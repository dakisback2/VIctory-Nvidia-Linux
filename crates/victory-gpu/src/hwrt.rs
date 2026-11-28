//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, VIctory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// Whether hardware RT-core raytracing is requested (`VICTORY_HW_RT=1`).
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1"))
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `VICTORY_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// Rockstar's custom GTA 6 XboxBvhBuilder formats (disassembled from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const ROCKSTAR_MESHLET_IFMT: u32 = 53;
const ROCKSTAR_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. Rockstar quant24 (16) is decoded to float3.
        1 | 2 | 5 | ROCKSTAR_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        ROCKSTAR_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    while cur < end {
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain VirtualQuery on a process VA.
        let got = unsafe { VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT {
            break;
        }
        if (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    cur.saturating_sub(addr)
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Decodes a Rockstar meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
fn decode_rockstar_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let max_vi_u16s = readable_len(vi_addr, 32 << 20) / 2;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let base_ptr = ib as *const u8;
    let packed_ptr = (ib + packed_tris_off) as *const u32;
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let m_off = 12usize + (meshlet_id as usize) * 16;
        // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(m_off).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        // SAFETY: `base_vi + max_loc < max_vi_u16s` verified by `readable_len`.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add((base_vi + i0_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i1_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i2_loc) as usize).read_unaligned(),
            )
        };
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        if u32::from(v0) >= vertex_count
            || u32::from(v1) >= vertex_count
            || u32::from(v2) >= vertex_count
        {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes a Rockstar 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
fn decode_rockstar_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        };
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    uint _pad;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= num_instances) return;

    uint src_off = src_bias + idx * 64;
    uint dst_off = idx * 64;

    uint4 d0 = g_src.Load4(src_off + 0);
    uint4 d1 = g_src.Load4(src_off + 16);
    uint4 d2 = g_src.Load4(src_off + 32);
    uint4 d3 = g_src.Load4(src_off + 48);

    uint c_lo = d3.z;
    uint c_hi = d3.w;
    uint h_lo = 0;
    uint h_hi = 0;
    bool found = false;

    if ((c_lo | c_hi) != 0) {
        uint slot = hash_u64(c_lo, c_hi) & table_mask;
        // Probe up to 64 slots (table load factor <= 0.5).
        [loop]
        for (uint step = 0; step < 64; ++step) {
            uint4 entry = g_table.Load4(((slot + step) & table_mask) * 16);
            if ((entry.x | entry.y) == 0) {
                break;
            }
            if (entry.x == c_lo && entry.y == c_hi) {
                h_lo = entry.z;
                h_hi = entry.w;
                found = true;
                break;
            }
        }
    }

    if (found) {
        d3.z = h_lo;
        d3.w = h_hi;
        uint dummy;
        g_stats.InterlockedAdd(0, 1, dummy);
    } else {
        // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
        d3.x &= 0x00FFFFFFu;
        d3.z = 0;
        d3.w = 0;
        if ((c_lo | c_hi) != 0) {
            uint prev;
            g_stats.InterlockedAdd(4, 1, prev);
            if (prev == 0) {
                g_stats.Store2(8, uint2(c_lo, c_hi));
            }
        }
    }

    g_dst.Store4(dst_off + 0, d0);
    g_dst.Store4(dst_off + 16, d1);
    g_dst.Store4(dst_off + 32, d2);
    g_dst.Store4(dst_off + 48, d3);
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

struct PreparedBlas<'a> {
    dest_va: u64,
    #[cfg(feature = "diagnostics")]
    is_rehydrate: bool,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    num_descs: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        // Defer GPU resource release past in-flight submissions.
        retire_resource(self.buffer.clone());
    }
}

struct ScratchPool {
    scratch: Option<(ID3D12Resource, u64)>,
    instances: Option<(ID3D12Resource, u64)>,
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Cache of decoded Rockstar meshlet index buffers (`(ib_va, icount, vcount, flip)` -> UPLOAD buffer).
    /// Skinned dynamic BLAS updates reuse the same immutable meshlet IB every frame.
    decoded_ibs: RwLock<HashMap<(u64, u32, u32, bool), Arc<DecodedIb>>>,
    pool: Mutex<ScratchPool>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
// 0: blas_builds, 1: blas_updates, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs, 9: decoded_meshlet_ibs

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            decoded_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                scratch: None,
                instances: None,
                postbuild,
                stats,
                stats_rb,
            }),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            num_descs: 0,
        }))
    }

    fn ensure_scratch(&self, list: &HostList, bytes: u64) -> Option<ID3D12Resource> {
        let need = bytes.max(256).next_multiple_of(65536);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ref buf, cap)) = pool.scratch
            && cap >= need
        {
            list.keep(buf);
            return Some(buf.clone());
        }
        let alloc = need.next_power_of_two().max(4 << 20);
        let buf = create_default_buffer(
            &self.device,
            alloc,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .ok()?;
        if let Some((old, _)) = pool.scratch.replace((buf.clone(), alloc)) {
            retire_resource(old);
        }
        list.keep(&buf);
        Some(buf)
    }

    fn ensure_instances(&self, list: &HostList, bytes: u64) -> Option<ID3D12Resource> {
        let need = bytes.max(256).next_multiple_of(4096);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ref buf, cap)) = pool.instances
            && cap >= need
        {
            list.keep(buf);
            return Some(buf.clone());
        }
        let alloc = need.next_power_of_two().max(256 << 10);
        let buf = create_default_buffer(
            &self.device,
            alloc,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .ok()?;
        if let Some((old, _)) = pool.instances.replace((buf.clone(), alloc)) {
            retire_resource(old);
        }
        list.keep(&buf);
        Some(buf)
    }

    /// Allocates or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy
    /// (`Arc::strong_count > 1`).
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        num_descs: u32,
        perform_update: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        if !perform_update {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update && existing.num_descs == num_descs))
                && Arc::strong_count(existing) == 1
            {
                return Some(existing.clone());
            }
        }
        // Round TLAS capacity up to a power of two so per-frame instance count
        // fluctuations reuse the same VRAM buffer and host GPU VA in place.
        let alloc_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4096)
        } else {
            need
        };
        let buffer = create_default_buffer(
            &self.device,
            alloc_size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            num_descs,
        });
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone());
        }
        if kind == AsKind::Tlas {
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    /// Looks up or decodes a Rockstar meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key) {
                list.keep(&entry.buffer);
                return Some((entry.gpu_va, entry.icount));
            }
        }
        let mut bytes = Vec::new();
        let (_, decoded_icount) =
            decode_rockstar_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb {
                buffer,
                gpu_va,
                icount: decoded_icount,
            })
        };
        list.keep(&entry.buffer);
        let ret = (entry.gpu_va, entry.icount);
        let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        cache.insert(key, entry);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some(ret)
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                // SAFETY: `plane_upload` allocated `len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
            }) else {
                prepared.clear();
                return;
            };
            list.keep(&buf);
            // SAFETY: live upload buffer kept on `list`.
            unsafe { buf.GetGPUVirtualAddress() }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute writes to VBs/IBs are visible to the RT builder.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier.clone()]) };

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let allow_update =
                (pb.flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: pb.flags,
                NumDescs: host_geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: host_geoms.as_ptr(),
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let Some(scratch) = self.ensure_scratch(list, info.ScratchDataSizeInBytes) else {
                continue;
            };
            let Some(dest_as) = self.alloc_or_reuse_as(
                pb.dest_va,
                AsKind::Blas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                host_geoms.len() as u32,
                false,
            ) else {
                continue;
            };
            list.keep(&dest_as.buffer);

            #[cfg(feature = "diagnostics")]
            list.gpu_breadcrumb(
                if pb.is_rehydrate { "hwrt_rehyd" } else { "hwrt_blas" },
                if pb.is_rehydrate { "rehydrate" } else { "blas" },
                [
                    host_geoms.len() as u32,
                    pb.dest_va as u32,
                    (pb.dest_va >> 32) as u32,
                ],
            );

            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                    },
                    None,
                );
                list4.ResourceBarrier(&[uav_barrier.clone()]);
            }
            self.emit_postbuild(list, list4, dest_as.gpu_va, pb.postbuild);
            if pb.was_update_req {
                STATS[1].fetch_add(1, Ordering::Relaxed);
            } else {
                STATS[0].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn execute_blas_batch(&self, list: &HostList, builds: &[OwnedBuild]) {
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let mut stage: Vec<u8> = Vec::new();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Always perform full BLAS rebuild rather than PERFORM_UPDATE:
            // DXR 1.1 requires exact flag/topology/vertex-count parity for
            // refits, and a mismatch hangs NVIDIA's BVH updater (Xid 109).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            for g in &b.geometries {
                match *g {
                    OwnedGeometry::Triangles {
                        flags: gflags,
                        transform3x4,
                        index_format,
                        vertex_format,
                        index_count,
                        vertex_count,
                        index_buffer,
                        vertex_buffer,
                        vertex_stride,
                    } => {
                        if vertex_buffer == 0 || vertex_count == 0 {
                            continue;
                        }
                        // Bit 15 of StrideInBytes is Rockstar's winding-flip flag
                        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
                        let flip_winding = (vertex_stride & 0x8000) != 0;
                        let actual_stride = vertex_stride & 0x7FFF;

                        let (vfmt, host_vb, vstride, vb_staged) =
                            if vertex_format == ROCKSTAR_QUANT24_VFMT {
                                let Some((vb_off, bias, scale, swizzle, first_pos)) =
                                    decode_rockstar_quant24_vb(
                                        vertex_buffer,
                                        vertex_count,
                                        actual_stride,
                                        &mut stage,
                                    )
                                else {
                                    static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                                    if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                                        tracing::warn!(
                                            rehydrate = b.is_rehydrate,
                                            dest = format_args!("{:#x}", b.dest_va),
                                            vb = format_args!("{vertex_buffer:#x}"),
                                            vertex_count,
                                            actual_stride,
                                            "hwrt: failed to decode Rockstar quant24 VB; skipping geometry"
                                        );
                                    }
                                    continue;
                                };
                                let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
                                if qn < 6 {
                                    tracing::debug!(
                                        idx = qn,
                                        rehydrate = b.is_rehydrate,
                                        dest = format_args!("{:#x}", b.dest_va),
                                        vcount = vertex_count,
                                        swizzle,
                                        bias = ?bias,
                                        scale = ?scale,
                                        v0 = ?first_pos,
                                        "hwrt: decoded Rockstar quant24 3D vertex buffer"
                                    );
                                }
                                (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
                            } else {
                                let vfmt = pc_vertex_format(vertex_format);
                                let Some(valign) = dxr_vertex_align(vfmt) else {
                                    static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                                    if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                                        tracing::warn!(
                                            console_fmt = vertex_format,
                                            pc_fmt = vfmt.0,
                                            rehydrate = b.is_rehydrate,
                                            "hwrt: unsupported BLAS vertex format; skipping geometry"
                                        );
                                    }
                                    continue;
                                };
                                let fmt_sz = format_bytes(vfmt);
                                let vstride = if actual_stride != 0 {
                                    actual_stride
                                } else {
                                    fmt_sz
                                };
                                let vbytes = u64::from(vertex_count.saturating_sub(1))
                                    .saturating_mul(vstride)
                                    .saturating_add(fmt_sz.max(vstride))
                                    .max(16);
                                let Some(sh) = crate::shadow::find(vertex_buffer, vbytes) else {
                                    continue;
                                };
                                sh.refresh(list, vertex_buffer, vbytes);
                                list.keep(&sh.buffer);
                                let host_vb = sh.gpu(vertex_buffer);
                                if host_vb == 0
                                    || !host_vb.is_multiple_of(valign)
                                    || !vstride.is_multiple_of(valign)
                                {
                                    continue;
                                }
                                (vfmt, host_vb, vstride, false)
                            };

                        let (host_ib, icount, ifmt_eff, vcount_eff, ib_staged) =
                            if index_format == ROCKSTAR_MESHLET_IFMT {
                                if index_buffer == 0 || index_count < 3 {
                                    continue;
                                }
                                if !b.is_rehydrate {
                                    // Dynamic/skinned BLASes rebuild every frame with the same
                                    // immutable meshlet IB: cache the decoded buffer once.
                                    let Some((ib_gpu, decoded_icount)) = self.cached_meshlet_ib(
                                        list,
                                        index_buffer,
                                        index_count,
                                        vertex_count,
                                        flip_winding,
                                    ) else {
                                        static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                                        if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                                            tracing::warn!(
                                                rehydrate = b.is_rehydrate,
                                                dest = format_args!("{:#x}", b.dest_va),
                                                ib = format_args!("{index_buffer:#x}"),
                                                index_count,
                                                vertex_count,
                                                "hwrt: failed to decode Rockstar meshlet IB; skipping geometry"
                                            );
                                        }
                                        continue;
                                    };
                                    (ib_gpu, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count, false)
                                } else {
                                    // Static rehydrated BLASes are built once: pack into the
                                    // shared batch upload chunk without allocating per-mesh buffers.
                                    let Some((ib_off, decoded_icount)) = decode_rockstar_meshlet_ib(
                                        index_buffer,
                                        index_count,
                                        vertex_count,
                                        flip_winding,
                                        &mut stage,
                                    ) else {
                                        static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                                        if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                                            tracing::warn!(
                                                rehydrate = b.is_rehydrate,
                                                dest = format_args!("{:#x}", b.dest_va),
                                                ib = format_args!("{index_buffer:#x}"),
                                                index_count,
                                                vertex_count,
                                                "hwrt: failed to decode Rockstar meshlet IB; skipping geometry"
                                            );
                                        }
                                        continue;
                                    };
                                    STATS[9].fetch_add(1, Ordering::Relaxed);
                                    (ib_off, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count, true)
                                }
                            } else {
                                let ifmt = pc_index_format(index_format);
                                if index_count > 0
                                    || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN)
                                {
                                    if index_buffer == 0
                                        || index_count < 3
                                        || !matches!(
                                            ifmt,
                                            DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT
                                        )
                                    {
                                        continue;
                                    }
                                    let icount = (index_count / 3) * 3;
                                    let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                                    let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                                    let Some(sh) = crate::shadow::find(index_buffer, ibytes) else {
                                        continue;
                                    };
                                    sh.refresh(list, index_buffer, ibytes);
                                    list.keep(&sh.buffer);
                                    let host_ib = sh.gpu(index_buffer);
                                    if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                                        continue;
                                    }
                                    let mut eff_vc = vertex_count;
                                    // Guard against OOB indices in CPU-readable index buffers.
                                    // Shared terrain/patch pools sometimes pass a sub-patch
                                    // `vertex_count` smaller than `max_idx + 1`: expand the
                                    // vertex count when the same shadow buffer covers it.
                                    if title_readable(index_buffer, ibytes) {
                                        let max_idx: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                                            // SAFETY: `title_readable` verified `ibytes`.
                                            unsafe {
                                                std::slice::from_raw_parts(
                                                    index_buffer as *const u16,
                                                    icount as usize,
                                                )
                                            }
                                            .iter()
                                            .copied()
                                            .max()
                                            .map_or(0, u32::from)
                                        } else {
                                            // SAFETY: `title_readable` verified `ibytes`.
                                            unsafe {
                                                std::slice::from_raw_parts(
                                                    index_buffer as *const u32,
                                                    icount as usize,
                                                )
                                            }
                                            .iter()
                                            .copied()
                                            .max()
                                            .unwrap_or(0)
                                        };
                                        if max_idx >= vertex_count {
                                            let exp_vc = max_idx.saturating_add(1);
                                            let exp_bytes = u64::from(max_idx)
                                                .saturating_mul(vstride)
                                                .saturating_add(format_bytes(vfmt).max(vstride));
                                            if !vb_staged
                                                && let Some(sh_exp) =
                                                    crate::shadow::find(vertex_buffer, exp_bytes)
                                                && sh_exp.gpu(vertex_buffer) == host_vb
                                            {
                                                sh_exp.refresh(list, vertex_buffer, exp_bytes);
                                                list.keep(&sh_exp.buffer);
                                                eff_vc = exp_vc;
                                            } else {
                                                static OOB_IB: AtomicU64 = AtomicU64::new(0);
                                                if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                                                    tracing::warn!(
                                                        rehydrate = b.is_rehydrate,
                                                        dest = format_args!("{:#x}", b.dest_va),
                                                        console_ifmt = index_format,
                                                        vertex_count,
                                                        icount,
                                                        max_idx,
                                                        "hwrt: BLAS standard IB has OOB index; skipping geometry"
                                                    );
                                                }
                                                continue;
                                            }
                                        }
                                    }
                                    (host_ib, icount, ifmt, eff_vc, false)
                                } else {
                                    let vc = (vertex_count / 3) * 3;
                                    if vc < 3 {
                                        continue;
                                    }
                                    (0, 0, DXGI_FORMAT_UNKNOWN, vc, false)
                                }
                            };

                        let (host_tx, tx_staged) = if transform3x4 != 0 {
                            if let Some(sh) = crate::shadow::find(transform3x4, 48) {
                                sh.refresh(list, transform3x4, 48);
                                list.keep(&sh.buffer);
                                let tx = sh.gpu(transform3x4);
                                if tx.is_multiple_of(16) {
                                    (tx, false)
                                } else if title_readable(transform3x4, 48) {
                                    let tx_off = align_stage(&mut stage);
                                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                                    let slice = unsafe {
                                        std::slice::from_raw_parts(transform3x4 as *const u8, 48)
                                    };
                                    stage.extend_from_slice(slice);
                                    (tx_off, true)
                                } else {
                                    (0, false)
                                }
                            } else {
                                (0, false)
                            }
                        } else {
                            (0, false)
                        };

                        let gi = host_geoms.len();
                        if vb_staged {
                            patches.push((gi, 1));
                        }
                        if ib_staged {
                            patches.push((gi, 2));
                        }
                        if tx_staged {
                            patches.push((gi, 3));
                        }
                        host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                    Transform3x4: host_tx,
                                    IndexFormat: ifmt_eff,
                                    VertexFormat: vfmt,
                                    IndexCount: icount,
                                    VertexCount: vcount_eff,
                                    IndexBuffer: host_ib,
                                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                        StartAddress: host_vb,
                                        StrideInBytes: vstride,
                                    },
                                },
                            },
                        });
                    }
                    OwnedGeometry::Aabbs {
                        flags: gflags,
                        count,
                        start_address,
                        stride,
                    } => {
                        if start_address == 0 || count == 0 || stride < 24 {
                            continue;
                        }
                        let bytes = count.saturating_mul(stride);
                        let Some(sh) = crate::shadow::find(start_address, bytes) else {
                            continue;
                        };
                        sh.refresh(list, start_address, bytes);
                        list.keep(&sh.buffer);
                        let host_aabb = sh.gpu(start_address);
                        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
                            continue;
                        }
                        host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                    AABBCount: count,
                                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                        StartAddress: host_aabb,
                                        StrideInBytes: stride,
                                    },
                                },
                            },
                        });
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    #[cfg(feature = "diagnostics")]
                    is_rehydrate: b.is_rehydrate,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared);
    }

    fn execute_build(
        &self,
        list: &HostList,
        state: &mut crate::draw::State,
        b: &OwnedBuild,
    ) {
        if !b.is_tlas {
            self.execute_blas_batch(list, std::slice::from_ref(b));
            return;
        }
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if n > 0 && b.instance_descs_va != 0 {
                let ibytes = u64::from(n) * 64;
                let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs shadow not found"
                    );
                    return;
                };
                src_shadow.refresh(list, b.instance_descs_va, ibytes);
                list.keep(&src_shadow.buffer);
                let src_gpu = src_shadow.gpu(b.instance_descs_va);
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                let Some(dst_inst_buf) = self.ensure_instances(list, ibytes) else {
                    return;
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings!
                // Generous capacity handles BLASes added concurrently by thin workers.
                let approx_blas = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let cap = ((approx_blas + 4096) * 2).next_power_of_two().max(4096) as u32;
                let table_bytes = u64::from(cap) * 16;
                let Some(table_buf) = list.plane_upload(table_bytes, (0, 0), move |dst_ptr| {
                    // Fill hash table at submission time with the freshest BLAS map!
                    let Some(mgr) = manager() else { return };
                    // SAFETY: plane_upload allocated `table_bytes` zero-initialized or writable bytes.
                    let table = unsafe {
                        std::slice::from_raw_parts_mut(dst_ptr as *mut [u64; 2], cap as usize)
                    };
                    table.fill([0, 0]);
                    let mask = (cap - 1) as usize;
                    let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
                    let mut inserted = 0usize;
                    let limit = (cap as usize * 3) / 4;
                    for (&c_va, entry) in map.iter() {
                        if entry.kind != AsKind::Blas || c_va == 0 {
                            continue;
                        }
                        if inserted >= limit {
                            break;
                        }
                        let mut slot = (hash_u64(c_va) as usize) & mask;
                        for _ in 0..64 {
                            if table[slot][0] == 0 {
                                table[slot] = [c_va, entry.gpu_va];
                                inserted += 1;
                                break;
                            }
                            slot = (slot + 1) & mask;
                        }
                    }
                }) else {
                    return;
                };
                list.keep(&table_buf);

                let stats_buf = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    pool.stats.clone()
                };

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 4] = [n, cap - 1, src_bias, 0];
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                #[cfg(feature = "diagnostics")]
                list.gpu_breadcrumb("hwrt_remap", "remap", [n, cap, src_bias]);
                // SAFETY: open list, live buffers kept on list, state clobber flagged below.
                unsafe {
                    list4.ResourceBarrier(&[uav_barrier.clone()]);
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    list4.ResourceBarrier(&[inst_to_read]);
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                state.clobber_compute();
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let Some(scratch) = self.ensure_scratch(list, info.ScratchDataSizeInBytes) else {
                return;
            };
            let Some(dest_as) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                inputs.NumDescs,
                false,
            ) else {
                return;
            };
            list.keep(&dest_as.buffer);

            #[cfg(feature = "diagnostics")]
            list.gpu_breadcrumb(
                "hwrt_tlas",
                "tlas",
                [inputs.NumDescs, b.dest_va as u32, (b.dest_va >> 32) as u32],
            );
            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                    },
                    None,
                );
                if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            self.emit_postbuild(list, &list4, dest_as.gpu_va, &b.postbuild);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if tlas_n <= 5 || tlas_n.is_multiple_of(600) {
                let (remap_matched, remap_missed, first_missed_blas) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 16);
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_updates = STATS[1].load(Ordering::Relaxed),
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 || info_type == 0x10 {
                continue;
            }
            let (pc_type, bytes) = match info_type {
                0 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE, 8u64),
                2 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16u64),
                3 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE, 8u64),
                _ => continue,
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes(list, dest_va, bytes);
            list.keep(&sh.buffer);
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            #[cfg(feature = "diagnostics")]
            list.gpu_breadcrumb("hwrt_postbuild", "pb", [info_type, bytes as u32, dest_va as u32]);
            // SAFETY: open list, live buffers kept on list.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[to_src]);
                list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[to_uav]);
            }
        }
    }

    fn execute_copy(&self, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&src).cloned() {
            // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
            // so a future build/update at `src` allocates a fresh buffer without
            // mutating `dest`!
            map.insert(dest, existing);
            STATS[4].fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == ROCKSTAR_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = info.ResultDataMaxSizeInBytes.max(256).next_multiple_of(256);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    crate::list::record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Executes a recorded `HwRtOp` on a real `HostList` (called directly or by `list::thin`).
pub(crate) fn execute_op(list: &HostList, state: &mut crate::draw::State, op: HwRtOp) {
    let Some(mgr) = manager() else { return };
    match op {
        HwRtOp::Build(builds) => {
            let mut i = 0;
            while i < builds.len() {
                if builds[i].is_tlas {
                    mgr.execute_build(list, state, &builds[i]);
                    i += 1;
                } else {
                    let start = i;
                    while i < builds.len() && !builds[i].is_tlas {
                        i += 1;
                    }
                    mgr.execute_blas_batch(list, &builds[start..i]);
                }
            }
        }
        HwRtOp::Copy { dest, src, mode } => mgr.execute_copy(dest, src, mode),
    }
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            list.keep(&entry.buffer);
            return entry.gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return Some((entry.gpu_va, entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    if len == 0 || !requested() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    map.retain(|&va, _| !(lo <= va && va < hi));
    let removed = before - map.len();
    drop(map);
    {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ibs.retain(|&(ib_va, ..), _| !(lo <= ib_va && ib_va < hi));
    }
    if removed > 0 {
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::Dxc::*;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{GUID, HRESULT as WinHr, PCWSTR};

    fn dxc_compile_and_disasm(source: &str, entry: &str, profile: &str) -> (Vec<u8>, String) {
        type Create = unsafe extern "system" fn(
            *const GUID,
            *const GUID,
            *mut *mut std::ffi::c_void,
        ) -> WinHr;
        unsafe {
            let module = LoadLibraryW(windows::core::w!("dxcompiler.dll"))
                .expect("load dxcompiler.dll");
            let sym = GetProcAddress(module, windows::core::s!("DxcCreateInstance"))
                .expect("DxcCreateInstance");
            let create: Create = std::mem::transmute(sym);
            let mut raw = std::ptr::null_mut();
            create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw)
                .ok()
                .expect("create IDxcCompiler3");
            let compiler = IDxcCompiler3::from_raw(raw);

            let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
            let owned = [
                wide("-T"),
                wide(profile),
                wide("-E"),
                wide(entry),
                wide("-O3"),
            ];
            let args: Vec<PCWSTR> = owned.iter().map(|a| PCWSTR(a.as_ptr())).collect();
            let buf = DxcBuffer {
                Ptr: source.as_ptr().cast(),
                Size: source.len(),
                Encoding: DXC_CP_UTF8.0,
            };
            let res: IDxcResult = compiler
                .Compile(&buf, Some(&args), None)
                .expect("DXC Compile");
            let status = res.GetStatus().expect("GetStatus");
            if status.is_err() {
                let err_txt = res
                    .GetErrorBuffer()
                    .map(|b| {
                        String::from_utf8_lossy(std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        ))
                        .into_owned()
                    })
                    .unwrap_or_default();
                panic!("DXC compile failed ({status:?}): {err_txt}");
            }
            let blob = res.GetResult().expect("GetResult");
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            )
            .to_vec();

            let dbuf = DxcBuffer {
                Ptr: bytes.as_ptr().cast(),
                Size: bytes.len(),
                Encoding: 0,
            };
            let dres: IDxcResult = compiler.Disassemble(&dbuf).expect("DXC Disassemble");
            let dblob = dres.GetResult().expect("Disassemble GetResult");
            let disasm = String::from_utf8_lossy(std::slice::from_raw_parts(
                dblob.GetBufferPointer().cast::<u8>(),
                dblob.GetBufferSize(),
            ))
            .into_owned();
            (bytes, disasm)
        }
    }

    fn make_buffer(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        bytes: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap_type,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes.max(256),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut res,
                )
                .expect("CreateCommittedResource");
        }
        res.expect("buffer")
    }

    #[test]
    fn dxr11_hardware_probe_and_dump() {
        let Some(host) = crate::host::host() else {
            return;
        };
        assert!(supported(&host.device), "host GPU does not support DXR 1.1");

        const HLSL: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0, space=1), UAV(u0, space=1), RootConstants(num32BitConstants=4, b0, space=0)"
cbuffer Params : register(b0, space0) { uint ray_flags; uint mask; uint commit_nonopaque; uint abort_after_first; };
RaytracingAccelerationStructure g_tlas : register(t0, space1);
RWByteAddressBuffer g_out : register(u0, space1);

[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    RayDesc ray;
    ray.Origin = float3(0.25, 0.25, -2.0);
    ray.TMin = 0.001;
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMax = 100.0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, ray_flags, mask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && commit_nonopaque != 0) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    g_out.Store4(0, uint4(q.CommittedStatus(), asuint(q.CommittedRayT()), asuint(q.CommittedTriangleBarycentrics().x), asuint(q.CommittedTriangleBarycentrics().y)));
    g_out.Store4(16, uint4(q.CommittedTriangleFrontFace() ? 1u : 0u, q.CommittedInstanceID(), q.CommittedInstanceIndex(), q.CommittedInstanceContributionToHitGroupIndex()));
}
"#;
        let (dxil, _) = dxc_compile_and_disasm(HLSL, "main", "cs_6_6");
        let mgr = manager().expect("HwRtManager init");
        assert_ne!(mgr.empty_tlas.gpu_va, 0);

        // End-to-end test through HwRtManager:
        // 1. Build BLAS at fake console VA 0x1000_0000 from title-RAM vertex buffer.
        // 2. Copy (COMPACT) BLAS to fake console VA 0x2000_0000.
        // 3. Build TLAS at fake console VA 0x3000_0000 with 2 instances:
        //    - instance 0 pointing to MISSING console BLAS VA 0xDEAD_BEEF (must be safely masked off!)
        //    - instance 1 pointing to COPIED console BLAS VA 0x2000_0000 (InstanceID=0x777, Contrib=0x33)
        // 4. Trace ray via RayQuery against `tlas_gpu_va(0x3000_0000)` and assert exact hit!
        let verts: Box<[f32; 9]> = Box::new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let vb_va = verts.as_ptr() as u64;
        let insts: Box<[D3D12_RAYTRACING_INSTANCE_DESC; 2]> = Box::new([
            D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0x999 | (0xFF << 24),
                _bitfield2: 0x11,
                AccelerationStructure: 0xDEAD_BEEF_0000,
            },
            D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: 0x777 | (0xFF << 24),
                _bitfield2: 0x33,
                AccelerationStructure: 0x2000_0000,
            },
        ]);
        let inst_va = insts.as_ptr() as u64;
        let postbuild_box: Box<[u64; 2]> = Box::new([0, 0]);
        let pb_va = postbuild_box.as_ptr() as u64;

        let list = host.new_list().expect("new_list");
        let mut draw_state = crate::draw::State::default();

        // 1. Build BLAS + request CURRENT_SIZE postbuild info
        mgr.execute_build(
            &list,
            &mut draw_state,
            &OwnedBuild {
                dest_va: 0x1000_0000,
                is_tlas: false,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
                num_descs: 1,
                instance_descs_va: 0,
                geometries: vec![OwnedGeometry::Triangles {
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
                    index_count: 0,
                    vertex_count: 3,
                    index_buffer: 0,
                    vertex_buffer: vb_va,
                    vertex_stride: 12,
                }],
                postbuild: vec![(pb_va, 3)],
            },
        );
        // 2. Compact/copy BLAS 0x1000_0000 -> 0x2000_0000
        mgr.execute_copy(0x2000_0000, 0x1000_0000, 1);
        // 3. Build TLAS at 0x3000_0000 (runs GPU remap_instances shader + DXR TLAS build!)
        mgr.execute_build(
            &list,
            &mut draw_state,
            &OwnedBuild {
                dest_va: 0x3000_0000,
                is_tlas: true,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
                num_descs: 2,
                instance_descs_va: inst_va,
                geometries: Vec::new(),
                postbuild: Vec::new(),
            },
        );

        let host_tlas_va = tlas_gpu_va(&list, 0x3000_0000);
        assert_ne!(host_tlas_va, mgr.empty_tlas.gpu_va);

        let out_uav = make_buffer(
            &host.device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let readback = make_buffer(
            &host.device,
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &dxil).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            list.keep(&root);
            list.keep(&pso);
            list.keep(&out_uav);
            list.keep(&readback);
            let params: [u32; 4] = [0, 0xFF, 1, 0];
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootShaderResourceView(0, host_tlas_va);
            list.list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstants(2, 4, params.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&out_uav),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            }]);
            list.list.CopyBufferRegion(&readback, 0, &out_uav, 0, 32);
        }

        unsafe { list.list.Close().expect("Close") };
        host.execute(&[&list]);
        let _ = (&verts, &insts);

        unsafe {
            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let out = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 8).to_vec();
            readback.Unmap(0, None);
            assert_eq!(out[0], 1, "expected COMMITTED_TRIANGLE_HIT");
            assert!((f32::from_bits(out[1]) - 2.0).abs() < 1e-4, "t={}", f32::from_bits(out[1]));
            assert_eq!(out[5], 0x777, "InstanceID from remapped copied BLAS");
            assert_eq!(out[6], 1, "InstanceIndex (slot 1; slot 0 was missing BLAS)");
            assert_eq!(out[7], 0x33, "InstanceContributionToHitGroupIndex");
            assert!(postbuild_box[0] > 0, "CURRENT_SIZE postbuild info must be copied back to title RAM");
        }
    }
}
