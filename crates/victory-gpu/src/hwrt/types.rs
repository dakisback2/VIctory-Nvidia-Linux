//! Xbox DXR ABI structs, geometry/format conversion, meshlet decoders, and instance-remap HLSL.

use super::*;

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
    pub source_va: u64,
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
pub(super) unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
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
pub(super) fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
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
pub(super) const ROCKSTAR_MESHLET_IFMT: u32 = 53;
pub(super) const ROCKSTAR_QUANT24_VFMT: u32 = 16;

pub(super) fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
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
pub(super) fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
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

pub(super) fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        ROCKSTAR_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

pub(super) fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`).
pub(super) fn readable_len(addr: u64, max_bytes: u64) -> u64 {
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
    // Lock-free fast path for committed mapped title views (`MAPPED_VIEWS`
    // bitmap in `views.rs`), avoiding `VirtualQuery` kernel transitions on
    // every meshlet IB / quant24 VB decode and `sweep_unused` probe.
    if let (Ok(at), Ok(len)) = (usize::try_from(addr), usize::try_from(max_bytes))
        && at.checked_add(len).is_some()
        && crate::views::shown_bytes(at, len) == Some(max_bytes)
    {
        return max_bytes;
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

pub(super) fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

/// Scans a CPU-readable standard `R16_UINT` or `R32_UINT` index buffer and
/// returns its maximum vertex index, or `None` if the buffer is not readable.
pub(super) fn scan_std_ib_max(index_buffer: u64, icount: u32, is_u16: bool) -> Option<u32> {
    let isize = if is_u16 { 2u64 } else { 4u64 };
    let ibytes = u64::from(icount).saturating_mul(isize).max(4);
    if !index_buffer.is_multiple_of(isize) {
        return None;
    }
    // Hold `MAPPING.read()` across the readability check and raw slice scan so
    // a concurrent `xmem` unmap cannot race between `shown_bytes`/`VirtualQuery`
    // and dereference.
    let _reading = crate::watch::title_memory_reading();
    if !title_readable(index_buffer, ibytes) {
        return None;
    }
    if is_u16 {
        // SAFETY: `index_buffer` is 2-byte aligned and `title_readable` verified `ibytes`.
        let slice = unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) };
        Some(slice.iter().copied().max().map_or(0, u32::from))
    } else {
        // SAFETY: `index_buffer` is 4-byte aligned and `title_readable` verified `ibytes`.
        let slice = unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) };
        Some(slice.iter().copied().max().unwrap_or(0))
    }
}

#[inline]
pub(super) fn align_stage(stage: &mut Vec<u8>) -> u64 {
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
pub(super) fn decode_rockstar_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return None;
    }
    // Hold `MAPPING.read()` across all readability probes and raw title-memory
    // reads so a concurrent `xmem` unmap cannot race with decoding.
    let _reading = crate::watch::title_memory_reading();
    if !title_readable(ib, 12) {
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
    let base_ptr = ib as *const u8;
    // Compute the tight upper bound on vertex-index reads from reachable
    // meshlet headers (`meshlet_id` is 11 bits -> at most 2048 headers, and
    // each local index is 7 bits -> `base_vi + 127`), avoiding a 32 MiB
    // `VirtualQuery` walk across unrelated VA regions.
    let reachable_meshlets = (num_meshlets as usize).min(2048);
    let mut max_base_vi = 0u32;
    for m in 0..reachable_meshlets {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(12 + m * 16).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        if base_vi > max_base_vi {
            max_base_vi = base_vi;
        }
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let vi_probe_bytes = u64::from(max_base_vi.saturating_add(128))
        .saturating_mul(2)
        .min(32 << 20);
    let max_vi_u16s = readable_len(vi_addr, vi_probe_bytes) / 2;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_off = align_stage(stage);
    let out_start = stage.len();
    let out_bytes = (tris as usize).checked_mul(6)?;
    let new_len = out_start.checked_add(out_bytes)?;
    stage.reserve(out_bytes);
    let dst_base = stage.as_mut_ptr();
    let packed_ptr = (ib + packed_tris_off) as *const u32;
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;
    let mut prev_meshlet_id = u32::MAX;
    let mut prev_base_vi = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            // SAFETY: `stage` reserved `out_start + tris * 6` writable bytes.
            unsafe { dst_base.add(out_start + t * 6).cast::<[u8; 6]>().write([0; 6]) };
            continue;
        }
        let base_vi = if meshlet_id == prev_meshlet_id {
            prev_base_vi
        } else {
            let m_off = 12usize + (meshlet_id as usize) * 16;
            // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
            let (m0, m1) = unsafe {
                let mp = base_ptr.add(m_off).cast::<u32>();
                (mp.read_unaligned(), mp.add(1).read_unaligned())
            };
            let b = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
            prev_meshlet_id = meshlet_id;
            prev_base_vi = b;
            b
        };
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            // SAFETY: `stage` reserved `out_start + tris * 6` writable bytes.
            unsafe { dst_base.add(out_start + t * 6).cast::<[u8; 6]>().write([0; 6]) };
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
            // SAFETY: `stage` reserved `out_start + tris * 6` writable bytes.
            unsafe { dst_base.add(out_start + t * 6).cast::<[u8; 6]>().write([0; 6]) };
            continue;
        }
        // SAFETY: `stage` reserved `out_start + tris * 6` writable bytes.
        unsafe {
            let out = dst_base.add(out_start + t * 6);
            out.cast::<[u8; 2]>().write(v0.to_le_bytes());
            out.add(2).cast::<[u8; 2]>().write(v1.to_le_bytes());
            out.add(4).cast::<[u8; 2]>().write(v2.to_le_bytes());
        }
    }
    // SAFETY: every iteration `t in 0..tris` initialized all 6 bytes at `out_start + t * 6`.
    unsafe { stage.set_len(new_len) };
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
pub(super) fn decode_rockstar_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    let total_bytes = vbytes.checked_add(0x20)?;
    // Hold `MAPPING.read()` across the readability probe and raw vertex reads
    // so a concurrent `xmem` unmap cannot race with decoding.
    let _reading = crate::watch::title_memory_reading();
    if !title_readable(vb_va - 0x20, total_bytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20 + vbytes)` verified.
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
    let out_start = stage.len();
    let out_bytes = (vcount as usize).checked_mul(12)?;
    let new_len = out_start.checked_add(out_bytes)?;
    stage.reserve(out_bytes);
    let dst_base = stage.as_mut_ptr();
    let stride_usize = actual_stride as usize;
    let src_base = vb_va as *const u8;
    let (s0, s1, s2) = (scale[0], scale[1], scale[2]);
    let (b0, b1, b2) = (bias[0], bias[1], bias[2]);

    // Hoist swizzle dispatch outside the vertex loop and write directly into
    // reserved output memory with no branch inside the loop so LLVM auto-vectorizes on Zen 5.
    #[inline(always)]
    unsafe fn write_pos(dst: *mut u8, p: [f32; 3]) {
        // SAFETY: caller ensures `dst` points to 12 writable bytes.
        unsafe {
            dst.cast::<[u8; 4]>().write(p[0].to_le_bytes());
            dst.add(4).cast::<[u8; 4]>().write(p[1].to_le_bytes());
            dst.add(8).cast::<[u8; 4]>().write(p[2].to_le_bytes());
        }
    }

    match swizzle {
        0 => {
            for i in 0..vcount as usize {
                // SAFETY: `title_readable(vb_va - 0x20, 0x20 + vbytes)` covers all vertices.
                let (w0, w1) = unsafe {
                    let p = src_base.add(i * stride_usize).cast::<u32>();
                    (p.read_unaligned(), p.add(1).read_unaligned())
                };
                let q0 = w0 >> 8;
                let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
                let q2 = w1 >> 16;
                let pos = [s2.mul_add(q2 as f32, b2), s1.mul_add(q1 as f32, b1), s0.mul_add(q0 as f32, b0)];
                // SAFETY: `stage` reserved `out_start + vcount * 12` writable bytes.
                unsafe { write_pos(dst_base.add(out_start + i * 12), pos) };
            }
        }
        1 => {
            for i in 0..vcount as usize {
                // SAFETY: `title_readable(vb_va - 0x20, 0x20 + vbytes)` covers all vertices.
                let (w0, w1) = unsafe {
                    let p = src_base.add(i * stride_usize).cast::<u32>();
                    (p.read_unaligned(), p.add(1).read_unaligned())
                };
                let q0 = w0 >> 8;
                let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
                let q2 = w1 >> 16;
                let pos = [s1.mul_add(q1 as f32, b1), s2.mul_add(q2 as f32, b2), s0.mul_add(q0 as f32, b0)];
                // SAFETY: `stage` reserved `out_start + vcount * 12` writable bytes.
                unsafe { write_pos(dst_base.add(out_start + i * 12), pos) };
            }
        }
        _ => {
            for i in 0..vcount as usize {
                // SAFETY: `title_readable(vb_va - 0x20, 0x20 + vbytes)` covers all vertices.
                let (w0, w1) = unsafe {
                    let p = src_base.add(i * stride_usize).cast::<u32>();
                    (p.read_unaligned(), p.add(1).read_unaligned())
                };
                let q0 = w0 >> 8;
                let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
                let q2 = w1 >> 16;
                let pos = [s0.mul_add(q0 as f32, b0), s1.mul_add(q1 as f32, b1), s2.mul_add(q2 as f32, b2)];
                // SAFETY: `stage` reserved `out_start + vcount * 12` writable bytes.
                unsafe { write_pos(dst_base.add(out_start + i * 12), pos) };
            }
        }
    }
    // SAFETY: every vertex `0..vcount` wrote 12 bytes to `out_start + i * 12`.
    unsafe { stage.set_len(new_len) };
    let first = &stage[out_start..out_start + 12];
    let first_pos = [
        f32::from_le_bytes(first[0..4].try_into().unwrap()),
        f32::from_le_bytes(first[4..8].try_into().unwrap()),
        f32::from_le_bytes(first[8..12].try_into().unwrap()),
    ];
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
pub(super) const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint _reserved;
    uint src_bias;
    uint record_stats;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
ByteAddressBuffer g_meta : register(t2);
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
    bool found = false;
    if (idx < num_instances) {
        uint2 meta = g_meta.Load2(0);
        uint table_base = meta.x;
        uint table_mask = meta.y;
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
        uint hit_slot = 0;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint probe = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(table_base + probe * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    h_lo = entry.z;
                    h_hi = entry.w;
                    hit_slot = probe;
                    found = true;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            // Bit 1 of `record_stats`: stamp `hit_slot` into the 16 KiB BLAS
            // liveness bitset at `g_stats[16..16400)` (up to 131,072 slots).
            // Pre-checking the bit avoids atomic contention on shared BLASes.
            if ((record_stats & 2u) != 0u && hit_slot < 131072u) {
                uint word_off = 16u + (hit_slot >> 5) * 4u;
                uint bit = 1u << (hit_slot & 31u);
                if ((g_stats.Load(word_off) & bit) == 0u) {
                    uint dummy;
                    g_stats.InterlockedOr(word_off, bit, dummy);
                }
            }
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if ((record_stats & 1u) != 0u && (c_lo | c_hi) != 0) {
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

    if ((record_stats & 1u) != 0u) {
        uint wave_matched = WaveActiveCountBits(found);
        if (WaveIsFirstLane() && wave_matched != 0u) {
            uint dummy;
            g_stats.InterlockedAdd(0, wave_matched, dummy);
        }
    }
}
"#;

/// Pure hysteresis capacity selector for the TLAS BLAS-remap hash table.
pub(super) fn tlas_table_cap_for(approx_blas: usize, cached_cap: u32) -> u32 {
    let needed = approx_blas.saturating_add(256).saturating_mul(2);
    let min_cap = needed.checked_next_power_of_two().unwrap_or(1 << 20).clamp(4096, 1 << 20) as u32;
    if cached_cap >= min_cap && cached_cap <= min_cap.saturating_mul(2) {
        cached_cap
    } else {
        min_cap
    }
}

#[inline]
pub(super) fn hash_u64(va: u64) -> u32 {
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

