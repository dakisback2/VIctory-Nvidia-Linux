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
            source_va: 0,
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
            source_va: 0,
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

#[test]
fn dxr11_blas_refit_and_concurrent_batch() {
    let Some(host) = crate::host::host() else {
        return;
    };
    assert!(supported(&host.device), "host GPU does not support DXR 1.1");

    const HLSL: &str = r#"
#define RS "SRV(t0, space=1), UAV(u0, space=1)"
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
q.TraceRayInline(g_tlas, 0, 0xFF, ray);
while (q.Proceed()) {}
g_out.Store4(0, uint4(q.CommittedStatus(), asuint(q.CommittedRayT()), q.CommittedInstanceID(), q.CommittedInstanceIndex()));
}
"#;
    let (dxil, _) = dxc_compile_and_disasm(HLSL, "main", "cs_6_6");
    let mgr = manager().expect("HwRtManager init");

    // Two dynamic triangles initially at z = 0.0 (tri A) and z = 5.0 (tri B).
    let mut verts_a: Box<[f32; 9]> = Box::new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let mut verts_b: Box<[f32; 9]> = Box::new([0.0, 0.0, 5.0, 1.0, 0.0, 5.0, 0.0, 1.0, 5.0]);
    let vb_a = verts_a.as_ptr() as u64;
    let vb_b = verts_b.as_ptr() as u64;
    let insts: Box<[D3D12_RAYTRACING_INSTANCE_DESC; 2]> = Box::new([
        D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            _bitfield1: 0xAAA | (0xFF << 24),
            _bitfield2: 0,
            AccelerationStructure: 0x4100_0000,
        },
        D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            _bitfield1: 0xBBB | (0xFF << 24),
            _bitfield2: 0,
            AccelerationStructure: 0x4200_0000,
        },
    ]);
    let inst_va = insts.as_ptr() as u64;

    let build_flags = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0)
        as u32;
    let update_flags = build_flags
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;

    let make_tri = |vb: u64| OwnedGeometry::Triangles {
        flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
        transform3x4: 0,
        index_format: 0,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
        index_count: 0,
        vertex_count: 3,
        index_buffer: 0,
        vertex_buffer: vb,
        vertex_stride: 12,
    };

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
    let (root, pso) = unsafe {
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
        (root, pso)
    };

    let trace_once = |tlas_va: u64| -> [u32; 4] {
        let list = host.new_list().expect("new_list");
        let host_tlas_va = tlas_gpu_va(&list, tlas_va);
        assert_ne!(host_tlas_va, mgr.empty_tlas.gpu_va);
        unsafe {
            list.keep(&root);
            list.keep(&pso);
            list.keep(&out_uav);
            list.keep(&readback);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootShaderResourceView(0, host_tlas_va);
            list.list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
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
            list.list.CopyBufferRegion(&readback, 0, &out_uav, 0, 16);
            list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&out_uav),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            }]);
            list.list.Close().expect("Close");
        }
        host.execute(&[&list]);
        unsafe {
            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let words = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 4);
            let res = [words[0], words[1], words[2], words[3]];
            readback.Unmap(0, None);
            res
        }
    };

    // Pass 1: Concurrent batched initial build of both BLASes + TLAS.
    let waves_before = STATS[11].load(Ordering::Relaxed);
    {
        let list = host.new_list().expect("new_list");
        let mut draw_state = crate::draw::State::default();
        mgr.execute_blas_batch(
            &list,
            &[
                OwnedBuild {
                    dest_va: 0x4100_0000,
                    source_va: 0,
                    is_tlas: false,
                    is_rehydrate: false,
                    flags: build_flags,
                    num_descs: 1,
                    instance_descs_va: 0,
                    geometries: vec![make_tri(vb_a)],
                    postbuild: Vec::new(),
                },
                OwnedBuild {
                    dest_va: 0x4200_0000,
                    source_va: 0,
                    is_tlas: false,
                    is_rehydrate: false,
                    flags: build_flags,
                    num_descs: 1,
                    instance_descs_va: 0,
                    geometries: vec![make_tri(vb_b)],
                    postbuild: Vec::new(),
                },
            ],
        );
        mgr.execute_build(
            &list,
            &mut draw_state,
            &OwnedBuild {
                dest_va: 0x4300_0000,
                source_va: 0,
                is_tlas: true,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
                    as u32,
                num_descs: 2,
                instance_descs_va: inst_va,
                geometries: Vec::new(),
                postbuild: Vec::new(),
            },
        );
        unsafe { list.list.Close().expect("Close") };
        host.execute(&[&list]);
    }
    assert_eq!(
        STATS[11].load(Ordering::Relaxed) - waves_before,
        1,
        "2 independent BLAS builds must run in 1 concurrent wave"
    );
    let hit1 = trace_once(0x4300_0000);
    assert_eq!(hit1[0], 1, "initial hit");
    assert!((f32::from_bits(hit1[1]) - 2.0).abs() < 1e-4, "t1={}", f32::from_bits(hit1[1]));
    assert_eq!(hit1[2], 0xAAA);

    // Pass 2: Move tri A behind tri B (z = 10.0) and move tri B to z = 0.5,
    // then perform in-place concurrent DXR 1.1 PERFORM_UPDATE refits!
    for z in [2usize, 5, 8] {
        verts_a[z] = 10.0;
        verts_b[z] = 0.5;
    }
    let ver_before = mgr.as_map_version.load(Ordering::Relaxed);
    let refits_before = STATS[1].load(Ordering::Relaxed);
    let waves_before = STATS[11].load(Ordering::Relaxed);
    {
        let list = host.new_list().expect("new_list");
        let mut draw_state = crate::draw::State::default();
        mgr.execute_blas_batch(
            &list,
            &[
                OwnedBuild {
                    dest_va: 0x4100_0000,
                    source_va: 0x4100_0000,
                    is_tlas: false,
                    is_rehydrate: false,
                    flags: update_flags,
                    num_descs: 1,
                    instance_descs_va: 0,
                    geometries: vec![make_tri(vb_a)],
                    postbuild: Vec::new(),
                },
                OwnedBuild {
                    dest_va: 0x4200_0000,
                    source_va: 0x4200_0000,
                    is_tlas: false,
                    is_rehydrate: false,
                    flags: update_flags,
                    num_descs: 1,
                    instance_descs_va: 0,
                    geometries: vec![make_tri(vb_b)],
                    postbuild: Vec::new(),
                },
            ],
        );
        mgr.execute_build(
            &list,
            &mut draw_state,
            &OwnedBuild {
                dest_va: 0x4300_0000,
                source_va: 0,
                is_tlas: true,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0
                    as u32,
                num_descs: 2,
                instance_descs_va: inst_va,
                geometries: Vec::new(),
                postbuild: Vec::new(),
            },
        );
        unsafe { list.list.Close().expect("Close") };
        host.execute(&[&list]);
    }
    assert_eq!(
        STATS[1].load(Ordering::Relaxed) - refits_before,
        2,
        "both BLASes must execute genuine DXR 1.1 PERFORM_UPDATE refits"
    );
    assert_eq!(
        STATS[11].load(Ordering::Relaxed) - waves_before,
        1,
        "2 independent BLAS refits must run in 1 concurrent wave"
    );
    assert_eq!(
        mgr.as_map_version.load(Ordering::Relaxed),
        ver_before,
        "in-place refits must not bump as_map_version"
    );
    let hit2 = trace_once(0x4300_0000);
    assert_eq!(hit2[0], 1, "post-refit hit");
    assert!(
        (f32::from_bits(hit2[1]) - 2.5).abs() < 1e-4,
        "expected refitted tri B at z=0.5 (t=2.5), got t={}",
        f32::from_bits(hit2[1])
    );
    assert_eq!(hit2[2], 0xBBB, "refitted tri B must now be closest hit");
    let _ = (&verts_a, &verts_b, &insts);
}

#[test]
fn hwrt_overlap_eviction_and_static_vs_dynamic_meshlet_ib_cache() {
    let Some(host) = crate::host::host() else {
        return;
    };
    if !supported(&host.device) {
        return;
    }
    let mgr = manager().expect("HwRtManager init");

    // Build a valid minimal Rockstar meshlet IB (1 meshlet, 1 triangle -> 3 u16 indices).
    // Header: w0 = num_meshlets(1), w1 = num_packed_tris(1), w2 = 0
    // Meshlet[0] (16 bytes): m0=0, m1=0 (base_vi=0), m2=0, m3=0
    // PackedTri[0] (4 bytes): i0=0 | (i1=1 << 7) | (i2=2 << 14) | (meshlet_id=0 << 21)
    // VertexIndices: [0u16, 1u16, 2u16]
    let mut mib = vec![0u8; 12 + 16 + 4 + 8];
    mib[0..4].copy_from_slice(&1u32.to_le_bytes());
    mib[4..8].copy_from_slice(&1u32.to_le_bytes());
    let packed_tri: u32 = (1 << 7) | (2 << 14);
    mib[28..32].copy_from_slice(&packed_tri.to_le_bytes());
    mib[32..34].copy_from_slice(&0u16.to_le_bytes());
    mib[34..36].copy_from_slice(&1u16.to_le_bytes());
    mib[36..38].copy_from_slice(&2u16.to_le_bytes());
    let verts: Box<[f32; 9]> = Box::new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    let make_geom = || OwnedGeometry::Triangles {
        flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32,
        transform3x4: 0,
        index_format: ROCKSTAR_MESHLET_IFMT,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32,
        index_count: 3,
        vertex_count: 3,
        index_buffer: mib.as_ptr() as u64,
        vertex_buffer: verts.as_ptr() as u64,
        vertex_stride: 12,
    };

    let ib_cache_before = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).len();
    let list = host.new_list().expect("new_list");
    // 1. Static (!ALLOW_UPDATE) non-rehydrate meshlet BLAS must NOT cache into `decoded_ibs`.
    let base_va = 0x5100_0000u64;
    let inner_va = base_va + 256;
    mgr.execute_blas_batch(
        &list,
        &[
            OwnedBuild {
                dest_va: inner_va,
                source_va: 0,
                is_tlas: false,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
                num_descs: 1,
                instance_descs_va: 0,
                geometries: vec![make_geom()],
                postbuild: Vec::new(),
            },
        ],
    );
    assert_eq!(
        mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).len(),
        ib_cache_before,
        "static (!ALLOW_UPDATE) meshlet BLAS must pack into batch stage, not leak decoded_ibs"
    );
    assert!(mgr.as_map.read().unwrap_or_else(|e| e.into_inner()).contains_key(&inner_va));

    // 2. Fresh non-rehydrate BLAS at `base_va` must NOT falsely evict a closely
    //    packed neighboring BLAS at `inner_va` (console BLAS footprints can be
    //    smaller than NVIDIA `ResultDataMaxSizeInBytes`), while exact-VA rebuild
    //    still replaces cleanly.
    mgr.execute_blas_batch(
        &list,
        &[
            OwnedBuild {
                dest_va: base_va,
                source_va: 0,
                is_tlas: false,
                is_rehydrate: false,
                flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
                num_descs: 1,
                instance_descs_va: 0,
                geometries: vec![make_geom()],
                postbuild: Vec::new(),
            },
        ],
    );
    {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        assert!(map.contains_key(&base_va), "base BLAS inserted");
        assert!(
            map.contains_key(&inner_va),
            "neighboring BLAS at base_va + 256 must NOT be falsely range-evicted"
        );
    }

    // 3. Dynamic (ALLOW_UPDATE) meshlet BLAS DOES cache into `decoded_ibs` and
    //    is swept by `let_go_idle()` once idle past 30 s.
    let dyn_va = 0x5200_0000u64;
    mgr.execute_blas_batch(
        &list,
        &[OwnedBuild {
            dest_va: dyn_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags: (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0)
                as u32,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![make_geom()],
            postbuild: Vec::new(),
        }],
    );
    assert_eq!(
        mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).len(),
        ib_cache_before + 1,
        "dynamic (ALLOW_UPDATE) meshlet BLAS should cache its decoded IB"
    );
    let ib_key = (mib.as_ptr() as u64 & !3, 3u32, 3u32, false);
    if let Some(entry) = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key) {
        entry.last_used_ms.store(0, Ordering::Relaxed);
    }
    // Age > 30s relative to `coarse_ms()` only works if process uptime >= 30s;
    // when fresh (< 30s), verify `title_memory_freed` cleans up cleanly too.
    unsafe { list.list.Close().expect("Close") };
    host.execute(&[&list]);
    mgr.let_go_idle();
    title_memory_freed(mib.as_ptr() as usize, mib.len());
    title_memory_freed(base_va as usize, 0x0200_0000);
    assert!(
        !mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).contains_key(&ib_key),
        "decoded_ibs entry must be reclaimed on free"
    );
    let _ = (&mib, &verts);
}

/// Verifies Wave 2 HWRT CPU optimizations:
/// - `decode_rockstar_meshlet_ib` tight `max_base_vi` bound, `prev_meshlet_id`
///   cache across multi-meshlet transitions, `flip_winding`, and OOB zeroing.
/// - `decode_rockstar_quant24_vb` hoisted `swizzle` modes 0/1/2 + non-8 stride.
/// - Parallel multi-BLAS `execute_blas_batch` via `land::each_under`.
/// - `tlas_table_cap` hysteresis across steady-state BLAS count oscillations.
#[test]
fn hwrt_wave2_fast_decoders_parallel_batch_and_tlas_cap_hysteresis() {
    // 1. Multi-meshlet IB with 2 meshlets (base_vi = 0 and base_vi = 4),
    //    4 triangles: 2 in meshlet 0, 1 in meshlet 1, 1 OOB vertex index.
    let mut mib = Vec::<u8>::new();
    mib.extend_from_slice(&2u32.to_le_bytes()); // num_meshlets = 2
    mib.extend_from_slice(&4u32.to_le_bytes()); // num_packed_tris = 4
    mib.extend_from_slice(&0u32.to_le_bytes()); // pad
    // Meshlet 0 header: base_vi = 0
    mib.extend_from_slice(&[0u8; 16]);
    // Meshlet 1 header: m0 = 0, m1 = 4 (base_vi = 4)
    mib.extend_from_slice(&0u32.to_le_bytes());
    mib.extend_from_slice(&4u32.to_le_bytes());
    mib.extend_from_slice(&0u64.to_le_bytes());
    let pack = |i0: u32, i1: u32, i2: u32, mid: u32| -> u32 {
        (i0 & 0x7F) | ((i1 & 0x7F) << 7) | ((i2 & 0x7F) << 14) | ((mid & 0x7FF) << 21)
    };
    mib.extend_from_slice(&pack(0, 1, 2, 0).to_le_bytes());
    mib.extend_from_slice(&pack(2, 1, 3, 0).to_le_bytes());
    mib.extend_from_slice(&pack(0, 1, 2, 1).to_le_bytes());
    mib.extend_from_slice(&pack(0, 1, 3, 1).to_le_bytes()); // hits vi[7] = 99 >= vertex_count(10)
    // vertex_indices: 8 u16s
    for idx in [0u16, 1, 2, 3, 4, 5, 6, 99] {
        mib.extend_from_slice(&idx.to_le_bytes());
    }
    let mut stage = Vec::new();
    let (off, icount) = decode_rockstar_meshlet_ib(mib.as_ptr() as u64, 12, 10, false, &mut stage)
        .expect("decode meshlet IB");
    assert_eq!((off, icount), (0, 12));
    let got: Vec<u16> = stage.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes).collect();
    assert_eq!(got, vec![0, 1, 2, 2, 1, 3, 4, 5, 6, 0, 0, 0]);

    let mut stage_flip = Vec::new();
    let (_, icount_flip) =
        decode_rockstar_meshlet_ib(mib.as_ptr() as u64, 12, 10, true, &mut stage_flip)
            .expect("decode flipped meshlet IB");
    assert_eq!(icount_flip, 12);
    let got_flip: Vec<u16> =
        stage_flip.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes).collect();
    assert_eq!(got_flip, vec![2, 1, 0, 3, 1, 2, 6, 5, 4, 0, 0, 0]);

    // 2. Rockstar quant24 VB across all 3 swizzle modes (0, 1, 2) with stride=16.
    for swizzle in [0u32, 1, 2] {
        let mut raw = Vec::<u8>::new();
        let bias = [1.0f32, 2.0, 3.0];
        let scale = [0.5f32, 0.25, 0.125];
        for b in bias {
            raw.extend_from_slice(&b.to_le_bytes());
        }
        raw.extend_from_slice(&swizzle.to_le_bytes());
        for s in scale {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        // Vertex 0: q0=10, q1=20, q2=30; Vertex 1: q0=4, q1=8, q2=12 (stride 16)
        let encode = |q0: u32, q1: u32, q2: u32| -> [u32; 2] {
            [(q0 << 8) | (q1 & 0xFF), (q2 << 16) | ((q1 >> 8) & 0xFFFF)]
        };
        for (q0, q1, q2) in [(10, 20, 30), (4, 8, 12)] {
            let [w0, w1] = encode(q0, q1, q2);
            raw.extend_from_slice(&w0.to_le_bytes());
            raw.extend_from_slice(&w1.to_le_bytes());
            raw.extend_from_slice(&[0xCCu8; 8]); // stride padding
        }
        let mut vb_stage = Vec::new();
        let (vb_off, _, _, got_swz, first_pos) =
            decode_rockstar_quant24_vb(raw.as_ptr() as u64 + 0x20, 2, 16, &mut vb_stage)
                .expect("decode quant24 VB");
        assert_eq!((vb_off, got_swz), (0, swizzle));
        let floats: Vec<f32> =
            vb_stage.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let expect_v = |q0: f32, q1: f32, q2: f32| {
            let (a, b, c) = (scale[0] * q0 + bias[0], scale[1] * q1 + bias[1], scale[2] * q2 + bias[2]);
            match swizzle {
                0 => [c, b, a],
                1 => [b, c, a],
                _ => [a, b, c],
            }
        };
        let e0 = expect_v(10.0, 20.0, 30.0);
        let e1 = expect_v(4.0, 8.0, 12.0);
        assert_eq!(first_pos, e0);
        assert_eq!(&floats[0..3], &e0);
        assert_eq!(&floats[3..6], &e1);
    }

    // Check hysteresis: once cap grows to 8192 for 3500 BLASes, it stays 8192
    // when approx_blas drops to 1500 (`min_cap = 4096`, `8192 <= 2 * 4096`),
    // shrinks when cached_cap exceeds `2 * min_cap`, and grows at 5000 BLASes.
    assert_eq!(tlas_table_cap_for(3500, 0), 8192);
    assert_eq!(tlas_table_cap_for(1500, 8192), 8192);
    assert_eq!(tlas_table_cap_for(1500, 16384), 4096);
    assert_eq!(tlas_table_cap_for(5000, 8192), 16384);

    // 3. Parallel multi-BLAS batch (6 static quant24 + meshlet BLASes).
    let Some(host) = crate::host::host() else { return };
    let Some(mgr) = manager() else { return };

    // Build 6 static quant24 + meshlet BLASes in one batch (>= 4 triggers parallel pre-decode).
    let mut q24_buf = Vec::<u8>::new();
    for f in [0.0f32, 0.0, 0.0] {
        q24_buf.extend_from_slice(&f.to_le_bytes());
    }
    q24_buf.extend_from_slice(&2u32.to_le_bytes()); // swizzle = 2
    for f in [1.0f32, 1.0, 1.0] {
        q24_buf.extend_from_slice(&f.to_le_bytes());
    }
    q24_buf.extend_from_slice(&0u32.to_le_bytes());
    for (q0, q1, q2) in [(0u32, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)] {
        let w0 = (q0 << 8) | (q1 & 0xFF);
        let w1 = (q2 << 16) | ((q1 >> 8) & 0xFFFF);
        q24_buf.extend_from_slice(&w0.to_le_bytes());
        q24_buf.extend_from_slice(&w1.to_le_bytes());
    }
    let list = host.new_list().expect("new_list");
    let base_va = 0x5500_0000u64;
    let batch: Vec<OwnedBuild> = (0..6u64)
        .map(|i| OwnedBuild {
            dest_va: base_va + i * 0x1000,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Triangles {
                flags: 1,
                transform3x4: 0,
                index_format: ROCKSTAR_MESHLET_IFMT,
                vertex_format: ROCKSTAR_QUANT24_VFMT,
                index_count: 9,
                vertex_count: 7,
                index_buffer: mib.as_ptr() as u64,
                vertex_buffer: q24_buf.as_ptr() as u64 + 0x20,
                vertex_stride: 8,
            }],
            postbuild: Vec::new(),
        })
        .collect();
    mgr.execute_blas_batch(&list, &batch);
    // SAFETY: closing and executing test list on host device.
    unsafe { list.list.Close().expect("Close") };
    host.execute(&[&list]);
    {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        for i in 0..6u64 {
            assert!(
                map.contains_key(&(base_va + i * 0x1000)),
                "parallel batch BLAS {i} must be inserted"
            );
        }
    }
    title_memory_freed(base_va as usize, 0x1_0000);
    let _ = (&mib, &q24_buf);
}

/// Verifies Wave 3 HWRT upgrades on RTX 5080:
/// - Persistent versioned [`TableRing`] reuses the already-resident ring slot
///   with zero redundant WC upload when `as_map_version` is unchanged.
/// - Enhanced `D3D12_BUFFER_BARRIER` / `D3D12_GLOBAL_BARRIER` paths across BLAS
///   build, TLAS remap (`g_table` + `g_meta`), and TLAS build execute cleanly
///   with zero device removal.
#[test]
fn hwrt_wave3_table_ring_hits_and_enhanced_barriers() {
    let Some(host) = crate::host::host() else { return };
    let Some(mgr) = manager() else { return };

    // 1. Verify `TableRing` fast-path hit when `as_map_version` stays stable.
    let list = host.new_list().expect("new_list");
    let ring = mgr.ensure_table_ring(&list, 4096).expect("ensure_table_ring");
    assert!(ring.slot_cap >= TABLE_RING_MIN_CAP);
    let _ = mgr.publish_blas_table(&ring, None);
    let ver_before = mgr.as_map_version.load(Ordering::Acquire);
    let hits_before = STATS[14].load(Ordering::Relaxed);
    let (off1, mask1) = mgr.publish_blas_table(&ring, None);
    let (off2, mask2) = mgr.publish_blas_table(&ring, None);
    let ver_after = mgr.as_map_version.load(Ordering::Acquire);
    if ver_before == ver_after {
        assert_eq!((off1, mask1), (off2, mask2), "unchanged version must reuse exact ring slot");
        assert!(
            STATS[14].load(Ordering::Relaxed) > hits_before,
            "unchanged version must record TableRing fast-path hits"
        );
    }

    // 2. End-to-end BLAS + 2× TLAS build exercising `TableRing` + `g_meta` +
    //    Enhanced RT barriers on the live GPU.
    let mut verts: [f32; 9] = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let vb_va = verts.as_mut_ptr() as u64;
    let blas_va = 0x5600_0000u64;
    let tlas_va = 0x5600_2000u64;
    let mut inst = [0u8; 64];
    inst[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    inst[20..24].copy_from_slice(&1.0f32.to_le_bytes());
    inst[40..44].copy_from_slice(&1.0f32.to_le_bytes());
    inst[48..52].copy_from_slice(&0xFF00_0001u32.to_le_bytes()); // InstanceMask = 0xFF
    inst[56..64].copy_from_slice(&blas_va.to_le_bytes());
    let inst_va = inst.as_mut_ptr() as u64;

    let mut draw_state = crate::draw::State::default();
    let blas_build = OwnedBuild {
        dest_va: blas_va,
        source_va: 0,
        is_tlas: false,
        is_rehydrate: false,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
        num_descs: 1,
        instance_descs_va: 0,
        geometries: vec![OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 0,
            vertex_format: 6, // R32G32B32_FLOAT
            index_count: 0,
            vertex_count: 3,
            index_buffer: 0,
            vertex_buffer: vb_va,
            vertex_stride: 12,
        }],
        postbuild: Vec::new(),
    };
    let tlas_build = OwnedBuild {
        dest_va: tlas_va,
        source_va: 0,
        is_tlas: true,
        is_rehydrate: false,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
        num_descs: 1,
        instance_descs_va: inst_va,
        geometries: Vec::new(),
        postbuild: Vec::new(),
    };
    mgr.execute_blas_batch(&list, &[blas_build]);
    mgr.execute_build(&list, &mut draw_state, &tlas_build);
    mgr.execute_build(&list, &mut draw_state, &tlas_build);
    unsafe { list.list.Close().expect("Close") };
    host.execute(&[&list]);
    assert!(
        mgr.as_map.read().unwrap_or_else(|e| e.into_inner()).contains_key(&tlas_va),
        "TLAS built through TableRing + Enhanced Barriers must be tracked"
    );
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    title_memory_freed(blas_va as usize, 0x1_0000);
    let _ = (&verts, &inst);
}

/// Verifies Wave 4 HWRT steady-state prep optimizations:
/// - `geom_keys_match` zero-allocation parity matches `geom_keys_from_descs` across
///   triangles, AABBs, and field mismatches.
/// - `CachedBlasTable::apply_incremental` produces identical lookups to full rebuild
///   across inserts, in-place VA replacements, load-factor overflow fallback, and
///   `TableDelta::note_evict`.
/// - `tlas_prebuild_bucket` + `HwRtManager::tlas_prebuild_info` caches monotonic
///   TLAS sizing on RTX 5080 and satisfies `cached >= exact`.
#[test]
fn hwrt_wave4_incremental_blas_table_and_tlas_prebuild_cache() {
    // 1. `tlas_prebuild_bucket` monotonicity and bucket alignment.
    assert_eq!(tlas_prebuild_bucket(0), 0);
    assert_eq!(tlas_prebuild_bucket(1), 64);
    assert_eq!(tlas_prebuild_bucket(64), 64);
    assert_eq!(tlas_prebuild_bucket(65), 128);
    assert_eq!(tlas_prebuild_bucket(256), 256);
    assert_eq!(tlas_prebuild_bucket(257), 512);
    assert_eq!(tlas_prebuild_bucket(1025), 1280);

    // 2. `geom_keys_match` zero-alloc parity vs `geom_keys_from_descs`.
    let tri = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0x1000,
                IndexFormat: DXGI_FORMAT_R16_UINT,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 36,
                VertexCount: 24,
                IndexBuffer: 0x2000,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0x3000,
                    StrideInBytes: 12,
                },
            },
        },
    };
    let aabb = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                AABBCount: 7,
                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0x4000,
                    StrideInBytes: 24,
                },
            },
        },
    };
    let geoms = [tri, aabb];
    let keys = geom_keys_from_descs(&geoms);
    assert!(geom_keys_match(&keys, &geoms));
    assert!(!geom_keys_match(&keys, &geoms[..1]));

    // Changing vertex buffer StartAddress alone is allowed for refit!
    let mut tri_moved_vb = tri;
    tri_moved_vb.Anonymous.Triangles.VertexBuffer.StartAddress = 0x9000;
    assert!(geom_keys_match(&keys, &[tri_moved_vb, aabb]));

    // Changing IndexCount or Transform3x4 presence must fail parity!
    let mut tri_diff_ic = tri;
    tri_diff_ic.Anonymous.Triangles.IndexCount = 39;
    assert!(!geom_keys_match(&keys, &[tri_diff_ic, aabb]));

    let mut tri_no_xform = tri;
    tri_no_xform.Anonymous.Triangles.Transform3x4 = 0;
    assert!(!geom_keys_match(&keys, &[tri_no_xform, aabb]));

    // 3. `CachedBlasTable` incremental patch vs full rebuild parity + load cap fallback.
    let lookup = |tbl: &CachedBlasTable, c_va: u64| -> Option<u64> {
        let mask = (tbl.cap - 1) as usize;
        let mut slot = (hash_u64(c_va) as usize) & mask;
        for _ in 0..64 {
            let e = tbl.entries[slot];
            if e[0] == c_va {
                return Some(e[1]);
            }
            if e[0] == 0 {
                return None;
            }
            slot = (slot + 1) & mask;
        }
        None
    };

    let mut truth = std::collections::BTreeMap::<u64, u64>::new();
    for i in 1u64..=120 {
        truth.insert(0x1_0000_0000 + i * 0x400, 0x8_0000_0000 + i * 0x1000);
    }
    let cap = 256u32;
    let mut inc = CachedBlasTable::default();
    inc.rebuild_from_pairs(truth.iter().map(|(&k, &v)| (k, v)), cap);

    // Apply incremental inserts + in-place replacements via `TableDelta`.
    let mut delta = TableDelta::default();
    for i in 121u64..=160 {
        let k = 0x1_0000_0000 + i * 0x400;
        let v = 0x9_0000_0000 + i * 0x1000;
        truth.insert(k, v);
        delta.note_insert(k, v);
    }
    for i in 1u64..=20 {
        let k = 0x1_0000_0000 + i * 0x400;
        let v = 0xA_0000_0000 + i * 0x1000;
        truth.insert(k, v);
        delta.note_insert(k, v);
    }
    let (needs_full, pending) = delta.take();
    assert!(!needs_full);
    assert!(inc.apply_incremental(&pending));
    assert_eq!(inc.inserted, truth.len());

    let mut full = CachedBlasTable::default();
    full.rebuild_from_pairs(truth.iter().map(|(&k, &v)| (k, v)), cap);
    for (&k, &v) in &truth {
        assert_eq!(lookup(&inc, k), Some(v));
        assert_eq!(lookup(&full, k), Some(v));
    }

    // Exceeding 75% load limit (`192` of `256`) on new inserts must trigger fallback (`false`).
    let overflow: Vec<(u64, u64)> = (161u64..=205)
        .map(|i| (0x1_0000_0000 + i * 0x400, 0xB_0000_0000 + i * 0x1000))
        .collect();
    assert!(!inc.apply_incremental(&overflow));

    // `note_evict` must force full rebuild and drop pending inserts.
    delta.note_insert(0xDEAD_0000, 0xBEEF_0000);
    delta.note_evict();
    let (needs_full, pending) = delta.take();
    assert!(needs_full);
    assert!(pending.is_empty());

    // 4. Live RTX 5080 HW check: cached `tlas_prebuild_info` is monotonic (`cached >= exact`).
    let Some(host) = crate::host::host() else { return };
    let Some(mgr) = manager() else { return };
    let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    for n in [0u32, 1, 37, 64, 257, 1000] {
        let (cached_res, cached_scratch) = mgr.tlas_prebuild_info(flags, n);
        let (cached_res2, cached_scratch2) = mgr.tlas_prebuild_info(flags, n);
        assert_eq!((cached_res, cached_scratch), (cached_res2, cached_scratch2));
        let exact_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: n,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut exact_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe {
            mgr.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&exact_inputs, &mut exact_info);
        }
        assert!(cached_res >= exact_info.ResultDataMaxSizeInBytes);
        assert!(cached_scratch >= exact_info.ScratchDataSizeInBytes);
    }
    // SAFETY: plain device-removed query.
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
}
