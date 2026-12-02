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
