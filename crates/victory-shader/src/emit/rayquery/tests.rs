use std::io::Read;

use super::*;
use crate::dxbc::{Container, FourCC};
use crate::emit::shader::SLOT_MEMORY;

fn extract_shader_name(container: &[u8]) -> String {
    // Look for `CS_` ASCII identifier inside the container's debug/name chunks.
    for i in 0..container.len().saturating_sub(4) {
        if &container[i..i + 3] == b"CS_" {
            let end = container[i..]
                .iter()
                .position(|&b| !(b.is_ascii_alphanumeric() || b == b'_'))
                .map_or(container.len(), |n| i + n);
            if (6..=120).contains(&(end - i))
                && let Ok(s) = std::str::from_utf8(&container[i..end])
            {
                return s.to_owned();
            }
        }
    }
    String::from("<unnamed>")
}

#[test]
fn expand_ptr_vals_ignores_implicit_old_dst_on_v_mov_overwrite() {
    // v1 = 1 (instance ptr root); v2 = 2 (unrelated zero/init);
    // v3 = v_mov_b32 v1 (explicit copy -> MUST expand);
    // v1 = v_mov_b32 v2 (overwrites v1; old v1 is only an implicit old-dst read -> MUST NOT expand!).
    let words: &[u32] = &[
        0x7E02_0281, // v_mov_b32 v1, 1
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0301, // v_mov_b32 v3, v1
        0x7E02_0302, // v_mov_b32 v1, v2
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 8).unwrap();
    let ir = IrIndex::build(&p);
    let root_v1 = p.blocks[0].insts[0].write(Reg::V(1)).unwrap();
    let copy_v3 = p.blocks[0].insts[2].write(Reg::V(3)).unwrap();
    let overwritten_v1 = p.blocks[0].insts[3].write(Reg::V(1)).unwrap();
    let roots = HashSet::from([root_v1]);
    let allowed = HashSet::from([0usize]);
    let expanded = expand_ptr_vals(&ir, &roots, &allowed);
    assert!(expanded.contains(&root_v1));
    assert!(expanded.contains(&copy_v3), "explicit v_mov_b32 copy must propagate");
    assert!(
        !expanded.contains(&overwritten_v1),
        "v_mov_b32 overwrite must not propagate taint through implicit old-dst read"
    );
}

#[test]
fn disjoint_outside_recognizes_atom_phi_else_branch() {
    // Models the `if (v0 == 0) { v1 = 5; } else { v2 = v1 + v3; }` RDNA2 pattern
    // where `s_andn2_b32 exec, s3, exec` at the `else` merge block creates an
    // `Atom::Phi(exec)` that is `true` on the `then` edge and `false` on the `else` path.
    let words: &[u32] = &[
        // B0: v1 = 1; s3 = exec; v_cmpx_eq_u32 0, v0; s_cbranch_execz -> B2
        0x7E02_0281, // 0: v_mov_b32 v1, 1
        0xBE83_037E, // 4: s_mov_b32 s3, exec_lo
        0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
        0xBF88_0002, // 12: s_cbranch_execz +2 -> word 6 (B2)
        // B1 (simulated BVH loop block): v1 = 5; s_mov_b32 exec, s4 (saved active = true)
        0x7E02_0285, // 16: v_mov_b32 v1, 5
        0xBEFE_037E, // 20: s_mov_b32 exec_lo, exec_lo
        // B2 (`else` merge): s_andn2_b32 exec, s3, exec; s_cbranch_execz -> B4
        0x8A7E_7E03, // 24: s_andn2_b32 exec_lo, s3, exec_lo
        0xBF88_0001, // 28: s_cbranch_execz +1 -> word 9 (B4)
        // B3 (`else` body): v2 = v1 + v3
        0x4A04_0701, // 32: v_add_nc_u32 v2, v1, v3
        // B4: s_endpgm
        0xBF81_0000, // 36: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 8).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let ir = IrIndex::build(&p);
    let loop_v1 = p.blocks[1].insts[0].write(Reg::V(1)).unwrap();
    let loop_blocks = HashSet::from([1usize]);
    let other_skipped = HashSet::new();
    assert!(
        is_only_implicit_or_disjoint_outside(&ir, &st, 1, loop_v1, &loop_blocks, &other_skipped),
        "else-branch read of v1 must be proven disjoint from then-branch def via Atom::Phi"
    );
}

#[test]
#[ignore = "translates all cached GTA 6 RT shaders (~55s in --release; run with --release -- --ignored)"]
fn lift_cached_gta6_rt_shaders() {
    let Some(path) = super::super::super::cached_known_shaders_path() else {
        eprintln!("no cached known-shaders.bin; skipped");
        return;
    };
    let Ok(mut f) = std::fs::File::open(&path) else {
        eprintln!("no cached known-shaders.bin at {}; skipped", path.display());
        return;
    };
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();

    let was_hw = super::super::TEST_HW_RT.replace(Some(true));
    let was_wave = super::super::TEST_HOST_WAVE.replace(Some(32));

    #[cfg(windows)]
    let mut validator = super::super::super::validator::Validator::load(
        super::super::super::validator::Validator::default_path().as_deref(),
    )
    .ok();

    let mut pos = 0usize;
    let mut total_bvh64 = 0usize;
    let mut total_bvh32 = 0usize;
    let mut lifted_shaders = 0usize;
    #[allow(unused_mut)]
    let mut validated = 0usize;
    let mut failed_translate: Vec<(String, String, String)> = Vec::new();
    #[allow(unused_mut)]
    let mut failed_validate: Vec<(String, String, String)> = Vec::new();

    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        let container = &buf[pos..pos + len];
        pos += len;
        // stage 5 = compute
        if stage != 5 {
            continue;
        }
        let Ok(c) = Container::parse(container) else { continue };
        let Some(dxil_part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { continue };
        let Ok(progs) = crate::native_programs(dxil_part.data) else { continue };
        let Some(native) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
        let Ok(insts) = crate::gfx10::decode(&native.code) else { continue };
        let n64 = insts.iter().filter(|i| i.name() == Some("image_bvh64_intersect_ray")).count();
        let n32 = insts.iter().filter(|i| i.name() == Some("image_bvh_intersect_ray")).count();
        if n64 == 0 && n32 == 0 {
            continue;
        }
        if n64 > 0 {
            total_bvh64 += 1;
        } else {
            total_bvh32 += 1;
        }
        let hex: String = hash[..8].iter().map(|b| format!("{b:02x}")).collect();
        let name = extract_shader_name(container);
        if let Ok(flt) = std::env::var("VICTORY_SHADER_FILTER")
            && !name.contains(&flt)
            && !hex.contains(&flt)
        {
            continue;
        }
        match super::super::super::translate(container) {
            Ok(hs) => {
                let has_mem = hs.root_srvs.contains(&SLOT_MEMORY);
                let lifted = !hs.tlas_srvs.is_empty();
                if lifted {
                    lifted_shaders += 1;
                    let expect_zero_mem = name.starts_with("CS_ScreenProbes_TraceRays")
                        || name.starts_with("CS_Primary_GatherVBuffer")
                        || name.starts_with("CS_IrradianceCache_GatherVBuffer")
                        || name.starts_with("CS_IrradianceCache_ShadowTrace")
                        || name.starts_with("CS_GatherAlphaVBuffer")
                        || name.starts_with("CS_PPR_Raytrace")
                        || name.starts_with("CS_RaytraceVBuffer")
                        || name.starts_with("CS_RaytraceShadows")
                        || (name.starts_with("CS_RTShadowTrace32")
                            && name.contains("FarOnly"));
                    assert!(
                        !expect_zero_mem || !has_mem,
                        "lifted shader {hex} {name} still references SLOT_MEMORY (un-lifted BVH attr load)"
                    );
                }
                eprintln!(
                    "OK   {hex} {name:64} wave64={} bvh64={n64} bvh32={n32} lifted={lifted} tlas={:?} slot_mem={has_mem} dxil={}B",
                    native.wave64,
                    hs.tlas_srvs,
                    hs.dxil.len()
                );
                #[cfg(windows)]
                if lifted
                    && let Some(v) = validator.as_mut()
                {
                    let mut copy = hs.dxil.clone();
                    match v.validate(&mut copy) {
                        Ok(()) => validated += 1,
                        Err(e) => {
                            eprintln!("  VALIDATE FAIL {hex} {name}: {e}");
                            failed_validate.push((hex, name, e.to_string()));
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("FAIL {hex} {name:64} wave64={} bvh64={n64} bvh32={n32}: {e}", native.wave64);
                failed_translate.push((hex, name, e.to_string()));
            }
        }
    }

    super::super::TEST_HW_RT.set(was_hw);
    super::super::TEST_HOST_WAVE.set(was_wave);

    eprintln!(
        "SUMMARY: bvh64={total_bvh64} bvh32={total_bvh32} lifted={lifted_shaders} validated={validated} fail_tr={} fail_val={}",
        failed_translate.len(),
        failed_validate.len()
    );
    assert!(
        failed_translate.is_empty(),
        "translation failures: {failed_translate:#?}"
    );
    assert!(
        failed_validate.is_empty(),
        "dxil.dll validation failures: {failed_validate:#?}"
    );
    assert!(lifted_shaders > 0, "expected at least one lifted bvh64 shader");
}

/// Compiles every lifted GTA 6 RT compute shader (both `bvh64` and `bvh32`)
/// into a real D3D12 compute PSO on the host GPU (via vkd3d-proton + driver
/// SPIR-V compiler), ensuring zero DXIL-to-SPIR-V or driver regressions
/// before launching the title.
#[cfg(windows)]
#[test]
fn lifted_gta6_rt_shaders_compile_to_d3d12_psos() {
    use windows::Win32::Graphics::Direct3D12::*;

    let Some(path) = super::super::super::cached_known_shaders_path() else {
        eprintln!("no cached known-shaders.bin; skipped");
        return;
    };
    let Ok(mut f) = std::fs::File::open(&path) else {
        eprintln!("no cached known-shaders.bin at {}; skipped", path.display());
        return;
    };
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();

    let Ok(host) = crate::emit::host::Host::new(false) else {
        eprintln!("no D3D12 host GPU; skipped");
        return;
    };
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain feature query.
    let tier_ok = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok()
        && opts5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    assert!(tier_ok, "expected DXR 1.1 on host GPU");

    let mut validator = super::super::super::validator::Validator::load(
        super::super::super::validator::Validator::default_path().as_deref(),
    )
    .ok();

    let was_hw = super::super::TEST_HW_RT.replace(Some(true));
    let was_wave = super::super::TEST_HOST_WAVE.replace(Some(32));

    let mut pos = 0usize;
    let mut compiled = 0usize;
    let mut failures: Vec<(String, String, String)> = Vec::new();

    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        let container = &buf[pos..pos + len];
        pos += len;
        if stage != 5 {
            continue;
        }
        let Ok(c) = Container::parse(container) else { continue };
        let Some(dxil_part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { continue };
        let Ok(progs) = crate::native_programs(dxil_part.data) else { continue };
        let Some(native) = progs.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
        let Ok(insts) = crate::gfx10::decode(&native.code) else { continue };
        let is_rt = insts.iter().any(|i| {
            matches!(
                i.name(),
                Some("image_bvh64_intersect_ray" | "image_bvh_intersect_ray")
            )
        });
        if !is_rt {
            continue;
        }
        let hex: String = hash[..8].iter().map(|b| format!("{b:02x}")).collect();
        let name = extract_shader_name(container);
        if let Ok(flt) = std::env::var("VICTORY_SHADER_FILTER")
            && !name.contains(&flt)
            && !hex.contains(&flt)
        {
            continue;
        }
        let mut hs = match super::super::super::translate(container) {
            Ok(hs) => hs,
            Err(e) => {
                failures.push((hex, name, format!("translate: {e}")));
                continue;
            }
        };
        if hs.tlas_srvs.is_empty() {
            continue;
        }
        if let Some(v) = validator.as_mut()
            && let Err(e) = v.validate(&mut hs.dxil)
        {
            failures.push((hex, name, format!("dxil.dll: {e}")));
            continue;
        }

        // Build exact matching D3D12 root signature (mirrors `victory-gpu/src/pipeline/host.rs`).
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let dwords = hs.user_data_dwords();
        if dwords > 0 {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: crate::emit::USER_DATA_SPACE,
                        Num32BitValues: dwords,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        for (slots, kind) in [
            (&hs.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
            (&hs.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
            (&hs.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
        ] {
            for &slot in slots {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: crate::emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
        }
        let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = hs
            .static_samplers
            .iter()
            .enumerate()
            .map(|(n, s)| D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter_for_host(false) as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias,
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: crate::emit::SAMPLER_SPACE,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: if params.is_empty() { std::ptr::null() } else { params.as_ptr() },
                    NumStaticSamplers: samplers.len() as u32,
                    pStaticSamplers: if samplers.is_empty() { std::ptr::null() } else { samplers.as_ptr() },
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        // SAFETY: valid root signature + validated DXIL bytecode.
        let pso_res: windows::core::Result<ID3D12PipelineState> = unsafe {
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, None).and_then(|()| {
                let blob = blob.unwrap();
                let rs_bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, rs_bytes)?;
                host.device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: hs.dxil.as_ptr().cast(),
                            BytecodeLength: hs.dxil.len(),
                        },
                        ..Default::default()
                    })
            })
        };
        match pso_res {
            Ok(_pso) => {
                compiled += 1;
                eprintln!("PSO-OK {hex} {name}");
            }
            Err(e) => {
                eprintln!("PSO-FAIL {hex} {name}: {e}");
                failures.push((hex, name, format!("CreateComputePipelineState: {e}")));
            }
        }
    }

    super::super::TEST_HW_RT.set(was_hw);
    super::super::TEST_HOST_WAVE.set(was_wave);

    eprintln!("PSO-SUMMARY: compiled={compiled} failures={}", failures.len());
    assert!(failures.is_empty(), "PSO compile failures: {failures:#?}");
    assert!(compiled > 0, "expected compiled lifted RT PSOs");
}

/// Executes a real lifted GTA 6 Template B (`bvh32`) RT shader
/// (`CS_LaserLightShadowRaytracing`) end-to-end on the host GPU's RT cores
/// against a real DXR 1.1 BLAS + TLAS, verifying hit distance (`t + 0.04`),
/// miss (`FLT_MAX`), and inactive-lane preservation (`FLT_MAX`).
#[cfg(windows)]
#[test]
fn lifted_gta6_laser_shadow_executes_on_rt_cores() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    let Some(path) = super::super::super::cached_known_shaders_path() else {
        eprintln!("no cached known-shaders.bin; skipped");
        return;
    };
    let Ok(mut f) = std::fs::File::open(&path) else {
        eprintln!("no cached known-shaders.bin at {}; skipped", path.display());
        return;
    };
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();

    let mut target_container: Option<&[u8]> = None;
    let mut pos = 0usize;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        let container = &buf[pos..pos + len];
        pos += len;
        if stage == 5
            && extract_shader_name(container).contains("CS_LaserLightShadowRaytracing")
            && let Ok(c) = Container::parse(container)
            && let Some(dp) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))
            && let Ok(progs) = crate::native_programs(dp.data)
            && let Some(nat) = progs.into_iter().find(|p| p.stage == HwStage::Cs)
            && let Ok(insts) = crate::gfx10::decode(&nat.code)
            && insts.iter().any(|i| i.name() == Some("image_bvh_intersect_ray"))
        {
            target_container = Some(container);
            break;
        }
    }
    let Some(container) = target_container else {
        eprintln!("CS_LaserLightShadowRaytracing not in known-shaders.bin; skipped");
        return;
    };

    let was_hw = super::super::TEST_HW_RT.replace(Some(true));
    let was_wave = super::super::TEST_HOST_WAVE.replace(Some(32));
    let mut hs = super::super::super::translate(container)
        .expect("translate CS_LaserLightShadowRaytracing");
    super::super::TEST_HW_RT.set(was_hw);
    super::super::TEST_HOST_WAVE.set(was_wave);

    assert!(!hs.tlas_srvs.is_empty(), "expected lifted TLAS SRV");
    assert!(!hs.root_srvs.contains(&SLOT_MEMORY), "expected SLOT_MEMORY eliminated");

    if let Ok(mut v) = super::super::super::validator::Validator::load(
        super::super::super::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut hs.dxil).expect("dxil.dll validation");
    }

    let Ok(host) = crate::emit::host::Host::new(false) else {
        return;
    };
    let make_buf = |heap: D3D12_HEAP_TYPE,
                    bytes: u64,
                    flags: D3D12_RESOURCE_FLAGS,
                    state: D3D12_RESOURCE_STATES|
     -> ID3D12Resource {
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid D3D12 buffer creation on the test host device.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes.max(256),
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
                )
                .expect("CreateCommittedResource");
        }
        res.unwrap()
    };

    // SAFETY: self-contained D3D12 DXR test harness on our own buffers/descriptors.
    unsafe {
        let dev5: ID3D12Device5 = host.device.cast().expect("ID3D12Device5");

        // Build exact matching root signature.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let ud_dwords = hs.user_data_dwords();
        let ud_param = if ud_dwords > 0 {
            let idx = params.len() as u32;
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: crate::emit::USER_DATA_SPACE,
                        Num32BitValues: ud_dwords,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            Some(idx)
        } else {
            None
        };
        let mut tlas_param = None;
        let mut strides_param = None;
        for (slots, kind) in [
            (&hs.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
            (&hs.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
            (&hs.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
        ] {
            for &slot in slots {
                let p_idx = params.len() as u32;
                if kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == SLOT_TLAS_BASE {
                    tlas_param = Some(p_idx);
                }
                if kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == crate::emit::SLOT_STRIDES {
                    strides_param = Some(p_idx);
                }
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: crate::emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
        }
        let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    ..Default::default()
                },
            },
        };
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let rs_bytes = std::slice::from_raw_parts(
            blob.GetBufferPointer().cast::<u8>(),
            blob.GetBufferSize(),
        );
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, rs_bytes).unwrap();
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: hs.dxil.as_ptr().cast(),
                    BytecodeLength: hs.dxil.len(),
                },
                ..Default::default()
            })
            .expect("CreateComputePipelineState for CS_LaserLightShadowRaytracing");

        // Build BLAS with 2 triangles at z=0:
        //   tri 0 (front-facing CW from -Z): (0,0,0), (0,1,0), (1,0,0) -> normal (0,0,-1) -> HIT!
        //   tri 1 (back-facing CCW from -Z): (3,0,0), (4,0,0), (3,1,0) -> normal (0,0,+1) -> CULLED by RAY_FLAG_CULL_BACK_FACING_TRIANGLES (0x10)!
        let verts: [f32; 18] = [
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0,
            3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 1.0, 0.0,
        ];
        let vb = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            size_of_val(&verts) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut ptr = std::ptr::null_mut();
        vb.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), ptr.cast(), size_of_val(&verts));
        vb.Unmap(0, None);

        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexCount: 6,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vb.GetGPUVirtualAddress(),
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geom,
            },
        };
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        dev5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info);
        let blas_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let blas_scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let inst = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            _bitfield1: 0x01 | (0xFF << 24),
            _bitfield2: 0,
            AccelerationStructure: blas_buf.GetGPUVirtualAddress(),
        };
        let inst_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            size_of_val(&inst) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        inst_buf.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::copy_nonoverlapping((&raw const inst).cast::<u8>(), ptr.cast(), size_of_val(&inst));
        inst_buf.Unmap(0, None);

        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: inst_buf.GetGPUVirtualAddress(),
            },
        };
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        dev5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
        let tlas_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let tlas_scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_info.ScratchDataSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        // Create shader inputs:
        //  - active_mask_buf: bits 0, 1, 2 set (lanes 0..2 active, lane 3 inactive)
        //  - rays_buf (stride 512 bytes):
        //      lane 0: origin=(0.25, 0.25, -2.0) -> front-facing tri 0 at t=2.0 -> stores 2.04!
        //      lane 1: origin=(3.25, 0.25, -2.0) -> back-facing tri 1 -> CULLED -> stores FLT_MAX!
        //      lane 2: origin=(8.0,  8.0,  -2.0) -> empty space -> MISS -> stores FLT_MAX!
        //      lane 3: inactive (aimed at tri 0) -> SKIPPED -> stores FLT_MAX!
        let mask_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        mask_buf.Map(0, None, Some(&mut ptr)).unwrap();
        *(ptr as *mut u32) = 0b0111;
        mask_buf.Unmap(0, None);

        let rays_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            512 * 32,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        rays_buf.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::write_bytes(ptr.cast::<u8>(), 0, 512 * 32);
        let write_ray = |lane: usize, ox: f32, oy: f32, oz: f32| {
            let base = (ptr as *mut u8).add(lane * 512);
            *(base.add(0) as *mut f32) = ox;
            *(base.add(4) as *mut f32) = oy;
            *(base.add(8) as *mut f32) = oz;
            // offset 12: u32 with f16 tmax in high 16 bits (`v_cvt_f32_f16 v4, v4 src0_sel:WORD_1`)
            *(base.add(12) as *mut u32) = 0x5640u32 << 16; // 100.0 in f16
            // offset 20: f16 dir.x (lo) | f16 dir.y (hi), offset 24: f16 dir.z (lo)
            *(base.add(20) as *mut u32) = 0;
            *(base.add(24) as *mut u32) = 0x3C00u32; // +1.0 in f16
        };
        write_ray(0, 0.25, 0.25, -2.0);
        write_ray(1, 3.25, 0.25, -2.0);
        write_ray(2, 8.0, 8.0, -2.0);
        write_ray(3, 0.25, 0.25, -2.0);
        rays_buf.Unmap(0, None);

        let out_uav = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            512,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let readback = make_buf(
            D3D12_HEAP_TYPE_READBACK,
            512,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let strides_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        strides_buf.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::write_bytes(ptr.cast::<u8>(), 0, 256);
        let sw = std::slice::from_raw_parts_mut(ptr as *mut u32, 64);
        sw[5] = 512; // slot 5: rays_buf stride 512
        sw[16] = 4;  // slot 16: mask_buf stride 4
        sw[18] = 8;  // slot 18: out_uav stride 8
        strides_buf.Unmap(0, None);

        // Shader-visible CBV/SRV/UAV descriptor heap with 32 descriptors:
        //   table 0 base = 0  -> off_dw=40 -> index 5  (rays_buf SRV, stride 512)
        //   table 1 base = 16 -> off_dw=0  -> index 16 (mask_buf SRV, R32_UINT)
        //                     -> off_dw=16 -> index 18 (out_uav UAV, stride 8)
        let heap: ID3D12DescriptorHeap = host
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .unwrap();
        let step = host
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let h0 = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let cpu_at = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0 + idx * step };

        // Slot 5: rays_buf structured SRV (stride 512)
        host.device.CreateShaderResourceView(
            &rays_buf,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 32,
                        StructureByteStride: 512,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            }),
            cpu_at(5),
        );
        // Slot 16: mask_buf typed R32_UINT SRV (`buffer_load_format_x`)
        host.device.CreateShaderResourceView(
            &mask_buf,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 64,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            }),
            cpu_at(16),
        );
        // Slot 18: out_uav structured UAV (stride 8)
        host.device.CreateUnorderedAccessView(
            &out_uav,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 32,
                        StructureByteStride: 8,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                    },
                },
            }),
            cpu_at(18),
        );

        // Populate user-data root constants matching `hs.user_data`.
        let mut ud_vals = vec![0u32; ud_dwords as usize];
        for u in &hs.user_data {
            let idx = u.index as usize;
            if idx < ud_vals.len() {
                ud_vals[idx] = match (u.root, u.slot) {
                    (RootType::Table, 0) => 0,
                    (RootType::Table, 1) => 16 * 32,
                    _ => 0,
                };
            }
        }

        let queue: ID3D12CommandQueue = host
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = host
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList4 = host
            .device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas_buf.GetGPUVirtualAddress(),
                Inputs: blas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: blas_scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        list.ResourceBarrier(std::slice::from_ref(&uav_barrier));
        list.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas_buf.GetGPUVirtualAddress(),
                Inputs: tlas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: tlas_scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        list.ResourceBarrier(&[uav_barrier]);

        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        if let Some(p) = ud_param {
            list.SetComputeRoot32BitConstants(p, ud_dwords, ud_vals.as_ptr().cast(), 0);
        }
        if let Some(p) = tlas_param {
            list.SetComputeRootShaderResourceView(p, tlas_buf.GetGPUVirtualAddress());
        }
        if let Some(p) = strides_param {
            list.SetComputeRootShaderResourceView(p, strides_buf.GetGPUVirtualAddress());
        }
        list.Dispatch(1, 1, 1);

        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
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
        list.CopyBufferRegion(&readback, 0, &out_uav, 0, 64);
        list.Close().unwrap();

        let cl: ID3D12CommandList = list.cast().unwrap();
        queue.ExecuteCommandLists(&[Some(cl)]);
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }

        let mut rb_ptr = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
        let out = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 16).to_vec();
        readback.Unmap(0, None);

        // Stride 8 -> lane i writes dword 0 of element i -> index `i * 2`.
        let lane0_f = f32::from_bits(out[0]);
        let lane1_bits = out[2];
        let lane2_bits = out[4];
        let lane3_bits = out[6];
        eprintln!(
            "LASER-RT-CORE: lane0={lane0_f} ({:#x}) lane1={:#x} lane2={:#x} lane3={:#x}",
            out[0], lane1_bits, lane2_bits, lane3_bits
        );
        assert!(
            (lane0_f - 2.04).abs() < 1e-3,
            "lane 0 front-facing hit at t=2.0 should store 2.0 + 0.04 = 2.04, got {lane0_f} ({:#x})",
            out[0]
        );
        assert_eq!(lane1_bits, 0x7f7f_ffff, "lane 1 back-facing triangle must be culled (FLT_MAX)");
        assert_eq!(lane2_bits, 0x7f7f_ffff, "lane 2 miss must store FLT_MAX");
        assert_eq!(lane3_bits, 0x7f7f_ffff, "lane 3 inactive must store FLT_MAX");
    }
}
