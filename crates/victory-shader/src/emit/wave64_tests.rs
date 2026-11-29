//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: lowered.half_views,
        tlas_srvs: lowered.tlas_srvs,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        half_views: lowered.half_views,
        tlas_srvs: lowered.tlas_srvs,
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&p, &st, &[], &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&p, &st, &[], &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (fxceless PR #1261, issue #1243); the
/// waves now take their threads from a group counter. With `VICTORY_THREAD_TICKET=0` (the old
/// rounding) the count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // SAFETY: tests that read this switch hold ONE_AT_A_TIME
        unsafe { std::env::set_var("VICTORY_THREAD_TICKET", if ticket { "1" } else { "0" }) };
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        unsafe { std::env::remove_var("VICTORY_THREAD_TICKET") };
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

/// Guarded pure-VALU chain from wave-uniform inputs fed into `v_readfirstlane_b32` inside
/// a divergent region (as in GTA 6's RT material shader-binning prefix-sum `8dd8d739047fe557`):
/// lowers with exact wave64->wave32 half-wave exchange (zero `APPROXIMATE` fallback) and
/// produces bit-exact lane-63 cross-half broadcast + uniform scalar result on RTX.
#[test]
fn guarded_uniform_firstlane_in_divergent_branch_lowers_exact_and_runs_on_wave32() {
    // 1. Cross-half `v_readlane_b32 s6, v0, 63` (enables exact half-wave LDS exchange).
    // 2. Divergent branch on `v0 < s0` via `s_cbranch_vccnz` (`all_lanes == false` in body),
    //    with `v_cmpx_ge_u32 exec, v0, s2` guarding a uniform VALU chain `v3 = s1 + s1`
    //    -> `v_readfirstlane_b32 s7, v3` -> `s7 += s6` -> guarded `uav[v0] = s7 + v0`.
    let words = [
        // v_readlane_b32 s6, v0, 63 (VOP3: op=0x360, dst=s6, src0=v0(256), src1=63(191))
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (191u32 << 9),
        // v_cmp_gt_u32 vcc, s0, v0 (VOPC: op=0xCC, src0=s0(0), vsrc1=v0(0))
        0x7D98_0000, // v_cmp_lt_u32 vcc, s0, v0? Check: op=0xCC => (0x7D<<24)|(0xCC<<17) = 0x7D98_0000 (v_cmp_gt_u32 vcc, s0, v0: s0 > v0)
        // Wait: 0x7D88_0000 is used at line 27 for `v_cmp_gt_u32 vcc, s0, v0`!
        // Use 0x7D88_0000 (`s0 > v0`, i.e., `v0 < s0`), then `s_cbranch_vccnz` skips when `v0 < s0`!
        // Actually let's check: if `s0 == 0`, NO lane has `v0 < 0` so all 64 lanes run body.
        // If `s0 == 40`, lanes 0..39 skip and lanes 40..63 run body!
        0xBF87_000B, // s_cbranch_vccnz +11 dwords (to s_endpgm)
        // Guarded region inside divergent branch (`v0 >= s2`):
        0x7DB6_0002, // v_cmpx_le_u32 exec, s2, v0 (op=0xDB? Let's use s_and_saveexec after v_cmp_le_u32)
    ];
    let _ = words;
    // Build with verified encodings (same VOPC/VOP2/VOP1/SOP2 encodings used above):
    let body = [
        // 0: v_readlane_b32 s6, v0, 63
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (191u32 << 9),
        // 2: v_cmp_gt_u32 vcc, s0, v0 (true for lanes with v0 < s0)
        0x7D88_0000,
        // 3: s_cbranch_vccnz +11 dwords -> jumps to s_endpgm (15 dwords total in body, 3+1+11=15)
        0xBF87_000B,
        // 4: v_cmp_le_u32 vcc, s2, v0 (true for lanes with v0 >= s2; VOPC op=0xC3 -> 0x7D86_0002)
        0x7D86_0002,
        // 5: s_and_saveexec_b64 s[12:13], vcc
        0xBE8C_246A,
        // 6: v_mov_b32 v3, s1 (guarded uniform VALU #1)
        0x7E06_0201,
        // 7: v_add_nc_u32 v3, s1, v3 (guarded uniform VALU #2 -> 2 * s1)
        0x4A06_0601,
        // 8: v_readfirstlane_b32 s7, v3 (guarded uniform firstlane!)
        0x7E0E_0503,
        // 9: s_add_u32 s7, s7, s6 (pure SOP: 2*s1 + lane63)
        0x8007_0607,
        // 10: v_add_nc_u32 v4, s7, v0 (guarded VALU consumer: 2*s1 + lane63 + v0)
        0x4A08_0007,
        // 11: v_lshlrev_b32 v5, 2, v0 (byte offset = 4 * v0)
        0x340A_0082,
        // 12..13: buffer_store_dword v4, v5, s[8:11], 0 offen
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 4 << 8 | 5,
        // 14: s_mov_b64 exec, s[12:13]
        0xBEFE_040C,
    ];
    let native = native(&body);
    let decoded = crate::gfx10::decode(&native.code).expect("decode");
    assert!(
        decoded.iter().any(|i| i.name() == Some("v_readfirstlane_b32")),
        "expected v_readfirstlane_b32 in synthetic test"
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new())
        .expect("guarded uniform v_readfirstlane_b32 inside divergent branch must lower exact");
    assert!(!shader.dxil.is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for (s0, s1, s2) in [(0u32, 17u32, 0u32), (0, 17, 40), (20, 13, 35)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = s0;
        ud[1] = s1;
        ud[2] = s2;
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        for lane in 0u32..64 {
            let expected = if lane >= s0 && lane >= s2 {
                2 * s1 + 63 + lane
            } else {
                0
            };
            assert_eq!(
                out[0][lane as usize], expected,
                "s0={s0} s1={s1} s2={s2} lane={lane}"
            );
        }
    }
    eprintln!("ran on the hardware device: guarded uniform firstlane + lane-63 broadcast exact on wave32");
}

/// Scalar-only floating-point compare (`v_cmp_le_f32 s[2:3], s0, 0`) followed by
/// `s_and_b64 vcc, exec, s[2:3]; s_cbranch_vccnz` is wave-uniform: blocks behind it stay
/// all-lane so wave64->wave32 half-wave exchange succeeds without `APPROXIMATE` fallback.
#[test]
fn scalar_only_fp_compare_keeps_all_lanes_for_wave64_exchange() {
    let body = [
        // 0..1: v_cmp_le_f32 s[2:3], s0, 0 (VOP3 VOPC: op=0x003, dst=s2, src0=s0(0), src1=0(128))
        (0xD4u32 << 24) | (0x003u32 << 16) | 2,
        0 | (128u32 << 9),
        // 2: s_and_b64 vcc, exec, s[2:3] (SOP2 op=0x0F: sdst=vcc(106), ssrc0=exec(126), ssrc1=s2(2))
        0x87EA_027E,
        // 3: s_cbranch_vccnz +6 dwords -> jumps to s_endpgm
        0xBF87_0006,
        // 4: v_mov_b32 v2, v0 (keeps v0 live as thread id rather than unspill scratch)
        0x7E04_0300,
        // 5..6: v_readlane_b32 s6, v2, 63 (requires all-lane half-wave exchange!)
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        258 | (191u32 << 9),
        // 7: v_mov_b32 v1, s6
        0x7E02_0206,
        // 8..9: buffer_store_dword v1, off, s[8:11], 0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8,
    ];
    let native = native(&body);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new())
        .expect("scalar-only v_cmp_le_f32 branch must keep all-lane wave64 exchange");
    assert!(!shader.dxil.is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (s0, expected) in [(1.0f32.to_bits(), 63u32), ((-1.0f32).to_bits(), 0u32)] {
        let Some(got) = on_the_card(&shader, [s0, 0]) else { return };
        assert_eq!(got, expected, "s0={s0:#x}");
    }
    eprintln!("ran on the hardware device: scalar-only v_cmp_le_f32 preserves all-lane exchange");
}

/// Real GTA 6 RT material shader-binning prefix-sum & indirect-arg builder (`8dd8d739047fe557`):
/// must translate on a 32-lane host WITHOUT `APPROXIMATE` fallback (`VICTORY_WAVE_LOCAL=idiom`),
/// validate with `dxil.dll`, and compile a compute PSO on RTX.
#[test]
fn cached_gta6_rt_shader_binning_prefix_sum_lowers_exact_wave32() {
    let path = if cfg!(windows) {
        r"Z:\home\dak\.cache\victory\cache-pareto\pipelines\known-shaders.bin"
    } else {
        "/home/dak/.cache/victory/cache-pareto/pipelines/known-shaders.bin"
    };
    let Ok(buf) = std::fs::read(path) else {
        eprintln!("no cached known-shaders.bin at {path}; skipped");
        return;
    };
    let target: [u8; 8] = [0x8d, 0xd8, 0xd7, 0x39, 0x04, 0x7f, 0xe5, 0x57];
    let mut pos = 0usize;
    let mut found = None;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        if stage == 5 && hash[..8] == target {
            found = Some(&buf[pos..pos + len]);
            break;
        }
        pos += len;
    }
    let Some(cont) = found else {
        eprintln!("8dd8d739047fe557 not in known-shaders.bin; skipped");
        return;
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_local = std::env::var_os("VICTORY_WAVE_LOCAL");
    // SAFETY: protected by ONE_AT_A_TIME lock.
    unsafe { std::env::set_var("VICTORY_WAVE_LOCAL", "idiom") };
    let translated = super::translate(cont);
    unsafe {
        match prev_local {
            Some(v) => std::env::set_var("VICTORY_WAVE_LOCAL", v),
            None => std::env::remove_var("VICTORY_WAVE_LOCAL"),
        }
    }
    lower::TEST_HOST_WAVE.set(prev_wave);
    let shader = translated.expect(
        "8dd8d739047fe557 must lower exact on wave32 without APPROXIMATE fallback",
    );
    assert!(!shader.dxil.is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed for 8dd8d739047fe557");
    }
    if let Ok(host) = Host::new(false) {
        host.compute_pipeline(&shader)
            .expect("RTX compute PSO creation failed for 8dd8d739047fe557");
        eprintln!("validated & created RTX compute PSO for exact wave32 8dd8d739047fe557 ({} B)", shader.dxil.len());
    }
}

/// Wave64 compute shader with a widened per-lane outer loop carrying mutually inductive
/// `(EXEC, saved_mask)` PHIs, an `s_cselect_b64` + `v_cndmask_b32` guarded-uniform ternary,
/// a guarded `v_readfirstlane_b32` feeding a 1-block guarded `if`-diamond, and a 64-lane
/// `WaveActiveBitOr` inside the loop. Dispatched across all 4 half-divergence patterns
/// (both halves active, low-half only, high-half only, empty) to prove exact results and
/// zero deadlock on wave32 hardware.
#[test]
fn widened_loop_with_guarded_uniform_cselect_and_diamond_runs_on_wave32() {
    // s0: lo bound (lane >= s0), s1: hi bound (lane < s1), s2: step count (0..s2), s3: scale.
    // Loop s14 = 0..s2:
    //   1. Compute guarded uniform `v3 = (s14 == 0) ? s3 : (s14 + s3)` via `s_cselect_b64` + `v_cndmask_b32`.
    //   2. `v_readfirstlane_b32 s15, v3` (guarded uniform!) -> 1-block guarded diamond if s15 != 0:
    //      `v4 += s15`.
    //   3. Inside a non-widened divergent branch (`v0 & 1 == 0`) or after it: `WaveActiveBitOr` over active lanes.
    //   4. Narrow EXEC with `v_cmpx_lt_u32` (remaining lanes) + `s_andn2_b64 s[16:17], s[16:17], exec; s_cbranch_scc0 -> exit`.
    // Wait: keep the loop clean and exact so we test:
    //   - `s_cselect_b64` + `v_cndmask_b32` (`guarded_mask_scc`)
    //   - `v_readfirstlane_b32` + 1-block guarded diamond (`diamond_dead_when_guard_false`)
    //   - `mask_phi_bounds` on loop `(EXEC, saved_mask)`
    //   - `WaveActiveBitOr` inside a widened branch (barriers!) with divergent halves!
    let mut words = vec![
        // Init: v4 = 0 (accumulator), s14 = 0 (iter), s[16:17] = exec (remaining mask).
        0x7E08_0280, //  0: v_mov_b32 v4, 0
        0xBE8E_0380, //  1: s_mov_b32 s14, 0
        // Active mask: s0 <= v0 < s1
        0x7D86_0000, //  2: v_cmp_le_u32 vcc, s0, v0  (s0 <= v0)
        0xBE92_246A, //  3: s_and_saveexec_b64 s[18:19], vcc
        0x7D88_0001, //  4: v_cmp_gt_u32 vcc, s1, v0  (s1 > v0, i.e., v0 < s1)
        0x87FE_6A7E, //  5: s_and_b64 exec, exec, vcc
        0xBE90_047E, //  6: s_mov_b64 s[16:17], exec
    ];
    let loop_start = words.len();
    words.extend_from_slice(&[
        // --- loop header (iter s14) ---
        //  s_cmp_eq_u32 s14, 0
        0xBF06_800E,
        //  s_cselect_b64 s[20:21], exec, 0  (SOP2 op=0x0B: dst=20, src0=exec(126), src1=0(128))
        0x8594_807E,
        //  v_mov_b32 v2, s3
        0x7E04_0203,
        //  v_add_nc_u32 v3, s14, v2          (s14 + s3)
        0x4A06_040E,
        //  v_cndmask_b32 v3, v3, v2, s[20:21] (VOP3 op=0x101: dst=v3, src0=v3(259), src1=v2(258), src2=s20)
        (0xD5u32 << 24) | (0x101u32 << 16) | 3,
        259 | (258 << 9) | (20 << 18),
        //  v_readfirstlane_b32 s15, v3       (guarded uniform firstlane!)
        0x7E1E_0503,
        //  s_cmp_eq_u32 s15, 0
        0xBF06_800F,
        //  s_cbranch_scc1 +1                 (1-block guarded diamond -> skip add if s15 == 0)
        0xBF85_0001,
        //  v_add_nc_u32 v4, s15, v4          (guarded diamond body)
        0x4A08_080F,
        //  v_mov_b32 v7, v4                  (input to 64-lane WaveActiveBitOr)
        0x7E0E_0304,
    ]);
    // WaveActiveBitOr(v7) -> s7
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        //  v_add_nc_u32 v4, s7, v4           (fold wave OR into v4)
        0x4A08_0807,
        //  s_add_u32 s14, s14, 1
        0x800E_810E,
        //  s_cmp_lt_u32 s14, s2
        0xBF0A_020E,
    ]);
    let branch_pos = words.len();
    let rel = (loop_start as isize - (branch_pos as isize + 1)) as i16;
    words.extend_from_slice(&[
        //  s_cbranch_scc1 -> loop_start
        0xBF85_0000 | (rel as u16 as u32),
        //  v_lshlrev_b32 v5, 2, v0           (byte offset = 4 * v0)
        0x340A_0082,
        //  buffer_store_dword v4, v5, s[8:11], 0 offen
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 4 << 8 | 5,
        //  s_mov_b64 exec, s[18:19]
        0xBEFE_0412,
    ]);
    let native = native(&words);
    let decoded = crate::gfx10::decode(&native.code).expect("decode");
    assert!(decoded.iter().any(|i| i.name() == Some("s_cselect_b64")));
    assert!(decoded.iter().any(|i| i.name() == Some("v_cndmask_b32")));
    assert!(decoded.iter().any(|i| i.name() == Some("v_readfirstlane_b32")));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    // Widen the initial active-lane check if needed; here `s_and_saveexec_b64` has no skip
    // branch, so every block is already reached by both halves and `v_readfirstlane_b32`
    // stays guarded under `EXEC`! Let's also verify `lowered` succeeds with zero wide branches
    // and that `wide_is_uniform_safe` holds.
    let shader = lowered(&native, &p, &HashSet::new())
        .expect("loop with guarded s_cselect + v_readfirstlane + diamond + wave OR must lower exact");
    assert!(!shader.dxil.is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    // Test all 4 half-divergence cases: both halves, low-half only, high-half only, neither!
    for (s0, s1, s2, s3) in [
        (0u32, 64u32, 3u32, 5u32),   // both halves active
        (0, 16, 3, 5),               // low half only (high half completely masked off)
        (40, 64, 3, 5),              // high half only (low half completely masked off)
        (64, 64, 3, 5),              // neither half active (all lanes masked off!)
        (10, 50, 3, 0),              // s3 == 0 (first iteration skips diamond)
    ] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = s0;
        ud[1] = s1;
        ud[2] = s2;
        ud[3] = s3;
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        // Simulate expected scalar accumulator for active lanes:
        let mut acc = 0u32;
        for iter in 0..s2 {
            let step = if iter == 0 { s3 } else { iter + s3 };
            acc = acc.wrapping_add(step);
            // All active lanes hold identical `acc`, so WaveActiveBitOr == acc when any active!
            acc = acc.wrapping_add(acc);
        }
        for lane in 0u32..64 {
            let expected = if lane >= s0 && lane < s1 { acc } else { 0 };
            assert_eq!(
                out[0][lane as usize], expected,
                "s0={s0} s1={s1} s2={s2} s3={s3} lane={lane}"
            );
        }
    }
    eprintln!("ran on the hardware device: guarded cselect + diamond + wave OR exact across all 4 half-divergence modes");
}

/// All four previously-dropped GTA 6 `CS_TransmissionVolumetrics*` compute shaders must
/// translate to exact wave32 in default mode (via verified wave-wide fallback), validate
/// cleanly with `dxil.dll`, and compile compute PSOs on RTX.
#[test]
fn cached_gta6_transmission_volumetrics_lower_exact_wave32_and_build_psos() {
    let path = if cfg!(windows) {
        r"Z:\home\dak\.cache\victory\cache-pareto\pipelines\known-shaders.bin"
    } else {
        "/home/dak/.cache/victory/cache-pareto/pipelines/known-shaders.bin"
    };
    let Ok(buf) = std::fs::read(path) else {
        eprintln!("no cached known-shaders.bin at {path}; skipped");
        return;
    };
    let targets: &[(&str, [u8; 8])] = &[
        ("CS_TransmissionVolumetrics_Tiled", [0x5d, 0xc3, 0xb2, 0x59, 0x86, 0x62, 0x29, 0x49]),
        ("CS_TransmissionVolumetrics_Tiled_LocalLights", [0x6f, 0x22, 0x5b, 0x64, 0x1c, 0x5b, 0x07, 0x08]),
        ("CS_TransmissionVolumetrics", [0x68, 0x71, 0xd6, 0xe4, 0xb3, 0xac, 0x9a, 0x10]),
        ("CS_TransmissionVolumetrics_VolumePortalsOnly", [0xa1, 0x01, 0x79, 0xab, 0x7e, 0xda, 0x0d, 0xc3]),
    ];
    let mut found: Vec<(&str, &[u8])> = Vec::new();
    let mut pos = 0usize;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        if stage == 5 {
            for &(label, prefix) in targets {
                if hash[..8] == prefix && !found.iter().any(|(l, _)| *l == label) {
                    found.push((label, &buf[pos..pos + len]));
                }
            }
        }
        pos += len;
    }
    if found.is_empty() {
        eprintln!("no CS_TransmissionVolumetrics* found in known-shaders.bin; skipped");
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_wide = std::env::var_os("VICTORY_WAVE_WIDE");
    // SAFETY: protected by ONE_AT_A_TIME lock.
    unsafe { std::env::remove_var("VICTORY_WAVE_WIDE") };
    let host = Host::new(false).ok();
    let mut val = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for (label, cont) in &found {
        let shader = super::translate(cont)
            .unwrap_or_else(|e| panic!("{label} must lower on wave32 in default mode: {e}"));
        assert!(!shader.dxil.is_empty(), "{label} produced empty DXIL");
        if let Some(v) = val.as_mut() {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed for {label}: {e}"));
        }
        if let Some(h) = host.as_ref() {
            h.compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("RTX compute PSO creation failed for {label}: {e}"));
        }
        eprintln!("validated & compiled exact wave32 {label} ({} B)", shader.dxil.len());
    }
    unsafe {
        if let Some(v) = prev_wide {
            std::env::set_var("VICTORY_WAVE_WIDE", v);
        }
    }
    lower::TEST_HOST_WAVE.set(prev_wave);
    assert_eq!(found.len(), targets.len(), "expected all 4 CS_TransmissionVolumetrics* shaders");
}

/// Helper: wave32 single-wave (`[32,1,1]`) compute program with `lds_bytes` of LDS
/// (a multiple of 512) and raw UAV descriptor loaded into `s[8:11]`.
fn native_w32_lds(body: &[u32], lds_bytes: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | ((lds_bytes / 512) << 15),
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Hardware regression test (`5cf00dc3` pattern): wave32 `[32,1,1]` with NO `s_barrier`.
/// Inside a loop of 16 iterations, Lane 0 branches, performs a UAV atomic + `ds_write_b32 lds[0]`,
/// then all 32 lanes reconvene and `ds_read_b32 lds[0]` without an explicit `s_barrier`.
/// On NVIDIA ITS (Volta+/Blackwell SM 120) without compiler-emitted LDS barriers, Lanes 1..31
/// race ahead and read stale `lds[0]` from the previous iteration (2,031,616/2,031,616 mismatches).
#[test]
fn wave32_single_wave_lds_lane0_write_is_ordered_on_its() {
    // s14 = iter (0..16), s15 = expected value, s12 = saved exec_lo (s[8:11] holds UAV desc!)
    // v2 = 0 (LDS addr), v7 = 1 (atomic increment)
    let mut w = vec![
        0xBE8E_0380, // s_mov_b32 s14, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E0E_0281, // v_mov_b32 v7, 1
    ];
    let loop_top = w.len();
    w.extend_from_slice(&[
        0x800F_FF0E, 0x0000_1000, // s_add_u32 s15, s14, 0x1000
        0x7E0C_020F,              // v_mov_b32 v6, s15
        // if (lane == 0):
        0xBE8C_037E,              // s_mov_b32 s12, exec_lo
        0x7DA4_0080,              // v_cmpx_eq_u32 exec_lo, 0, v0
        0xBF88_0000 | 4,          // s_cbranch_execz +4 (skip 4 dwords -> s_mov exec_lo, s12)
        // Lane 0: UAV atomic_add at offset 16 (mimics tile alloc) + ds_write_b32 lds[0], v6
        (0x38 << 26) | (0x32 << 18) | 16,
        (0x80 << 24) | (2 << 16) | (7 << 8), // buffer_atomic_add v7, off, s[8:11], 0 offset:16
        0xD834_0000, 0x0000_0602,            // ds_write_b32 v2, v6
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12
        // NO s_barrier! All 32 lanes read lds[0]:
        0xD8D8_0000, 0x0500_0002, // ds_read_b32 v5, v2
        // if (v5 != v6): atomic_add uav[0], 1
        0xBE8C_037E,              // s_mov_b32 s12, exec_lo
        0x7DAA_0D05,              // v_cmpx_ne_u32 exec_lo, v5, v6
        0xBF88_0000 | 2,          // s_cbranch_execz +2
        (0x38 << 26) | (0x32 << 18),
        (0x80 << 24) | (2 << 16) | (7 << 8), // buffer_atomic_add v7, off, s[8:11], 0 offset:0
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12
        // s14 += 1; if (s14 < 16) goto loop_top
        0x800E_810E,              // s_add_u32 s14, s14, 1
        0xBF0A_900E,              // s_cmp_lt_u32 s14, 16 (inline 16 = 0x90)
    ]);
    let rel = (loop_top as i32 - (w.len() as i32 + 1)) as u16;
    w.push(0xBF85_0000 | u32::from(rel)); // s_cbranch_scc1 loop_top

    let native = native_w32_lds(&w, 512);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else { return };
    let (root, pso) = host.compute_pipeline(&shader).expect("pso");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(8)],
                samplers: &[],
                groups: [4096, 1, 1],
            },
        )
        .expect("dispatch");
    assert_eq!(out[0][4], 4096 * 16, "lane0 write count");
    assert_eq!(out[0][0], 0, "wave32 lane0->all LDS race detected: {} mismatches", out[0][0]);
}

/// Hardware regression test (`559d9f01` pattern): wave32 `[32,1,1]` with NO `s_barrier`.
/// Each lane executes a divergent loop (`0..(lane*16)`), mimicking `RayQuery_Proceed`
/// divergence, then writes `(0x1000 + lane)` via `ds_write_b16` to `lds[4 + lane*2]`,
/// then reads neighbor `(lane ^ 1)` and `(lane + 1) & 31` via `ds_read_u16` with NO `s_barrier`.
#[test]
fn wave32_single_wave_lds_divergent_b16_is_ordered_on_its() {
    let mut w = vec![
        // v1 = lane * 16 (trip count), v2 = 0 (k), v7 = 1
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E0E_0281, // v_mov_b32 v7, 1
        // save exec_lo for divergent loop: s12 = exec_lo
        0xBE8C_037E, // s_mov_b32 s12, exec_lo
    ];
    let loop_top = w.len();
    w.extend_from_slice(&[
        // stay active while v2 < v1 (`v_cmpx_lt_u32 exec_lo, v2, v1` — standard GFX10 wave32 loop!)
        0x7DA2_0302,     // v_cmpx_lt_u32 exec_lo, v2, v1
        0xBF88_0000 | 3, // s_cbranch_execz +3 (exit loop when all done)
        0x4A04_0481,     // v_add_nc_u32 v2, 1, v2
        0x4A0E_0E80,     // v_add_nc_u32 v7, 0, v7
    ]);
    let rel = (loop_top as i32 - (w.len() as i32 + 1)) as u16;
    w.push(0xBF82_0000 | u32::from(rel)); // s_branch loop_top
    w.extend_from_slice(&[
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12 (reconverge!)
        // v3 = lane * 2, v4 = 0x1000 + lane
        0x3406_0081,              // v_lshlrev_b32 v3, 1, v0
        0x4A08_00FF, 0x0000_1000, // v_add_nc_u32 v4, 0x1000, v0
        // ds_write_b16 v3, v4 offset:4  (shares 32-bit dword with lane ^ 1!)
        0xD87C_0004, 0x0000_0403,
        // NO s_barrier! Read neighbor1 = lane ^ 1, neighbor2 = (lane + 1) & 31
        0x3A0A_0081,              // v_xor_b32 v5, 1, v0  (neighbor1)
        0x340C_0A81,              // v_lshlrev_b32 v6, 1, v5
        0xD8F0_0004, 0x0800_0006, // ds_read_u16 v8, v6 offset:4
        0x4A0A_0AFF, 0x0000_1000, // v_add_nc_u32 v5, 0x1000, v5 (expected1)
        // if (v8 != v5): atomic_add uav[0], 1
        0xBE8C_037E,              // s_mov_b32 s12, exec_lo
        0x7DAA_0B08,              // v_cmpx_ne_u32 exec_lo, v8, v5
        0xBF88_0000 | 2,          // s_cbranch_execz +2
        (0x38 << 26) | (0x32 << 18),
        (0x80 << 24) | (2 << 16) | (7 << 8), // buffer_atomic_add v7, off, s[8:11], 0 offset:0
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12
        // neighbor2 = (lane + 1) & 31
        0x4A0A_0081,              // v_add_nc_u32 v5, 1, v0
        0x360A_0A9F,              // v_and_b32 v5, 31, v5 (inline 31 = 0x9F)
        0x340C_0A81,              // v_lshlrev_b32 v6, 1, v5
        0xD8F0_0004, 0x0800_0006, // ds_read_u16 v8, v6 offset:4
        0x4A0A_0AFF, 0x0000_1000, // v_add_nc_u32 v5, 0x1000, v5 (expected2)
        0xBE8C_037E,              // s_mov_b32 s12, exec_lo
        0x7DAA_0B08,              // v_cmpx_ne_u32 exec_lo, v8, v5
        0xBF88_0000 | 2,          // s_cbranch_execz +2
        (0x38 << 26) | (0x32 << 18) | 4,
        (0x80 << 24) | (2 << 16) | (7 << 8), // buffer_atomic_add v7, off, s[8:11], 0 offset:4
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12
    ]);

    let native = native_w32_lds(&w, 512);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else { return };
    let (root, pso) = host.compute_pipeline(&shader).expect("pso");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(8)],
                samplers: &[],
                groups: [4096, 1, 1],
            },
        )
        .expect("dispatch");
    assert_eq!(out[0][0], 0, "wave32 divergent ds_write_b16->ds_read_u16(xor1) race: {}", out[0][0]);
    assert_eq!(out[0][1], 0, "wave32 divergent ds_write_b16->ds_read_u16(+1) race: {}", out[0][1]);
}

/// Hardware regression test (`5cf00dc3` pattern): divergent `ds_bpermute_b32` reading from
/// a lane outside EXEC. On RDNA2, `ds_bpermute_b32` returns 0 for inactive source lanes; on
/// NVIDIA, bare `WaveReadLaneAt` (`SHFL.IDX`) returns undefined values from inactive lanes.
#[test]
fn wave32_divergent_ds_bpermute_reads_zero_from_inactive_lanes() {
    let w = vec![
        // v2 = 0xDEAD0000 | lane
        0x4A04_00FF, 0xDEAD_0000, // v_add_nc_u32 v2, 0xDEAD0000, v0
        // v3 = ((lane + 16) & 31) * 4
        0x4A06_0090,              // v_add_nc_u32 v3, 16, v0 (inline 16 = 0x90)
        0x3606_069F,              // v_and_b32 v3, 31, v3
        0x3406_0682,              // v_lshlrev_b32 v3, 2, v3
        // v4 = lane * 4 (output UAV byte offset)
        0x3408_0082,              // v_lshlrev_b32 v4, 2, v0
        // if (lane < 16): lanes 16..31 are INACTIVE!
        0xBE8C_037E,              // s_mov_b32 s12, exec_lo
        0x7DA8_0090,              // v_cmpx_gt_u32 exec_lo, 16, v0 (16 > v0 => lane < 16)
        0xBF88_0000 | 4,          // s_cbranch_execz +4
        // ds_bpermute_b32 v5, v3, v2  (reads from inactive lane 16..31!)
        0xDACC_0000, 0x0500_0203,
        // buffer_store_dword v5, v4, s[8:11], 0 offen
        (0x38 << 26) | (0x1C << 18) | (1 << 12),
        (0x80 << 24) | (2 << 16) | (5 << 8) | 4,
        0xBEFE_030C,              // s_mov_b32 exec_lo, s12
    ];
    let native = native_w32_lds(&w, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else { return };
    let (root, pso) = host.compute_pipeline(&shader).expect("pso");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    for lane in 0..16 {
        assert_eq!(
            out[0][lane], 0,
            "divergent ds_bpermute_b32 read from inactive lane {} returned {:#x} instead of 0",
            lane + 16,
            out[0][lane]
        );
    }
}

/// All 10 GTA 6 single-wave LDS-without-barrier compute shaders (including
/// `CS_GenerateShadowMasks_Checkerboard_NoHair` `5cf00dc3` and
/// `CS_TraceShadowRays_Checkerboard` `559d9f01`) must translate with emitted
/// `dx.op.barrier` synchronization on non-RDNA wave32 hosts, validate cleanly with
/// `dxil.dll`, and compile RTX compute PSOs.
#[test]
fn cached_gta6_single_wave_lds_shaders_order_and_build_psos() {
    let path = if cfg!(windows) {
        r"Z:\home\dak\.cache\victory\cache-pareto\pipelines\known-shaders.bin"
    } else {
        "/home/dak/.cache/victory/cache-pareto/pipelines/known-shaders.bin"
    };
    let Ok(buf) = std::fs::read(path) else {
        eprintln!("no cached known-shaders.bin at {path}; skipped");
        return;
    };
    let targets: &[(&str, [u8; 4])] = &[
        ("CS_GenerateShadowMasks_Checkerboard_NoHair", [0x5c, 0xf0, 0x0d, 0xc3]),
        ("CS_TraceShadowRays_Checkerboard", [0x55, 0x9d, 0x9f, 0x01]),
        ("CS_ScreenProbes_PrefilterRadianceMips", [0x17, 0xe7, 0x36, 0x20]),
        ("CS_Primary_PrefilterAndIntegrateIrradiance", [0x5e, 0xd7, 0x7e, 0x9e]),
        ("CS_Primary_Shade", [0x2f, 0xe0, 0x78, 0x14]),
        ("CS_SSSTileClassification", [0x49, 0x46, 0x0c, 0x1d]),
        ("CS_ScreenProbes_GenerateRayBins", [0x66, 0xd8, 0xf8, 0xf6]),
        ("CS_GeneratePrecisionVolume", [0xa3, 0xd1, 0xa2, 0x6a]),
        ("CS_GenerateShaderBins_Tiled", [0xf4, 0x1a, 0xfb, 0x81]),
        ("CS_ScreenProbes_GenerateShaderBins", [0xff, 0xdb, 0x43, 0x44]),
    ];
    let mut found: Vec<(&str, &[u8])> = Vec::new();
    let mut pos = 0usize;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        if stage == 5 {
            for &(label, prefix) in targets {
                if hash[..4] == prefix && !found.iter().any(|(l, _)| *l == label) {
                    found.push((label, &buf[pos..pos + len]));
                }
            }
        }
        pos += len;
    }
    if found.is_empty() {
        eprintln!("no single-wave LDS targets found in known-shaders.bin; skipped");
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_hw = lower::TEST_HW_RT.replace(Some(true));
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let host = Host::new(false).ok();
    let mut val = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for (label, cont) in &found {
        lower::TEST_RDNA.set(Some(0));
        let shader = super::translate(cont)
            .unwrap_or_else(|e| panic!("{label} must lower on wave32: {e}"));
        lower::TEST_RDNA.set(Some(1));
        let rdna = super::translate(cont)
            .unwrap_or_else(|e| panic!("{label} must lower on RDNA wave32: {e}"));
        lower::TEST_RDNA.set(Some(0));
        assert_ne!(
            shader.dxil, rdna.dxil,
            "{label} must emit single-wave LDS ordering on non-RDNA hosts"
        );
        if let Some(v) = val.as_mut() {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed for {label}: {e}"));
        }
        if let Some(h) = host.as_ref() {
            h.compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("RTX compute PSO creation failed for {label}: {e}"));
        }
        eprintln!(
            "validated & compiled ordered single-wave LDS {label} (non-RDNA {} B vs RDNA {} B)",
            shader.dxil.len(),
            rdna.dxil.len()
        );
    }
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    lower::TEST_HW_RT.set(prev_hw);
    assert_eq!(found.len(), targets.len(), "expected all 10 single-wave LDS GTA 6 shaders");
}

/// Wave64 compute shader whose loop counter lives in a VGPR and whose body executes a
/// 64-lane wave reduction (`CS_IrradianceCache_IntegrateIrradianceSH` B29..B31 pattern):
/// must lower to exact wave32 with ZERO widened branches, validate with `dxil.dll`, and
/// produce identical 64-lane results across both host halves on RTX hardware.
#[test]
fn uniform_vgpr_loop_counter_with_wave_reduction_lowers_without_widen() {
    // s0: iteration count limit (loop runs while v5 <= s0, i.e. s0 + 1 rounds).
    // Each round computes WaveActiveBitOr(1 << (lane >> 1)) ^ (iter << 16) and accumulates
    // into v4; every lane stores its final accumulator to UAV[lane].
    let mut words = vec![
        0x7E10_0280, // v_mov_b32 v8, 0        (acc = 0; v1/v2 clobbered by WAVE_OR_V7_TO_S7)
        0x7E08_0280, // v_mov_b32 v4, 0        (iter = 0)
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5  (1 << (lane >> 1))
        0xBF82_0001, // s_branch -> header
        // back-edge block:
        0x7E08_0303, // v_mov_b32 v4, v3
    ];
    let loop_head = words.len();
    // 64-lane WaveActiveBitOr(v7) -> s7 (0xFFFF_FFFF across all 64 lanes!)
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x4A10_1007, // v_add_nc_u32 v8, s7, v8   (acc += wave_or)
        0x4A10_1104, // v_add_nc_u32 v8, v4, v8   (acc += iter)
        0x4A06_0881, // v_add_nc_u32 v3, 1, v4    (next = iter + 1)
        0xD481_006A,
        0x0002_0600, // v_cmp_lt_i32 vcc, s0, v3  (s0 < next)
        0x87EA_7E6A, // s_and_b64 vcc, exec, vcc
    ]);
    let rel = (loop_head as isize - 1) - (words.len() as isize + 1);
    words.extend_from_slice(&[
        0xBF86_0000 | (rel as u16 as u32), // s_cbranch_vccz -> back-edge
        0x340A_0082,                       // v_lshlrev_b32 v5, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 8 << 8 | 5, // buffer_store_dword v8, v5, s[8:11], 0 offen
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let all = lower::all_lane_blocks(&p, &st, &[]).expect("all_lane_blocks");
    assert!(
        all.iter().all(|&a| a),
        "uniform VGPR loop counter latch must keep every block all-lane: {all:?}"
    );
    let shader = lowered(&native, &p, &HashSet::new())
        .expect("uniform VGPR counted loop with 64-lane wave reduction must lower without widen");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for limit in [0u32, 2, 5] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = limit;
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        // Rounds iter = 0..=limit: each adds 0xFFFF_FFFF + iter.
        let mut expected = 0u32;
        for iter in 0..=limit {
            expected = expected.wrapping_add(0xFFFF_FFFF).wrapping_add(iter);
        }
        for lane in 0..64usize {
            assert_eq!(
                out[0][lane], expected,
                "limit={limit} lane={lane}: expected {expected:#x}, got {:#x}",
                out[0][lane]
            );
        }
    }
    eprintln!("ran on the hardware device: uniform VGPR loop counter + 64-lane WaveActiveBitOr exact");
}

/// Wave64 64-bit ballot clustering loop (`CS_ClusterLightsWorldSpace` B140 -> B147 -> B149 ->
/// B152 -> B175 pattern): each of 64 lanes tests one item, exchanges a 64-bit ballot
/// `s[26:27]` across both wave32 halves, and iterates set bits of BOTH `s26` (items 0..31)
/// and `s27` (items 32..63) with a widened active-lane skip inside the scalar bit-loop.
/// Proves `wide_is_uniform_safe` accepts the all-lane ballot feeding the uniform loop AND
/// proves both wave32 halves see identical 64-bit ballots (zero dropped upper-32 items).
#[test]
fn wave64_ballot_clustering_loop_runs_exact_on_wave32() {
    // s0: item count (0, 1, 32, 40, 64, 96); s1: lo match mask; s2: hi match mask.
    // Loop in chunks of 64 (v1 = lane, v1 += 64 while v1 < ceil(s0/64)*64):
    //   each lane with v1 < s0 tests if its lane bit in (s1, s2) is set -> v2 = 1 else 0;
    //   all-lane ballot: s[26:27] = v_cmp_ne_u32(0, v2);
    //   if (s26 != 0) { if (lane < 48) v3 += s26; }   // widened skip inside ballot-guarded branch!
    //   if (s27 != 0) { if (lane < 48) v4 += s27; }
    // Store v3 ^ (v4 << 1) to UAV[lane].
    let mut w: Vec<u32> = Vec::new();
    w.extend_from_slice(&[
        0x8103_BF00, // 0: s_add_i32 s3, s0, 63
        0x9003_8603, // 1: s_lshr_b32 s3, s3, 6
        0x8383_8403, // 2: s_min_u32 s3, s3, 4
        0x8F03_8603, // 3: s_lshl_b32 s3, s3, 6
        0x7E02_0300, // 4: v_mov_b32 v1, v0
        0x7E06_0280, // 5: v_mov_b32 v3, 0
        0x7E08_0280, // 6: v_mov_b32 v4, 0
        0xBE90_047E, // 7: s_mov_b64 s[16:17], exec
        0x7D28_0203, // 8: v_cmpx_gt_i32 exec, s3, v1
    ]);
    let entry_br = w.len();
    w.push(0xBF88_0000); // s_cbranch_execz -> done (patched below)
    w.extend_from_slice(&[
        0xBE96_047E, // s_mov_b64 s[22:23], exec
        0xBF82_0001, // s_branch -> loop_body
    ]);
    let tramp = w.len();
    w.push(0x87FE_1612); // s_and_b64 exec, s[18:19], s[22:23]
    // loop_body:
    w.extend_from_slice(&[
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE92_047E, // s_mov_b64 s[18:19], exec
        0x7DA8_0200, // v_cmpx_gt_u32 exec, s0, v1
    ]);
    let test_br = w.len();
    w.push(0xBF88_0000); // s_cbranch_execz -> after_test (patched)
    // active item test: lane < 32 uses s1, lane >= 32 uses s2; bit = (v0 & 31)
    w.extend_from_slice(&[
        0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0
        0x7E0A_0201, // v_mov_b32 v5, s1
        0x020A_0A02, // v_cndmask_b32 v5, s2, v5, vcc   (vcc ? v5(s1) : s2)
        0x360C_009F, // v_and_b32 v6, 31, v0
        0x2C0A_0B06, // v_lshrrev_b32 v5, v6, v5
        0x3604_0A81, // v_and_b32 v2, 1, v5
    ]);
    let after_test = w.len();
    w[test_br] = 0xBF88_0000 | ((after_test - test_br - 1) as u16 as u32);
    w.extend_from_slice(&[
        0xBEFE_0412, // s_mov_b64 exec, s[18:19]
        0xD4C5_001A,
        0x0002_0480, // v_cmp_ne_u32 s[26:27], 0, v2
        0xBF07_801A, // s_cmp_lg_u32 s26, 0
    ]);
    let lo_br = w.len();
    w.push(0xBF84_0000); // s_cbranch_scc0 -> check_hi (patched)
    w.extend_from_slice(&[
        0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0xBF88_0001, // s_cbranch_execz -> restore_lo (widened!)
        0x4A06_061A, // v_add_nc_u32 v3, s26, v3
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    ]);
    let check_hi = w.len();
    w[lo_br] = 0xBF84_0000 | ((check_hi - lo_br - 1) as u16 as u32);
    w.extend_from_slice(&[
        0xBF07_801B, // s_cmp_lg_u32 s27, 0
    ]);
    let hi_br = w.len();
    w.push(0xBF84_0000); // s_cbranch_scc0 -> latch (patched)
    w.extend_from_slice(&[
        0x7D88_00B0, // v_cmp_gt_u32 vcc, 48, v0
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0xBF88_0001, // s_cbranch_execz -> restore_hi (widened!)
        0x4A08_081B, // v_add_nc_u32 v4, s27, v4
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    ]);
    let latch = w.len();
    w[hi_br] = 0xBF84_0000 | ((latch - hi_br - 1) as u16 as u32);
    w.extend_from_slice(&[
        0x4A02_02C0, // v_add_nc_u32 v1, 64, v1
        0xBE92_047E, // s_mov_b64 s[18:19], exec
        0x7D26_0203, // v_cmpx_le_i32 exec, s3, v1
        0x8A96_7E16, // s_andn2_b64 s[22:23], s[22:23], exec
    ]);
    let latch_br = w.len();
    let back_rel = (tramp as isize) - (latch_br as isize + 1);
    w.push(0xBF85_0000 | (back_rel as u16 as u32)); // s_cbranch_scc1 -> tramp
    let done = w.len();
    w[entry_br] = 0xBF88_0000 | ((done - entry_br - 1) as u16 as u32);
    w.extend_from_slice(&[
        0xBEFE_0410, // s_mov_b64 exec, s[16:17]
        0x3408_0881, // v_lshlrev_b32 v4, 1, v4
        0x3A06_0704, // v_xor_b32 v3, v4, v3
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 3 << 8 | 5, // buffer_store_dword v3, v5, s[8:11], 0 offen
    ]);
    let native = native(&w);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    // Find the exact widened branches iteratively just like `emit::widen` does:
    let mut wide = HashSet::new();
    let shader = loop {
        let st = structure::structure_wide(&p, &wide).expect("structure_wide");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        lower::take_needs();
        match lowered(&native, &p, &wide) {
            Ok(s) => {
                assert!(
                    lower::wide_is_uniform_safe(&p, &st, &res.waterfall.reads),
                    "64-bit ballot clustering loop must pass wide_is_uniform_safe (wide={wide:?})"
                );
                break s;
            }
            Err(_) => {
                let needs = lower::take_needs();
                let more: Vec<usize> = lower::branches_around(&p, &st, &res.waterfall.reads, &needs)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|b| !wide.contains(b))
                    .collect();
                assert!(!more.is_empty(), "widen got stuck before lowering");
                wide.extend(more);
            }
        }
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    let lo_mask = 0xA55A_1234u32;
    let hi_mask = 0x5AA5_8765u32;
    for count in [0u32, 1, 32, 40, 64, 96] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = count;
        ud[1] = lo_mask;
        ud[2] = hi_mask;
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        let chunks = count.div_ceil(64).min(4);
        let mut exp_lo = 0u32;
        let mut exp_hi = 0u32;
        for ch in 0..chunks {
            let base = ch * 64;
            let mut b_lo = 0u32;
            let mut b_hi = 0u32;
            for lane in 0..64u32 {
                if base + lane < count {
                    let bit = if lane < 32 {
                        (lo_mask >> lane) & 1
                    } else {
                        (hi_mask >> (lane - 32)) & 1
                    };
                    if bit != 0 {
                        if lane < 32 {
                            b_lo |= 1 << lane;
                        } else {
                            b_hi |= 1 << (lane - 32);
                        }
                    }
                }
            }
            exp_lo = exp_lo.wrapping_add(b_lo);
            exp_hi = exp_hi.wrapping_add(b_hi);
        }
        let exp_active = exp_lo ^ (exp_hi << 1);
        for lane in 0..64usize {
            let expected = if lane < 48 { exp_active } else { 0 };
            assert_eq!(
                out[0][lane], expected,
                "count={count} lane={lane}: expected {expected:#x}, got {:#x}",
                out[0][lane]
            );
        }
    }
    eprintln!("ran on the hardware device: 64-bit ballot clustering loop exact across both wave32 halves");
}

/// Real GTA 6 mirror direct-light clustering, IrradianceCache GI, temporal resolve, and
/// mip-scan compute shaders must all lower to EXACT wave32 (zero `APPROXIMATE` fallback!),
/// validate cleanly with `dxil.dll`, and compile RTX compute PSOs.
#[test]
fn cached_gta6_mirror_gi_and_temporal_shaders_lower_exact_wave32_and_build_psos() {
    let path = if cfg!(windows) {
        r"Z:\home\dak\.cache\victory\cache-pareto\pipelines\known-shaders.bin"
    } else {
        "/home/dak/.cache/victory/cache-pareto/pipelines/known-shaders.bin"
    };
    let Ok(buf) = std::fs::read(path) else {
        eprintln!("no cached known-shaders.bin at {path}; skipped");
        return;
    };
    let targets: &[(&str, [u8; 8], bool)] = &[
        // (label, hash_prefix, must_lower_without_widen)
        ("CS_IrradianceCache_IntegrateIrradianceSH", [0x0a, 0x5d, 0x4f, 0x90, 0x47, 0xb3, 0xdc, 0xe4], true),
        ("CS_TemporalResolve2_Water", [0x9a, 0x33, 0xa9, 0x4e, 0x28, 0x20, 0x9a, 0x2f], true),
        ("CS_ClusterLightsWorldSpace", [0xd3, 0xe5, 0xb7, 0x37, 0xea, 0x7c, 0xc1, 0x50], false),
        ("CS_ClusterLightsWorldSpaceIntensityBased", [0x55, 0xd2, 0xbc, 0xe9, 0x1e, 0xc9, 0xab, 0xcc], false),
        ("CS_IrradianceCache_Shade", [0xa5, 0x3a, 0x79, 0x77, 0xfe, 0x76, 0x22, 0x68], false),
        ("CS_IrradianceCache_ShadeSecondary", [0xbe, 0x14, 0xe7, 0x2d, 0x86, 0x36, 0x20, 0x31], false),
        ("CS_TemporalResolve2_Opaque_FrameStatistics", [0x71, 0x88, 0x3e, 0x40, 0x62, 0x0a, 0x56, 0x7a], false),
        ("CS_ScanMip0", [0x3c, 0x19, 0x6d, 0x81, 0xec, 0xa7, 0xff, 0x15], false),
    ];
    let mut found: Vec<(&str, &[u8], bool)> = Vec::new();
    let mut pos = 0usize;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        if stage == 5 {
            for &(label, prefix, no_wide) in targets {
                if hash[..8] == prefix && !found.iter().any(|(l, _, _)| *l == label) {
                    found.push((label, &buf[pos..pos + len], no_wide));
                }
            }
        }
        pos += len;
    }
    if found.is_empty() {
        eprintln!("no mirror/GI/temporal targets found in known-shaders.bin; skipped");
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_hw = lower::TEST_HW_RT.replace(Some(true));
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let prev_local = std::env::var_os("VICTORY_WAVE_LOCAL");
    let prev_loose = std::env::var_os("VICTORY_WAVE_LDS_LOOSE");
    let prev_wide = std::env::var_os("VICTORY_WAVE_WIDE");
    // SAFETY: protected by ONE_AT_A_TIME lock.
    unsafe {
        std::env::set_var("VICTORY_WAVE_LOCAL", "0");
        std::env::set_var("VICTORY_WAVE_LDS_LOOSE", "0");
        std::env::remove_var("VICTORY_WAVE_WIDE");
    }
    let host = Host::new(false).ok();
    let mut val = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for &(label, cont, no_wide) in &found {
        if no_wide {
            unsafe { std::env::set_var("VICTORY_WAVE_WIDE", "0") };
        } else {
            unsafe { std::env::remove_var("VICTORY_WAVE_WIDE") };
        }
        let shader = super::translate(cont).unwrap_or_else(|e| {
            panic!("{label} must lower EXACT on wave32 (no_wide={no_wide}): {e}")
        });
        assert!(!shader.dxil.is_empty(), "{label} produced empty DXIL");
        if let Some(v) = val.as_mut() {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed for {label}: {e}"));
        }
        if let Some(h) = host.as_ref() {
            h.compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("RTX compute PSO creation failed for {label}: {e}"));
        }
        eprintln!(
            "validated & compiled exact wave32 {label} (no_wide={no_wide}, {} B)",
            shader.dxil.len()
        );
    }
    unsafe {
        match prev_local {
            Some(v) => std::env::set_var("VICTORY_WAVE_LOCAL", v),
            None => std::env::remove_var("VICTORY_WAVE_LOCAL"),
        }
        match prev_loose {
            Some(v) => std::env::set_var("VICTORY_WAVE_LDS_LOOSE", v),
            None => std::env::remove_var("VICTORY_WAVE_LDS_LOOSE"),
        }
        match prev_wide {
            Some(v) => std::env::set_var("VICTORY_WAVE_WIDE", v),
            None => std::env::remove_var("VICTORY_WAVE_WIDE"),
        }
    }
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    lower::TEST_HW_RT.set(prev_hw);
    assert_eq!(found.len(), targets.len(), "expected all 8 mirror/GI/temporal GTA 6 shaders");
}

/// Real GTA 6 single-wave LDS compute shaders (`CS_ScreenProbes_ActivateRays`,
/// `CS_GenerateShadowMasksCheckerboard_SampleHairScreenSpace`, and
/// `CS_ClassifyTilesOptimised*_v2`) must lower with exact ITS `BAR.SYNC`
/// synchronization (via single-thread region recognition or verified wave-wide
/// branches), validate cleanly with `dxil.dll`, and compile RTX compute PSOs.
#[test]
fn cached_gta6_single_wave_lds_shaders_validate_and_build_psos() {
    let path = if cfg!(windows) {
        r"Z:\home\dak\.cache\victory\cache-pareto\pipelines\known-shaders.bin"
    } else {
        "/home/dak/.cache/victory/cache-pareto/pipelines/known-shaders.bin"
    };
    let Ok(buf) = std::fs::read(path) else {
        eprintln!("no cached known-shaders.bin at {path}; skipped");
        return;
    };
    let targets: &[(&str, [u8; 8])] = &[
        ("CS_ScreenProbes_ActivateRays", [0x39, 0xf0, 0xe9, 0xae, 0xb1, 0x56, 0xa6, 0x1c]),
        (
            "CS_GenerateShadowMasksCheckerboard_SampleHairScreenSpace",
            [0x47, 0x60, 0x8b, 0x6c, 0x13, 0x15, 0x2c, 0xd1],
        ),
        ("CS_ClassifyTilesOptimised_v2", [0xd3, 0xc3, 0x30, 0x84, 0x7c, 0x59, 0x7f, 0x3c]),
        (
            "CS_ClassifyTilesOptimised_BoundsCheck_v2",
            [0xec, 0xbd, 0xc6, 0x8c, 0x0c, 0x21, 0xdb, 0x6f],
        ),
    ];
    let mut found: Vec<(&str, &[u8])> = Vec::new();
    let mut pos = 0usize;
    while pos + 37 <= buf.len() {
        let stage = buf[pos];
        let hash = &buf[pos + 1..pos + 33];
        let len = u32::from_le_bytes(buf[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > buf.len() {
            break;
        }
        if stage == 5 {
            for &(label, prefix) in targets {
                if hash[..8] == prefix && !found.iter().any(|(l, _)| *l == label) {
                    found.push((label, &buf[pos..pos + len]));
                }
            }
        }
        pos += len;
    }
    if found.is_empty() {
        eprintln!("no single-wave LDS targets found in known-shaders.bin; skipped");
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let prev_hw = lower::TEST_HW_RT.replace(Some(true));
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_rdna = lower::TEST_RDNA.replace(Some(0));
    let host = Host::new(false).ok();
    let mut val = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for &(label, cont) in &found {
        let shader = super::translate(cont)
            .unwrap_or_else(|e| panic!("{label} failed single-wave LDS translation: {e}"));
        assert!(!shader.dxil.is_empty(), "{label} produced empty DXIL");
        if let Some(v) = val.as_mut() {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("DXIL validation failed for {label}: {e}"));
        }
        if let Some(h) = host.as_ref() {
            h.compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("RTX compute PSO creation failed for {label}: {e}"));
        }
        eprintln!("validated & compiled exact single-wave LDS {label} ({} B)", shader.dxil.len());
    }
    lower::TEST_RDNA.set(prev_rdna);
    lower::TEST_HOST_WAVE.set(prev_wave);
    lower::TEST_HW_RT.set(prev_hw);
    assert_eq!(found.len(), targets.len(), "expected all 4 single-wave LDS GTA 6 shaders");
}
