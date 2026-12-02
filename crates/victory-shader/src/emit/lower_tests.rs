use super::{Lowered, Numeric, Parts, buffer_format, code_table_start, half_shift, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A program's constant table starts after its instructions, unless a
/// load at a fixed offset reads below that (Marvisak/VIctory e04c078).
#[test]
fn the_code_table_starts_after_the_instructions() {
    // s_nop 0, s_endpgm, then 1,000 dwords of constants.
    let mut words = vec![0xBF80_0000, S_ENDPGM];
    words.extend(0..1000u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).unwrap();
    let at = |offset: u32, dynamic: bool| resource::Address {
        param: resource::CODE,
        offset,
        dynamic: dynamic.then_some(ir::Value(0)),
    };
    let (computed, fixed_after, fixed_inside) = (at(0, true), at(12, false), at(4, false));
    // A load at a computed offset from the code's start: the table is
    // the constants only, not the whole program.
    assert_eq!(code_table_start(&p, &[&computed], 0), 8);
    assert_eq!(code_table_start(&p, &[&computed, &fixed_after], 0), 8);
    // A load at a fixed offset inside the instructions keeps the start.
    assert_eq!(code_table_start(&p, &[&computed, &fixed_inside], 0), 0);
    // Loads past the instructions only: from the lowest of them.
    assert_eq!(code_table_start(&p, &[&fixed_after], 12), 12);
}

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
    .map(|_| ())
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

#[test]
fn sums_of_absolute_differences_lower() {
    // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
    // v_sad_u32 and v_msad_u8.
    for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
        let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
        lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

#[test]
fn v_readlane_guards_inactive_lanes() {
    // v_readlane_b32 s4, v0, 5; v_mov_b32 v1, s4; ds_write_b32 v0, v1; s_endpgm
    // (VOP3 opcode 0x360 = v_readlane_b32, dst=s4, src0=v0 (256), src1=inline 5 (133))
    let words = [
        (0xD5u32 << 24) | (0x360u32 << 16) | 4,
        256 | (133u32 << 9),
        0x7E02_0204, // v_mov_b32 v1, s4
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let lowered = lower_wave(&words, vec![], vec![], false).unwrap();

    assert!(lowered.wave_ops);
    assert!(
        lowered.safe_lane_guards > 0,
        "v_readlane_b32 should emit active-lane ballot guard"
    );
}

#[test]
fn all_lane_blocks_marks_divergent_loops_and_latches() {
    use structure::LaneExit;
    let check = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let all = super::all_lane_blocks(&p, &st, &[]).unwrap();
        (st, all)
    };

    // 1. Divergent self-loop: blk 0 -> blk 1 (back to 1 or exit to 2).
    // `lane_regions` must not stop at `b == d` (self-post-dominance), so
    // blk 1 is divergent (`all[1] == false`) while entry/exit stay all-lane.
    let (st, all) = check(&[
        0xBE82_0480, // blk 0: s_mov_b64 s[2:3], 0
        0x4A00_0081, // blk 1: v_add_nc_u32 v0, 1, v0
        0x7D84_0080, //        v_cmp_eq_u32 vcc, 0, v0
        0x8882_026A, //        s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, //        s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFFB, //        s_cbranch_execnz -> blk 1
        0x88FE_027E, // blk 2: s_or_b64 exec, exec, s[2:3]
        0x7E02_0280, //        v_mov_b32 v1, 0
        S_ENDPGM,
    ]);
    assert!(matches!(
        st.exits[1],
        LaneExit::Branch { taken: 1, not_taken: 2, .. }
    ));
    assert_eq!(all, vec![true, false, true]);

    // 2. Divergent multi-block loop: blk 0 -> blk 1 (header) -> blk 2 (latch -> {1, 3}).
    // Both header and latch must be marked divergent; entry and exit stay all-lane.
    let (st, all) = check(&[
        0xBE82_0480, // blk 0: s_mov_b64 s[2:3], 0
        0x4A00_0081, // blk 1: v_add_nc_u32 v0, 1, v0
        0xBF82_0000, //        s_branch -> blk 2
        0x7D84_0080, // blk 2: v_cmp_eq_u32 vcc, 0, v0
        0x8882_026A, //        s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, //        s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFFA, //        s_cbranch_execnz -> blk 1
        0x88FE_027E, // blk 3: s_or_b64 exec, exec, s[2:3]
        0x7E02_0280, //        v_mov_b32 v1, 0
        S_ENDPGM,
    ]);
    assert!(matches!(
        st.exits[2],
        LaneExit::Branch { taken: 1, not_taken: 3, .. }
    ));
    assert_eq!(all, vec![true, false, false, true]);

    // 3. Control: acyclic divergent branch (`blk 0 -> {1, 2}`, `1 -> 2`).
    // The branch header (blk 0) and post-dominating merge (blk 2) stay all-lane.
    let (st, all) = check(&[
        0x7D84_0080, // blk 0: v_cmp_eq_u32 vcc, 0, v0
        0xBE82_3C6A, //        s_and_saveexec_b64 s[2:3], vcc
        0xBF88_0001, //        s_cbranch_execz -> blk 2
        0x7E02_0281, // blk 1: v_mov_b32 v1, 1
        0xBEFE_0402, // blk 2: s_mov_b64 exec, s[2:3]
        0x7E04_0280, //        v_mov_b32 v2, 0
        S_ENDPGM,
    ]);
    assert!(matches!(
        st.exits[0],
        LaneExit::Branch { taken: 2, not_taken: 1, .. }
            | LaneExit::Branch { taken: 1, not_taken: 2, .. }
    ));
    assert_eq!(all, vec![true, false, true]);

    // 4. Scalar-only floating-point compare (`v_cmp_le_f32 s[2:3], s0, 0` +
    // `s_and_b64 vcc, exec, s[2:3]` + `s_cbranch_vccnz`): uniform branch, so all blocks
    // stay all-lane.
    let (st, all) = check(&[
        (0xD4u32 << 24) | (0x003u32 << 16) | 2,
        128u32 << 9, // blk 0: v_cmp_le_f32 s[2:3], s0, 0
        0x87EA_027E,       //        s_and_b64 vcc, exec, s[2:3]
        0xBF87_0001,       //        s_cbranch_vccnz -> blk 2
        0x7E02_0281,       // blk 1: v_mov_b32 v1, 1
        S_ENDPGM,          // blk 2: s_endpgm
    ]);
    assert!(matches!(
        st.exits[0],
        LaneExit::Branch { taken: 2, not_taken: 1, .. }
    ));
    assert_eq!(all, vec![true, true, true]);
}

#[test]
fn wave64_on_wave32_refuses_exchange_barrier_in_divergent_self_loop() {
    // Wave64 compute shader (64 threads -> two host wave32 halves exchanging via LDS)
    // with a per-lane v_readfirstlane_b32 inside a divergent self-loop. Lowering must
    // refuse rather than emit a group barrier (BAR.SYNC) inside the divergent loop.
    let words = [
        // Cross-half op in entry so wave32 lowering enables half-wave LDS exchange.
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (133u32 << 9), // v_readlane_b32 s6, v0, 5
        0x7E02_0206,         // v_mov_b32 v1, s6
        0xBE82_0480,         // s_mov_b64 s[2:3], 0
        // blk 1 (divergent self-loop):
        0x7E08_0500, // v_readfirstlane_b32 s4, v0
        0x4A02_0204, // v_add_nc_u32 v1, s4, v1
        0x4A00_0081, // v_add_nc_u32 v0, 1, v0
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFF9, // s_cbranch_execnz -> blk 1
        // blk 2 (reconverged):
        0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (1 << 15) | (2 << 1),
            threads: [64, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, true, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let prev = super::TEST_HOST_WAVE.replace(Some(32));
    let res = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    super::TEST_HOST_WAVE.set(prev);
    let err = match res {
        Err(err) => err,
        Ok(_) => panic!("divergent self-loop v_readfirstlane_b32 must not lower with exchange barriers"),
    };
    assert!(
        matches!(
            err,
            crate::ShaderError::Unsupported {
                what: "a first-lane read where not every lane runs",
                ..
            }
        ),
        "expected divergent first-lane read refusal, got {err:?}"
    );
}

#[test]
fn lane_uniform_vgpr_operand_range_excludes_adjacent_dest_vgpr() {
    // v1 = s0 (uniform), v2 = v0 (divergent), then v2 = v1 + s0.
    // The operand `v1` has dwords=1, so the old divergent value of `v2` (read as the
    // instruction's destination VGPR) must NOT taint `v1`'s uniformity check.
    let words = [
        // Cross-half op so exchange mode + lane_uniform runs:
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (191u32 << 9), // v_readlane_b32 s6, v0, 63
        0x7E02_0206,         // v_mov_b32 v1, s6          (uniform)
        0x7E04_0300,         // v_mov_b32 v2, v0          (divergent)
        0x4A04_0206,         // v_add_nc_u32 v2, s6, v1   (uniform -> v2; old v2 is divergent)
        0x7E0E_0502,         // v_readfirstlane_b32 s7, v2
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [64, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, true, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let all = super::all_lane_blocks(&p, &st, &res.waterfall.reads).unwrap();
    let (same, _, _, _) = super::lane_uniform(&p, &st, &res, &native, &all, false);
    let add_out = p.blocks[0].insts[3].write(ir::Reg::V(2)).unwrap();
    assert!(
        same.contains(&add_out),
        "v_add_nc_u32 v2, s6, v1 must mark v2 uniform despite old divergent v2"
    );
}

#[test]
fn wide_is_uniform_safe_checks_wide_and_lds_uniformity() {
    // 1. Widened `s_cbranch_execz` inside a uniform scalar loop -> safe.
    let safe_words = [
        0xBE82_0380, // blk 0: s_mov_b32 s2, 0
        // blk 1 (loop header):
        0x7D84_0080, //        v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, //        s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, //        s_cbranch_execz -> blk 3 (widened)
        0x7E02_0281, // blk 2: v_mov_b32 v1, 1
        0xBEFE_0404, // blk 3: s_mov_b64 exec, s[4:5]
        0x8002_8102, //        s_add_u32 s2, s2, 1
        0xBF0A_8402, //        s_cmp_lt_u32 s2, 4
        0xBF85_FFF8, //        s_cbranch_scc1 -> blk 1
        S_ENDPGM,
    ];
    let code: Vec<u8> = safe_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let wide = std::collections::HashSet::from([1usize]);
    let st = structure::structure_wide(&p, &wide).unwrap();
    assert!(super::wide_is_uniform_safe(&p, &st, &[]));

    // 2. Write-only LDS inside a non-widened divergent branch -> safe via all-lane
    //    `lds_meetings` boundaries (no barrier emitted inside the divergent block).
    let write_only_lds_words = [
        0x7D84_0080, // blk 0: v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, //        s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0002, //        s_cbranch_execz -> blk 2 (NOT widened)
        0xD834_0000,
        0x0000_0100, // blk 1: ds_write_b32 v0, v1
        0xBEFE_0404, // blk 2: s_mov_b64 exec, s[4:5]
        S_ENDPGM,
    ];
    let code: Vec<u8> = write_only_lds_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    assert!(super::wide_is_uniform_safe(&p, &st, &[]));

    // 3. Mixed LDS write + read inside one non-widened divergent branch -> unsafe.
    let mixed_lds_words = [
        0x7D84_0080, // blk 0: v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, //        s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0004, //        s_cbranch_execz -> blk 2 (NOT widened)
        0xD834_0000,
        0x0000_0100, // blk 1: ds_write_b32 v0, v1
        0xD8D8_0000,
        0x0200_0000, //        ds_read_b32 v2, v0
        0xBEFE_0404, // blk 2: s_mov_b64 exec, s[4:5]
        S_ENDPGM,
    ];
    let code: Vec<u8> = mixed_lds_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    assert!(!super::wide_is_uniform_safe(&p, &st, &[]));

    // 4. All-lane wave ballot (`v_cmp_ne_u32` of a VGPR modified inside a divergent
    //    diamond) feeding a uniform scalar branch that wraps a widened block
    //    (`CS_ClusterLightsWorldSpace` B104 -> B106 -> B109) -> safe because both
    //    halves exchange the all-lane ballot across LDS.
    let ballot_branch_words = [
        0x7E02_0280, // blk 0: v_mov_b32 v1, 0
        0x7D84_0080, //        v_cmp_eq_u32 vcc, 0, v0
        0xBE84_246A, //        s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, //        s_cbranch_execz -> blk 2 (NOT widened)
        0x7E02_0281, // blk 1: v_mov_b32 v1, 1
        0xBEFE_0404, // blk 2 (all-lane): s_mov_b64 exec, s[4:5]
        0xD4C5_001A,
        0x0002_0280, //        v_cmp_ne_u32 s[26:27], 0, v1 (wave ballot!)
        0xBF07_801A, //        s_cmp_lg_u32 s26, 0
        0xBF84_0004, //        s_cbranch_scc0 -> blk 5
        0x7D84_0080, // blk 3: v_cmp_eq_u32 vcc, 0, v0
        0xBE86_246A, //        s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0001, //        s_cbranch_execz -> blk 5 (widened!)
        0x7E04_0281, // blk 4: v_mov_b32 v2, 1
        0xBEFE_0406, // blk 5: s_mov_b64 exec, s[6:7]
        S_ENDPGM,
    ];
    let code: Vec<u8> = ballot_branch_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let wide = std::collections::HashSet::from([3usize]);
    let st = structure::structure_wide(&p, &wide).unwrap();
    assert!(super::wide_is_uniform_safe(&p, &st, &[]));
}

#[test]
fn all_lane_blocks_proves_uniform_vgpr_loop_counter_latch() {
    // Wave64 counted loop whose counter lives in a VGPR (`CS_IrradianceCache_IntegrateIrradianceSH`
    // B29..B31): v4 = 0; loop { v5 = v4 + 1; vcc = (5 < v5); v4 = v5; if (vcc == 0) continue; }
    let words = [
        0x7E08_0280, // blk 0: v_mov_b32 v4, 0
        0xBF82_0001, //        s_branch -> blk 2 (loop latch/header)
        0x7E08_0305, // blk 1 (back-edge): v_mov_b32 v4, v5
        // blk 2:
        0x4A0A_0881, //        v_add_nc_u32 v5, 1, v4
        0xD481_006A,
        0x0002_0A85, //        v_cmp_lt_i32 vcc, 5, v5
        0x87EA_7E6A, //        s_and_b64 vcc, exec, vcc
        0xBF86_FFFA, //        s_cbranch_vccz -> blk 1
        S_ENDPGM,    // blk 3: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let all = super::all_lane_blocks(&p, &st, &[]).unwrap();
    assert_eq!(all, vec![true, true, true, true]);
}

#[test]
fn ds_bpermute_guards_inactive_lanes() {
    // ds_bpermute_b32 v1, v0, v0; ds_write_b32 v0, v1; s_endpgm
    let words = [
        0xDACC_0000,
        0x0100_0000, // ds_bpermute_b32 v1, v0, v0
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower_wave(&words, vec![], vec![], false).unwrap();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(lowered.wave_ops);
    assert!(
        lowered.safe_lane_guards > 0,
        "ds_bpermute_b32 should emit active-lane ballot guard"
    );
}

#[test]
fn single_wave_lds_emits_barriers() {
    // Single-wave [32,1,1] compute shader with LDS write+read and no explicit s_barrier.
    let words = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0000,
        0x0000_0002, // ds_write_b32 v2, v0
        0xD8D8_0000,
        0x0100_0002, // ds_read_b32 v1, v2
        0xD834_0004,
        0x0000_0102, // ds_write_b32 v2, v1 offset:4
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (1 << 15) | (2 << 1),
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower(&parts).unwrap();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(
        lowered.barriers >= 3,
        "single-wave LDS shader must emit dx.op.barrier on ITS hosts (got {})",
        lowered.barriers
    );
    assert!(!lowered.lds_loose_single_wave);
}

#[test]
fn all_lane_blocks_ordered_lds_marks_uniform_lds_read_branch() {
    // Wave32 tile-ID broadcast pattern (`559d9f01`):
    // v2 = 0; v5 = ds_read_b32(v2); if (v5 < 256) { ... }
    let words = [
        0x7E04_0280, // blk 0: v_mov_b32 v2, 0
        0xD8D8_0000,
        0x0500_0002, //        ds_read_b32 v5, v2
        0x7D88_0AFF,
        0x0000_0100, //        v_cmp_gt_u32 vcc_lo, 256, v5
        0x876A_7E6A, //        s_and_b32 vcc_lo, vcc_lo, exec_lo
        0xBF86_0001, //        s_cbranch_vccz -> blk 2
        0x7E02_0281, // blk 1: v_mov_b32 v1, 1
        S_ENDPGM,    // blk 2: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let plain = super::all_lane_blocks(&p, &st, &[]).unwrap();
    let ordered = super::all_lane_blocks_ordered_lds(&p, &st, &[]).unwrap();
    assert_eq!(plain, vec![true, false, true]);
    assert_eq!(ordered, vec![true, true, true]);
}

#[test]
fn single_wave_lds_single_thread_read_write_region_is_exact() {
    // Single-wave [32,1,1] compute shader matching `CS_ScreenProbes_ActivateRays`:
    // `if (tid == 0) { v1 = ds_read(0); ds_write(0, v1); }` followed by all-lane `ds_read(0)`.
    // Because ONLY `tid == 0` can enter B1, intra-region reads and writes are program-ordered
    // on a single thread and exact `BAR.SYNC` entry/exit meetings suffice.
    let words: &[u32] = &[
        // B0: v2 = 0; s0 = (0 == v0); s1 = exec; exec &= s0; if (exec == 0) goto B2
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD4C2_0000,
        0x0002_0080, // v_cmp_eq_u32 s0, 0, v0
        0xBE81_3C00, // s_and_saveexec_b32 s1, s0
        0xBF88_0004, // s_cbranch_execz +4 -> B2 (skip 4 dwords of B1)
        // B1 (tid == 0 only): ds_read_b32 v1, v2; ds_write_b32 v2, v1
        0xD8D8_0000,
        0x0100_0002, // ds_read_b32 v1, v2
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        // B2 (all lanes): exec = s1; ds_read_b32 v3, v2; s_endpgm
        0xBEFE_0301, // s_mov_b32 exec_lo, s1
        0xD8D8_0000,
        0x0300_0002, // ds_read_b32 v3, v2
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (1 << 15) | (2 << 1),
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    let non_rdna = lower(&parts).unwrap();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(
        !non_rdna.lds_loose_single_wave,
        "single-thread tid==0 read+write LDS region must resolve exact (not loose)"
    );
    assert!(
        non_rdna.barriers >= 2,
        "single-thread LDS region must still emit entry/exit BAR.SYNC meetings (got {})",
        non_rdna.barriers
    );
}

#[test]
fn single_wave_lds_two_distinct_single_threads_in_one_region_stays_loose() {
    // Negative test: `if (v0 < 2) { if (v0 == 0) ds_write; else ds_read; }` has TWO
    // distinct single-thread blocks (`tid == 0` and `tid == 1`) in one non-all-lane region.
    // Because two different threads execute concurrently inside the region, `lds_meetings`
    // MUST reject it (marking `lds_loose_single_wave = true`) so it cannot race on ITS!
    let words: &[u32] = &[
        // B0: v2 = 0; v_cmp_gt_u32 vcc, 2, v0; s_and_saveexec s2, vcc; s_cbranch_execz B4
        0x7E04_0280, // 0: v_mov_b32 v2, 0
        0x7D88_0082, // 1: v_cmp_gt_u32 vcc_lo, 2, v0
        0xBE82_3C6A, // 2: s_and_saveexec_b32 s2, vcc_lo
        0xBF88_000B, // 3: s_cbranch_execz +11 -> word 15 (B4)
        // B1: s3 = exec; v_cmpx_eq_u32 0, v0; s_cbranch_execz B3
        0xBE83_037E, // 4: s_mov_b32 s3, exec_lo
        0x7DA4_0080, // 5: v_cmpx_eq_u32 0, v0
        0xBF88_0002, // 6: s_cbranch_execz +2 -> word 9 (B3)
        // B2 (tid == 0): ds_write_b32 v2, v0
        0xD834_0000, // 7
        0x0000_0002, // 8
        // B3: s_andn2_b32 exec, s3, exec; ds_read_b32 v1, v2; s_mov_b32 exec, s3
        0x8A7E_7E03, // 9: s_andn2_b32 exec_lo, s3, exec_lo (tid == 1)
        0xD8D8_0000, // 10
        0x0100_0002, // 11: ds_read_b32 v1, v2
        0xBEFE_0303, // 12: s_mov_b32 exec_lo, s3
        0x7E06_0281, // 13: v_mov_b32 v3, 1 (padding to match offset)
        0xBF80_0000, // 14: s_nop 0
        // B4 (all lanes): exec = s2; s_endpgm
        0xBEFE_0302, // 15: s_mov_b32 exec_lo, s2
        S_ENDPGM,    // 16: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (1 << 15) | (2 << 1),
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    super::take_needs();
    let non_rdna = lower(&parts).unwrap();
    let needs = super::take_needs();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(
        non_rdna.lds_loose_single_wave,
        "two distinct threads (tid==0 write + tid==1 read) in one region must NOT pass single-thread check"
    );
    assert!(
        !needs.is_empty(),
        "offending mixed-LDS read block must be reported via take_needs for single-wave widening"
    );
    // Widening the enclosing branch B0 resolves the region cleanly and passes `wide_is_uniform_safe`.
    let wide = std::collections::HashSet::from([0usize]);
    let st_w = structure::structure_wide(&p, &wide).unwrap();
    let res_w = resource::track(&p, &native.layout, native.stage, Some(&st_w)).unwrap();
    let parts_w = Parts {
        native: &native,
        p: &p,
        st: &st_w,
        io: &io,
        res: &res_w,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    let widened = lower(&parts_w).unwrap();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(
        !widened.lds_loose_single_wave,
        "widening the enclosing branch must resolve single-wave LDS exact"
    );
    assert!(
        super::wide_is_uniform_safe(&p, &st_w, &res_w.waterfall.reads),
        "widened single-wave LDS shader must pass wide_is_uniform_safe"
    );
    assert!(widened.barriers >= 2);
}

#[test]
fn dpp_guards_inactive_source_lane() {
    // Compute wave32: `v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf`
    // (fi=0, bound_ctrl=0) must emit a safe-lane ballot guard.
    let words: [u32; 3] = [
        0x7E02_02FA, // v_mov_b32_dpp v1, v0 ...
        0xFF01_1100, // src0=v0, ctrl=0x111 (row_shr:1), fi=0, bound_ctrl=0, row=0xf, bank=0xf
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 0,
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 4).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower(&parts).unwrap();
    super::TEST_HOST_WAVE.set(prev_wave);

    assert!(
        lowered.safe_lane_guards > 0,
        "DPP must guard inactive source lanes (got {})",
        lowered.safe_lane_guards
    );
}

#[test]
fn wave64_readlane_uniform_fast_path_and_wave32_ballot_trim() {
    let lower_cs = |words: &[u32], wave64: bool, threads: [u32; 3], host_wave: u32| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (2 << 1),
                threads,
            }),
            code,
        };
        let p = ir::build(&native.code, wave64, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let prev = super::TEST_HOST_WAVE.replace(Some(host_wave));
        let lowered = lower(&parts).unwrap();
        super::TEST_HOST_WAVE.set(prev);
        lowered
    };

    // 1. Wave64-on-wave32: reading lane 63 of a uniform VGPR (`v1 = s6`, with `v_readlane v0, 31`
    //    only to trigger exchange mode) must bypass LDS exchange completely (no extra barrier/LDS).
    let single_div = [
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (159u32 << 9), // v_readlane_b32 s6, v0, 31
        0x7E04_0206,         // v_mov_b32 v2, s6
        0xD834_0000,
        0x0000_0200,
        S_ENDPGM,
    ];
    let with_uniform_readlane = [
        (0xD5u32 << 24) | (0x360u32 << 16) | 6,
        256 | (159u32 << 9), // v_readlane_b32 s6, v0, 31 (divergent -> 1 exchange)
        0x7E02_0206,         // v_mov_b32 v1, s6 (uniform across all 64 lanes!)
        (0xD5u32 << 24) | (0x360u32 << 16) | 7,
        257 | (191u32 << 9), // v_readlane_b32 s7, v1, 63 (uniform VGPR -> 0 extra exchanges!)
        0x7E04_0207,
        0xD834_0000,
        0x0000_0200,
        S_ENDPGM,
    ];
    let base_out = lower_cs(&single_div, true, [64, 1, 1], 32);
    let uni_out = lower_cs(&with_uniform_readlane, true, [64, 1, 1], 32);
    assert_eq!(
        uni_out.dxil.len(),
        base_out.dxil.len(),
        "uniform VGPR v_readlane_b32 must bypass LDS exchange completely"
    );

    // 2. Wave32 host trims dead upper-half ballot extract/select while preserving safe_lane_guards.
    let w32_words = [
        (0xD5u32 << 24) | (0x360u32 << 16) | 4,
        256 | (133u32 << 9), // v_readlane_b32 s4, v0, 5
        0x7E02_0204,
        0xD834_0000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let w32_on_32 = lower_cs(&w32_words, false, [32, 1, 1], 32);
    let w32_on_64 = lower_cs(&w32_words, false, [32, 1, 1], 64);
    assert!(w32_on_32.safe_lane_guards > 0);
    assert!(
        w32_on_32.dxil.len() <= w32_on_64.dxil.len(),
        "wave32 host ballot trim should not grow DXIL (w32={} B vs w64={} B)",
        w32_on_32.dxil.len(),
        w32_on_64.dxil.len()
    );
}

#[test]
fn v_perm_b32_constant_sgpr_folds_to_static_permute() {
    let lower_perm = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [32, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap()
    };

    // Constant selector held in SGPR s4 (`s_mov_b32 s4, 0x05040100; v_perm_b32 v3, v1, v2, s4`)
    // vs truly dynamic VGPR selector (`v_perm_b32 v3, v1, v2, v0`).
    let const_sgpr = [
        0xBE84_03FFu32,
        0x0504_0100, // s_mov_b32 s4, 0x05040100
        0x7E02_02FF,
        0x817F_34AB, // v_mov_b32 v1, 0x817F34AB
        0x7E04_02FF,
        0xFE01_56CD, // v_mov_b32 v2, 0xFE0156CD
        0xD744_0003,
        257 | (258 << 9) | (4 << 18), // v_perm_b32 v3, v1, v2, s4
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];
    let dyn_vgpr = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (256 << 18), // v_perm_b32 v3, v1, v2, v0
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];
    let k_out = lower_perm(&const_sgpr);
    let d_out = lower_perm(&dyn_vgpr);
    assert!(
        k_out.dxil.len() + 200 < d_out.dxil.len(),
        "constant SGPR selector must fold to static permute (const={} B vs dynamic={} B)",
        k_out.dxil.len(),
        d_out.dxil.len()
    );
}
