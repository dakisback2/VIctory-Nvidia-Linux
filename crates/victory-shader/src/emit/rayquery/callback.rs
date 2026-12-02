//! Triangle hit analysis, non-opaque candidate callbacks, and live-out classification.

use super::*;

// ---------------------------------------------------------------------------
// Step 7: Triangle Hit Block & Optional Non-Opaque Candidate Callback
// ---------------------------------------------------------------------------

pub(super) struct TriHitInfo {
    pub(super) tmin: TMin,
    pub(super) accept_first_hit: bool,
    pub(super) cull_non_opaque: bool,
    pub(super) cull_opaque: bool,
    pub(super) hit_tri_phi: Option<Value>,
    pub(super) hit_inst_phi: Option<Value>,
    pub(super) hit_u_phi: Option<Value>,
    pub(super) hit_v_phi: Option<Value>,
    pub(super) hit_ff_phi: Option<Value>,
    pub(super) callback: Option<Callback>,
    /// `v_flags` header PHI (if any).
    pub(super) flags_phi: Option<Value>,
    /// Blocks in `loop_blocks` where committed hit values or user callback state
    /// can be written (`tri_block`, `search_blk`, `tri_merge_block`, `cb_blocks`).
    /// Any live-out defined strictly outside these blocks is provably BVH-internal
    /// traversal scratch (e.g. wave stack / box sort temporaries reused as
    /// uninitialized register slots by a post-loop array).
    pub(super) hit_and_cb_blocks: HashSet<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn find_triangle_hit_info(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    header: usize,
    _latch: usize,
    loop_blocks: &HashSet<usize>,
    bvh_res: [Value; 4],
    tmax_phi: Option<Value>,
    leaf: &LeafFetchInfo,
    inst_info: &InstanceBlockInfo,
) -> Result<TriHitInfo, String> {
    let p = parts.p;
    let st = parts.st;

    // 7a. Find `v_rcp_f32 v_inv_d, denom` inside `loop_blocks` (expanding `bvh_res[0..4]`
    //     forward through non-header merge PHIs, since the box branch may clobber the same VGPRs!).
    let num_vals = expand_forward_in_loop(ir, bvh_res[0], header, loop_blocks);
    let denom_vals = expand_forward_in_loop(ir, bvh_res[1], header, loop_blocks);
    let u_num_vals = expand_forward_in_loop(ir, bvh_res[2], header, loop_blocks);
    let v_num_vals = expand_forward_in_loop(ir, bvh_res[3], header, loop_blocks);
    let rcp_site = denom_vals
        .iter()
        .find_map(|dv| {
            ir.inst_uses.get(dv).and_then(|uses| {
                uses.iter()
                    .copied()
                    .find(|&s| loop_blocks.contains(&s.0) && ir.inst(s).name() == "v_rcp_f32")
            })
        })
        .ok_or("cannot find v_rcp_f32 of bvh denom in triangle block")?;
    let tri_block = rcp_site.0;
    let rcp_inst = ir.inst(rcp_site);
    let inv_d = primary_write(rcp_inst).ok_or("missing rcp dst")?;

    // Find `v_t = v_mul[_legacy]_f32(inv_d, bvh_res[0])` in `tri_block`.
    let mut v_t = None;
    let mut flags_vals_roots: Vec<Value> = Vec::new();
    let mut flags_phi = None;
    for (ii, inst) in p.blocks[tri_block].insts.iter().enumerate() {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| num_vals.contains(&x)))
            {
                v_t = primary_write(inst);
            }
        }
        // Also find `v_bfe_i32 ..., v_flags, 2, 2` to identify `v_flags` and `flags_phi`!
        if name == "v_bfe_i32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && const_u32(&v.src[1]) == Some(2)
            && const_u32(&v.src[2]) == Some(2)
            && let Some(fv) = read_op(inst, &v.src[0])
        {
            flags_vals_roots.push(fv);
            flags_phi = ir.trace_to_header_phi(fv, header, loop_blocks);
            if let Some(fp) = flags_phi {
                flags_vals_roots.push(fp);
            }
            let _ = ii;
        }
    }
    let v_t = v_t.ok_or("cannot find t = inv_d * num in triangle block")?;
    flags_vals_roots.push(inst_info.flags_bfi_val);

    // 7b. Extract `tmin` and `tmax_in_tri` from comparisons against `v_t` in `tri_block`.
    let is_tmax_val = |tv: Value| {
        tmax_phi.is_some() && ir.trace_to_header_phi(tv, header, loop_blocks) == tmax_phi
    };
    let mut tmin = None;
    let mut tmax_in_tri = None;
    for inst in &p.blocks[tri_block].insts {
        let name = inst.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 2 {
            continue;
        }
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        match name {
            // `0 > t` (miss if negative) -> tmin = 0.0; OR `tmax > t` -> record tmax_in_tri!
            "v_cmp_gt_f32" if s1 == Some(v_t) => {
                if const_u32(&v.src[0]) == Some(0) {
                    tmin = Some(TMin::Zero);
                } else if let Some(tv) = s0
                    && is_tmax_val(tv)
                {
                    tmax_in_tri = Some(tv);
                }
            }
            // `0 <= t` (hit if non-negative) -> tmin = 0.0
            "v_cmp_le_f32" if const_u32(&v.src[0]) == Some(0) && s1 == Some(v_t) => {
                tmin = Some(TMin::Zero);
            }
            // `t < tmax` (hit if closer) OR `t < tmin` (miss if below tmin)
            "v_cmp_lt_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                } else if const_u32(&v.src[1]) == Some(0) {
                    tmin = Some(TMin::Zero);
                }
            }
            // `t >= tmin` (hit if >= tmin) or `t >= tmax` (miss if >= tmax)
            "v_cmp_ge_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                }
            }
            _ => {}
        }
    }
    let tmin = tmin.ok_or("cannot determine TMin in triangle block")?;

    // 7c. Check if there is a non-opaque check `v_cmpx_ne_u32 exec, 1, v_opaque`
    //     in `tri_block` or its immediate accepted-hit successor `tri_accept_block`!
    //     First find `tri_accept_block` (if `tri_block` branches on `s_cbranch_execz`
    //     for `t in [tmin, tmax] && !culled`).
    let tri_accept_block = match st.exits[tri_block] {
        LaneExit::Branch { taken, not_taken, .. } => {
            // Look for which successor computes `v_and_or_b32 ..., 1, ...` or `v_cmp_lt_f32 0, inv_d`
            // (and is NOT the box-node block `v_and_b32 ..., 14, ...`).
            let is_accept = |b: usize| {
                loop_blocks.contains(&b)
                    && p.blocks[b].insts.iter().any(|inst| {
                        inst.name() == "v_cmpx_ne_u32"
                            || (inst.name() == "v_cmp_lt_f32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && read_op(inst, &v.src[1]) == Some(inv_d)))
                            || (matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32")
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2
                                    && (read_op(inst, &v.src[0]) == Some(inv_d)
                                        || read_op(inst, &v.src[1]) == Some(inv_d))))
                            || (inst.name() == "v_mov_b32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t)))
                    })
            };
            if is_accept(not_taken) {
                Some(not_taken)
            } else if is_accept(taken) {
                Some(taken)
            } else {
                None
            }
        }
        _ => None,
    };

    // Look for `v_cmpx_ne_u32 exec..., 1, v_opaque` in `tri_accept_block` (or `tri_block`).
    let search_blk = tri_accept_block.unwrap_or(tri_block);
    let nonop_idx = p.blocks[search_blk].insts.iter().position(|inst| {
        inst.name() == "v_cmpx_ne_u32"
            && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && const_u32(&v.src[0]) == Some(1))
    });

    // Helper: identify `cand_u`, `cand_v`, `cand_ff` computed in `search_blk` (before `nonop_idx` or whole block).
    let scan_end = nonop_idx.unwrap_or(p.blocks[search_blk].insts.len());
    let mut cand_u = None;
    let mut cand_v = None;
    let mut cand_ff = None;
    let mut opaque_sets_state_zero = false;
    for inst in &p.blocks[search_blk].insts[..scan_end] {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| u_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| u_num_vals.contains(&x)))
            {
                cand_u = primary_write(inst);
            } else if (a == Some(inv_d) && b.is_some_and(|x| v_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| v_num_vals.contains(&x)))
            {
                cand_v = primary_write(inst);
            }
        }
        if name == "v_xor_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            // Check if one input is `v_cndmask_b32(..., 0xff, 0xfe, ...)`!
            let is_fe_ff = |op: &Operand| {
                read_op(inst, op)
                    .and_then(|val| ir.def_inst.get(&val).copied())
                    .is_some_and(|s| {
                        let di = ir.inst(s);
                        di.name() == "v_cndmask_b32"
                            && matches!(&di.fields, Fields::Valu(dv) if dv.src.len() >= 2
                                && (const_u32(&dv.src[0]) == Some(0xff)
                                    || const_u32(&dv.src[1]) == Some(0xff)))
                    })
            };
            if is_fe_ff(&v.src[0]) || is_fe_ff(&v.src[1]) {
                cand_ff = primary_write(inst);
            }
        }
        // Check for `v_cndmask_b32 v_state, 0, 3, miss` OR `v_cndmask_b32 v_state, 3, 0, hit`
        // (in opaque-only `tri_block`) feeding the latch state check!
        if name == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && ((const_u32(&v.src[0]) == Some(0) && const_u32(&v.src[1]) == Some(3))
                || (const_u32(&v.src[0]) == Some(3) && const_u32(&v.src[1]) == Some(0)))
            && let Some(w) = primary_write(inst)
            && feeds_latch_state_check(ir, w, loop_blocks)
        {
            opaque_sets_state_zero = true;
        }
    }
    if let Some(ni) = nonop_idx
        && ni > 0
    {
        // Check last few instructions before `v_cmpx_ne_u32` for `v_mov_b32 v_state, 0`
        // where `v_state` is later compared against 3 (`v_cmp[x]_ne_u32 ..., 3, v_state`)!
        for inst in &p.blocks[search_blk].insts[ni.saturating_sub(4)..ni] {
            if inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 1
                && const_u32(&v.src[0]) == Some(0)
                && let Some(w) = primary_write(inst)
                && feeds_latch_state_check(ir, w, loop_blocks)
            {
                opaque_sets_state_zero = true;
            }
        }
    }

    // 7d. If NO non-opaque callback (`nonop_idx.is_none()`):
    //     Detect `RAY_FLAG_CULL_NON_OPAQUE` / `CULL_OPAQUE` (when `tri_block` is
    //     pre-filtered by `v_and_or_b32(..., tri_dw12, 1, ...) == 1` as in
    //     `CS_ComputeClosestDepth`), and trace which header PHIs are updated!
    if nonop_idx.is_none() {
        let mut cull_non_opaque = false;
        let mut cull_opaque = false;
        let check_blks: Vec<usize> = std::iter::once(tri_block)
            .chain(p.blocks[tri_block].preds.iter().copied().filter(|pr| loop_blocks.contains(pr)))
            .collect();
        for cb in check_blks {
            for inst in &p.blocks[cb].insts {
                if inst.name() == "v_and_or_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 3
                    && const_u32(&v.src[1]) == Some(1)
                    && read_op(inst, &v.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x))
                    && let Some(op_v) = primary_write(inst)
                    && let Some(uses) = ir.inst_uses.get(&op_v)
                {
                    for &u in uses {
                        if u.0 != cb {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if let Fields::Valu(uv) = &ui.fields
                            && uv.src.len() >= 2
                            && (const_u32(&uv.src[0]) == Some(1) || const_u32(&uv.src[1]) == Some(1))
                        {
                            if matches!(ui.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32") {
                                cull_non_opaque = true;
                            } else if matches!(ui.name(), "v_cmp_ne_u32" | "v_cmpx_ne_u32") {
                                cull_opaque = true;
                            }
                        }
                    }
                }
            }
        }

        let mut hit_tri_phi = None;
        let mut hit_inst_phi = None;
        let mut hit_u_phi = None;
        let mut hit_v_phi = None;
        let mut hit_ff_phi = None;

        for inst in &p.blocks[search_blk].insts {
            let Some(w) = primary_write(inst) else { continue };
            let target_phi = find_updated_header_phi(ir, w, header, loop_blocks);
            let Some(phi_v) = target_phi else { continue };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            // Check what value `inst` assigns to `phi_v` on hit!
            let assigned = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(v)) if v.src.len() == 1 => read_op(inst, &v.src[0]),
                ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    let s0 = read_op(inst, &v.src[0]);
                    let s1 = read_op(inst, &v.src[1]);
                    if s0.and_then(|x| ir.trace_to_header_phi(x, header, loop_blocks)) == Some(phi_v) {
                        s1
                    } else {
                        s0
                    }
                }
                _ => Some(w),
            };
            let Some(a) = assigned else { continue };
            if leaf.cur_tri_vals.contains(&a) || leaf.cur_tri_vals.contains(&ir.strip_mov(a)) {
                hit_tri_phi = Some(phi_v);
            } else if leaf.cur_inst_vals.contains(&a) || leaf.cur_inst_vals.contains(&ir.strip_mov(a)) {
                hit_inst_phi = Some(phi_v);
            } else if cand_u.is_some_and(|u| a == u || w == u) {
                hit_u_phi = Some(phi_v);
            } else if cand_v.is_some_and(|vv| a == vv || w == vv) {
                hit_v_phi = Some(phi_v);
            } else if cand_ff.is_some_and(|ff| a == ff || w == ff) {
                hit_ff_phi = Some(phi_v);
            }
        }

        let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk]);
        if let Some(ab) = tri_accept_block {
            hit_and_cb_blocks.insert(ab);
        }
        return Ok(TriHitInfo {
            tmin,
            accept_first_hit: opaque_sets_state_zero,
            cull_non_opaque,
            cull_opaque,
            hit_tri_phi,
            hit_inst_phi,
            hit_u_phi,
            hit_v_phi,
            hit_ff_phi,
            callback: None,
            flags_phi,
            hit_and_cb_blocks,
        });
    }

    // 7e. Non-opaque callback exists at `(search_blk, ni)`!
    let ni = nonop_idx.unwrap();
    let (cb_kind, tri_merge_block, cb_inst_sites) =
        extract_callback_region(p, st, ir, search_blk, ni, loop_blocks)?;

    // Determine committed hit PHIs updated at `tri_merge_block` (right after `s_mov_b32/64 exec, saved`!).
    let mut hit_tri_phi = None;
    let mut hit_inst_phi = None;
    let mut hit_u_phi = None;
    let mut hit_v_phi = None;
    let mut hit_ff_phi = None;

    // Look at `v_mov_b32` writes in `tri_merge_block` (after the inline callback end, or whole block).
    let merge_start = match &cb_kind {
        CallbackKind::Blocks { .. } => 0,
        CallbackKind::Inline { end, .. } => *end,
    };

    // Also inspect the `v_cndmask_b32` instructions at the tail of the callback
    // (selecting between `old_committed` and `cand_*` based on commit mask!)!
    let mut commit_decision = None;
    let mut abort_on_commit = false;

    // Gather all values defined in `cb_inst_sites` that select `v_t` vs `tmax_old`!
    let tmax_old = tmax_in_tri.or(tmax_phi).unwrap_or(v_t);
    let mut committed_tri_old = None;
    let mut committed_inst_old = None;
    let mut committed_u_old = None;
    let mut committed_v_old = None;
    let mut committed_ff_old = None;

    // Identify `v_cndmask_b32` at the end of callback that feeds `tmax_phi`!
    for &site in cb_inst_sites.iter().rev() {
        let inst = ir.inst(site);
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 3 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        let Some(mask_val) = read_op(inst, &v.src[2]) else { continue };

        // Check if this `cndmask` selects `v_t` vs `tmax_old`!
        let s0_is_t = s0 == Some(v_t);
        let s1_is_t = s1 == Some(v_t);
        let s0_is_old = s0.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        let s1_is_old = s1.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        if (s1_is_t && s0_is_old) || (s0_is_t && s1_is_old) {
            let invert = s0_is_t;
            commit_decision = Some(CommitDecision::Mask { mask_val, invert });
            break;
        }
        let _ = w;
    }

    // If no `cndmask` selected `v_t`, check if `v_t` flows unconditionally to `tmax_phi` (Always) or never (Never).
    let commit_decision = match commit_decision {
        Some(d) => d,
        None => {
            // Check if any instruction in `tri_merge_block[merge_start..]` copies `v_t` to `tmax_phi`.
            let direct_t = p.blocks[tri_merge_block].insts[merge_start..]
                .iter()
                .any(|inst| {
                    inst.name() == "v_mov_b32"
                        && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t))
                });
            if direct_t {
                CommitDecision::Always
            } else {
                CommitDecision::Never
            }
        }
    };

    // Check `cndmask` instructions using the same `commit_decision` mask to identify
    // `hit_tri_phi`, `hit_inst_phi`, `hit_u_phi`, `hit_v_phi`, `hit_ff_phi`, AND `abort_on_commit`!
    if let CommitDecision::Mask { mask_val, invert } = commit_decision {
        for &site in &cb_inst_sites {
            let inst = ir.inst(site);
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.src.len() < 3 || read_op(inst, &v.src[2]) != Some(mask_val) {
                continue;
            }
            let Some(w) = primary_write(inst) else { continue };
            let (old_op, new_op) = if !invert {
                (&v.src[0], &v.src[1])
            } else {
                (&v.src[1], &v.src[0])
            };
            // Check `v_cndmask_b32 v_state, 3, 0, mask` (abort on commit!).
            if const_u32(old_op) == Some(3) && const_u32(new_op) == Some(0) {
                abort_on_commit = true;
                continue;
            }
            let Some(old_v) = read_op(inst, old_op) else { continue };
            let Some(new_v) = read_op(inst, new_op) else { continue };
            let Some(phi_v) = ir.trace_to_header_phi(old_v, header, loop_blocks) else {
                continue;
            };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            let new_stripped = ir.strip_mov(new_v);
            if leaf.cur_tri_vals.contains(&new_v) || leaf.cur_tri_vals.contains(&new_stripped) {
                hit_tri_phi = Some(phi_v);
                committed_tri_old = Some(old_v);
            } else if leaf.cur_inst_vals.contains(&new_v) || leaf.cur_inst_vals.contains(&new_stripped) {
                hit_inst_phi = Some(phi_v);
                committed_inst_old = Some(old_v);
            } else if cand_u.is_some_and(|u| new_v == u || new_stripped == u) {
                hit_u_phi = Some(phi_v);
                committed_u_old = Some(old_v);
            } else if cand_v.is_some_and(|vv| new_v == vv || new_stripped == vv) {
                hit_v_phi = Some(phi_v);
                committed_v_old = Some(old_v);
            } else if cand_ff.is_some_and(|ff| new_v == ff || new_stripped == ff) {
                hit_ff_phi = Some(phi_v);
                committed_ff_old = Some(old_v);
            }
            let _ = w;
        }
    }

    // Also scan `tri_merge_block[merge_start..]` for any `v_mov_b32` updating `hit_*_phi`
    // directly (for `CommitDecision::Always` or opaque-bypass merges!).
    for inst in &p.blocks[tri_merge_block].insts[merge_start..] {
        if inst.name() != "v_mov_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() != 1 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        let Some(phi_v) = find_updated_header_phi(ir, w, header, loop_blocks) else {
            continue;
        };
        if tmax_phi == Some(phi_v) {
            continue;
        }
        let Some(src_v) = read_op(inst, &v.src[0]) else { continue };
        // If `src_v` is a PHI at `tri_merge_block` (merging opaque vs callback), check opaque arm!
        let check_val = |x: Value| {
            let xs = ir.strip_mov(x);
            if leaf.cur_tri_vals.contains(&x) || leaf.cur_tri_vals.contains(&xs) {
                return Some(0u8);
            }
            if leaf.cur_inst_vals.contains(&x) || leaf.cur_inst_vals.contains(&xs) {
                return Some(1u8);
            }
            if cand_u.is_some_and(|u| xs == u) {
                return Some(2u8);
            }
            if cand_v.is_some_and(|vv| xs == vv) {
                return Some(3u8);
            }
            if cand_ff.is_some_and(|ff| xs == ff) {
                return Some(4u8);
            }
            None
        };
        let mut kind = check_val(src_v);
        if kind.is_none()
            && let Some(&(pb, pi)) = ir.def_phi.get(&src_v)
            && pb == tri_merge_block
        {
            for &arg in &p.blocks[pb].phis[pi].args {
                if let Some(k) = check_val(arg) {
                    kind = Some(k);
                    break;
                }
            }
        }
        match kind {
            Some(0) => {
                hit_tri_phi.get_or_insert(phi_v);
            }
            Some(1) => {
                hit_inst_phi.get_or_insert(phi_v);
            }
            Some(2) => {
                hit_u_phi.get_or_insert(phi_v);
            }
            Some(3) => {
                hit_v_phi.get_or_insert(phi_v);
            }
            Some(4) => {
                hit_ff_phi.get_or_insert(phi_v);
            }
            _ => {}
        }
    }

    // Collect `prebound_lanes` and `prebound_mask_phis`: every `Atom::Lane(v)` and
    // `Atom::Phi(id)` referenced by `st.guards`, `st.exits`, `st.phi_masks`,
    // `st.masks` of reads inside the callback, or `commit_decision` whose defining
    // site is in `loop_blocks \ callback`!
    let cb_block_set: HashSet<usize> = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };
    let cb_site_set: HashSet<Site> = cb_inst_sites.iter().copied().collect();
    let mut prebound_lanes = Vec::new();
    let mut prebound_mask_phis = Vec::new();
    let mut seen_lanes = HashSet::new();
    let mut seen_phis = HashSet::new();
    let mut collect_bool_atoms = |b: Bool| {
        for atom in st.bools.support(b) {
            match atom {
                Atom::Lane(lv) => {
                    if seen_lanes.insert(lv)
                        && let Some(&site) = ir.def_inst.get(&lv)
                        && loop_blocks.contains(&site.0)
                        && !cb_site_set.contains(&site)
                    {
                        let val = eval_pre_callback_lane_bit(
                            ir,
                            site,
                            inv_d,
                            v_t,
                            tmax_phi,
                            header,
                            loop_blocks,
                        );
                        prebound_lanes.push((lv, val));
                    }
                }
                Atom::Phi(id) => {
                    if seen_phis.insert(id)
                        && let Some(&(pb, _)) = ir.def_phi.get(&id)
                        && loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                    {
                        prebound_mask_phis.push(id);
                    }
                }
                _ => {}
            }
        }
    };
    // 1. Guards, exits, and phi_masks of callback blocks/instructions.
    match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => {
            for &b in blocks {
                for i in 0..p.blocks[b].insts.len() {
                    if let Some(g) = st.guards[b][i] {
                        collect_bool_atoms(g);
                    }
                }
                if let LaneExit::Branch { when, .. } = st.exits[b] {
                    collect_bool_atoms(when);
                }
                for phi in &p.blocks[b].phis {
                    if let Some(masks) = st.phi_masks.get(&phi.value) {
                        for &m in masks {
                            collect_bool_atoms(m);
                        }
                    }
                }
            }
        }
        CallbackKind::Inline { block, start, end } => {
            for i in *start..*end {
                if let Some(g) = st.guards[*block][i] {
                    collect_bool_atoms(g);
                }
            }
        }
    }
    // 2. Lane masks read by ANY instruction inside the callback (`v_cndmask`, `s_and`, etc.)
    //    (in `structure.rs`, `v_cmp` inside callback intersects with `exec`, which carries
    //    pre-callback `Atom::Lane` and `Atom::Phi` atoms!).
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(_, rv) in &inst.reads {
            if let Some(&b) = st.masks.get(&rv) {
                collect_bool_atoms(b);
            }
            if let Some(&lo) = st.highs.get(&rv)
                && let Some(&b) = st.masks.get(&lo)
            {
                collect_bool_atoms(b);
            }
        }
    }
    // 3. `commit_decision` mask itself!
    if let CommitDecision::Mask { mask_val, .. } = commit_decision
        && let Some(&b) = st.masks.get(&mask_val)
    {
        collect_bool_atoms(b);
    }

    // Collect implicit old-dst VGPR reads on guarded instructions inside the callback
    // whose definitions lie in `loop_blocks \ cb_inst_sites` (e.g. `v_mov_b32 v50, v28`
    // right before `v_cmpx_ne_u32 exec, 1, v51` in `CS_ScreenProbes`!).
    let mut dead_old_dsts = Vec::new();
    let mut seen_old = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(_)) || reg == Reg::Scc || is_explicit_read(inst, reg) {
                continue;
            }
            if !seen_old.insert(rv) {
                continue;
            }
            let in_skipped_loop = ir
                .def_inst
                .get(&rv)
                .is_some_and(|s| loop_blocks.contains(&s.0) && !cb_site_set.contains(s))
                || ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                    loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                });
            if in_skipped_loop {
                dead_old_dsts.push(rv);
            }
        }
    }

    let mut cand_flags_set: HashSet<Value> = HashSet::new();
    for root in flags_vals_roots {
        cand_flags_set.extend(expand_forward_in_loop(ir, root, header, loop_blocks));
    }

    // Collect read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    // explicitly read inside the callback so they resolve to their outer `header`
    // PHI or pre-loop value when `cb_body` is lowered!
    // Exclude values already explicitly bound as candidate/committed/flags inputs
    // so we never falsely seed dead pre-loop scratch values into other queries!
    let mut already_bound: HashSet<Value> = HashSet::new();
    already_bound.insert(v_t);
    already_bound.insert(inv_d);
    already_bound.insert(tmax_old);
    for v in [
        cand_u,
        cand_v,
        cand_ff,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        tmax_phi,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        flags_phi,
    ]
    .into_iter()
    .flatten()
    {
        already_bound.insert(v);
    }
    already_bound.extend(leaf.cur_tri_vals.iter().copied());
    already_bound.extend(leaf.cur_inst_vals.iter().copied());
    already_bound.extend(cand_flags_set.iter().copied());

    let mut forwarded_in_loop_vals = Vec::new();
    let mut seen_fwd = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || reg == Reg::Scc
                || !is_explicit_read(inst, reg)
                || st.masks.contains_key(&rv)
                || st.highs.contains_key(&rv)
                || already_bound.contains(&rv)
            {
                continue;
            }
            if !seen_fwd.insert(rv) {
                continue;
            }
            // Only forward non-header PHIs in `loop_blocks \ cb_blocks` (Template B `inner_header` PHIs).
            let is_inner_phi = ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                loop_blocks.contains(&pb)
                    && pb != header
                    && (!cb_block_set.contains(&pb)
                        || matches!(cb_kind, CallbackKind::Inline { .. }))
            });
            if !is_inner_phi {
                continue;
            }
            if let Some((src_v, _)) = ir.trace_ray_input(rv, header, loop_blocks)
                && src_v != rv
                && !already_bound.contains(&src_v)
            {
                forwarded_in_loop_vals.push((rv, src_v));
            }
        }
    }

    let cand_flags: Vec<Value> = cand_flags_set.into_iter().collect();
    let callback = Callback {
        kind: cb_kind,
        cand_t: v_t,
        cand_inv_d: Some(inv_d),
        cand_u,
        cand_v,
        cand_ff,
        cand_tris: leaf.cur_tri_vals.iter().copied().collect(),
        cand_insts: leaf.cur_inst_vals.iter().copied().collect(),
        cand_flags,
        committed_t_old: tmax_old,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        commit_decision,
        abort_on_commit,
        prebound_lanes,
        prebound_mask_phis,
        dead_old_dsts,
        forwarded_in_loop_vals,
    };

    let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk, tri_merge_block]);
    if let Some(ab) = tri_accept_block {
        hit_and_cb_blocks.insert(ab);
    }
    hit_and_cb_blocks.extend(cb_block_set.iter().copied());

    Ok(TriHitInfo {
        tmin,
        accept_first_hit: opaque_sets_state_zero,
        cull_non_opaque: false,
        cull_opaque: false,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        callback: Some(callback),
        flags_phi,
        hit_and_cb_blocks,
    })
}

/// Evaluates the known truth value of a pre-callback comparison in the
/// triangle-hit setup block when execution enters a non-opaque candidate callback.
pub(super) fn eval_pre_callback_lane_bit(
    ir: &IrIndex<'_>,
    site: Site,
    inv_d: Value,
    v_t: Value,
    tmax_phi: Option<Value>,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> PreboundLane {
    let inst = ir.inst(site);
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else {
        return PreboundLane::Const(true);
    };
    let s0 = v.src.first().and_then(|o| read_op(inst, o));
    let s1 = v.src.get(1).and_then(|o| read_op(inst, o));
    let c0 = v.src.first().and_then(const_u32);
    let c1 = v.src.get(1).and_then(const_u32);
    let is_tmax_val = |x: Value| {
        tmax_phi.is_some() && ir.trace_to_header_phi(x, header, loop_blocks) == tmax_phi
    };
    match name {
        // Front-face comparison `0 < inv_d` computed before non-opaque branch!
        "v_cmp_lt_f32" if c0 == Some(0) && s1 == Some(inv_d) => PreboundLane::CandFrontFace,
        // `v_cmpx_eq_u32 exec, 3, v_state`, `v_cmpx_gt_u32 exec, 4, v_kind`,
        // `v_cmpx_ne_u32 exec, 1, v_opaque`, `v_cmp_ne_u32 0, cur_tri/cur_inst` -> TRUE!
        "v_cmpx_eq_u32" | "v_cmpx_gt_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_u32" => {
            PreboundLane::Const(true)
        }
        // `-1 < cull_prod` (not culled) -> TRUE!
        "v_cmp_lt_i32" if c0 == Some(u32::MAX) => PreboundLane::Const(true),
        // `cull_prod >= 0` (not culled) -> TRUE!
        "v_cmp_ge_i32" if c1 == Some(0) => PreboundLane::Const(true),
        // `0 > cull_prod` (culled) -> FALSE!
        "v_cmp_gt_i32" => PreboundLane::Const(false),
        // `0 > t` -> FALSE; `tmax > t` -> TRUE!
        "v_cmp_gt_f32" => {
            if c0 == Some(0) && s1 == Some(v_t) {
                PreboundLane::Const(false)
            } else {
                PreboundLane::Const(true)
            }
        }
        // `0 <= t` -> TRUE; `tmax <= t` -> FALSE!
        "v_cmp_le_f32" => {
            if c0 == Some(0) && s1 == Some(v_t) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // `t < tmin` -> FALSE; `t < tmax` -> TRUE!
        "v_cmp_lt_f32" => {
            if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // `t >= tmax` -> FALSE; `t >= tmin` -> TRUE!
        "v_cmp_ge_f32" => {
            if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) {
                PreboundLane::Const(false)
            } else if c1 == Some(0) || s0 == Some(v_t) {
                PreboundLane::Const(true)
            } else {
                PreboundLane::Const(false)
            }
        }
        // Default: active lane guard -> true.
        _ => PreboundLane::Const(true),
    }
}

/// Checks whether `v_state_val` flows into the loop latch's `v_cmp[x]_ne_u32 ..., 3, v_state`.
pub(super) fn feeds_latch_state_check(ir: &IrIndex<'_>, start: Value, loop_blocks: &HashSet<usize>) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                    && matches!(&ui.fields, Fields::Valu(val) if val.src.len() >= 2 && const_u32(&val.src[0]) == Some(3))
                {
                    return true;
                }
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

/// Follows a written value forward inside `loop_blocks` through PHIs and moves
/// to see which `header` PHI it updates on the back-edge.
pub(super) fn find_updated_header_phi(
    ir: &IrIndex<'_>,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb == header {
                    return Some(ir.p.blocks[pb].phis[pi].value);
                }
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
    }
    None
}

/// Extracts the non-opaque candidate callback region starting after
/// `v_cmpx_ne_u32 exec..., 1, v_opaque` at `(search_blk, ni)`.
pub(super) fn extract_callback_region(
    p: &Program,
    st: &crate::structure::Structured,
    ir: &IrIndex<'_>,
    search_blk: usize,
    ni: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<(CallbackKind, usize, Vec<Site>), String> {
    let blk = &p.blocks[search_blk];
    // Case 1: Branched callback (`ni + 1` is the block's `s_cbranch_execz` terminator).
    if ni + 2 == blk.insts.len() && blk.insts[ni + 1].name() == "s_cbranch_execz" {
        let LaneExit::Branch { taken, not_taken, .. } = st.exits[search_blk] else {
            return Err("non-opaque branch exit is not LaneExit::Branch".to_owned());
        };
        // In `s_cbranch_execz label_merge`, `taken` is `tri_commit_merge` (when
        // opaque/execz -> skip callback), and `not_taken` is `callback_entry`!
        // Note: `structure.rs` reverses `taken`/`not_taken` if needed, so check
        // `p.blocks[search_blk].exit` directly!
        let crate::ir::Exit::Branch { taken: raw_taken, not_taken: raw_not_taken } = blk.exit else {
            return Err("raw exit of non-opaque block is not Branch".to_owned());
        };
        let _ = (taken, not_taken);
        let merge_block = raw_taken;
        let cb_entry = raw_not_taken;
        if !loop_blocks.contains(&cb_entry) || !loop_blocks.contains(&merge_block) {
            return Err("callback entry or merge outside loop".to_owned());
        }
        // BFS from `cb_entry` stopping at `merge_block`.
        let mut cb_set = HashSet::new();
        let mut work = vec![cb_entry];
        while let Some(b) = work.pop() {
            if b == merge_block || !cb_set.insert(b) {
                continue;
            }
            if !loop_blocks.contains(&b) {
                return Err(format!("callback block B{b} escapes loop"));
            }
            match st.exits[b] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch { taken: t, not_taken: f, .. } => {
                    work.push(t);
                    work.push(f);
                }
                _ => return Err(format!("callback block B{b} has unsupported exit")),
            }
        }
        let mut blocks: Vec<usize> = cb_set.into_iter().collect();
        blocks.sort_by_key(|&b| ir.rpo[b]);
        let mut sites = Vec::new();
        for &b in &blocks {
            for i in 0..p.blocks[b].insts.len() {
                sites.push((b, i));
            }
        }
        return Ok((
            CallbackKind::Blocks {
                blocks,
                merge_block,
            },
            merge_block,
            sites,
        ));
    }

    // Case 1b: `without_execz_skips` (wave64->wave32 lowering) removed
    // `s_cbranch_execz` after `v_cmpx_ne_u32`, turning `Branch` into `Jump(cb_entry)`.
    // Trace forward from `cb_entry` until the block that restores `EXEC` from the
    // SGPR saved before `v_cmpx_ne_u32` (e.g. `s_mov_b64 s[56:57], exec`).
    if ni + 1 == blk.insts.len()
        && let crate::ir::Exit::Jump(cb_entry) = blk.exit
        && loop_blocks.contains(&cb_entry)
    {
        let saved_reg = blk.insts[..ni].iter().rev().find_map(|ins| {
            if matches!(
                ins.name(),
                "s_mov_b32" | "s_mov_b64" | "s_and_saveexec_b32" | "s_and_saveexec_b64"
            ) && ins.reads.iter().any(|&(r, _)| r == Reg::S(EXEC))
            {
                ins.writes.iter().find_map(|&(r, _)| match r {
                    Reg::S(sr) if sr != EXEC && sr != EXEC + 1 => Some(sr),
                    _ => None,
                })
            } else {
                None
            }
        });
        if let Some(saved_sr) = saved_reg {
            let is_restore_block = |b: usize| -> bool {
                p.blocks[b].insts.iter().any(|ins| {
                    matches!(ins.name(), "s_mov_b32" | "s_mov_b64")
                        && ins.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
                        && ins.reads.iter().any(|&(r, _)| r == Reg::S(saved_sr))
                })
            };
            let mut merge_found: Option<usize> = None;
            let mut cb_set = HashSet::new();
            let mut work = vec![cb_entry];
            let mut ok = true;
            while let Some(b) = work.pop() {
                if !loop_blocks.contains(&b) {
                    ok = false;
                    break;
                }
                if is_restore_block(b) {
                    match merge_found {
                        None => merge_found = Some(b),
                        Some(prev) if prev == b => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                    continue;
                }
                if !cb_set.insert(b) {
                    continue;
                }
                match st.exits[b] {
                    LaneExit::Jump(t) => work.push(t),
                    LaneExit::Branch { taken: t, not_taken: f, .. } => {
                        work.push(t);
                        work.push(f);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok
                && let Some(merge_block) = merge_found
                && !cb_set.is_empty()
            {
                let mut blocks: Vec<usize> = cb_set.into_iter().collect();
                blocks.sort_by_key(|&b| ir.rpo[b]);
                let mut sites = Vec::new();
                for &b in &blocks {
                    for i in 0..p.blocks[b].insts.len() {
                        sites.push((b, i));
                    }
                }
                return Ok((
                    CallbackKind::Blocks {
                        blocks,
                        merge_block,
                    },
                    merge_block,
                    sites,
                ));
            }
        }
    }

    // Case 2: Inline predicated callback inside `search_blk` up to the matching
    // `s_mov_b32/b64 exec, saved`!
    let end = (ni + 1..blk.insts.len())
        .find(|&i| {
            let inst = &blk.insts[i];
            matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
        })
        .ok_or("cannot find exec restore ending inline non-opaque callback")?;
    let sites: Vec<Site> = (ni + 1..end).map(|i| (search_blk, i)).collect();
    Ok((
        CallbackKind::Inline {
            block: search_blk,
            start: ni + 1,
            end,
        },
        search_blk,
        sites,
    ))
}

pub(super) fn callback_sites(p: &Program, cb: &Callback) -> Vec<Site> {
    match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks
            .iter()
            .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
            .collect(),
        CallbackKind::Inline { block, start, end } => {
            (*start..*end).map(|i| (*block, i)).collect()
        }
    }
}

// ---------------------------------------------------------------------------
// Step 8: Live-Out & User Accumulator Classification
// ---------------------------------------------------------------------------

/// Returns true if `inst` explicitly reads `reg` as a source operand (not merely
/// as the implicit old-destination VGPR preserved for inactive lanes).
pub(super) fn is_explicit_read(inst: &Inst, reg: Reg) -> bool {
    let op_reads = |op: &Operand| match (*op, reg) {
        (Operand::Vector { reg: r, dwords }, Reg::V(q)) => q >= r && q < r + dwords,
        (Operand::Scalar { code: c, dwords }, Reg::S(q)) if c != crate::gfx10::NULL => {
            q >= c && q < c + dwords
        }
        _ => false,
    };
    let name = inst.name();
    // Read-modify-write instructions read their dst as an operand too.
    let rmw = matches!(
        name,
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_dot2c_f32_f16" | "v_dot4c_i32_i8"
    ) || name.contains("atomic")
        || name.contains("wrxchg")
        || name.contains("inc_rtn")
        || name.contains("dec_rtn")
        || name.contains("movrel")
        || name.contains("swaprel");
    match &inst.fields {
        Fields::Valu(v) => {
            v.src.iter().any(op_reads) || (rmw && v.dst.as_ref().is_some_and(op_reads))
        }
        Fields::Sop { src, .. } => src.iter().any(op_reads),
        Fields::Smem { base, soffset, data, .. } => {
            op_reads(base)
                || op_reads(soffset)
                || (name.contains("store") && data.as_ref().is_some_and(op_reads))
        }
        Fields::Flat { addr, data, saddr, .. } => {
            addr.as_ref().is_some_and(op_reads)
                || saddr.as_ref().is_some_and(op_reads)
                || data.as_ref().is_some_and(op_reads)
        }
        Fields::Buffer { data, addr, rsrc, soffset, .. } => {
            op_reads(addr)
                || op_reads(rsrc)
                || op_reads(soffset)
                || ((name.contains("store") || name.contains("atomic"))
                    && data.as_ref().is_some_and(op_reads))
        }
        Fields::Image { data, addr, rsrc, sampler, .. } => {
            addr.iter().any(op_reads)
                || op_reads(rsrc)
                || sampler.as_ref().is_some_and(op_reads)
                || ((name.contains("store") || name.contains("atomic")) && op_reads(data))
        }
        Fields::Ds { addr, data, .. } => {
            addr.as_ref().is_some_and(op_reads) || data.iter().any(op_reads)
        }
        Fields::Vintrp { src, .. } => op_reads(src),
        Fields::Exp { src, .. } => src.iter().flatten().any(op_reads),
        Fields::Sopp { .. } => false,
    }
}

/// Returns true if `inst` uses `val` purely as a lane-mask operand (handled by
/// `Structured::masks`, never lowered via `Lower::i32_of`), OR if `inst` is a
/// pure lane-mask instruction (`s_mov_b32/64 exec`, `s_and/or/xor/andn2` whose
/// result is itself a tracked lane mask).
pub(super) fn is_lane_mask_only_read(
    st: &crate::structure::Structured,
    inst: &Inst,
    reg: Reg,
    val: Value,
) -> bool {
    let is_mask_val = st.masks.contains_key(&val) || st.highs.contains_key(&val);
    if !is_mask_val {
        return false;
    }
    let name = inst.name();
    // `v_cndmask_b32` src[2] and `v_add/sub_co_ci` src[2] are lane masks!
    if matches!(name, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32")
        && let Fields::Valu(v) = &inst.fields
        && let Some(op) = v.src.get(2)
        && matches!((*op, reg), (Operand::Scalar { code, dwords }, Reg::S(q)) if q >= code && q < code + dwords)
    {
        return true;
    }
    // Pure scalar lane-mask operations whose outputs are ALL EXEC/SCC/tracked masks.
    if matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_and_b32"
            | "s_and_b64"
            | "s_or_b32"
            | "s_or_b64"
            | "s_xor_b32"
            | "s_xor_b64"
            | "s_andn2_b32"
            | "s_andn2_b64"
            | "s_orn2_b32"
            | "s_orn2_b64"
            | "s_nand_b32"
            | "s_nand_b64"
            | "s_nor_b32"
            | "s_nor_b64"
            | "s_xnor_b32"
            | "s_xnor_b64"
            | "s_not_b32"
            | "s_not_b64"
            | "s_and_saveexec_b32"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b32"
            | "s_or_saveexec_b64"
            | "s_xor_saveexec_b32"
            | "s_xor_saveexec_b64"
            | "s_andn2_saveexec_b32"
            | "s_andn2_saveexec_b64"
            | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
    ) {
        let all_mask_writes = inst.writes.iter().all(|&(r, w)| {
            matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || r == Reg::Scc
                || st.masks.contains_key(&w)
                || st.highs.contains_key(&w)
        });
        if all_mask_writes {
            return true;
        }
    }
    false
}

/// A conjunction of `(Bool, polarity)` clauses holding at an observation site
/// (capped at 6 literals; fewer literals = strictly weaker = 100% sound).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ClauseSet(Vec<(Bool, bool)>);

impl ClauseSet {
    pub(super) fn from_pair(a: Bool, b: Bool) -> Self {
        let mut v = Vec::with_capacity(2);
        if a != Bool::TRUE {
            v.push((a, true));
        }
        if b != Bool::TRUE && b != a {
            v.push((b, true));
        }
        Self(v)
    }

    pub(super) fn with_lit(&self, b: Bool, pol: bool) -> Self {
        if b == Bool::TRUE && pol {
            return self.clone();
        }
        if self.0.contains(&(b, pol)) || self.0.len() >= 12 {
            return self.clone();
        }
        let mut v = self.0.clone();
        v.push((b, pol));
        Self(v)
    }

    pub(super) fn meets_with(
        &self,
        st: &crate::structure::Structured,
        extra: &[(Bool, bool)],
        meets: &mut crate::structure::Meets,
    ) -> bool {
        let mut all = Vec::with_capacity(self.0.len() + extra.len());
        all.extend_from_slice(&self.0);
        for &(b, p) in extra {
            if !(b == Bool::TRUE && p) {
                all.push((b, p));
            }
        }
        if all.is_empty() {
            return true;
        }
        st.bools.meet_seen(&all, meets)
    }
}

/// Disjunctive observation-condition lattice per SSA value:
/// - `Disj(sets)`: every live observation of `v` so far satisfies at least one
///   conjunction in `sets` (capped at 6 distinct sets before widening to `Any`).
/// - `Any`: `v` may be observed unconditionally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ObsState {
    Disj(Vec<ClauseSet>),
    Any,
}

impl ObsState {
    pub(super) fn single(cs: ClauseSet) -> Self {
        if cs.0.is_empty() {
            Self::Any
        } else {
            Self::Disj(vec![cs])
        }
    }

    /// Merges `cs` into `self`; returns `true` if `self` grew.
    pub(super) fn merge_clause(&mut self, cs: ClauseSet) -> bool {
        if cs.0.is_empty() {
            if matches!(self, Self::Any) {
                return false;
            }
            *self = Self::Any;
            return true;
        }
        match self {
            Self::Any => false,
            Self::Disj(sets) => {
                if sets.contains(&cs) {
                    return false;
                }
                if sets.len() >= 16 {
                    *self = Self::Any;
                    return true;
                }
                sets.push(cs);
                true
            }
        }
    }
}

/// Computes the exact set of SSA values that are genuinely read by live
/// instructions outside `loop_blocks`, using `Structured`'s BDD (`st.bools`) to:
/// 1. Prune dead implicit old-dst VGPR reads on guarded overwrites whose results
///    are never observed by inactive lanes (recording `!def_g` on `old_v`!); and
/// 2. Prune impossible incoming PHI edges (e.g. `s_andn2` else-branch reads
///    after a merge PHI whose `then` arm ran the BVH loop!).
pub(super) fn compute_live_outside(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    meets: &mut crate::structure::Meets,
) -> HashSet<Value> {
    // 0. Forward-reachability cone from `loop_blocks` definitions along the exact
    //    reverse of Step 2's backward edges (non-mask PHIs outside `loop_blocks`
    //    and guarded old-dst overwrites outside `loop_blocks`). A backward path
    //    from any seed to a value defined inside `loop_blocks` lies 100% inside
    //    `relevant`, so restricting seeds & propagation to `relevant` yields the
    //    exact same `obs` state on every `v ∈ relevant` while avoiding full-shader
    //    scans and unrelated BDD queries.
    let mut relevant: HashSet<Value> = HashSet::new();
    let mut fwd_work: Vec<Value> = Vec::new();
    let mut push_rel = |v: Value| {
        if relevant.insert(v) {
            fwd_work.push(v);
        }
    };
    for &b in loop_blocks {
        for phi in &ir.p.blocks[b].phis {
            if !matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                push_rel(phi.value);
            }
        }
        for inst in &ir.p.blocks[b].insts {
            for &(r, w) in &inst.writes {
                if !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) && r != Reg::Scc {
                    push_rel(w);
                }
            }
        }
    }
    while let Some(u) = fwd_work.pop() {
        if let Some(puses) = ir.phi_uses.get(&u) {
            for &(pb, pi) in puses {
                if loop_blocks.contains(&pb) || ir.rpo[pb] == usize::MAX {
                    continue;
                }
                let pv = ir.p.blocks[pb].phis[pi].value;
                if st.masks.contains_key(&pv) || st.highs.contains_key(&pv) {
                    continue;
                }
                if relevant.insert(pv) {
                    fwd_work.push(pv);
                }
            }
        }
        if let Some(iuses) = ir.inst_uses.get(&u) {
            for &site in iuses {
                if loop_blocks.contains(&site.0) || ir.rpo[site.0] == usize::MAX {
                    continue;
                }
                if st.guards[site.0][site.1].is_none() {
                    continue;
                }
                let inst = ir.inst(site);
                for &(wreg, wval) in &inst.writes {
                    if inst.read(wreg) == Some(u)
                        && !is_explicit_read(inst, wreg)
                        && relevant.insert(wval)
                    {
                        fwd_work.push(wval);
                    }
                }
            }
        }
    }

    let mut obs: HashMap<Value, ObsState> = HashMap::new();
    let mut work: Vec<Value> = Vec::new();

    let mark = |obs: &mut HashMap<Value, ObsState>, work: &mut Vec<Value>, val: Value, cs: ClauseSet| {
        if !relevant.contains(&val) {
            return;
        }
        match obs.get_mut(&val) {
            None => {
                obs.insert(val, ObsState::single(cs));
                work.push(val);
            }
            Some(prev) => {
                if prev.merge_clause(cs) {
                    work.push(val);
                }
            }
        }
    };

    // 1. Seed with genuine explicit data reads of reachable instructions outside
    //    `loop_blocks` and `other_skipped`, PLUS entry inputs of other lifted queries
    //    (restricted to `relevant` values via `ir.inst_uses`).
    for &(sv, sb) in other_seeds {
        if relevant.contains(&sv) && !loop_blocks.contains(&sb) && ir.rpo[sb] != usize::MAX {
            mark(&mut obs, &mut work, sv, ClauseSet::from_pair(st.reach[sb], Bool::TRUE));
        }
    }
    for &val in &relevant {
        let Some(uses) = ir.inst_uses.get(&val) else {
            continue;
        };
        for &(b, i) in uses {
            if loop_blocks.contains(&b)
                || other_skipped.contains(&b)
                || ir.rpo[b] == usize::MAX
                || other_dead_sites.contains(&(b, i))
            {
                continue;
            }
            let inst = &ir.p.blocks[b].insts[i];
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst
                    .writes
                    .iter()
                    .all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
            {
                continue;
            }
            let reach = st.reach[b];
            let guard = st.guards[b][i].unwrap_or(Bool::TRUE);
            for &(reg, rv) in &inst.reads {
                if rv != val {
                    continue;
                }
                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) || reg == Reg::Scc {
                    continue;
                }
                if is_lane_mask_only_read(st, inst, reg, val) {
                    continue;
                }
                if is_explicit_read(inst, reg) {
                    mark(&mut obs, &mut work, val, ClauseSet::from_pair(reach, guard));
                }
            }
        }
    }

    // 2. Fixed-point backward propagation through:
    //    (a) PHIs outside `loop_blocks` (checking BDD satisfiability of each
    //        disjunct of `v_obs` against the incoming edge condition!), and
    //    (b) Guarded overwrites outside `loop_blocks` whose written value CAN be
    //        observed when the instruction's guard is FALSE (attaching `!def_g`!).
    while let Some(v) = work.pop() {
        let Some(v_obs) = obs.get(&v).cloned() else { continue };
        if ir.def_block.get(&v).is_some_and(|b| loop_blocks.contains(b)) {
            continue;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            let block = &ir.p.blocks[pb];
            let phi = &block.phis[pi];
            // Skip pure lane-mask PHIs (tracked by `Structured::phi_masks`).
            if st.masks.contains_key(&v) || st.highs.contains_key(&v) {
                continue;
            }
            for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
                if ir.rpo[pred] == usize::MAX {
                    continue;
                }
                let mut edge_extra = Vec::with_capacity(2);
                if st.reach[pred] != Bool::TRUE {
                    edge_extra.push((st.reach[pred], true));
                }
                match st.exits[pred] {
                    LaneExit::Branch { when, taken, not_taken } if taken == pb && not_taken != pb => {
                        if when != Bool::TRUE {
                            edge_extra.push((when, true));
                        }
                    }
                    LaneExit::Branch { when, taken, not_taken } if not_taken == pb && taken != pb => {
                        edge_extra.push((when, false));
                    }
                    _ => {}
                }
                let forward = ir.rpo[pred] < ir.rpo[pb];
                match &v_obs {
                    ObsState::Any => {
                        if edge_extra.is_empty() || st.bools.meet_seen(&edge_extra, meets) {
                            mark(&mut obs, &mut work, arg, ClauseSet(edge_extra));
                        }
                    }
                    ObsState::Disj(sets) => {
                        for cs in sets {
                            if !cs.meets_with(st, &edge_extra, meets) {
                                continue;
                            }
                            let prop = if forward {
                                cs.clone()
                            } else {
                                ClauseSet(edge_extra.clone())
                            };
                            mark(&mut obs, &mut work, arg, prop);
                        }
                    }
                }
            }
        } else if let Some(&site) = ir.def_inst.get(&v) {
            // Only guarded instructions preserve an implicit old-dst VGPR!
            let Some(def_g) = st.guards[site.0][site.1] else {
                continue;
            };
            let inst = ir.inst(site);
            let mut old_vals = Vec::new();
            for &(wreg, wval) in &inst.writes {
                if wval == v
                    && let Some(old_v) = inst.read(wreg)
                    && !is_explicit_read(inst, wreg)
                {
                    old_vals.push(old_v);
                }
            }
            if old_vals.is_empty() {
                continue;
            }
            match &v_obs {
                ObsState::Any => {
                    let cs = ClauseSet(vec![(def_g, false)]);
                    for old_v in old_vals {
                        mark(&mut obs, &mut work, old_v, cs.clone());
                    }
                }
                ObsState::Disj(sets) => {
                    for cs in sets {
                        if !cs.meets_with(st, &[(def_g, false)], meets) {
                            continue;
                        }
                        let next_cs = cs.with_lit(def_g, false);
                        for &old_v in &old_vals {
                            mark(&mut obs, &mut work, old_v, next_cs.clone());
                        }
                    }
                }
            }
        }
    }

    obs.into_keys().collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn classify_live_outs(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    header: usize,
    _latch: usize,
    _exit: usize,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    tmax_phi: Option<Value>,
    tri: &TriHitInfo,
    meets: &mut crate::structure::Meets,
) -> Result<
    (
        Vec<(Value, LiveOutKind, Option<Value>)>,
        Vec<Accumulator>,
        HashSet<Value>,
        HashSet<Value>,
    ),
    String,
> {
    let p = ir.p;
    let live_outside = compute_live_outside(
        ir,
        st,
        loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        meets,
    );

    // Collect EVERY SSA value defined inside `loop_blocks` that is referenced
    // anywhere outside `loop_blocks` (genuine reads go through full classification;
    // dead PHI-only args get `LiveOutKind::DeadZero` so `fill_phis` stays happy!).
    let mut live_out_vals: BTreeSet<Value> = BTreeSet::new();
    let mut dead_phi_args: BTreeSet<Value> = BTreeSet::new();
    for &b in loop_blocks {
        for phi in &p.blocks[b].phis {
            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            if live_outside.contains(&phi.value) {
                live_out_vals.insert(phi.value);
            } else if is_used_outside(ir, phi.value, loop_blocks) {
                dead_phi_args.insert(phi.value);
            }
        }
        for inst in &p.blocks[b].insts {
            for &(r, w) in &inst.writes {
                if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc {
                    continue;
                }
                if live_outside.contains(&w) {
                    live_out_vals.insert(w);
                } else if is_used_outside(ir, w, loop_blocks) {
                    dead_phi_args.insert(w);
                }
            }
        }
    }

    // Build sets of values inside `loop_blocks` corresponding to each known
    // committed state slot (starting from its header PHI and following copies/PHIs
    // inside `loop_blocks` that preserve that register down to `latch`).
    let mut live_outs: Vec<(Value, LiveOutKind, Option<Value>)> = Vec::new();
    let mut accumulators: Vec<Accumulator> = Vec::new();
    let mut acc_by_phi: HashMap<Value, usize> = HashMap::new();
    let mut committed_inst_vals: HashSet<Value> = HashSet::new();
    let mut committed_tri_vals: HashSet<Value> = HashSet::new();

    // Map EVERY back-edge value (from any predecessor of `header` inside `loop_blocks`) -> `header_phi`.
    let back_edge_indices: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .enumerate()
        .filter(|&(_, q)| loop_blocks.contains(q))
        .map(|(i, _)| i)
        .collect();
    if back_edge_indices.is_empty() {
        return Err("no back-edge pred in header preds".to_owned());
    }
    let mut back_to_header_phi: HashMap<Value, Value> = HashMap::new();
    for phi in &p.blocks[header].phis {
        for &bi in &back_edge_indices {
            back_to_header_phi.insert(phi.args[bi], phi.value);
        }
        back_to_header_phi.insert(phi.value, phi.value);
    }

    // Identify iteration-overflow flag & counter values:
    //  - `v_cndmask_b32(..., 0, -1, ...)`
    //  - `s_add_i32 s_iter, s_iter, 1`
    //  - `v_add_nc_u32 v_iter, 1, v_iter` (Template B per-lane iteration counter!)
    let is_iter_inst = |v: Value| -> bool {
        let vs = ir.strip_mov(v);
        let Some(&site) = ir.def_inst.get(&vs) else {
            return false;
        };
        let inst = ir.inst(site);
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && const_u32(&val.src[0]) == Some(0)
            && const_u32(&val.src[1]) == Some(u32::MAX)
        {
            return true;
        }
        if inst.name() == "s_add_i32"
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() >= 2
            && const_u32(&src[1]) == Some(1)
        {
            return true;
        }
        if inst.name() == "v_add_nc_u32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && (const_u32(&val.src[0]) == Some(1) || const_u32(&val.src[1]) == Some(1))
        {
            return true;
        }
        false
    };
    let cb_site_set: HashSet<Site> = tri
        .callback
        .as_ref()
        .map(|cb| callback_sites(p, cb).into_iter().collect())
        .unwrap_or_default();
    let mut iter_counter_phis: HashSet<Value> = HashSet::new();
    for phi in &p.blocks[header].phis {
        if back_edge_indices
            .iter()
            .any(|&bi| is_iter_inst(phi.args[bi]))
        {
            iter_counter_phis.insert(phi.value);
        }
    }
    // Also detect loop-carried iteration counters whose back-edge passes through
    // inner-loop / box-join merge PHIs (`v_add_nc_u32 v_iter, 1, v_iter` or
    // `s_add_i32 s_iter, s_iter, 1` outside callback, reading & feeding the same header PHI)!
    for &b in loop_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if cb_site_set.contains(&(b, i)) {
                continue;
            }
            let src_val = match (inst.name(), &inst.fields) {
                ("v_add_nc_u32", Fields::Valu(val)) if val.src.len() >= 2 => {
                    if const_u32(&val.src[0]) == Some(1) {
                        read_op(inst, &val.src[1])
                    } else if const_u32(&val.src[1]) == Some(1) {
                        read_op(inst, &val.src[0])
                    } else {
                        None
                    }
                }
                ("s_add_i32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    if const_u32(&src[1]) == Some(1) {
                        read_op(inst, &src[0])
                    } else if const_u32(&src[0]) == Some(1) {
                        read_op(inst, &src[1])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(sv) = src_val
                && let Some(w) = primary_write(inst)
                && let Some(hp) = ir.trace_to_header_phi(sv, header, loop_blocks)
                && find_updated_header_phi(ir, w, header, loop_blocks) == Some(hp)
            {
                iter_counter_phis.insert(hp);
            }
        }
    }

    for v in live_out_vals {
        // Resolve `v` to a header PHI if it's carried around the loop.
        let header_phi = back_to_header_phi
            .get(&v)
            .copied()
            .or_else(|| {
                // Check if `v` is a PHI at a merge inside `loop_blocks` that feeds a header PHI.
                find_updated_header_phi(ir, v, header, loop_blocks)
            });

        if is_iter_inst(v) || header_phi.is_some_and(|hp| iter_counter_phis.contains(&hp)) {
            live_outs.push((v, LiveOutKind::IterOverflowZero, None));
            continue;
        }

        if let Some(hp) = header_phi {
            if tmax_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedRayT, Some(hp)));
                continue;
            }
            if tri.hit_tri_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_tri_vals.insert(v);
                continue;
            }
            if tri.hit_inst_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_inst_vals.insert(v);
                continue;
            }
            if tri.hit_u_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryU, Some(hp)));
                continue;
            }
            if tri.hit_v_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryV, Some(hp)));
                continue;
            }
            if tri.hit_ff_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedFrontFace, Some(hp)));
                continue;
            }
            if tri.flags_phi == Some(hp)
                && is_only_implicit_or_disjoint_outside(ir, st, header, v, loop_blocks, other_skipped)
            {
                let vgpr_hp = ir
                    .def_phi
                    .get(&hp)
                    .is_some_and(|&(pb, pi)| matches!(p.blocks[pb].phis[pi].reg, Reg::V(_)))
                    .then_some(hp);
                live_outs.push((v, LiveOutKind::DeadZero, vgpr_hp));
                continue;
            }
            // Otherwise, if there is a non-opaque callback, check if `hp` is a
            // user callback accumulator (modified inside `callback`!).
            if let Some(cb) = &tri.callback
                && let Some(next_val) = find_callback_accumulator_next(ir, hp, v, cb, loop_blocks)
            {
                let acc_idx = if let Some(&idx) = acc_by_phi.get(&hp) {
                    accumulators[idx].out_vals.push(v);
                    idx
                } else {
                    let idx = accumulators.len();
                    acc_by_phi.insert(hp, idx);
                    let in_loop_vals: Vec<Value> = expand_forward_in_loop(ir, hp, header, loop_blocks)
                        .into_iter()
                        .collect();
                    accumulators.push(Accumulator {
                        header_phi: hp,
                        in_loop_vals,
                        next_val,
                        out_vals: vec![v],
                    });
                    idx
                };
                live_outs.push((v, LiveOutKind::Accumulator(acc_idx), Some(hp)));
                continue;
            }
        }

        // Check if `v` is a scalar lane mask / EXEC-saved register only read by
        // `Structured` (e.g. `s_andn2_b32 s_active, s_active, exec`) — skip if
        // every outside use is in a `Structured` mask or `s_mov_b32 exec, ...`.
        if is_only_exec_or_dead_outside(ir, v, loop_blocks) {
            continue;
        }

        // Check if `v` is provably BVH-internal traversal scratch (its definitions
        // inside `loop_blocks` lie strictly outside `tri.hit_and_cb_blocks` — e.g.
        // wave-stack `v_writelane_b32` or box-sort scratch VGPRs that only appear
        // live outside because a post-loop register-allocated array slot like
        // `for (i=0..4) v_cndmask(arr[1], arr[1], x, i==1)` leaves its initial
        // register value uninitialized on iteration 0!), or every explicit outside
        // use lies on lanes SAT-disjoint from `st.reach[header]` (e.g. a register
        // holding an `else`-branch value reused as BVH scratch inside the `if`-branch).
        if is_pure_bvh_internal_scratch(ir, v, loop_blocks, &tri.hit_and_cb_blocks)
            || is_only_implicit_or_disjoint_outside(ir, st, header, v, loop_blocks, other_skipped)
        {
            // Preserve the pre-loop VGPR value on inactive lanes when `active_guard`
            // skips `TraceRayInline` (Template B wave-shared loops), matching RDNA2
            // hardware where masked-off lanes retain their pre-loop register state.
            let vgpr_hp = header_phi.filter(|hp| {
                ir.def_phi
                    .get(hp)
                    .is_some_and(|&(pb, pi)| matches!(p.blocks[pb].phis[pi].reg, Reg::V(_)))
            });
            live_outs.push((v, LiveOutKind::DeadZero, vgpr_hp));
            continue;
        }

        let def_desc = match ir.def_inst.get(&v) {
            Some(&s) => format!("B{}:{} ({})", s.0, s.1, ir.inst(s).name()),
            None => match ir.def_phi.get(&v) {
                Some(&(b, pi)) => format!("PHI B{b}:{pi} ({:?})", p.blocks[b].phis[pi].reg),
                None => "unknown".to_owned(),
            },
        };
        if std::env::var("VICTORY_HW_RT_WHY").ok().as_deref() == Some("2") {
            let mut udesc = Vec::new();
            if let Some(us) = ir.inst_uses.get(&v) {
                for &(ub, ui) in us {
                    if !loop_blocks.contains(&ub) && !other_skipped.contains(&ub) {
                        udesc.push(format!("inst B{ub}:{ui}({})", ir.inst((ub, ui)).name()));
                    }
                }
            }
            if let Some(ps) = ir.phi_uses.get(&v) {
                for &(pb, pi) in ps {
                    if !loop_blocks.contains(&pb) && !other_skipped.contains(&pb) {
                        udesc.push(format!("phi B{pb}:{pi}({:?})", p.blocks[pb].phis[pi].reg));
                    }
                }
            }
            eprintln!("  HWRT-WHY2 live-out {v:?} ({def_desc}) outside uses: {udesc:?}");
        }
        return Err(format!("unrecognized live-out value {v:?} ({def_desc})"));
    }

    // Also include any user callback accumulator that is read/written inside the
    // callback even if it wasn't live-out (just in case it's carried across
    // multiple `Proceed()` calls internally).
    if let Some(cb) = &tri.callback {
        let cb_sites_set: HashSet<Site> = callback_sites(p, cb).into_iter().collect();
        for phi in &p.blocks[header].phis {
            let hp = phi.value;
            if tmax_phi == Some(hp)
                || tri.hit_tri_phi == Some(hp)
                || tri.hit_inst_phi == Some(hp)
                || tri.hit_u_phi == Some(hp)
                || tri.hit_v_phi == Some(hp)
                || tri.hit_ff_phi == Some(hp)
                || tri.flags_phi == Some(hp)
                || acc_by_phi.contains_key(&hp)
                || matches!(phi.reg, Reg::S(_))
            {
                continue;
            }
            // Check if `hp` (or any in-loop copy / inner_header PHI of `hp`) is read inside `cb_sites_set`!
            let expanded = expand_forward_in_loop(ir, hp, header, loop_blocks);
            let read_in_cb = expanded.iter().any(|ev| {
                ir.inst_uses
                    .get(ev)
                    .is_some_and(|uses| uses.iter().any(|u| cb_sites_set.contains(u)))
            });
            if read_in_cb {
                for &bi in &back_edge_indices {
                    let back_val = phi.args[bi];
                    if let Some(next_val) = find_callback_accumulator_next(ir, hp, back_val, cb, loop_blocks) {
                        let idx = accumulators.len();
                        acc_by_phi.insert(hp, idx);
                        let in_loop_vals: Vec<Value> = expanded.into_iter().collect();
                        accumulators.push(Accumulator {
                            header_phi: hp,
                            in_loop_vals,
                            next_val,
                            out_vals: Vec::new(),
                        });
                        break;
                    }
                }
            }
        }
    }

    // Bind dead non-pruned SSA PHI args to 0 so `fill_phis` never sees missing values.
    for dv in dead_phi_args {
        live_outs.push((dv, LiveOutKind::DeadZero, None));
    }

    Ok((live_outs, accumulators, committed_inst_vals, committed_tri_vals))
}

/// Returns true if `start` (defined inside `loop_blocks`) is produced solely by
/// BVH-internal traversal instructions outside `hit_and_cb_blocks` (never written
/// inside triangle-hit commit or callback blocks), proving its value cannot carry
/// any HLSL `RayQuery` hit result or user callback state.
pub(super) fn is_pure_bvh_internal_scratch(
    ir: &IrIndex<'_>,
    start: Value,
    loop_blocks: &HashSet<usize>,
    hit_and_cb_blocks: &HashSet<usize>,
) -> bool {
    let mut visited = HashSet::new();
    let mut work = vec![start];
    let mut saw_bvh_internal_def = false;
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if !loop_blocks.contains(&site.0) {
                // Incoming pre-loop value flowing into an in-loop PHI: harmless,
                // because any register clobbered inside the BVH traversal loop
                // cannot hold a live-across pre-loop variable!
                continue;
            }
            if hit_and_cb_blocks.contains(&site.0) {
                return false;
            }
            saw_bvh_internal_def = true;
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if !loop_blocks.contains(&pb) {
                continue;
            }
            if hit_and_cb_blocks.contains(&pb) {
                return false;
            }
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push(arg);
            }
        }
    }
    saw_bvh_internal_def
}

/// Checks if `v` has any data use outside `loop_blocks`.
pub(super) fn is_used_outside(ir: &IrIndex<'_>, v: Value, loop_blocks: &HashSet<usize>) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v)
        && uses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    if let Some(puses) = ir.phi_uses.get(&v)
        && puses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    false
}

/// Returns true if all uses of `v` outside `loop_blocks` are dead EXEC restores
/// or dead PHIs (i.e. lane-mask bookkeeping only).
pub(super) fn is_only_exec_or_dead_outside(
    ir: &IrIndex<'_>,
    v: Value,
    loop_blocks: &HashSet<usize>,
) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v) {
        for &(b, i) in uses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let inst = ir.inst((b, i));
            let is_exec_restore = matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1));
            if !is_exec_restore {
                return false;
            }
        }
    }
    if let Some(puses) = ir.phi_uses.get(&v) {
        for &(b, pi) in puses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let phi = &ir.p.blocks[b].phis[pi];
            // Check if that PHI itself has any real uses!
            if ir.inst_uses.contains_key(&phi.value) || ir.phi_uses.contains_key(&phi.value) {
                return false;
            }
        }
    }
    true
}

/// Given a header PHI `hp` and its loop-exit/back-edge value `out_v`, traces
/// `out_v` back into `callback` to find the SSA value computed inside the
/// callback that produces the updated accumulator.
pub(super) fn find_callback_accumulator_next(
    ir: &IrIndex<'_>,
    hp: Value,
    out_v: Value,
    cb: &Callback,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let cb_sites: HashSet<Site> = callback_sites(ir.p, cb).into_iter().collect();
    let cb_blocks: HashSet<usize> = match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };

    let mut visited = HashSet::new();
    let mut work = vec![out_v];
    let mut found = None;
    while let Some(v) = work.pop() {
        if !visited.insert(v) || v == hp {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if cb_sites.contains(&site) {
                found = Some(v);
                break;
            }
            // Follow `v_mov_b32` outside callback inside `loop_blocks`.
            if loop_blocks.contains(&site.0)
                && ir.inst(site).name() == "v_mov_b32"
                && let Fields::Valu(val) = &ir.inst(site).fields
                && val.src.len() == 1
                && let Some(src) = read_op(ir.inst(site), &val.src[0])
            {
                work.push(src);
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if cb_blocks.contains(&pb)
                && !matches!(cb.kind, CallbackKind::Inline { .. })
            {
                found = Some(v);
                break;
            }
            if loop_blocks.contains(&pb) {
                for &arg in &ir.p.blocks[pb].phis[pi].args {
                    if arg != hp {
                        work.push(arg);
                    }
                }
            }
        }
    }
    found
}

/// Returns true if every reachable explicit use of `start` outside
/// `loop_blocks ∪ other_skipped` (following PHIs outside those blocks) executes
/// only on lanes proven mutually exclusive with the flow from `start` — either
/// via `st.reach[header]` or via `Atom::Phi` lane-mask joins along acyclic merge
/// blocks (such as `s_andn2_b32 exec, saved_exec, exec` `else`-branches where
/// `start` enters on the `then`-branch edge with `Atom::Phi(exec) == true` and
/// the `else`-branch runs only when `Atom::Phi(exec) == false`).
pub(super) fn is_only_implicit_or_disjoint_outside(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    header: usize,
    start: Value,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
) -> bool {
    // 1. Collect all SSA values reachable from `start` via PHIs outside
    //    `loop_blocks ∪ other_skipped`.
    let mut tainted = HashSet::new();
    let mut tainted_phis: Vec<(usize, usize, Value)> = Vec::new();
    let mut work = vec![start];
    tainted.insert(start);
    while let Some(v) = work.pop() {
        if let Some(ps) = ir.phi_uses.get(&v) {
            for &(pb, pi) in ps {
                if loop_blocks.contains(&pb) || other_skipped.contains(&pb) {
                    continue;
                }
                let pv = ir.p.blocks[pb].phis[pi].value;
                if tainted.insert(pv) {
                    tainted_phis.push((pb, pi, pv));
                    work.push(pv);
                }
            }
        }
    }

    // Fast path: if no explicit outside use exists anywhere in `tainted`, we
    // can accept immediately without touching the BDD solver.
    let mut explicit_uses: Vec<(Value, Site)> = Vec::new();
    for &v in &tainted {
        if let Some(us) = ir.inst_uses.get(&v) {
            for &u in us {
                if loop_blocks.contains(&u.0) || other_skipped.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                {
                    explicit_uses.push((v, u));
                }
            }
        }
    }
    if explicit_uses.is_empty() {
        return true;
    }

    // 2. Propagate provable lane constraints forward over acyclic merge blocks
    //    in RPO order. At any loop header (pred RPO >= block RPO), drop all
    //    constraints conservatively so back-edges can never alias different
    //    dynamic executions of an `Atom::Phi` or `header`.
    tainted_phis.sort_by_key(|&(pb, pi, _)| (ir.rpo[pb], pi));
    let header_reach = st.reach[header];
    let mut valid_phi_conds: HashMap<Value, Vec<(crate::structure::Atom, Bool, bool)>> =
        HashMap::new();
    let mut has_header_reach: HashMap<Value, bool> = HashMap::new();
    valid_phi_conds.insert(start, Vec::new());
    has_header_reach.insert(start, header_reach != Bool::TRUE);

    for &(pb, pi, pv) in &tainted_phis {
        let blk = &ir.p.blocks[pb];
        if ir.rpo[pb] == usize::MAX || blk.preds.iter().any(|&q| ir.rpo[q] >= ir.rpo[pb]) {
            valid_phi_conds.insert(pv, Vec::new());
            has_header_reach.insert(pv, false);
            continue;
        }
        let phi = &blk.phis[pi];
        let mut tainted_edges: Vec<(usize, Value)> = Vec::new();
        for (edge_idx, &arg) in phi.args.iter().enumerate() {
            if tainted.contains(&arg) {
                tainted_edges.push((edge_idx, arg));
            }
        }
        if tainted_edges.is_empty() {
            valid_phi_conds.insert(pv, Vec::new());
            has_header_reach.insert(pv, false);
            continue;
        }
        let hr = tainted_edges
            .iter()
            .all(|&(_, arg)| has_header_reach.get(&arg).copied().unwrap_or(false));
        has_header_reach.insert(pv, hr);

        let mut conds: Vec<(crate::structure::Atom, Bool, bool)> = valid_phi_conds
            .get(&tainted_edges[0].1)
            .cloned()
            .unwrap_or_default();
        for &(_, arg) in &tainted_edges[1..] {
            let other = valid_phi_conds.get(&arg);
            conds.retain(|c| other.is_some_and(|o| o.contains(c)));
        }

        for mphi in &blk.phis {
            let Some(edge_masks) = st.phi_masks.get(&mphi.value) else {
                continue;
            };
            let Some(&mb) = st.masks.get(&mphi.value) else {
                continue;
            };
            let atom = crate::structure::Atom::Phi(mphi.value);
            if st.bools.node(mb) != Some((atom, Bool::FALSE, Bool::TRUE)) {
                continue;
            }
            let expected = match edge_masks.get(tainted_edges[0].0).copied() {
                Some(Bool::TRUE) => true,
                Some(Bool::FALSE) => false,
                _ => continue,
            };
            let want = if expected { Bool::TRUE } else { Bool::FALSE };
            if tainted_edges
                .iter()
                .all(|&(ei, _)| edge_masks.get(ei).copied() == Some(want))
            {
                let item = (atom, mb, expected);
                if !conds.contains(&item) {
                    conds.push(item);
                }
            }
        }

        valid_phi_conds.insert(pv, conds);
    }

    // 3. Verify every explicit outside use is SAT-disjoint from the lane
    //    constraints on `v`. First run exact linear-time O(|BDD|) restriction
    //    by `Atom::Phi` constraints, then fall back to `meet_seen` with
    //    `header_reach` if needed.
    let mut meets = crate::structure::Meets::default();
    for (v, u) in explicit_uses {
        let load_cond = make_load_cond(st, u);
        if load_cond.is_empty() {
            return false;
        }
        let phi_conds = valid_phi_conds.get(&v).map(Vec::as_slice).unwrap_or(&[]);
        if !phi_conds.is_empty() {
            let mut fixed: HashMap<crate::structure::Atom, bool> =
                HashMap::with_capacity(phi_conds.len());
            let mut contradiction = false;
            for &(atom, _, expected) in phi_conds {
                if let Some(&prev) = fixed.get(&atom)
                    && prev != expected
                {
                    contradiction = true;
                    break;
                }
                fixed.insert(atom, expected);
            }
            if contradiction
                || load_cond
                    .iter()
                    .any(|&(b, want)| !st.bools.sat_under_atoms(b, want, &fixed))
            {
                continue;
            }
        }
        if has_header_reach.get(&v).copied().unwrap_or(false) {
            let mut cond = load_cond;
            for &(_, mb, expected) in phi_conds {
                cond.push((mb, expected));
            }
            cond.push((header_reach, true));
            if !st.bools.meet_seen(&cond, &mut meets) {
                continue;
            }
        }
        return false;
    }
    true
}

