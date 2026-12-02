//! BVH traversal loop structure, TLAS, leaf, and instance block detection.

use super::*;

pub(super) struct SurvivingMeta {
    pub(super) tlas_shr8_lo_vals: HashSet<Value>,
    pub(super) tlas_lo_vals: HashSet<Value>,
    pub(super) committed_inst_vals: HashSet<Value>,
    pub(super) committed_tri_vals: HashSet<Value>,
}

pub(super) struct LoopCandidate {
    pub(super) is_bvh32: bool,
    pub(super) bvh_site: Site,
    pub(super) header: usize,
    pub(super) latch: usize,
    pub(super) exit: usize,
    pub(super) loop_blocks: HashSet<usize>,
    pub(super) entry_preds: Vec<usize>,
    pub(super) origin_vals: [Value; 3],
    pub(super) dir_vals: [Value; 3],
    pub(super) tmax_val: Value,
    pub(super) tmax_phi: Option<Value>,
    pub(super) active_mask: Option<Value>,
    pub(super) tlas_info: TlasInfo,
    pub(super) inst_block_info: InstanceBlockInfo,
    pub(super) tri_info: TriHitInfo,
    pub(super) const_ray_flags: u32,
    pub(super) tlas_root_load: Option<Site>,
    pub(super) bvh32_preloop_regs: Vec<Value>,
    pub(super) bvh32_preloop_dead: Vec<Site>,
}

pub(super) struct FinalizedCandidate {
    pub(super) live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
    pub(super) accumulators: Vec<Accumulator>,
    pub(super) attr_loads: Vec<(Site, AttrLoad)>,
    pub(super) dead_sites: Vec<(Site, u32)>,
    pub(super) committed_inst_vals: HashSet<Value>,
    pub(super) committed_tri_vals: HashSet<Value>,
}

/// Steps 1..7: Structurally analyzes a single Template A (`image_bvh64_intersect_ray`)
/// traversal loop without touching live-outs yet.
pub(super) fn analyze_bvh64_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_site: Site,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Find innermost natural loop containing `bvh_site.0`.
    let (header, loop_blocks) = ir
        .innermost_loop_containing(bvh_site.0)
        .ok_or_else(|| "not inside a natural loop".to_owned())?;
    if loop_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    // Verify no second `image_bvh*_intersect_ray` inside this same loop.
    let bvh_count = loop_blocks
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count();
    if bvh_count != 1 {
        return Err(format!("loop contains {bvh_count} image_bvh instructions"));
    }

    // 2. Find loop entry preds and single exit edge `(latch -> exit)` in `st.exits`.
    let entry_preds: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|q| !loop_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &loop_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !loop_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !loop_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !loop_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside BVH loop"));
            }
            _ => {}
        }
    }
    if exit_edges.len() != 1 {
        return Err(format!("expected 1 loop exit edge, found {exit_edges:?}"));
    }
    let (latch, exit) = exit_edges[0];
    // Verify `latch` branches both to `exit` and back inside `loop_blocks`
    // (GFX10 BVH loops branch to a 1-inst `s_and_b32/64 exec` back-edge block
    // that falls through to `header`!).
    let latch_succs = match st.exits[latch] {
        LaneExit::Branch { taken, not_taken, .. } => [taken, not_taken],
        _ => return Err("latch is not a conditional branch".to_owned()),
    };
    if !latch_succs.iter().any(|s| loop_blocks.contains(s)) {
        return Err("exit latch does not stay in loop".to_owned());
    }

    // 3. Extract `image_bvh64_intersect_ray` operands & results.
    let bvh_inst = ir.inst(bvh_site);
    let Fields::Image { data, addr, .. } = &bvh_inst.fields else {
        return Err("not an image instruction".to_owned());
    };
    let mut addr_regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if addr_regs.len() != 12 {
        return Err(format!("expected 12 addr VGPRs, got {}", addr_regs.len()));
    }
    let Operand::Vector { reg: bvh_dst_reg, .. } = *data else {
        return Err("bvh result is not vector".to_owned());
    };
    let bvh_addr: Vec<Value> = addr_regs
        .iter()
        .map(|&r| bvh_inst.read(Reg::V(r)).ok_or_else(|| format!("missing v{r} read")))
        .collect::<Result<_, _>>()?;
    let bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| bvh_inst.write(Reg::V(bvh_dst_reg + k)).ok_or("missing bvh dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // Trace `tmax`, `origin`, `dir` back to `header` PHIs (or pre-loop invariants).
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(bvh_addr[2], header, &loop_blocks)
        .ok_or_else(|| "cannot trace tmax to header PHI".to_owned())?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(bvh_addr[3 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace origin[{c}] to header PHI"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(bvh_addr[6 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace dir[{c}] to header PHI"))?
            .0;
    }

    // 4. Trace TLAS table descriptor `(table_root_slot, table_dword)` & `(s_tlas_lo, s_tlas_hi)`.
    let tlas_info = trace_tlas_source(parts, ir, bvh_addr[0], header, &loop_blocks)?;

    // 5. Find leaf/instance-fetch block (`global_load_dwordx4` right after `bvh_inst`)
    //    to identify `v_inst48`, `cur_inst`, `cur_tri`.
    let leaf_info = find_leaf_fetch_info(ir, bvh_site, header, &loop_blocks)?;

    // 6. Find instance block (`kind == 6`): extract `instance_mask` & `cull/opacity flags`.
    let inst_block_info = find_instance_block_info(ir, &leaf_info, &loop_blocks)?;

    // 7. Find triangle-hit block (`v_rcp_f32` of `bvh_res[1]`): extract `tmin`,
    //    `accept_first_hit`, committed hit PHIs, and optional non-opaque `Callback`.
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        header,
        latch,
        &loop_blocks,
        bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: false,
        bvh_site,
        header,
        latch,
        exit,
        loop_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask: None,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load: None,
        bvh32_preloop_regs: Vec::new(),
        bvh32_preloop_dead: Vec::new(),
    })
}

/// Steps 1..7 for Template B (`image_bvh_intersect_ray`): wave-shared outer TLAS
/// loop (`outer_header`, `outer_blocks`) wrapping a per-lane inner BLAS loop
/// (`inner_header`, `inner_blocks`).
pub(super) fn analyze_bvh32_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    outer_bvh: Site,
    outer_header: usize,
    outer_blocks: HashSet<usize>,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Verify no overlap with previously claimed loops and find the unique
    //    inner `image_bvh_intersect_ray` loop nested strictly inside `outer_blocks`.
    if outer_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let mut inner_bvh_opt = None;
    for &b in &outer_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "image_bvh_intersect_ray" && (b, i) != outer_bvh {
                inner_bvh_opt = Some((b, i));
            }
        }
    }
    let inner_bvh = inner_bvh_opt.ok_or("cannot find inner image_bvh_intersect_ray")?;
    let (_inner_header, inner_blocks) = ir
        .innermost_loop_containing(inner_bvh.0)
        .ok_or("inner image_bvh_intersect_ray not inside a natural loop")?;
    if !inner_blocks.is_subset(&outer_blocks) || inner_blocks.len() >= outer_blocks.len() {
        return Err("inner bvh32 loop is not strictly nested inside outer loop".to_owned());
    }

    // 2. Entry preds and single exit target block (Template B loops may have 1..3
    //    exit latches — box-node exit & post-BLAS pop-stack exits — often via
    //    1-instruction `s_branch label_exit` trampoline blocks, all jumping to
    //    the SAME single `exit` block!).
    let mut outer_blocks = outer_blocks;
    loop {
        let mut to_add = Vec::new();
        for &b in &outer_blocks {
            let succs: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                _ => vec![],
            };
            for t in succs {
                if outer_blocks.contains(&t) || claimed_blocks.contains(&t) {
                    continue;
                }
                if let LaneExit::Jump(next) = st.exits[t]
                    && next != t
                    && !outer_blocks.contains(&next)
                    && p.blocks[t].preds.iter().all(|pr| outer_blocks.contains(pr))
                    && p.blocks[t]
                        .insts
                        .iter()
                        .all(|inst| matches!(inst.name(), "s_branch" | "s_nop"))
                {
                    to_add.push(t);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for t in to_add {
            outer_blocks.insert(t);
        }
    }

    let entry_preds: Vec<usize> = p.blocks[outer_header]
        .preds
        .iter()
        .copied()
        .filter(|q| !outer_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside outer loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &outer_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !outer_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !outer_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !outer_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside bvh32 loop"));
            }
            _ => {}
        }
    }
    if exit_edges.is_empty() {
        return Err("outer bvh32 loop has no exit edge".to_owned());
    }
    let exit = exit_edges[0].1;
    if !exit_edges.iter().all(|&(_, t)| t == exit) {
        return Err(format!("outer bvh32 loop exits to multiple targets: {exit_edges:?}"));
    }
    // Prefer the exit latch with highest RPO (the post-BLAS pop-stack exit latch).
    let latch = exit_edges
        .iter()
        .map(|&(b, _)| b)
        .max_by_key(|&b| ir.rpo[b])
        .unwrap();

    // 3. Extract outer (11 addr VGPRs + 4 rsrc SGPRs) and inner `image_bvh_intersect_ray` operands.
    let outer_inst = ir.inst(outer_bvh);
    let Fields::Image { addr: outer_addr_ops, rsrc: outer_rsrc, .. } = &outer_inst.fields else {
        return Err("outer bvh32 not an image instruction".to_owned());
    };
    let mut outer_addr_regs = Vec::new();
    for a in outer_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            outer_addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if outer_addr_regs.len() != 11 {
        return Err(format!("expected 11 outer bvh32 addr VGPRs, got {}", outer_addr_regs.len()));
    }
    let outer_addr: Vec<Value> = outer_addr_regs
        .iter()
        .map(|&r| outer_inst.read(Reg::V(r)).ok_or_else(|| format!("missing outer v{r} read")))
        .collect::<Result<_, _>>()?;
    let outer_rsrc_lo = read_op_word(outer_inst, outer_rsrc, 0)
        .ok_or("missing outer bvh32 rsrc word 0")?;

    let inner_inst = ir.inst(inner_bvh);
    let Fields::Image { data: inner_data, addr: inner_addr_ops, .. } = &inner_inst.fields else {
        return Err("inner bvh32 not an image instruction".to_owned());
    };
    let Operand::Vector { reg: inner_dst_reg, .. } = *inner_data else {
        return Err("inner bvh32 result is not vector".to_owned());
    };
    let inner_bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| inner_inst.write(Reg::V(inner_dst_reg + k)).ok_or("missing inner bvh32 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();
    let mut inner_addr_regs = Vec::new();
    for a in inner_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            inner_addr_regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if inner_addr_regs.len() != 11 {
        return Err(format!("expected 11 inner bvh32 addr VGPRs, got {}", inner_addr_regs.len()));
    }
    let inner_v_node = inner_inst
        .read(Reg::V(inner_addr_regs[0]))
        .ok_or("missing inner v_node read")?;

    // Trace `tmax`, `origin`, `dir` from outer `image_bvh_intersect_ray`!
    // Layout: `[v_node, v_tmax, orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, inv_dx, inv_dy, inv_dz]`.
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(outer_addr[1], outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 tmax")?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(outer_addr[2 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 origin[{c}]"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(outer_addr[5 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 dir[{c}]"))?
            .0;
    }

    // Extract scalar `cur_inst` (`s_node` feeding `v_mov_b32 v_node, s_node` -> `outer_addr[0]`)!
    let s_node_raw = ir.strip_mov(outer_addr[0]);
    let s_node_phi = ir
        .trace_to_header_phi(s_node_raw, outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 s_node to outer_header PHI")?;

    // Find per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`) in `outer_header`!
    let (active_mask, mut bvh32_preloop_regs) =
        find_bvh32_active_mask_and_preloop(ir, st, outer_header, &outer_blocks);

    // 4. Trace TLAS source & pre-loop `s_load_dword s_root, [TLAS + 48]`!
    let (tlas_info, tlas_root_load) =
        trace_tlas_source_bvh32(parts, ir, outer_rsrc_lo, s_node_phi, outer_header, &outer_blocks)?;

    // Also record pre-loop `v_writelane_b32 v_stack, 0, 12/13/14` stack VGPR (and its chain
    // of `v_writelane_b32` sites feeding only `outer_blocks`) for dead pre-loop cleanup AND
    // cross-query liveness pruning!
    let mut bvh32_preloop_dead: Vec<Site> = Vec::new();
    let mut wl_seen: HashSet<Site> = HashSet::new();
    for phi in &p.blocks[outer_header].phis {
        if matches!(phi.reg, Reg::V(_))
            && let Some(ev) = ir.header_phi_entry_val(phi.value, &outer_blocks)
        {
            bvh32_preloop_regs.push(ev);
            let mut wl_work = vec![ev];
            while let Some(v) = wl_work.pop() {
                if let Some(&s) = ir.def_inst.get(&v)
                    && !outer_blocks.contains(&s.0)
                    && ir.inst(s).name() == "v_writelane_b32"
                    && wl_seen.insert(s)
                {
                    let only_chain = ir.inst_uses.get(&v).is_none_or(|us| {
                        us.iter().all(|&u| {
                            outer_blocks.contains(&u.0)
                                || wl_seen.contains(&u)
                                || ir.inst(u).name() == "v_writelane_b32"
                        })
                    }) && ir.phi_uses.get(&v).is_none_or(|ps| {
                        ps.iter().all(|&(pb, _)| outer_blocks.contains(&pb))
                    });
                    if only_chain {
                        bvh32_preloop_dead.push(s);
                        for &(_, rv) in &ir.inst(s).reads {
                            wl_work.push(rv);
                        }
                    }
                }
            }
        }
    }

    // 5. Collect outer instance `dw0_vals`, scalar `cur_inst_vals`, and inner `cur_tri_vals`!
    let leaf_info = find_leaf_fetch_info_bvh32(
        ir,
        inner_bvh,
        inner_v_node,
        s_node_phi,
        outer_header,
        &outer_blocks,
        &inner_blocks,
    )?;

    // 6. Extract scalar instance mask (in `outer_blocks \ inner_blocks`) & `v_bfi_b32 ..., 60, ...` flags!
    let inst_block_info = find_instance_block_info_bvh32(ir, &leaf_info, &outer_blocks, &inner_blocks)?;

    // 7. Find triangle-hit block & optional non-opaque callback inside `inner_blocks`
    //    (tracing PHIs all the way back to `outer_header`!).
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        outer_header,
        latch,
        &outer_blocks,
        inner_bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: true,
        bvh_site: outer_bvh,
        header: outer_header,
        latch,
        exit,
        loop_blocks: outer_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load,
        bvh32_preloop_regs,
        bvh32_preloop_dead,
    })
}

/// Steps 8..10: Verifies live-outs, attribute loads, and dead pre-loop setup
/// for `cand`, ignoring `other_skipped` (non-callback blocks of other active
/// candidates) and `other_dead_sites` (their dead pre-loop stack-init chains)
/// while still seeding `other_seeds` (their lifted entry inputs).
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_candidate(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    cand: &LoopCandidate,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    all_global_loads: &[Site],
    meets: &mut crate::structure::Meets,
) -> Result<FinalizedCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 8. Identify EVERY genuinely live-out SSA value defined in `loop_blocks` and
    //    used outside `loop_blocks`, and verify every single one is accounted for!
    let (live_outs, accumulators, committed_inst_vals, committed_tri_vals) = classify_live_outs(
        ir,
        st,
        cand.header,
        cand.latch,
        cand.exit,
        &cand.loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        cand.tmax_phi,
        &cand.tri_info,
        meets,
    )?;

    // 9. Identify ALL `global_load_dword*` attribute loads (both candidate loads
    //    inside `callback` and committed loads outside `loop_blocks`), and verify
    //    there are ZERO unrecognized BVH memory loads (e.g. vertex position fetch
    //    `0x43312210`)!
    let mut attr_loads = Vec::new();
    let mut dead_sites_raw = Vec::new();

    // 9a. Candidate attribute loads inside callback (if any).
    if let Some(cb) = &cand.tri_info.callback {
        let cb_sites = callback_sites(p, cb);
        let cb_blocks: HashSet<usize> = cb_sites.iter().map(|&(b, _)| b).collect();
        let cand_inst_set: HashSet<Value> = cb.cand_insts.iter().copied().collect();
        let cand_tri_set: HashSet<Value> = cb.cand_tris.iter().copied().collect();
        find_attr_loads(
            ir,
            st,
            &cb_sites,
            &cb_blocks,
            &cand.tlas_info,
            &cand_inst_set,
            &cand_tri_set,
            true,
            &mut attr_loads,
            &mut dead_sites_raw,
            meets,
        )?;
    }

    // 9b. Committed attribute loads outside `loop_blocks` (ignoring other skipped loops).
    if !committed_inst_vals.is_empty() {
        let post_blocks: HashSet<usize> = (0..p.blocks.len())
            .filter(|b| !cand.loop_blocks.contains(b) && !other_skipped.contains(b))
            .collect();
        let post_loads: Vec<Site> = all_global_loads
            .iter()
            .copied()
            .filter(|&(b, _)| post_blocks.contains(&b))
            .collect();
        find_attr_loads(
            ir,
            st,
            &post_loads,
            &post_blocks,
            &cand.tlas_info,
            &committed_inst_vals,
            &committed_tri_vals,
            false,
            &mut attr_loads,
            &mut dead_sites_raw,
            meets,
        )?;
    }

    // 10. Find dead pre-loop setup instructions (TLAS+48 root load, LDS stack init `ds_write_b32` + `v_mbcnt`).
    if !cand.is_bvh32 {
        collect_dead_preloop_sites(ir, &cand.tlas_info, cand.header, &cand.loop_blocks, &mut dead_sites_raw);
    }

    let dead_sites = dead_sites_raw.into_iter().map(|s| (s, 0u32)).collect();
    Ok(FinalizedCandidate {
        live_outs,
        accumulators,
        attr_loads,
        dead_sites,
        committed_inst_vals,
        committed_tri_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 4: TLAS Source Tracing
// ---------------------------------------------------------------------------

pub(super) enum TlasKind {
    Table((u8, u32)),
    Heap { const_off: u32, dynamic: Option<Value> },
}

pub(super) struct TlasInfo {
    pub(super) kind: TlasKind,
    pub(super) load_site: Site,
    /// Masked TLAS VA low (`s_and_b32 ..., d0, 0xffffff00`).
    pub(super) tlas_lo_vals: HashSet<Value>,
    /// Shifted TLAS base low (`s_lshr_b64 ..., [d0:d1], 8`) and its direct
    /// non-PHI register copies (used to identify cross-query merge PHIs).
    pub(super) tlas_shr8_lo_vals: HashSet<Value>,
}

pub(super) fn trace_tlas_source(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_ptr_lo: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    // `bvh_ptr_lo` is `v_add_co_u32(v_lshlrev_b64(cur_base, 5), cur_node)`.
    let add_site = *ir
        .def_inst
        .get(&bvh_ptr_lo)
        .ok_or("bvh ptr_lo has no def inst")?;
    let add_inst = ir.inst(add_site);
    let Fields::Valu(add_v) = &add_inst.fields else {
        return Err("bvh ptr_lo def is not VALU".to_owned());
    };
    let mut cur_base_val = None;
    for op in &add_v.src {
        if let Some(sv) = read_op(add_inst, op)
            && let Some(&shl_site) = ir.def_inst.get(&sv)
        {
            let shl_inst = ir.inst(shl_site);
            if shl_inst.name() == "v_lshlrev_b64"
                && let Fields::Valu(shl_v) = &shl_inst.fields
                && shl_v.src.len() >= 2
                && const_u32(&shl_v.src[0]) == Some(5)
            {
                cur_base_val = read_op_word(shl_inst, &shl_v.src[1], 0);
            }
        }
    }
    let cur_base_val = cur_base_val.ok_or("cannot find v_lshlrev_b64(..., 5) feeding bvh ptr")?;
    let base_phi = ir
        .trace_to_header_phi(cur_base_val, header, loop_blocks)
        .ok_or("cannot trace cur_base to header PHI")?;
    let entry_base = ir
        .header_phi_entry_val(base_phi, loop_blocks)
        .ok_or("cur_base PHI has no entry value")?;
    let tlas_base_lo = ir.strip_mov(entry_base);

    // `tlas_base_lo` comes from `s_lshr_b64 s[base_lo:base_hi], s[d0:d1], 8`.
    let shr_site = *ir
        .def_inst
        .get(&tlas_base_lo)
        .ok_or("tlas_base_lo has no def")?;
    trace_tlas_from_shr(parts, ir, shr_site)
}

/// Traces a Template B outer `image_bvh_intersect_ray`'s `rsrc[0]` (`tlas_base_lo`)
/// back through copies, `v_readlane_b32`/`v_readfirstlane_b32`, and `outer_header`
/// PHIs to `s_lshr_b64`, and also locates the pre-loop `s_load_dword [TLAS+48]`
/// feeding `s_node_phi`.
pub(super) fn trace_tlas_source_bvh32(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    rsrc_lo: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> Result<(TlasInfo, Option<Site>), String> {
    let mut cur = rsrc_lo;
    let mut visited = HashSet::new();
    let mut shr_site = None;
    for _ in 0..32 {
        if !visited.insert(cur) {
            break;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&cur) {
            if pb == outer_header {
                if let Some(ev) = ir.header_phi_entry_val(cur, outer_blocks) {
                    cur = ev;
                    continue;
                }
                break;
            }
            let blk = &ir.p.blocks[pb];
            if let Some(&arg) = blk
                .preds
                .iter()
                .zip(&blk.phis[pi].args)
                .find(|&(&pr, _)| ir.rpo[pr] < ir.rpo[pb])
                .map(|(_, a)| a)
            {
                cur = arg;
                continue;
            }
            break;
        }
        let Some(&site) = ir.def_inst.get(&cur) else {
            break;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("s_lshr_b64", _) => {
                shr_site = Some(site);
                break;
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(n) = read_op(inst, &src[0]) {
                    cur = n;
                    continue;
                }
            }
            ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                if !val.src.is_empty() =>
            {
                if let Some(n) = read_op(inst, &val.src[0]) {
                    cur = n;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    let shr_site = shr_site.ok_or("cannot trace bvh32 rsrc[0] back to s_lshr_b64")?;
    let tlas_info = trace_tlas_from_shr(parts, ir, shr_site)?;

    // Locate the pre-loop `s_load_dword s_root, [TLAS + 48]` feeding `s_node_phi`!
    let mut tlas_root_load = None;
    if let Some(entry_node) = ir.header_phi_entry_val(s_node_phi, outer_blocks) {
        let entry_node = ir.strip_mov(entry_node);
        if let Some(&ls) = ir.def_inst.get(&entry_node)
            && !outer_blocks.contains(&ls.0)
            && ir.inst(ls).name() == "s_load_dword"
        {
            // Verify every use of `entry_node` outside `outer_blocks` is ONLY `s_cmp_*` against 0!
            let safe = ir.inst_uses.get(&entry_node).is_none_or(|us| {
                us.iter().all(|&u| {
                    if outer_blocks.contains(&u.0) {
                        return true;
                    }
                    let ui = ir.inst(u);
                    matches!(ui.name(), "s_cmp_gt_i32" | "s_cmp_lt_i32" | "s_cmp_le_i32" | "s_cmp_ge_i32")
                        && matches!(&ui.fields, Fields::Sop { src, .. } if src.iter().any(|o| const_u32(o) == Some(0)))
                })
            });
            if safe {
                tlas_root_load = Some(ls);
            }
        }
    }

    Ok((tlas_info, tlas_root_load))
}

pub(super) fn trace_tlas_from_shr(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    shr_site: Site,
) -> Result<TlasInfo, String> {
    let shr_inst = ir.inst(shr_site);
    if shr_inst.name() != "s_lshr_b64" {
        return Err(format!("expected s_lshr_b64 for tlas_base, got {}", shr_inst.name()));
    }
    let Fields::Sop { src, dst, .. } = &shr_inst.fields else {
        return Err("s_lshr_b64 not Sop".to_owned());
    };
    let d0_raw = read_op_word(shr_inst, &src[0], 0).ok_or("missing s_lshr_b64 src lo")?;
    let d0 = ir.strip_mov(d0_raw);

    // `d0` is dword 0 of `s_load_dwordx4` (or `s_load_dwordx2`).
    let load_site = *ir.def_inst.get(&d0).ok_or("tlas d0 has no def")?;
    let load_inst = ir.inst(load_site);
    if !load_inst.name().starts_with("s_load_dword") {
        return Err(format!("expected s_load_dword* for TLAS descriptor, got {}", load_inst.name()));
    }
    let addr = parts
        .res
        .scalar
        .iter()
        .find(|&&(s, _)| s == load_site)
        .map(|&(_, a)| a)
        .ok_or("TLAS s_load not in res.scalar")?;
    let rp = parts
        .native
        .layout
        .get(addr.param)
        .copied()
        .ok_or("TLAS address param out of range")?;
    let kind = if rp.root == RootType::Table && addr.dynamic.is_none() && addr.offset.is_multiple_of(4) {
        TlasKind::Table((rp.slot, addr.offset / 4))
    } else if rp.root == RootType::ResourceHeap {
        TlasKind::Heap {
            const_off: addr.offset,
            dynamic: addr.dynamic,
        }
    } else {
        return Err(format!(
            "TLAS load not a supported table/heap source: root={:?} off={} dyn={:?}",
            rp.root, addr.offset, addr.dynamic
        ));
    };

    // Collect `d0` of `load_inst` and its masked VA forms:
    //  (1) `s_and_b32 ..., d0_copy, 0xffffff00`
    //  (2) `s_lshl_b64 ..., [base_lo_copy, _], 8` (Template B!)
    let Fields::Smem { data: Some(Operand::Scalar { code: ld_reg, dwords: ld_dw }), .. } =
        load_inst.fields
    else {
        return Err("TLAS s_load has non-scalar data".to_owned());
    };
    if ld_dw < 2 {
        return Err("TLAS s_load < 2 dwords".to_owned());
    }
    let ld_d0 = load_inst.write(Reg::S(ld_reg)).ok_or("missing ld_d0")?;

    let mut tlas_lo_vals = HashSet::new();
    let mut d0_copies = vec![ld_d0];
    let mut idx = 0;
    while idx < d0_copies.len() {
        let v = d0_copies[idx];
        idx += 1;
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_mov_b32"
                    && let Some(w) = primary_write(ui)
                    && !d0_copies.contains(&w)
                {
                    d0_copies.push(w);
                }
            }
        }
    }
    for &v in &d0_copies {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_and_b32"
                    && let Fields::Sop { src, .. } = &ui.fields
                    && src.iter().any(|o| const_u32(o) == Some(0xffff_ff00))
                    && let Some(w) = primary_write(ui)
                {
                    tlas_lo_vals.insert(w);
                }
            }
        }
    }

    // Also collect `s_lshl_b64 ..., [base_lo_copy, _], 8` from `shr_site` dst0,
    // and track direct non-PHI copies of `base_lo0` (`tlas_shr8_lo_vals`) for
    // cross-query Near+Far merge detection!
    let mut tlas_shr8_lo_vals = HashSet::new();
    if let Some(Operand::Scalar { code: shr_dst_reg, .. }) = *dst
        && let Some(base_lo0) = shr_inst.write(Reg::S(shr_dst_reg))
    {
        // Direct non-PHI copy closure for `tlas_shr8_lo_vals`.
        let mut shr_work = vec![base_lo0];
        tlas_shr8_lo_vals.insert(base_lo0);
        while let Some(bv) = shr_work.pop() {
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && ui.reads.iter().any(|&(r, rv)| rv == bv && is_explicit_read(ui, r))
                        && let Some(w) = primary_write(ui)
                        && tlas_shr8_lo_vals.insert(w)
                    {
                        shr_work.push(w);
                    }
                }
            }
        }

        let mut base_copies = vec![base_lo0];
        let mut seen_base = HashSet::from([base_lo0]);
        let mut bi = 0;
        while bi < base_copies.len() {
            let bv = base_copies[bi];
            bi += 1;
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && let Some(w) = primary_write(ui)
                        && seen_base.insert(w)
                    {
                        base_copies.push(w);
                    } else if ui.name() == "s_lshl_b64"
                        && let Fields::Sop { src: shl_src, dst: Some(Operand::Scalar { code: shl_dst, .. }), .. } = &ui.fields
                        && shl_src.len() >= 2
                        && const_u32(&shl_src[1]) == Some(8)
                        && read_op_word(ui, &shl_src[0], 0) == Some(bv)
                        && let Some(w) = ui.write(Reg::S(*shl_dst))
                    {
                        tlas_lo_vals.insert(w);
                    }
                }
            }
            if let Some(puses) = ir.phi_uses.get(&bv) {
                for &(pb, pi) in puses {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if seen_base.insert(pv) {
                        base_copies.push(pv);
                    }
                }
            }
        }
    }

    let mut work: Vec<Value> = tlas_lo_vals.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                    && let Some(w) = primary_write(ui)
                    && tlas_lo_vals.insert(w)
                {
                    work.push(w);
                }
            }
        }
    }

    Ok(TlasInfo {
        kind,
        load_site,
        tlas_lo_vals,
        tlas_shr8_lo_vals,
    })
}

/// Finds the Template B per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`)
/// in `outer_header` and returns `(Some(s_active_entry_mask_val), preloop_regs_to_clean)`.
pub(super) fn find_bvh32_active_mask_and_preloop(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> (Option<Value>, Vec<Value>) {
    let mut preloop_regs = Vec::new();
    let blk = &ir.p.blocks[outer_header];
    let mut lane_bit_vals: HashSet<Value> = HashSet::new();
    for inst in &blk.insts {
        if inst.name() == "v_lshlrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[1]) == Some(1)
            && let Some(w) = primary_write(inst)
        {
            lane_bit_vals.insert(w);
            if let Some(mb) = read_op(inst, &v.src[0]) {
                preloop_regs.push(mb);
            }
        }
    }
    for inst in &blk.insts {
        if inst.name() == "v_and_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            let s_act = if b.is_some_and(|x| lane_bit_vals.contains(&x)) {
                a
            } else if a.is_some_and(|x| lane_bit_vals.contains(&x)) {
                b
            } else {
                continue;
            };
            if let Some(sa) = s_act
                && let Some(sa_phi) = ir.trace_to_header_phi(sa, outer_header, outer_blocks)
                && let Some(entry_act) = ir.header_phi_entry_val(sa_phi, outer_blocks)
            {
                let m = if st.masks.contains_key(&entry_act) {
                    Some(entry_act)
                } else {
                    let s = ir.strip_mov(entry_act);
                    st.masks.contains_key(&s).then_some(s)
                };
                if m.is_some() {
                    return (m, preloop_regs);
                }
            }
        }
    }
    (None, preloop_regs)
}

// ---------------------------------------------------------------------------
// Step 5: Leaf / Instance Fetch Block
// ---------------------------------------------------------------------------

pub(super) struct LeafFetchInfo {
    /// `inst_dwords[0]` plus any forward PHIs/copies inside `loop_blocks` (not crossing `header`).
    pub(super) dw0_vals: HashSet<Value>,
    /// `cur_inst` VGPR/SGPR plus forward PHIs/copies inside `loop_blocks`.
    pub(super) cur_inst_vals: HashSet<Value>,
    /// `cur_tri` VGPR written when `kind != 6` plus forward PHIs/copies inside `loop_blocks`.
    pub(super) cur_tri_vals: HashSet<Value>,
    /// Triangle dword 12 (`tri_dw12`, loaded via `global_load_dword [tri+48]`), if separate from `dw0_vals`.
    pub(super) tri_dw12_vals: HashSet<Value>,
}

/// Expands `root` forward through `v_mov_b32`, `s_mov_b32`, and PHIs inside `loop_blocks`
/// (stopping before `header` PHIs so we don't wrap around the back-edge).
pub(super) fn expand_forward_in_loop(
    ir: &IrIndex<'_>,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    let mut set = HashSet::from([root]);
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                let is_mov = match (ui.name(), &ui.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        read_op(ui, &val.src[0]) == Some(v)
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        read_op(ui, &src[0]) == Some(v)
                    }
                    _ => false,
                };
                if is_mov
                    && let Some(w) = primary_write(ui)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb != header && loop_blocks.contains(&pb) {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if set.insert(pv) {
                        work.push(pv);
                    }
                }
            }
        }
    }
    set
}

pub(super) fn find_leaf_fetch_info_bvh32(
    ir: &IrIndex<'_>,
    inner_bvh: Site,
    inner_v_node: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // 1. Collect outer instance `s_load_dwordx4` dword 0 values in `outer_blocks \ inner_blocks`
    //    (skipping the transform-matrix loads at offsets 0x40/0x50/0x60!).
    let mut dw0_vals = HashSet::new();
    for &b in outer_blocks {
        if inner_blocks.contains(&b) {
            continue;
        }
        for inst in &ir.p.blocks[b].insts {
            if inst.name() == "s_load_dwordx4"
                && let Fields::Smem { data: Some(Operand::Scalar { code, .. }), soffset, offset, .. } = &inst.fields
                && *offset == 0
                && const_u32(soffset) == Some(0)
                && let Some(d0) = inst.write(Reg::S(*code))
            {
                dw0_vals.extend(expand_forward_in_loop(ir, d0, outer_header, outer_blocks));
            }
        }
    }
    if dw0_vals.is_empty() {
        return Err("no outer s_load_dwordx4 instance fetch in bvh32 loop".to_owned());
    }

    // 2. Collect `cur_inst_vals` from scalar `s_node_phi`!
    let cur_inst_vals = expand_forward_in_loop(ir, s_node_phi, outer_header, outer_blocks);

    // 3. Inside `inner_blocks` (dominated by `inner_bvh.0`), find the `global_load_dword`
    //    fetching `[tri_node + 48]` and its companion `v_mov_b32 v_cur_tri, inner_v_node`!
    let mut cur_tri_val = None;
    let mut tri_dw12_val = None;
    for &b in inner_blocks {
        if !ir.dominates(inner_bvh.0, b) {
            continue;
        }
        let blk = &ir.p.blocks[b];
        let mut blk_has_tri_load = false;
        for inst in &blk.insts {
            if inst.name() == "global_load_dword"
                && let Fields::Flat { addr: Some(addr_op), .. } = &inst.fields
                && let Some(alo) = read_op_word(inst, addr_op, 0)
            {
                let (_, off) = strip_const_byte_offset(ir, alo, 0);
                if off == 48 {
                    blk_has_tri_load = true;
                    tri_dw12_val = primary_write(inst);
                }
            }
        }
        if blk_has_tri_load {
            for inst in &blk.insts {
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 1
                    && read_op(inst, &v.src[0]) == Some(inner_v_node)
                {
                    cur_tri_val = primary_write(inst);
                    break;
                }
            }
            if cur_tri_val.is_some() {
                break;
            }
        }
    }
    let cur_tri_val = cur_tri_val.ok_or("cannot find inner bvh32 cur_tri copy beside [tri+48] load")?;
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, outer_header, outer_blocks);
    let tri_dw12_vals = tri_dw12_val
        .map(|v| expand_forward_in_loop(ir, v, outer_header, outer_blocks))
        .unwrap_or_default();

    Ok(LeafFetchInfo {
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
        tri_dw12_vals,
    })
}

pub(super) fn find_leaf_fetch_info(
    ir: &IrIndex<'_>,
    bvh_site: Site,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // Inside `loop_blocks`, dominated by `bvh_site.0`, find the single
    // `global_load_dwordx4` that loads 4 dwords at `node_addr | 48`.
    let mut found = None;
    for &b in loop_blocks {
        if !ir.dominates(bvh_site.0, b) {
            continue;
        }
        let block = &ir.p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "global_load_dwordx4" {
                if found.is_some() {
                    return Err("multiple global_load_dwordx4 inside BVH loop".to_owned());
                }
                found = Some((b, i));
            }
        }
    }
    let load_site = found.ok_or("no global_load_dwordx4 leaf/instance fetch in BVH loop")?;
    let load_inst = ir.inst(load_site);
    let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = load_inst.fields else {
        return Err("leaf global_load_dwordx4 has non-vector dst".to_owned());
    };
    let inst_dwords: [Value; 4] = [0, 1, 2, 3]
        .map(|k| load_inst.write(Reg::V(reg + k)).ok_or("missing dwordx4 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // In the same block as `load_site`, find `v_cmp_eq_u32 is_inst, 6, v_kind`
    // and the two `v_cndmask_b32` writing `cur_inst` (when true) and `cur_tri` (when false)!
    let blk = &ir.p.blocks[load_site.0];
    let mut is_inst_mask = None;
    let mut cur_node_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_lshrrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[0]) == Some(3)
        {
            cur_node_val = read_op(inst, &v.src[1]);
        }
        if inst.name() == "v_cmp_eq_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6))
        {
            is_inst_mask = primary_write(inst);
        }
    }
    let is_inst_mask = is_inst_mask.ok_or("cannot find v_cmp_eq_u32(..., 6, kind) in leaf fetch block")?;
    let cur_node_val = cur_node_val.ok_or("cannot find cur_node in leaf fetch block")?;

    let mut cur_inst_val = None;
    let mut cur_tri_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && read_op(inst, &v.src[2]) == Some(is_inst_mask)
        {
            let s0 = read_op(inst, &v.src[0]);
            let s1 = read_op(inst, &v.src[1]);
            if s1 == Some(cur_node_val) {
                cur_inst_val = primary_write(inst);
            } else if s0 == Some(cur_node_val) {
                cur_tri_val = primary_write(inst);
            }
        }
    }
    let cur_inst_val = cur_inst_val.ok_or("cannot find cur_inst cndmask in leaf fetch block")?;
    let cur_tri_val = cur_tri_val.ok_or("cannot find cur_tri cndmask in leaf fetch block")?;
    let dw0_vals = expand_forward_in_loop(ir, inst_dwords[0], header, loop_blocks);
    let cur_inst_vals = expand_forward_in_loop(ir, cur_inst_val, header, loop_blocks);
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, header, loop_blocks);

    Ok(LeafFetchInfo {
        tri_dw12_vals: dw0_vals.clone(),
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 6: Instance Block (`kind == 6`): Mask & Cull/Opacity Flags
// ---------------------------------------------------------------------------

pub(super) struct InstanceBlockInfo {
    pub(super) mask: InstanceMask,
    /// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` / `CULL_FRONT` / `NONE`.
    pub(super) cull_flags: u32,
    /// `RAY_FLAG_FORCE_OPAQUE` / `FORCE_NON_OPAQUE` / `NONE`.
    pub(super) opacity_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` register passed directly to `TraceRayInline`.
    pub(super) dyn_ray_flags: Option<Value>,
    /// The `v_flags` value updated by `v_bfi_b32 ..., 60, ...` (or its final `v_bfi_b32 ..., 0xffffff80, ...`).
    pub(super) flags_bfi_val: Value,
}

pub(super) fn find_instance_block_info(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    loop_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    // 6a. Extract instance mask from uses of `leaf.inst_dwords[0]` (offset 48:
    //     bits[23:0]=InstanceID, bits[31:24]=InstanceMask) inside `loop_blocks`.
    //     NOTE: in the triangle block `inst_dwords[0]` is ALSO used as tri_dw12
    //     (`v_lshrrev_b32 ..., 7, inst_dw0` and `v_and_or_b32 ..., inst_dw0, 1, ...`),
    //     so filter specifically for mask tests on bits 24..31!
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !loop_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            match inst.name() {
                "v_lshrrev_b32" if v.src.len() >= 2 => {
                    if let Some(shift) = const_u32(&v.src[0])
                        && (24..=31).contains(&shift)
                        && read_op(inst, &v.src[1]) == Some(dw0)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (shift - 24)));
                        break 'mask_search;
                    }
                }
                "v_and_b32" if v.src.len() >= 2 => {
                    let other = if read_op(inst, &v.src[0]) == Some(dw0) {
                        &v.src[1]
                    } else if read_op(inst, &v.src[1]) == Some(dw0) {
                        &v.src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        // Dynamic mask: check if `sv = raw_mask << 24`!
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            let shifted = match (shl_inst.name(), &shl_inst.fields) {
                                ("s_lshl_b32", Fields::Sop { src, .. })
                                    if src.len() >= 2 && const_u32(&src[1]) == Some(24) =>
                                {
                                    read_op(shl_inst, &src[0])
                                }
                                ("v_lshlrev_b32", Fields::Valu(sv2))
                                    if sv2.src.len() >= 2 && const_u32(&sv2.src[0]) == Some(24) =>
                                {
                                    read_op(shl_inst, &sv2.src[1])
                                }
                                _ => None,
                            };
                            if let Some(raw) = shifted
                                && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| loop_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                "v_cmp_lt_u32" if v.src.len() >= 2 => {
                    // `K < dw0` where `K + 1 == 1 << N` (24 <= N <= 31), e.g. `0x00ffffff` -> 0xFF, `0x3fffffff` -> 0xC0!
                    if let Some(k) = const_u32(&v.src[0])
                        && read_op(inst, &v.src[1]) == Some(dw0)
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine instance mask in kind==6 block")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, loop_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Template B (`bvh32`) scalar instance mask extraction (in `outer_blocks \ inner_blocks`)
/// plus shared `v_bfi_b32(..., 60, ...)` cull & opacity extraction.
pub(super) fn find_instance_block_info_bvh32(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !outer_blocks.contains(&u.0) || inner_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            match inst.name() {
                "s_and_b32" if src.len() >= 2 => {
                    let other = if read_op(inst, &src[0]) == Some(dw0) {
                        &src[1]
                    } else if read_op(inst, &src[1]) == Some(dw0) {
                        &src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            if shl_inst.name() == "s_lshl_b32"
                                && let Fields::Sop { src: ss, .. } = &shl_inst.fields
                                && ss.len() >= 2
                                && const_u32(&ss[1]) == Some(24)
                                && let Some(raw) = read_op(shl_inst, &ss[0])
                                && !ir.def_block.get(&raw).is_some_and(|b| outer_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| outer_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                // `s_cmp_lt_i32 dw0, 0` / `s_cmp_ge_i32 dw0, 0` / `s_cmp_gt_i32 0, dw0` -> bit 31 (`0x80`)!
                "s_cmp_lt_i32" | "s_cmp_ge_i32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]) == Some(0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                "s_cmp_gt_i32" | "s_cmp_le_i32"
                    if src.len() >= 2
                        && const_u32(&src[0]) == Some(0)
                        && read_op(inst, &src[1]) == Some(dw0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                // `s_lshr_b32 dst, dw0, shift` where `shift in 24..=31` (e.g. `s_lshr_b32 s0, s0, 30; s_and_b32 s0, 1, s0`)!
                "s_lshr_b32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]).is_some_and(|s| (24..=31).contains(&s)) =>
                {
                    let shift = const_u32(&src[1]).unwrap();
                    let mut m = 1u32 << (shift - 24);
                    // Check if shifted value is masked by a multi-bit constant (e.g. `s_and_b32 ..., k`)!
                    if let Some(w) = primary_write(inst)
                        && let Some(wuses) = ir.inst_uses.get(&w)
                    {
                        for &wu in wuses {
                            let wui = ir.inst(wu);
                            if wui.name() == "s_and_b32"
                                && let Fields::Sop { src: ws, .. } = &wui.fields
                                && ws.len() >= 2
                                && let Some(k) = const_u32(&ws[0]).or_else(|| const_u32(&ws[1]))
                            {
                                m = (k << (shift - 24)) & 0xff;
                                break;
                            }
                        }
                    }
                    if m != 0 {
                        mask = Some(InstanceMask::Const(m as u8));
                        break 'mask_search;
                    }
                }
                "s_bfe_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(imm) = const_u32(&src[1]) {
                        let off = imm & 0x1f;
                        let width = (imm >> 16) & 0x7f;
                        if off >= 24 && (1..=8).contains(&width) {
                            let m = (((1u32 << width) - 1) << (off - 24)) & 0xff;
                            if m != 0 {
                                mask = Some(InstanceMask::Const(m as u8));
                                break 'mask_search;
                            }
                        }
                    }
                }
                "s_bitcmp1_b32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(bit) = const_u32(&src[1])
                        && (24..=31).contains(&bit)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (bit - 24)));
                        break 'mask_search;
                    }
                }
                "s_cmp_lt_u32" if src.len() >= 2 && read_op(inst, &src[1]) == Some(dw0) => {
                    let k_opt = const_u32(&src[0])
                        .or_else(|| read_op(inst, &src[0]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                "s_cmp_gt_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    let k_opt = const_u32(&src[1])
                        .or_else(|| read_op(inst, &src[1]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine scalar instance mask in bvh32 outer loop")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, outer_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Shared Step 6b: extracts cull & opacity flags (plus optional dynamic `RayFlags`)
/// from `v_bfi_b32 ..., 60, ...`.
pub(super) fn extract_cull_opacity_from_bfi60(
    ir: &IrIndex<'_>,
    loop_blocks: &HashSet<usize>,
) -> Result<(u32, u32, Option<Value>, Value), String> {
    let mut bfi_site = None;
    for &b in loop_blocks {
        for (i, inst) in ir.p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && const_u32(&v.src[0]) == Some(60)
            {
                bfi_site = Some((b, i));
                break;
            }
        }
    }
    let bfi_site = bfi_site.ok_or("cannot find v_bfi_b32(..., 60, ...) in instance block")?;
    let bfi_inst = ir.inst(bfi_site);
    let Fields::Valu(bfi_v) = &bfi_inst.fields else {
        unreachable!()
    };
    let flags_bfi_val = primary_write(bfi_inst).ok_or("missing bfi dst")?;
    let shl2_val = read_op(bfi_inst, &bfi_v.src[1]).ok_or("missing bfi src1")?;
    let shl2_site = *ir.def_inst.get(&shl2_val).ok_or("no def for bfi src1")?;
    let shl2_inst = ir.inst(shl2_site);
    if shl2_inst.name() != "v_lshlrev_b32" {
        return Err(format!("expected v_lshlrev_b32 feeding bfi 60, got {}", shl2_inst.name()));
    }
    let Fields::Valu(shl2_v) = &shl2_inst.fields else {
        unreachable!()
    };
    let packed_val = read_op(shl2_inst, &shl2_v.src[1]).ok_or("missing shl2 src1")?;
    let packed_site = *ir.def_inst.get(&packed_val).ok_or("no def for packed flags")?;
    let packed_inst = ir.inst(packed_site);

    // `packed_inst` is `v_and_or_b32 dst, cull_val, 3, opacity_op`
    // OR `v_or_b32 dst, opacity_op, v_and_b32(3, cull_val)`.
    let (cull_val, opacity_op) = match (packed_inst.name(), &packed_inst.fields) {
        ("v_and_or_b32", Fields::Valu(v)) if v.src.len() >= 3 && const_u32(&v.src[1]) == Some(3) => {
            (read_op(packed_inst, &v.src[0]).ok_or("missing and_or src0")?, v.src[2])
        }
        ("v_or_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
            // Find which arm is `v_and_b32(..., 3, cull_val)`.
            let mut found = None;
            for (a, b) in [(0, 1), (1, 0)] {
                if let Some(av) = read_op(packed_inst, &v.src[a])
                    && let Some(&and_site) = ir.def_inst.get(&av)
                    && ir.inst(and_site).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(and_site).fields
                    && av2.src.len() >= 2
                {
                    if const_u32(&av2.src[0]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[1])
                    {
                        found = Some((cv, v.src[b]));
                    } else if const_u32(&av2.src[1]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[0])
                    {
                        found = Some((cv, v.src[b]));
                    }
                }
            }
            found.ok_or("cannot parse v_or_b32 opacity/cull pattern")?
        }
        _ => return Err(format!("unexpected packed flags op: {}", packed_inst.name())),
    };

    let mut dyn_ray_flags = None;
    let opacity_flags = if let Some(c) = const_u32(&opacity_op) {
        match c {
            0 => ray_flag::NONE,
            4 => ray_flag::FORCE_OPAQUE,
            8 => ray_flag::FORCE_NON_OPAQUE,
            other => return Err(format!("unknown constant opacity bits {other}")),
        }
    } else {
        // Check if `opacity_op` comes from `v_cndmask_b32(inst_op, v_and_b32(12, v_lshlrev_b32(2, dyn_flags)), _)`
        // (dynamic `RayFlags` passed to `TraceRayInline`, e.g. `CS_RTShadowTrace32HQ`!).
        if let Some(ov) = read_op(packed_inst, &opacity_op)
            && let Some(&cm_site) = ir.def_inst.get(&ov)
            && ir.inst(cm_site).name() == "v_cndmask_b32"
            && let Fields::Valu(cm_v) = &ir.inst(cm_site).fields
            && cm_v.src.len() >= 2
        {
            for op in [&cm_v.src[0], &cm_v.src[1]] {
                if let Some(av) = read_op(ir.inst(cm_site), op)
                    && let Some(&asite) = ir.def_inst.get(&av)
                    && ir.inst(asite).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(asite).fields
                    && av2.src.len() >= 2
                {
                    let inner = if const_u32(&av2.src[0]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[1])
                    } else if const_u32(&av2.src[1]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[0])
                    } else {
                        None
                    };
                    if let Some(shv) = inner
                        && let Some(&ssite) = ir.def_inst.get(&shv)
                        && ir.inst(ssite).name() == "v_lshlrev_b32"
                        && let Fields::Valu(sv2) = &ir.inst(ssite).fields
                        && sv2.src.len() >= 2
                        && const_u32(&sv2.src[0]) == Some(2)
                        && let Some(df) = read_op(ir.inst(ssite), &sv2.src[1])
                        && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                    {
                        dyn_ray_flags = Some(df);
                    }
                }
            }
        }
        // Register from `v_and_b32`/`s_and_b32 ..., 12, byte3(inst_dw1)` -> respect instance/geom flags!
        ray_flag::NONE
    };

    // `cull_val` comes from `v_mul_i32_i24 dst, K, inst_cull` (or dynamic cull when `dyn_ray_flags` is set).
    let cull_site = *ir.def_inst.get(&cull_val).ok_or("no def for cull_val")?;
    let cull_inst = ir.inst(cull_site);
    if cull_inst.name() != "v_mul_i32_i24" {
        return Err(format!("expected v_mul_i32_i24 for cull, got {}", cull_inst.name()));
    }
    let Fields::Valu(cv) = &cull_inst.fields else {
        unreachable!()
    };
    let cull_flags = if let Some(k) = const_u32(&cv.src[0]).or_else(|| const_u32(&cv.src[1])) {
        match k as i32 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            -1 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unexpected cull multiplier {other}")),
        }
    } else if dyn_ray_flags.is_some() {
        // Dynamic cull bits are already carried in `dyn_ray_flags` passed to `TraceRayInline`!
        ray_flag::NONE
    } else {
        // Check for dynamic cull dir `v_max_i32(-1, v_bfe_i32(dyn_flags, 4, 2))`
        // (e.g. `CS_RTDistantLODLightShadow`)!
        let mut dyn_cull_flags = None;
        for op in [&cv.src[0], &cv.src[1]] {
            if let Some(mv) = read_op(cull_inst, op)
                && let Some(&msite) = ir.def_inst.get(&mv)
                && ir.inst(msite).name() == "v_max_i32"
                && let Fields::Valu(mv2) = &ir.inst(msite).fields
                && mv2.src.len() >= 2
            {
                let inner = if const_u32(&mv2.src[0]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[1])
                } else if const_u32(&mv2.src[1]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[0])
                } else {
                    None
                };
                if let Some(bv) = inner
                    && let Some(&bsite) = ir.def_inst.get(&bv)
                    && ir.inst(bsite).name() == "v_bfe_i32"
                    && let Fields::Valu(bv2) = &ir.inst(bsite).fields
                    && bv2.src.len() >= 3
                    && const_u32(&bv2.src[1]) == Some(4)
                    && const_u32(&bv2.src[2]) == Some(2)
                    && let Some(df) = read_op(ir.inst(bsite), &bv2.src[0])
                    && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                {
                    dyn_cull_flags = Some(df);
                }
            }
        }
        if let Some(df) = dyn_cull_flags {
            dyn_ray_flags = Some(df);
            ray_flag::NONE
        } else {
            return Err("dynamic cull multiplier not yet supported".to_owned());
        }
    };

    Ok((cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val))
}

