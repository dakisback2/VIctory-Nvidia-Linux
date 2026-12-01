//! DXIL SM 6.6 `RayQuery` emission inside `Lower`.

use super::*;

// ---------------------------------------------------------------------------
// DXIL `RayQuery` Emission inside `Lower`
// ---------------------------------------------------------------------------

impl<'a> Lower<'a> {
    /// Emits DXIL `RayQuery` code for the lifted query whose header is `header_block`.
    pub(crate) fn emit_ray_query(&mut self, header_block: usize) -> Result<(), Stop> {
        let qidx = self.rq.by_header[&header_block];
        let q = self.rq.query_list[qidx].clone();
        let offset = self.x.p.blocks[header_block].offset;
        let fail = |w: Why| Stop::Fail(crate::ShaderError::Unsupported { offset, what: w });

        // 1. Bind `header_block`'s entry-only PHIs (only from predecessors outside `q.loop_blocks`).
        //    When there is only 1 entry pred, resolve directly from `self.vals` (no single-pred PHI);
        //    when there are >= 2 entry preds, create a DXIL PHI whose back-edge is skipped in `fill_phis`.
        let p = self.x.p;
        if q.entry_preds.len() == 1 {
            let ep = q.entry_preds[0];
            let ep_idx = p.blocks[header_block]
                .preds
                .iter()
                .position(|&x| x == ep)
                .unwrap();
            for phi in &p.blocks[header_block].phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    continue;
                }
                let arg = phi.args[ep_idx];
                let val = match self.get(arg) {
                    Ok(v) => v,
                    Err(w) => Val::Missing(w),
                };
                self.vals.insert(phi.value, val);
            }
        } else {
            for (pi, phi) in p.blocks[header_block].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, header_block, pi));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, header_block, pi));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
            }
        }

        // 2. Allocate `RayQuery` handle in entry block (dominates all post-loop uses!)
        //    and obtain the TLAS SRV handle (either root TLAS SRV or `ResourceDescriptorHeap`).
        let rq = self.s.allocate_ray_query(self.s.entry, q.const_ray_flags);
        self.rq_handles.insert(qidx, rq);
        let tlas_handle = match q.tlas {
            TlasSource::RootTable { tlas_slot, .. } => self.s.root_tlas_handle(tlas_slot),
            TlasSource::Heap { const_off, dynamic } => {
                let c = self.cur;
                let mut byte = self.s.m.i32(const_off);
                if let Some(dv) = dynamic {
                    let d = self.i32_of(dv).map_err(fail)?;
                    byte = self.s.m.bin(c, Bin::Add, byte, d);
                }
                let k5 = self.s.m.i32(5);
                let idx = self.s.m.bin(c, Bin::LShr, byte, k5);
                // DXIL ResourceKind::RTAccelerationStructure = 16, props1 = 0.
                self.s.heap_handle(c, idx, false, false, (16, 0))
            }
        };

        // 3. Read ray parameters at `self.cur` (inside `header_block`).
        let mut origin = [rq; 3];
        let mut dir = [rq; 3];
        for c in 0..3 {
            let ov = self.i32_of(q.origin_vals[c]).map_err(fail)?;
            let dv = self.i32_of(q.dir_vals[c]).map_err(fail)?;
            origin[c] = self.as_float(ov);
            dir[c] = self.as_float(dv);
        }
        let tmax_i32 = self.i32_of(q.tmax_val).map_err(fail)?;
        let tmax = self.as_float(tmax_i32);
        let tmin = match q.tmin {
            TMin::Zero => self.s.m.f32(0.0f32.to_bits()),
            TMin::Value(v) => {
                let tv = self.i32_of(v).map_err(fail)?;
                self.as_float(tv)
            }
        };
        let entry_blk = self.cur;
        let instance_mask = match q.instance_mask {
            InstanceMask::Const(m) => self.s.m.i32(u32::from(m)),
            InstanceMask::Value(v) => {
                let mv = self.i32_of(v).map_err(fail)?;
                let kff = self.s.m.i32(0xFF);
                self.s.m.bin(entry_blk, Bin::And, mv, kff)
            }
            InstanceMask::ValueShr24(v) => {
                let mv = self.i32_of(v).map_err(fail)?;
                let k24 = self.s.m.i32(24);
                self.s.m.bin(entry_blk, Bin::LShr, mv, k24)
            }
        };
        // Read initial values of user callback accumulators (if any).
        let mut acc_inits = Vec::with_capacity(q.accumulators.len());
        for (ai, acc) in q.accumulators.iter().enumerate() {
            let iv = self.i32_of(acc.header_phi).map_err(|w| {
                if why_enabled() {
                    eprintln!("  HWRT-EMIT-ERR Q{qidx} at {offset:#x}: acc[{ai}].header_phi {:?}: {w}", acc.header_phi);
                }
                fail(w)
            })?;
            acc_inits.push(iv);
        }

        // 3b. Optional per-lane active-mask guard (Template B wave-shared loops:
        //     skip `TraceRayInline` + `Proceed` for lanes whose bit in `s_active` is 0,
        //     preserving their pre-loop initial values in `merge_blk`!).
        let zero = self.s.m.i32(0);
        let active_guard = if let Some(mask_v) = q.active_mask
            && let Some(&b_node) = self.x.st.masks.get(&mask_v)
            && self.x.st.bools.meet_seen(
                &[(self.x.st.reach[header_block], true), (b_node, false)],
                &mut crate::structure::Meets::default(),
            )
        {
            let active_cond = self.boolean(b_node, entry_blk).map_err(fail)?;
            // Capture pre-loop initial values for all live-outs before branching!
            let mut live_inits = Vec::with_capacity(q.live_outs.len());
            for &(_, kind, init_phi) in &q.live_outs {
                let iv = match kind {
                    LiveOutKind::IterOverflowZero => zero,
                    LiveOutKind::DeadZero => init_phi
                        .and_then(|hp| self.i32_of(hp).ok())
                        .unwrap_or(zero),
                    LiveOutKind::Accumulator(ai) => acc_inits[ai],
                    LiveOutKind::CommittedRayT => tmax_i32,
                    _ => init_phi
                        .and_then(|hp| self.i32_of(hp).ok())
                        .unwrap_or(zero),
                };
                live_inits.push(iv);
            }
            let trace_blk = self.s.m.new_block();
            let merge_blk = self.s.m.new_block();
            self.s
                .m
                .terminate(entry_blk, Term::CondBr(active_cond, trace_blk, merge_blk));
            self.cur = trace_blk;
            Some((trace_blk, merge_blk, live_inits))
        } else {
            None
        };

        let trace_c = self.cur;

        // 4. Emit `dx.op.rayQuery_TraceRayInline`!
        let dyn_flags = match q.dyn_ray_flags {
            Some(df) => self.i32_of(df).map_err(fail)?,
            None => self.s.m.i32(0),
        };
        self.s.ray_query_trace_inline(
            trace_c,
            rq,
            tlas_handle,
            dyn_flags,
            instance_mask,
            origin,
            tmin,
            dir,
            tmax,
        );

        // 5. Emit the `while (rayQuery_Proceed(rq))` loop!
        let proceed_hdr = self.s.m.new_block();
        let done_blk = self.s.m.new_block();
        self.s.m.terminate(trace_c, Term::Br(proceed_hdr));

        // Create `proceed_hdr` PHIs for user callback accumulators.
        let i32t = self.s.t.i32;
        let mut acc_phis = Vec::with_capacity(q.accumulators.len());
        for _ in &q.accumulators {
            acc_phis.push(self.s.m.phi(proceed_hdr, i32t));
        }

        let has_more = self.s.ray_query_proceed(proceed_hdr, rq);

        if let Some(cb) = &q.callback {
            let cb_check = self.s.m.new_block();
            let cb_body = self.s.m.new_block();
            let cb_latch = self.s.m.new_block();
            self.s
                .m
                .terminate(proceed_hdr, Term::CondBr(has_more, cb_check, done_blk));

            // Guard: only run triangle candidate callback if `CandidateType(rq) == 0` (non-opaque triangle).
            let ctype = self.s.ray_query_state_i32(cb_check, rq, rq_op::CANDIDATE_TYPE);
            let k0 = self.s.m.i32(0);
            let is_tri = self.s.m.cmp(cb_check, pred::EQ, ctype, k0);
            self.s
                .m
                .terminate(cb_check, Term::CondBr(is_tri, cb_body, cb_latch));

            // Inside `cb_body`: bind candidate inputs, committed-so-far inputs,
            // accumulator PHIs, and prebound pre-callback lane bits!
            self.cur = cb_body;
            let cand_t_f = self
                .s
                .ray_query_state_f32(cb_body, rq, rq_op::CANDIDATE_TRIANGLE_RAY_T);
            let cand_t_i = self.as_int(cand_t_f);
            self.vals.insert(cb.cand_t, Val::I32(cand_t_i));

            let cand_ff_b =
                self.s
                    .ray_query_state_i1(cb_body, rq, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE);
            let k_fe = self.s.m.i32(0xfe);
            let k_ff = self.s.m.i32(0xff);
            let cand_ff_i = self.s.m.select(cb_body, cand_ff_b, k_fe, k_ff);
            if let Some(ff_v) = cb.cand_ff {
                self.vals.insert(ff_v, Val::I32(cand_ff_i));
            }
            if let Some(inv_v) = cb.cand_inv_d {
                // `inv_d > 0` iff front-face (with `v_flags = 0`, so `ccw = 0`),
                // making inline front-face calculations evaluate identically!
                let pos1 = self.s.m.i32(1.0f32.to_bits());
                let neg1 = self.s.m.i32((-1.0f32).to_bits());
                let synth_inv_d = self.s.m.select(cb_body, cand_ff_b, pos1, neg1);
                self.vals.insert(inv_v, Val::I32(synth_inv_d));
            }
            if let Some(u_v) = cb.cand_u {
                let u_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                    0,
                );
                let u_i = self.as_int(u_f);
                self.vals.insert(u_v, Val::I32(u_i));
            }
            if let Some(v_v) = cb.cand_v {
                let v_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                    1,
                );
                let v_i = self.as_int(v_f);
                self.vals.insert(v_v, Val::I32(v_i));
            }
            let k8 = self.s.m.i32(8);
            for &ct_v in &cb.cand_tris {
                self.vals.insert(ct_v, Val::I32(k8));
            }
            for &ci_v in &cb.cand_insts {
                self.vals.insert(ci_v, Val::I32(k8));
            }
            for &cf_v in &cb.cand_flags {
                self.vals.insert(cf_v, Val::I32(zero));
            }
            // Bind committed-so-far values in case the callback reads them.
            let old_t_f = self.s.ray_query_state_f32(cb_body, rq, rq_op::COMMITTED_RAY_T);
            let old_t_i = self.as_int(old_t_f);
            self.vals.insert(cb.committed_t_old, Val::I32(old_t_i));
            if cb.committed_tri_old.is_some() || cb.committed_inst_old.is_some() {
                let st_i = self
                    .s
                    .ray_query_state_i32(cb_body, rq, rq_op::COMMITTED_STATUS);
                let k1 = self.s.m.i32(1);
                let is_hit = self.s.m.cmp(cb_body, pred::EQ, st_i, k1);
                let sent = self.s.m.select(cb_body, is_hit, k8, zero);
                if let Some(v) = cb.committed_tri_old {
                    self.vals.insert(v, Val::I32(sent));
                }
                if let Some(v) = cb.committed_inst_old {
                    self.vals.insert(v, Val::I32(sent));
                }
            }
            if let Some(v) = cb.committed_u_old {
                let u_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                    0,
                );
                let u_i = self.as_int(u_f);
                self.vals.insert(v, Val::I32(u_i));
            }
            if let Some(v) = cb.committed_v_old {
                let v_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                    1,
                );
                let v_i = self.as_int(v_f);
                self.vals.insert(v, Val::I32(v_i));
            }
            if let Some(v) = cb.committed_ff_old {
                let ff_b =
                    self.s
                        .ray_query_state_i1(cb_body, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
                let ff_i = self.s.m.select(cb_body, ff_b, k_fe, k_ff);
                self.vals.insert(v, Val::I32(ff_i));
            }
            // Bind read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
            // first so accumulator & candidate bindings below take precedence if any overlap!
            for &(rv, src_v) in &cb.forwarded_in_loop_vals {
                if !self.vals.contains_key(&rv)
                    && let Ok(v) = self.get(src_v)
                {
                    self.vals.insert(rv, v);
                }
            }
            // Bind accumulator header PHIs (and any in-loop copies/PHIs) to `proceed_hdr` PHIs.
            for (acc, &ap) in q.accumulators.iter().zip(&acc_phis) {
                self.vals.insert(acc.header_phi, Val::I32(ap));
                for &v in &acc.in_loop_vals {
                    self.vals.insert(v, Val::I32(ap));
                }
            }
            // Prebind outer lane-mask atoms and mask PHIs so guards/branches/masks inside callback work cleanly.
            for &(lv, kind) in &cb.prebound_lanes {
                let bit = match kind {
                    PreboundLane::Const(truth) => self.s.m.bool(truth),
                    PreboundLane::CandFrontFace => cand_ff_b,
                };
                self.lane_bits.insert(lv, bit);
            }
            for &pid in &cb.prebound_mask_phis {
                self.mask_phis.insert(pid, self.s.m.bool(true));
            }
            for &old_v in &cb.dead_old_dsts {
                self.vals.entry(old_v).or_insert(Val::I32(zero));
            }

            // Lower the callback instructions!
            let cb_end_dxil = match &cb.kind {
                CallbackKind::Inline { block, start, end } => {
                    self.cur_ir = *block;
                    for i in *start..*end {
                        self.inst(*block, i)?;
                    }
                    self.cur
                }
                CallbackKind::Blocks { blocks, merge_block } => {
                    // Allocate DXIL blocks for the callback blocks & redirect `merge_block`
                    // temporarily to `cb_commit_blk` so callback branches into `merge_block`
                    // land at our commit check!
                    let cb_commit_blk = self.s.m.new_block();
                    let saved_merge = self.block[*merge_block];
                    self.block[*merge_block] = Some(cb_commit_blk);

                    // Pre-create loop counters for any inner waterfall loops inside callback!
                    let cb_set: HashSet<usize> = blocks.iter().copied().collect();
                    for &b in blocks {
                        let is_hdr = p.blocks[b]
                            .preds
                            .iter()
                            .any(|&pr| cb_set.contains(&pr) && self.rpo[b] <= self.rpo[pr]);
                        if is_hdr {
                            let blk = self.block[b].expect("reachable");
                            let phi = self.s.m.phi(blk, self.s.t.i32);
                            self.counters.insert(b, (phi, Vec::new()));
                        }
                    }

                    let cb_entry_dxil = self.block[blocks[0]].expect("reachable");
                    self.enter_loop(header_block, blocks[0], cb_body);
                    self.s.m.terminate(cb_body, Term::Br(cb_entry_dxil));

                    for &b in blocks {
                        self.cur = self.block[b].expect("reachable");
                        self.cur_ir = b;
                        for (pi, phi) in p.blocks[b].phis.iter().enumerate() {
                            let val = match phi.reg {
                                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                                _ if self.bad.contains_key(&phi.value) => {
                                    Val::Missing(self.bad[&phi.value])
                                }
                                Reg::Scc => {
                                    let v = self.s.m.phi(self.cur, self.s.t.i1);
                                    self.data_phis.push((v, b, pi));
                                    Val::Bit(v)
                                }
                                _ => {
                                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                                    self.data_phis.push((v, b, pi));
                                    Val::I32(v)
                                }
                            };
                            self.vals.insert(phi.value, val);
                        }
                        let mut i = 0;
                        while i < p.blocks[b].insts.len() {
                            self.inst(b, i)?;
                            if let Some(end) =
                                self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end)
                            {
                                for j in i + 1..end {
                                    self.section_inst(b, j, i);
                                }
                                i = end;
                                continue;
                            }
                            i += 1;
                        }
                        self.tail[b] = Some(self.cur);
                        self.exit(b)?;
                    }

                    // Restore `self.block[*merge_block]` (unused since `merge_block` is skipped).
                    self.block[*merge_block] = saved_merge;
                    cb_commit_blk
                }
            };

            // Emit commit / abort decision at `cb_end_dxil`!
            self.cur = cb_end_dxil;
            let mut acc_nexts = Vec::with_capacity(q.accumulators.len());
            for (ai, acc) in q.accumulators.iter().enumerate() {
                let nv = self.i32_of(acc.next_val).map_err(|w| {
                    if why_enabled() {
                        eprintln!("  HWRT-EMIT-ERR Q{qidx} at {offset:#x}: acc[{ai}].next_val {:?}: {w}", acc.next_val);
                    }
                    fail(w)
                })?;
                acc_nexts.push(nv);
            }

            let commit_cond = match cb.commit_decision {
                CommitDecision::Always => Some(self.s.m.bool(true)),
                CommitDecision::Never => None,
                CommitDecision::Mask { mask_val, invert } => {
                    let &b_node = self
                        .x
                        .st
                        .masks
                        .get(&mask_val)
                        .ok_or_else(|| fail("callback commit mask not tracked"))?;
                    let mut cond = self.boolean(b_node, cb_end_dxil).map_err(fail)?;
                    if invert {
                        let t = self.s.m.bool(true);
                        cond = self.s.m.bin(cb_end_dxil, Bin::Xor, cond, t);
                    }
                    Some(cond)
                }
            };

            if let Some(cond) = commit_cond {
                let do_commit = self.s.m.new_block();
                self.s
                    .m
                    .terminate(cb_end_dxil, Term::CondBr(cond, do_commit, cb_latch));
                self.s.ray_query_commit_non_opaque(do_commit, rq);
                if cb.abort_on_commit {
                    self.s.ray_query_abort(do_commit, rq);
                }
                self.s.m.terminate(do_commit, Term::Br(cb_latch));
                // Merge accumulator values at `cb_latch` from `cb_check` (non-tri), `cb_end_dxil`, `do_commit`.
                for ((acc_phi, &init), &next_v) in
                    acc_phis.iter().zip(&acc_inits).zip(&acc_nexts)
                {
                    let latch_phi = self.s.m.phi(cb_latch, i32t);
                    self.s.m.set_phi(
                        latch_phi,
                        vec![
                            (*acc_phi, cb_check),
                            (next_v, cb_end_dxil),
                            (next_v, do_commit),
                        ],
                    );
                    self.s
                        .m
                        .set_phi(*acc_phi, vec![(init, trace_c), (latch_phi, cb_latch)]);
                }
            } else {
                self.s.m.terminate(cb_end_dxil, Term::Br(cb_latch));
                for ((acc_phi, &init), &next_v) in
                    acc_phis.iter().zip(&acc_inits).zip(&acc_nexts)
                {
                    let latch_phi = self.s.m.phi(cb_latch, i32t);
                    self.s
                        .m
                        .set_phi(latch_phi, vec![(*acc_phi, cb_check), (next_v, cb_end_dxil)]);
                    self.s
                        .m
                        .set_phi(*acc_phi, vec![(init, trace_c), (latch_phi, cb_latch)]);
                }
            }
            self.s.m.terminate(cb_latch, Term::Br(proceed_hdr));
        } else {
            // Opaque-only: trivial `while (rayQuery_Proceed(rq)) {}` loop.
            self.s
                .m
                .terminate(proceed_hdr, Term::CondBr(has_more, proceed_hdr, done_blk));
        }

        // 6. Materialize all live-out committed values in `done_blk`!
        self.cur = done_blk;
        let mut cached_t: Option<V> = None;
        let mut cached_sent: Option<V> = None;
        let mut cached_u: Option<V> = None;
        let mut cached_v: Option<V> = None;
        let mut cached_ff: Option<V> = None;

        let mut rq_live_vals = Vec::with_capacity(q.live_outs.len());
        for &(_, kind, _) in &q.live_outs {
            let v = match kind {
                LiveOutKind::CommittedRayT => *cached_t.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_f32(done_blk, rq, rq_op::COMMITTED_RAY_T);
                    self.as_int(f)
                }),
                LiveOutKind::CommittedHitSentinel => *cached_sent.get_or_insert_with(|| {
                    let st_i = self
                        .s
                        .ray_query_state_i32(done_blk, rq, rq_op::COMMITTED_STATUS);
                    let k1 = self.s.m.i32(1);
                    let hit = self.s.m.cmp(done_blk, pred::EQ, st_i, k1);
                    let k8 = self.s.m.i32(8);
                    self.s.m.select(done_blk, hit, k8, zero)
                }),
                LiveOutKind::CommittedBaryU => *cached_u.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        0,
                    );
                    self.as_int(f)
                }),
                LiveOutKind::CommittedBaryV => *cached_v.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        1,
                    );
                    self.as_int(f)
                }),
                LiveOutKind::CommittedFrontFace => *cached_ff.get_or_insert_with(|| {
                    let ff = self.s.ray_query_state_i1(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_FRONT_FACE,
                    );
                    let k_fe = self.s.m.i32(0xfe);
                    let k_ff = self.s.m.i32(0xff);
                    self.s.m.select(done_blk, ff, k_fe, k_ff)
                }),
                LiveOutKind::IterOverflowZero | LiveOutKind::DeadZero => zero,
                LiveOutKind::Accumulator(idx) => acc_phis[idx],
            };
            rq_live_vals.push(v);
        }

        // If `active_guard` wrapped the query, merge `done_blk` with `entry_blk` in `merge_blk`!
        let final_blk = if let Some((_, merge_blk, live_inits)) = active_guard {
            self.s.m.terminate(done_blk, Term::Br(merge_blk));
            self.cur = merge_blk;
            for ((&(val, kind, init_phi), &rq_v), &init_v) in
                q.live_outs.iter().zip(&rq_live_vals).zip(&live_inits)
            {
                let merged = if matches!(kind, LiveOutKind::IterOverflowZero)
                    || (matches!(kind, LiveOutKind::DeadZero) && init_phi.is_none())
                {
                    zero
                } else {
                    let phi = self.s.m.phi(merge_blk, i32t);
                    self.s
                        .m
                        .set_phi(phi, vec![(rq_v, done_blk), (init_v, entry_blk)]);
                    phi
                };
                self.vals.insert(val, Val::I32(merged));
            }
            merge_blk
        } else {
            for (&(val, _, _), &rq_v) in q.live_outs.iter().zip(&rq_live_vals) {
                self.vals.insert(val, Val::I32(rq_v));
            }
            done_blk
        };

        // 7. Connect `final_blk` directly to `q.exit`, masquerading as `q.latch` for `q.exit`'s PHIs!
        self.tail[q.latch] = Some(final_blk);
        if self.rpo[q.exit] > self.rpo[q.latch] {
            self.enter_loop(q.latch, q.exit, final_blk);
        }
        let exit_dxil = self.block[q.exit].expect("reachable exit");
        self.s.m.terminate(final_blk, Term::Br(exit_dxil));
        Ok(())
    }

    /// Emits DXIL `RayQuery` state getter(s) for `kind` on `rq` in `self.cur`,
    /// returning the 1, 3, or 4 `i32` words to store into `dst..dst+N`.
    pub(super) fn emit_rq_attr_words(&mut self, rq: V, candidate: bool, kind: AttrKind) -> Vec<V> {
        let c = self.cur;
        match kind {
            AttrKind::InstanceId => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_ID
                } else {
                    rq_op::COMMITTED_INSTANCE_ID
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::InstanceContribution => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_CONTRIBUTION
                } else {
                    rq_op::COMMITTED_INSTANCE_CONTRIBUTION
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::InstanceIndex => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_INDEX
                } else {
                    rq_op::COMMITTED_INSTANCE_INDEX
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::GeometryIndexShl8 => {
                let op = if candidate {
                    rq_op::CANDIDATE_GEOMETRY_INDEX
                } else {
                    rq_op::COMMITTED_GEOMETRY_INDEX
                };
                let g = self.s.ray_query_state_i32(c, rq, op);
                let k8 = self.s.m.i32(8);
                vec![self.s.m.bin(c, Bin::Shl, g, k8)]
            }
            AttrKind::PrimitiveIndex => {
                let op = if candidate {
                    rq_op::CANDIDATE_PRIMITIVE_INDEX
                } else {
                    rq_op::COMMITTED_PRIMITIVE_INDEX
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::ObjToWorldRow(row) => {
                let op = if candidate {
                    rq_op::CANDIDATE_OBJ_TO_WORLD_3X4
                } else {
                    rq_op::COMMITTED_OBJ_TO_WORLD_3X4
                };
                (0..4u8)
                    .map(|col| {
                        let f = self.s.ray_query_state_matrix_f32(c, rq, op, row, col);
                        self.as_int(f)
                    })
                    .collect()
            }
            AttrKind::ConstU32(k) => vec![self.s.m.i32(k)],
            AttrKind::SynthTriVertex(0) => {
                let z = self.s.m.i32(0);
                vec![z, z, z]
            }
            AttrKind::SynthTriVertex(idx) => {
                // Build a branchless Duff orthonormal basis `(t1, t2)` whose cross product
                // equals `n = -normalize(ObjectRayDir) * (FrontFace ? 1 : -1)` so downstream
                // `ObjectToWorld3x3 * n * (FrontFace ? 1 : -1)` yields `-normalize(WorldRayDir)`.
                let (dir_op, ff_op) = if candidate {
                    (rq_op::CANDIDATE_OBJECT_RAY_DIR, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE)
                } else {
                    (rq_op::COMMITTED_OBJECT_RAY_DIR, rq_op::COMMITTED_TRIANGLE_FRONT_FACE)
                };
                let dx = self.s.ray_query_state_vec_f32(c, rq, dir_op, 0);
                let dy = self.s.ray_query_state_vec_f32(c, rq, dir_op, 1);
                let dz = self.s.ray_query_state_vec_f32(c, rq, dir_op, 2);
                let ff = self.s.ray_query_state_i1(c, rq, ff_op);

                let xx = self.s.m.bin(c, Bin::Mul, dx, dx);
                let yy = self.s.m.bin(c, Bin::Mul, dy, dy);
                let zz = self.s.m.bin(c, Bin::Mul, dz, dz);
                let xy = self.s.m.bin(c, Bin::Add, xx, yy);
                let len_sq = self.s.m.bin(c, Bin::Add, xy, zz);
                let eps = self.s.m.f32(1e-12f32.to_bits());
                let k_one = self.s.m.f32(1.0f32.to_bits());
                let k_neg1 = self.s.m.f32((-1.0f32).to_bits());
                let k_zero = self.s.m.f32(0.0f32.to_bits());
                let ok_len = self.s.m.cmp(c, pred::OGE, len_sq, eps);
                let safe_len_sq = self.s.m.select(c, ok_len, len_sq, k_one);
                let inv_len = self.unary(25, safe_len_sq);
                let flip = self.s.m.select(c, ff, k_neg1, k_one);
                let scale = self.s.m.bin(c, Bin::Mul, inv_len, flip);
                let nx = self.s.m.bin(c, Bin::Mul, dx, scale);
                let ny = self.s.m.bin(c, Bin::Mul, dy, scale);
                let nz = self.s.m.bin(c, Bin::Mul, dz, scale);

                let nz_ge0 = self.s.m.cmp(c, pred::OGE, nz, k_zero);
                let s = self.s.m.select(c, nz_ge0, k_one, k_neg1);
                let s_plus_nz = self.s.m.bin(c, Bin::Add, s, nz);
                let a = self.s.m.bin(c, Bin::SDiv, k_neg1, s_plus_nz);
                let nxy = self.s.m.bin(c, Bin::Mul, nx, ny);
                let b = self.s.m.bin(c, Bin::Mul, nxy, a);

                let (vx, vy, vz) = if idx == 1 {
                    let nx2 = self.s.m.bin(c, Bin::Mul, nx, nx);
                    let snx2 = self.s.m.bin(c, Bin::Mul, s, nx2);
                    let snx2a = self.s.m.bin(c, Bin::Mul, snx2, a);
                    let x = self.s.m.bin(c, Bin::Add, k_one, snx2a);
                    let y = self.s.m.bin(c, Bin::Mul, s, b);
                    let snx = self.s.m.bin(c, Bin::Mul, s, nx);
                    let z = self.s.m.bin(c, Bin::Sub, k_zero, snx);
                    (x, y, z)
                } else {
                    let ny2 = self.s.m.bin(c, Bin::Mul, ny, ny);
                    let ny2a = self.s.m.bin(c, Bin::Mul, ny2, a);
                    let y = self.s.m.bin(c, Bin::Add, s, ny2a);
                    let z = self.s.m.bin(c, Bin::Sub, k_zero, ny);
                    (b, y, z)
                };
                vec![self.as_int(vx), self.as_int(vy), self.as_int(vz)]
            }
        }
    }

    /// Emits a DXIL `RayQuery` attribute state getter in place of a
    /// `global_load_dword*` reading an instance or BLAS triangle node.
    pub(crate) fn emit_rq_attr_load(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let al = self.rq.attr_loads[&(b, i)];
        let inst = &self.x.p.blocks[b].insts[i];
        let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = inst.fields else {
            return Err("attr load without vector dst");
        };
        let guard = self.guard(b, i)?;

        // Handle query-independent constant attributes directly without branching.
        match al.kind {
            AttrKind::ConstU32(k) => {
                let v = self.s.m.i32(k);
                self.write(inst, Reg::V(reg), v, guard);
                return Ok(());
            }
            AttrKind::SynthTriVertex(0) => {
                let z = self.s.m.i32(0);
                for comp in 0..3u8 {
                    self.write(inst, Reg::V(reg + comp), z, guard);
                }
                return Ok(());
            }
            _ => {}
        }

        match al.source {
            AttrSource::Single(qidx) => {
                let rq = *self
                    .rq_handles
                    .get(&qidx)
                    .ok_or("RayQuery handle not yet allocated for attribute load")?;
                let words = self.emit_rq_attr_words(rq, al.candidate, al.kind);
                for (comp, w) in words.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + comp as u8), w, guard);
                }
            }
            AttrSource::Merged(midx) => {
                let sel_phi = *self
                    .rq_merge_phis
                    .get(&midx)
                    .ok_or("RayQuery merge selector PHI not yet created")?;
                let queries = self.rq.merged_queries[midx].queries.clone();
                let has_none = self.rq.merged_queries[midx]
                    .pred_query
                    .iter()
                    .any(|x| x.is_none());
                let word_count = match al.kind {
                    AttrKind::ObjToWorldRow(_) => 4,
                    AttrKind::SynthTriVertex(_) => 3,
                    _ => 1,
                };
                let zero = self.s.m.i32(0);
                let join_blk = self.s.m.new_block();
                let mut incoming: Vec<Vec<(V, usize)>> = vec![Vec::new(); word_count];

                // Guard the query-handle dispatch so inactive lanes never call
                // `Committed*()` on a `RayQuery` handle that wasn't traced.
                if let Some(g) = guard {
                    let pre_blk = self.cur;
                    let dispatch_blk = self.s.m.new_block();
                    self.s
                        .m
                        .terminate(pre_blk, Term::CondBr(g, dispatch_blk, join_blk));
                    for inc in &mut incoming {
                        inc.push((zero, pre_blk));
                    }
                    self.cur = dispatch_blk;
                }

                for (pos, &qidx) in queries.iter().enumerate() {
                    let rq = *self
                        .rq_handles
                        .get(&qidx)
                        .ok_or("RayQuery handle not yet allocated for merged attribute load")?;
                    let is_last = pos + 1 == queries.len() && !has_none;
                    if is_last {
                        let words = self.emit_rq_attr_words(rq, false, al.kind);
                        let end_blk = self.cur;
                        self.s.m.terminate(end_blk, Term::Br(join_blk));
                        for (c, w) in words.into_iter().enumerate() {
                            incoming[c].push((w, end_blk));
                        }
                    } else {
                        let cur_blk = self.cur;
                        let hit_blk = self.s.m.new_block();
                        let next_blk = self.s.m.new_block();
                        let tag = self.s.m.i32(qidx as u32);
                        let eq = self.s.m.cmp(cur_blk, pred::EQ, sel_phi, tag);
                        self.s
                            .m
                            .terminate(cur_blk, Term::CondBr(eq, hit_blk, next_blk));
                        self.cur = hit_blk;
                        let words = self.emit_rq_attr_words(rq, false, al.kind);
                        let end_blk = self.cur;
                        self.s.m.terminate(end_blk, Term::Br(join_blk));
                        for (c, w) in words.into_iter().enumerate() {
                            incoming[c].push((w, end_blk));
                        }
                        self.cur = next_blk;
                    }
                }
                if has_none {
                    let end_blk = self.cur;
                    self.s.m.terminate(end_blk, Term::Br(join_blk));
                    for inc in &mut incoming {
                        inc.push((zero, end_blk));
                    }
                }

                self.cur = join_blk;
                // Emit ALL PHIs at the top of `join_blk` before any `select` from `self.write`.
                let mut phis = Vec::with_capacity(word_count);
                for inc in incoming {
                    let phi = self.s.m.phi(join_blk, self.s.t.i32);
                    self.s.m.set_phi(phi, inc);
                    phis.push(phi);
                }
                for (comp, phi) in phis.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + comp as u8), phi, guard);
                }
            }
        }
        Ok(())
    }
}

