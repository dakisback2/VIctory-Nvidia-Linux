//! Candidate/committed attribute load recognition and dead pre-loop cleanup.

use super::*;

// ---------------------------------------------------------------------------
// Step 9: Attribute Load Recognition (Candidate & Committed)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn find_attr_loads(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    sites: &[Site],
    site_blocks: &HashSet<usize>,
    tlas: &TlasInfo,
    inst_ptr_roots: &HashSet<Value>,
    tri_ptr_roots: &HashSet<Value>,
    candidate: bool,
    attr_loads: &mut Vec<(Site, AttrLoad)>,
    dead_sites: &mut Vec<Site>,
    meets: &mut crate::structure::Meets,
) -> Result<(), String> {
    if inst_ptr_roots.is_empty() || sites.is_empty() {
        return Ok(());
    }
    // Expand `inst_ptr_roots` and `tri_ptr_roots` through `v_mov_b32` and PHIs in `site_blocks`.
    let inst_ptrs = expand_ptr_vals(ir, inst_ptr_roots, site_blocks);
    if inst_ptrs.is_empty() {
        return Ok(());
    }
    let tri_ptrs = expand_ptr_vals(ir, tri_ptr_roots, site_blocks);

    // Pass 1: Find all instance-node loads (`tlas_base + ((inst_ptr >> 3) << 6) + offset`).
    //         Track `[instance + 60]` results as `blas_base_vals`!
    let mut blas_base_loads: Vec<(Site, Value)> = Vec::new();
    let mut blas_base_vals: HashSet<Value> = HashSet::new();
    let mut handled_loads: HashSet<Site> = HashSet::new();

    for &site in sites {
        let inst = ir.inst(site);
        if !inst.name().starts_with("global_load_") {
            continue;
        }
        let Fields::Flat { addr: Some(addr_op), offset: inst_off, .. } = &inst.fields else {
            continue;
        };
        let Some(addr_lo) = read_op_word(inst, addr_op, 0) else { continue };
        let Some(addr_hi) = read_op_word(inst, addr_op, 1) else { continue };
        let load_cond = make_load_cond(st, site);

        if let Some(byte_off) = match_instance_addr(
            ir,
            st,
            addr_lo,
            addr_hi,
            *inst_off,
            tlas,
            &inst_ptrs,
            site_blocks,
            &load_cond,
            meets,
        ) {
            match (inst.name(), byte_off) {
                ("global_load_dword", 48) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceId }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 52) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceContribution }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 112) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceIndex }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 60) => {
                    if let Some(w) = primary_write(inst) {
                        blas_base_loads.push((site, w));
                        blas_base_vals.insert(w);
                    }
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 0) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(0) }));
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 16) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(1) }));
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 32) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(2) }));
                    handled_loads.insert(site);
                }
                (op, off) => {
                    return Err(format!("unsupported instance node load {op} at offset {off}"));
                }
            }
        }
    }

    // Pass 2: Find all BLAS triangle-node loads (`(blas_base << 8) + ((tri_ptr >> 3) << 6) + offset`).
    //         Verify that EVERY use of every `blas_base` value is accounted for!
    let mut vertex_loads_by_block: BTreeMap<usize, Vec<Site>> = BTreeMap::new();
    if !blas_base_vals.is_empty() && !tri_ptrs.is_empty() {
        for &site in sites {
            if handled_loads.contains(&site) {
                continue;
            }
            let inst = ir.inst(site);
            if !inst.name().starts_with("global_load_") {
                continue;
            }
            let Fields::Flat { addr: Some(addr_op), offset: inst_off, .. } = &inst.fields else {
                continue;
            };
            let Some(addr_lo) = read_op_word(inst, addr_op, 0) else { continue };
            let Some(addr_hi) = read_op_word(inst, addr_op, 1) else { continue };
            let load_cond = make_load_cond(st, site);

            if let Some(tri_off) = match_blas_tri_addr(
                ir,
                st,
                addr_lo,
                addr_hi,
                *inst_off,
                &blas_base_vals,
                &tri_ptrs,
                &load_cond,
                meets,
            ) {
                match (inst.name(), tri_off) {
                    ("global_load_dword", TriNodeOff::Fixed(48)) => {
                        attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::GeometryIndexShl8 }));
                        handled_loads.insert(site);
                    }
                    ("global_load_dword", TriNodeOff::Fixed(52) | TriNodeOff::PrimIdDynamic) => {
                        attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::PrimitiveIndex }));
                        handled_loads.insert(site);
                    }
                    ("global_load_dword", TriNodeOff::Fixed(60)) => {
                        // RDNA2 triangle_id word: identity rotation (I0=0, I1=1, I2=2) for all 4 sub-tris.
                        attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ConstU32(0x0404_0404) }));
                        handled_loads.insert(site);
                    }
                    ("global_load_dword", TriNodeOff::BlasHeader(60)) => {
                        // RDNA2 BLAS vertex-quantization / OBB-rotation header word:
                        // `0x00ff_ffff` = unquantized (skip quant scale) & rotation 0 (identity).
                        attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ConstU32(0x00ff_ffff) }));
                        handled_loads.insert(site);
                    }
                    ("global_load_dwordx3", TriNodeOff::VertexDynamic) => {
                        vertex_loads_by_block.entry(site.0).or_default().push(site);
                        handled_loads.insert(site);
                    }
                    (op, off) => {
                        return Err(format!("unsupported BLAS triangle node load {op} at {off:?}"));
                    }
                }
            }
        }
    }

    // Assign synthetic triangle vertices `(v0, v1, v2)` to any matched 3-vertex fetch block.
    for (_, v_sites) in vertex_loads_by_block {
        if v_sites.len() != 3 {
            return Err(format!(
                "expected 3 BLAS vertex loads in block B{}, found {}",
                v_sites[0].0,
                v_sites.len()
            ));
        }
        let roles = classify_tri_vertex_loads(ir, [v_sites[0], v_sites[1], v_sites[2]], site_blocks);
        for (site, role) in v_sites.into_iter().zip(roles) {
            attr_loads.push((
                site,
                AttrLoad {
                    source: AttrSource::Single(0),
                    candidate,
                    kind: AttrKind::SynthTriVertex(role),
                },
            ));
        }
    }

    // Verify no `blas_base` value escapes into an unrecognized `global_load_*`.
    for (site, bv) in blas_base_loads {
        if blas_base_has_unhandled_load(ir, bv, &handled_loads, site_blocks) {
            return Err(format!("BLAS base from B{}:{} feeds an unrecognized global_load (e.g. vertex fetch)", site.0, site.1));
        }
        dead_sites.push(site);
    }

    Ok(())
}

/// Phase 4: Recognizes post-loop committed attribute loads shared across 2+
/// lifted queries (e.g. Near TLAS hit vs Far TLAS fallback merging at `B_merge`),
/// creating a `MergedQuery` selector PHI in `B_merge` and lifting all downstream
/// instance/BLAS triangle attribute loads via dynamic query-handle dispatch.
pub(super) fn find_merged_attr_loads(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    surviving: &[SurvivingMeta],
    plan: &mut Plan,
    meets: &mut crate::structure::Meets,
    why: bool,
) {
    let p = parts.p;
    let st = parts.st;

    // Build reverse maps from per-query committed sentinel values & TLAS shifted-base values.
    let mut inst_owner: HashMap<Value, usize> = HashMap::new();
    let mut inst_ambig: HashSet<Value> = HashSet::new();
    let mut tri_owner: HashMap<Value, usize> = HashMap::new();
    let mut tri_ambig: HashSet<Value> = HashSet::new();
    let mut tlas_shr8_owner: HashMap<Value, Vec<usize>> = HashMap::new();
    let mut tlas_lo_owner: HashMap<Value, Vec<usize>> = HashMap::new();

    for (qidx, meta) in surviving.iter().enumerate() {
        for &v in &meta.committed_inst_vals {
            if let Some(&prev) = inst_owner.get(&v)
                && prev != qidx
            {
                inst_ambig.insert(v);
            } else {
                inst_owner.insert(v, qidx);
            }
        }
        for &v in &meta.committed_tri_vals {
            if let Some(&prev) = tri_owner.get(&v)
                && prev != qidx
            {
                tri_ambig.insert(v);
            } else {
                tri_owner.insert(v, qidx);
            }
        }
        for &v in &meta.tlas_shr8_lo_vals {
            let e = tlas_shr8_owner.entry(v).or_default();
            if !e.contains(&qidx) {
                e.push(qidx);
            }
        }
        for &v in &meta.tlas_lo_vals {
            let e = tlas_lo_owner.entry(v).or_default();
            if !e.contains(&qidx) {
                e.push(qidx);
            }
        }
    }
    for v in inst_ambig {
        inst_owner.remove(&v);
    }
    for v in tri_ambig {
        tri_owner.remove(&v);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Resolved {
        Query(usize),
        Zero,
        Unknown,
    }

    let resolve_unique_query = |start: Value,
                                owner: &HashMap<Value, usize>,
                                merge_block: usize,
                                max_rpo: usize|
     -> Resolved {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        let mut found: Option<usize> = None;
        let mut saw_zero = false;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 24 {
                return Resolved::Unknown;
            }
            if let Some(&qidx) = owner.get(&v) {
                if ir.rpo[plan.query_list[qidx].header] >= max_rpo {
                    return Resolved::Unknown;
                }
                match found {
                    None => found = Some(qidx),
                    Some(prev) if prev == qidx => {}
                    Some(_) => return Resolved::Unknown,
                }
                continue;
            }
            if let Some(&site) = ir.def_inst.get(&v) {
                let inst = ir.inst(site);
                let is_guarded = st.guards[site.0][site.1].is_some();
                if is_guarded
                    && let Some(old_v) = inst.writes.iter().find_map(|&(wr, wv)| {
                        if wv == v && matches!(wr, Reg::V(_)) {
                            inst.read(wr)
                        } else {
                            None
                        }
                    })
                {
                    work.push(old_v);
                }
                match (inst.name(), &inst.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        if const_u32(&val.src[0]) == Some(0) {
                            saw_zero = true;
                        } else if let Some(s) = read_op(inst, &val.src[0]) {
                            work.push(s);
                        } else {
                            return Resolved::Unknown;
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        if const_u32(&src[0]) == Some(0) {
                            saw_zero = true;
                        } else if let Some(s) = read_op(inst, &src[0]) {
                            work.push(s);
                        } else {
                            return Resolved::Unknown;
                        }
                    }
                    ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
                        let mut handled = false;
                        if const_u32(&val.src[0]) == Some(0)
                            && let Some(s) = read_op(inst, &val.src[1])
                        {
                            saw_zero = true;
                            work.push(s);
                            handled = true;
                        } else if const_u32(&val.src[1]) == Some(0)
                            && let Some(s) = read_op(inst, &val.src[0])
                        {
                            saw_zero = true;
                            work.push(s);
                            handled = true;
                        }
                        if !handled {
                            return Resolved::Unknown;
                        }
                    }
                    _ => return Resolved::Unknown,
                }
            } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
                if pb == merge_block || ir.rpo[pb] >= max_rpo {
                    return Resolved::Unknown;
                }
                for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pr] != usize::MAX {
                        work.push(arg);
                    }
                }
            } else {
                return Resolved::Unknown;
            }
        }
        match (found, saw_zero) {
            (Some(q), _) => Resolved::Query(q),
            (None, true) => Resolved::Zero,
            (None, false) => Resolved::Unknown,
        }
    };

    let val_tlas_queries = |start: Value,
                            owner: &HashMap<Value, Vec<usize>>,
                            merge_block: usize,
                            max_rpo: usize|
     -> HashSet<usize> {
        let mut out = HashSet::new();
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !seen.insert(v) || seen.len() > 24 {
                continue;
            }
            if let Some(qs) = owner.get(&v) {
                for &q in qs {
                    if ir.rpo[plan.query_list[q].header] < max_rpo {
                        out.insert(q);
                    }
                }
                continue;
            }
            if let Some(&site) = ir.def_inst.get(&v) {
                let inst = ir.inst(site);
                if st.guards[site.0][site.1].is_some()
                    && let Some(old_v) = inst.writes.iter().find_map(|&(wr, wv)| {
                        if wv == v && matches!(wr, Reg::V(_)) {
                            inst.read(wr)
                        } else {
                            None
                        }
                    })
                {
                    work.push(old_v);
                }
                match (inst.name(), &inst.fields) {
                    ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                        if !val.src.is_empty() =>
                    {
                        if let Some(s) = read_op(inst, &val.src[0]) {
                            work.push(s);
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        if let Some(s) = read_op(inst, &src[0]) {
                            work.push(s);
                        }
                    }
                    _ => {}
                }
            } else if let Some(&(pb, pi)) = ir.def_phi.get(&v)
                && pb != merge_block
                && ir.rpo[pb] < max_rpo
            {
                for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pr] != usize::MAX {
                        work.push(arg);
                    }
                }
            }
        }
        out
    };

    for b in 0..p.blocks.len() {
        let max_rpo = ir.rpo[b];
        if max_rpo == usize::MAX
            || plan.skipped_blocks.contains(&b)
            || plan.by_header.contains_key(&b)
            || p.blocks[b].preds.len() < 2
        {
            continue;
        }
        let blk = &p.blocks[b];

        // 1. Find all `hit_inst` PHIs in `b` merging >= 2 lifted queries, grouped by `pred_query`.
        let mut inst_groups: BTreeMap<Vec<Option<usize>>, Vec<Value>> = BTreeMap::new();
        for phi in &blk.phis {
            if !matches!(phi.reg, Reg::V(_)) {
                continue;
            }
            let mut pred_q = Vec::with_capacity(blk.preds.len());
            let mut distinct = BTreeSet::new();
            let mut ok = true;
            for (&pr, &arg) in blk.preds.iter().zip(&phi.args) {
                if ir.rpo[pr] == usize::MAX {
                    pred_q.push(None);
                    continue;
                }
                match resolve_unique_query(arg, &inst_owner, b, max_rpo) {
                    Resolved::Query(q) => {
                        distinct.insert(q);
                        pred_q.push(Some(q));
                    }
                    Resolved::Zero => pred_q.push(None),
                    Resolved::Unknown => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && distinct.len() >= 2 {
                inst_groups.entry(pred_q).or_default().push(phi.value);
            }
        }
        if inst_groups.is_empty() {
            continue;
        }

        for (pred_query, inst_vals) in inst_groups {
            let queries: Vec<usize> = pred_query
                .iter()
                .flatten()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let query_set: HashSet<usize> = queries.iter().copied().collect();

            // 2. Find matching `hit_tri` PHIs in `b` agreeing with `pred_query`.
            let mut tri_roots: HashSet<Value> = HashSet::new();
            for phi in &blk.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let mut distinct = BTreeSet::new();
                let mut ok = true;
                for ((&pr, &arg), &expected) in
                    blk.preds.iter().zip(&phi.args).zip(&pred_query)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    match (resolve_unique_query(arg, &tri_owner, b, max_rpo), expected) {
                        (Resolved::Query(q), Some(eq)) if q == eq => {
                            distinct.insert(q);
                        }
                        (Resolved::Zero, _) => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && distinct.len() >= 2 {
                    tri_roots.insert(phi.value);
                }
            }

            // 3. Find merged `tlas_shr8_lo` (or direct `tlas_lo`) PHIs in `b` covering >= 2 queries in `query_set`.
            let mut tlas_shr8_phis: Vec<Value> = Vec::new();
            let mut tlas_lo_phis: Vec<Value> = Vec::new();
            for phi in &blk.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let mut shr_matched = HashSet::new();
                let mut lo_matched = HashSet::new();
                for ((&pr, &arg), &expected) in
                    blk.preds.iter().zip(&phi.args).zip(&pred_query)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    let Some(eq) = expected else { continue };
                    if val_tlas_queries(arg, &tlas_shr8_owner, b, max_rpo).contains(&eq) {
                        shr_matched.insert(eq);
                    }
                    if val_tlas_queries(arg, &tlas_lo_owner, b, max_rpo).contains(&eq) {
                        lo_matched.insert(eq);
                    }
                }
                if shr_matched.len() >= 2 && shr_matched.is_subset(&query_set) {
                    tlas_shr8_phis.push(phi.value);
                }
                if lo_matched.len() >= 2 && lo_matched.is_subset(&query_set) {
                    tlas_lo_phis.push(phi.value);
                }
            }

            // Expand `tlas_shr8_phis` forward to `v_lshlrev_b64(..., 8, ...)` / `s_lshl_b64(..., 8)`.
            let mut merged_tlas_lo_vals: HashSet<Value> = tlas_lo_phis.into_iter().collect();
            let mut shr_seen: HashSet<Value> = tlas_shr8_phis.iter().copied().collect();
            let mut shr_work: Vec<Value> = tlas_shr8_phis;
            while let Some(v) = shr_work.pop() {
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !ir.dominates(b, u.0)
                            || plan.skipped_blocks.contains(&u.0)
                            || plan.by_header.contains_key(&u.0)
                        {
                            continue;
                        }
                        let ui = ir.inst(u);
                        match (ui.name(), &ui.fields) {
                            ("v_mov_b32" | "s_mov_b32", _)
                                if ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r)) =>
                            {
                                if let Some(w) = primary_write(ui)
                                    && shr_seen.insert(w)
                                {
                                    shr_work.push(w);
                                }
                            }
                            (
                                "v_lshlrev_b64",
                                Fields::Valu(val),
                            ) if val.src.len() >= 2
                                && const_u32(&val.src[0]) == Some(8)
                                && read_op_word(ui, &val.src[1], 0) == Some(v) =>
                            {
                                if let Some(Operand::Vector { reg, .. }) = val.dst
                                    && let Some(w) = ui.write(Reg::V(reg))
                                {
                                    merged_tlas_lo_vals.insert(w);
                                }
                            }
                            (
                                "s_lshl_b64",
                                Fields::Sop {
                                    src,
                                    dst: Some(Operand::Scalar { code, .. }),
                                    ..
                                },
                            ) if src.len() >= 2
                                && const_u32(&src[1]) == Some(8)
                                && read_op_word(ui, &src[0], 0) == Some(v) =>
                            {
                                if let Some(w) = ui.write(Reg::S(*code)) {
                                    merged_tlas_lo_vals.insert(w);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(puses) = ir.phi_uses.get(&v) {
                    for &(pb, pi) in puses {
                        if ir.dominates(b, pb)
                            && !plan.skipped_blocks.contains(&pb)
                            && !plan.by_header.contains_key(&pb)
                        {
                            let pv = p.blocks[pb].phis[pi].value;
                            if shr_seen.insert(pv) {
                                shr_work.push(pv);
                            }
                        }
                    }
                }
            }
            // Expand `merged_tlas_lo_vals` through direct copies in dominated blocks.
            let mut lo_work: Vec<Value> = merged_tlas_lo_vals.iter().copied().collect();
            while let Some(v) = lo_work.pop() {
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !ir.dominates(b, u.0) {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if matches!(ui.name(), "v_mov_b32" | "s_mov_b32")
                            && ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r))
                            && let Some(w) = primary_write(ui)
                            && merged_tlas_lo_vals.insert(w)
                        {
                            lo_work.push(w);
                        }
                    }
                }
            }
            if merged_tlas_lo_vals.is_empty() {
                continue;
            }

            // 4. Match all post-merge attribute loads in blocks dominated by `b`!
            let post_sites: Vec<Site> = (0..p.blocks.len())
                .filter(|&sb| {
                    ir.dominates(b, sb)
                        && !plan.skipped_blocks.contains(&sb)
                        && !plan.by_header.contains_key(&sb)
                })
                .flat_map(|sb| (0..p.blocks[sb].insts.len()).map(move |si| (sb, si)))
                .filter(|s| !plan.dead_sites.contains_key(s) && !plan.attr_loads.contains_key(s))
                .collect();

            let inst_roots: HashSet<Value> = inst_vals.into_iter().collect();
            let merged_tlas = TlasInfo {
                kind: TlasKind::Table((0, 0)),
                load_site: (b, 0),
                tlas_lo_vals: merged_tlas_lo_vals,
                tlas_shr8_lo_vals: HashSet::new(),
            };
            let post_blocks: HashSet<usize> = post_sites.iter().map(|&(pb, _)| pb).collect();
            let mut merged_attrs = Vec::new();
            let mut merged_dead = Vec::new();
            match find_attr_loads(
                ir,
                st,
                &post_sites,
                &post_blocks,
                &merged_tlas,
                &inst_roots,
                &tri_roots,
                false,
                &mut merged_attrs,
                &mut merged_dead,
                meets,
            ) {
                Ok(()) if !merged_attrs.is_empty() || !merged_dead.is_empty() => {
                    let midx = plan.merged_queries.len();
                    if why {
                        eprintln!(
                            "HWRT-MERGE M{midx}: block=B{b} queries={queries:?} attrs={} dead={}",
                            merged_attrs.len(),
                            merged_dead.len(),
                        );
                    }
                    plan.merged_queries.push(MergedQuery {
                        merge_block: b,
                        queries,
                        pred_query,
                    });
                    plan.merged_by_block.entry(b).or_default().push(midx);
                    for ds in merged_dead {
                        plan.dead_sites.insert(ds, 0);
                    }
                    for (site, mut al) in merged_attrs {
                        al.source = AttrSource::Merged(midx);
                        plan.attr_loads.insert(site, al);
                    }
                }
                Ok(()) => {}
                Err(reason) => {
                    if why {
                        eprintln!("HWRT-MERGE-SKIP at B{b} queries={queries:?}: {reason}");
                    }
                }
            }
        }
    }
}

/// Builds the execution condition `(reach ∧ guard)` holding at `site`.
pub(super) fn make_load_cond(st: &crate::structure::Structured, site: Site) -> Vec<(Bool, bool)> {
    let mut cond = Vec::with_capacity(2);
    let reach = st.reach[site.0];
    if reach != Bool::TRUE {
        cond.push((reach, true));
    }
    if let Some(g) = st.guards[site.0][site.1]
        && g != Bool::TRUE
        && g != reach
    {
        cond.push((g, true));
    }
    cond
}

/// If `v` is defined by a guarded VGPR instruction whose guard `def_g` can be
/// `false` when `load_cond` holds, returns `(Some(old_dst), new_can_reach)` where
/// `old_dst` is the pre-instruction VGPR value preserved for `!def_g` lanes and
/// `new_can_reach` is true iff `load_cond ∧ def_g` is satisfiable.
pub(super) fn guarded_vgpr_split(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    v: Value,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> (Option<Value>, bool) {
    let Some(&def_site) = ir.def_inst.get(&v) else {
        return (None, true);
    };
    let Some(def_g) = st.guards[def_site.0][def_site.1] else {
        return (None, true);
    };
    let inst = ir.inst(def_site);
    let old = inst.writes.iter().find_map(|&(wreg, wval)| {
        if wval == v && matches!(wreg, Reg::V(_)) {
            inst.read(wreg)
        } else {
            None
        }
    });
    let Some(old_v) = old else {
        return (None, true);
    };
    let mut c_false = load_cond.to_vec();
    c_false.push((def_g, false));
    if !st.bools.meet_seen(&c_false, meets) {
        return (None, true);
    }
    let mut c_true = load_cond.to_vec();
    c_true.push((def_g, true));
    let new_can_reach = st.bools.meet_seen(&c_true, meets);
    (Some(old_v), new_can_reach)
}

/// Returns true if `start` matches a member of `set` directly or via `mov` /
/// BDD-reachable guarded old-dst VGPR forwarding.
pub(super) fn in_set_guarded(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    set: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) || seen.len() > 24 {
            continue;
        }
        if set.contains(&cur) {
            return true;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push(ov);
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(s) = read_op(inst, &val.src[0]) {
                        work.push(s);
                    }
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(s) = read_op(inst, &src[0]) {
                        work.push(s);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Classifies 3 `global_load_dwordx3` BLAS triangle-vertex loads into `(v0, v1, v2)`
/// roles (`0` = shared origin subtracted by `v_sub_f32`, `1` = first cross-product edge
/// `v1 - v0`, `2` = second cross-product edge `v2 - v0`).
pub(super) fn classify_tri_vertex_loads(
    ir: &IrIndex<'_>,
    loads: [Site; 3],
    allowed_blocks: &HashSet<usize>,
) -> [u8; 3] {
    // Follow each load's `.x` (dword 0) through PHIs and scaling `v_mul_f32` to `v_sub_f32`.
    let mut sub_src1_count = [0usize; 3];
    let mut sub_dsts: [Vec<Value>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    for (idx, &site) in loads.iter().enumerate() {
        let Some(w0) = primary_write(ir.inst(site)) else { continue };
        let mut seen = HashSet::new();
        let mut work = vec![w0];
        while let Some(v) = work.pop() {
            if !seen.insert(v) || seen.len() > 32 {
                continue;
            }
            if let Some(us) = ir.inst_uses.get(&v) {
                for &u in us {
                    if !allowed_blocks.contains(&u.0) {
                        continue;
                    }
                    let ui = ir.inst(u);
                    match (ui.name(), &ui.fields) {
                        ("v_sub_f32", Fields::Valu(val)) if val.src.len() >= 2 => {
                            if read_op(ui, &val.src[1]) == Some(v) {
                                sub_src1_count[idx] += 1;
                            } else if read_op(ui, &val.src[0]) == Some(v)
                                && let Some(dw) = primary_write(ui)
                            {
                                sub_dsts[idx].push(dw);
                            }
                        }
                        ("v_mul_f32" | "v_mov_b32", _) => {
                            if ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r))
                                && let Some(dw) = primary_write(ui)
                            {
                                work.push(dw);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Some(ps) = ir.phi_uses.get(&v) {
                for &(pb, pi) in ps {
                    if allowed_blocks.contains(&pb) {
                        work.push(ir.p.blocks[pb].phis[pi].value);
                    }
                }
            }
        }
    }

    // `v0` is the vertex subtracted from both `v1` and `v2` (`sub_src1_count >= 2`).
    let Some(v0_idx) = (0..3).max_by_key(|&i| sub_src1_count[i]).filter(|&i| sub_src1_count[i] >= 2) else {
        // Fallback matching `CS_RaytraceVBuffer` standard emit order `(v1, v0, v2)`.
        return [1, 0, 2];
    };
    let others: Vec<usize> = (0..3).filter(|&i| i != v0_idx).collect();
    // Distinguish `v1` from `v2`: normalized `e1.x = (v1 - v0).x` feeds `src[0]` of
    // `v_mad_f32(..., neg: 4)` (`e1.x * e2.y - e1.y * e2.x`), whereas `e2.x` feeds `src[1]`.
    let feeds_mad_src0 = |idx: usize| -> bool {
        let mut seen = HashSet::new();
        let mut work = sub_dsts[idx].clone();
        while let Some(v) = work.pop() {
            if !seen.insert(v) || seen.len() > 24 {
                continue;
            }
            if let Some(us) = ir.inst_uses.get(&v) {
                for &u in us {
                    if !allowed_blocks.contains(&u.0) {
                        continue;
                    }
                    let ui = ir.inst(u);
                    match (ui.name(), &ui.fields) {
                        ("v_mad_f32", Fields::Valu(val))
                            if val.neg == 4
                                && val.src.len() >= 2
                                && read_op(ui, &val.src[0]) == Some(v) =>
                        {
                            return true;
                        }
                        ("v_mul_f32" | "v_mov_b32", _) => {
                            if ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r))
                                && let Some(dw) = primary_write(ui)
                            {
                                work.push(dw);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    };
    let (v1_idx, v2_idx) = if feeds_mad_src0(others[0]) {
        (others[0], others[1])
    } else if feeds_mad_src0(others[1]) {
        (others[1], others[0])
    } else {
        (others[0], others[1])
    };
    let mut roles = [0u8; 3];
    roles[v0_idx] = 0;
    roles[v1_idx] = 1;
    roles[v2_idx] = 2;
    roles
}

pub(super) fn expand_ptr_vals(ir: &IrIndex<'_>, roots: &HashSet<Value>, allowed_blocks: &HashSet<usize>) -> HashSet<Value> {
    let mut set = roots.clone();
    let mut work: Vec<Value> = roots.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !allowed_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                // Only follow `v_mov_b32` / `s_mov_b32` copies where `v` is the explicit
                // source operand — never an implicit old-destination VGPR overwrite
                // (e.g. `v_mov_b32 v_inst, v_zero` resetting the register for a later query!).
                if matches!(ui.name(), "v_mov_b32" | "s_mov_b32")
                    && ui
                        .reads
                        .iter()
                        .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                    && let Some(w) = primary_write(ui)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if allowed_blocks.contains(&pb) {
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

/// Matches `((ptr >> 3) << 6)` in either vector (`v_lshlrev_b64` + `v_lshrrev_b32`)
/// or scalar (`s_lshl_b64` + `s_lshr_b32`) form, stepping through BDD-reachable
/// guarded old-dst VGPR overwrites (e.g. disjoint `s_andn2` branches).
pub(super) fn match_node_byte_offset(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    ptr_set: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 24 {
            continue;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, v, load_cond, meets);
        if let Some(ov) = old_v {
            work.push(ov);
        }
        if !new_ok {
            continue;
        }
        let Some(&site) = ir.def_inst.get(&v) else {
            continue;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                if let Some(s) = read_op(inst, &val.src[0]) {
                    work.push(s);
                }
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(s) = read_op(inst, &src[0]) {
                    work.push(s);
                }
            }
            ("v_lshlrev_b64", Fields::Valu(val))
                if val.src.len() >= 2 && const_u32(&val.src[0]) == Some(6) =>
            {
                if let Some(src_lo0) = read_op_word(inst, &val.src[1], 0) {
                    let mut shr_seen = HashSet::new();
                    let mut shr_work = vec![src_lo0];
                    while let Some(src_lo) = shr_work.pop() {
                        if !shr_seen.insert(src_lo) || shr_seen.len() > 16 {
                            continue;
                        }
                        let (so, sn) = guarded_vgpr_split(ir, st, src_lo, load_cond, meets);
                        if let Some(ov) = so {
                            shr_work.push(ov);
                        }
                        if !sn {
                            continue;
                        }
                        if let Some(&shr_site) = ir.def_inst.get(&src_lo) {
                            let shr_inst = ir.inst(shr_site);
                            if shr_inst.name() == "v_mov_b32"
                                && let Fields::Valu(mv) = &shr_inst.fields
                                && mv.src.len() == 1
                                && let Some(ms) = read_op(shr_inst, &mv.src[0])
                            {
                                shr_work.push(ms);
                            } else if shr_inst.name() == "v_lshrrev_b32"
                                && let Fields::Valu(sv) = &shr_inst.fields
                                && sv.src.len() >= 2
                                && const_u32(&sv.src[0]) == Some(3)
                                && let Some(ptr) = read_op(shr_inst, &sv.src[1])
                                && in_set_guarded(ir, st, ptr, ptr_set, load_cond, meets)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            ("s_lshl_b64", Fields::Sop { src, .. })
                if src.len() >= 2 && const_u32(&src[1]) == Some(6) =>
            {
                if let Some(src_lo) = read_op_word(inst, &src[0], 0) {
                    let src_lo = ir.strip_mov(src_lo);
                    if let Some(&shr_site) = ir.def_inst.get(&src_lo) {
                        let shr_inst = ir.inst(shr_site);
                        if shr_inst.name() == "s_lshr_b32"
                            && let Fields::Sop { src: sv, .. } = &shr_inst.fields
                            && sv.len() >= 2
                            && const_u32(&sv[1]) == Some(3)
                            && let Some(ptr) = read_op(shr_inst, &sv[0])
                            && in_set_guarded(ir, st, ptr, ptr_set, load_cond, meets)
                        {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// One step of stripping a small constant byte offset (`< 256`) added via
/// `v_or_b32`, `s_or_b32`, `v_add_co_u32`, `v_add_nc_u32`, or `s_add_u32`.
pub(super) fn peel_const_byte_offset_step(inst: &Inst) -> Option<(Value, u32)> {
    match (inst.name(), &inst.fields) {
        ("v_or_b32" | "v_add_co_u32" | "v_add_nc_u32", Fields::Valu(val)) if val.src.len() >= 2 => {
            if let Some(k) = const_u32(&val.src[0])
                && k < 256
                && let Some(r) = read_op(inst, &val.src[1])
            {
                return Some((r, k));
            }
            if let Some(k) = const_u32(&val.src[1])
                && k < 256
                && let Some(r) = read_op(inst, &val.src[0])
            {
                return Some((r, k));
            }
        }
        ("s_or_b32" | "s_add_u32", Fields::Sop { src, .. }) if src.len() >= 2 => {
            if let Some(k) = const_u32(&src[0])
                && k < 256
                && let Some(r) = read_op(inst, &src[1])
            {
                return Some((r, k));
            }
            if let Some(k) = const_u32(&src[1])
                && k < 256
                && let Some(r) = read_op(inst, &src[0])
            {
                return Some((r, k));
            }
        }
        _ => {}
    }
    None
}

/// Strips small constant byte offsets (`< 256`) added via `v_or_b32`, `s_or_b32`,
/// or `v_add_co_u32`/`v_add_nc_u32`/`s_add_u32`.
pub(super) fn strip_const_byte_offset(ir: &IrIndex<'_>, mut v: Value, initial_off: i16) -> (Value, u32) {
    let mut off = initial_off.max(0) as u32;
    for _ in 0..4 {
        v = ir.strip_mov(v);
        let Some(&site) = ir.def_inst.get(&v) else {
            break;
        };
        if let Some((next, k)) = peel_const_byte_offset_step(ir.inst(site)) {
            off += k;
            v = next;
            continue;
        }
        break;
    }
    (v, off)
}

/// Matches a TLAS base value (possibly plus a small constant byte offset `< 256`),
/// stepping through `mov` and BDD-reachable guarded old-dst VGPR overwrites.
pub(super) fn match_tlas_base_with_off(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    tlas_lo_vals: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<u32> {
    let mut seen = HashSet::new();
    let mut work = vec![(start, 0u32)];
    while let Some((cur, off)) = work.pop() {
        if !seen.insert((cur, off)) || seen.len() > 24 {
            continue;
        }
        if tlas_lo_vals.contains(&cur) {
            return Some(off);
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push((ov, off));
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            if let Some((next, k)) = peel_const_byte_offset_step(inst) {
                work.push((next, off + k));
            } else if inst.name() == "v_mov_b32"
                && let Fields::Valu(val) = &inst.fields
                && val.src.len() == 1
                && let Some(s) = read_op(inst, &val.src[0])
            {
                work.push((s, off));
            } else if inst.name() == "s_mov_b32"
                && let Fields::Sop { src, .. } = &inst.fields
                && src.len() == 1
                && let Some(s) = read_op(inst, &src[0])
            {
                work.push((s, off));
            }
        }
    }
    None
}

/// Matches `addr = tlas_base + ((inst_ptr >> 3) << 6) + byte_off` (vector OR scalar),
/// tracing through PHI nodes inside `site_blocks` AND BDD-reachable guarded old-dst
/// VGPR overwrites (e.g. disjoint `s_andn2` branches).
#[allow(clippy::too_many_arguments)]
pub(super) fn match_instance_addr(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    addr_lo: Value,
    _addr_hi: Value,
    inst_off: i16,
    tlas: &TlasInfo,
    inst_ptrs: &HashSet<Value>,
    site_blocks: &HashSet<usize>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<u32> {
    let off0 = inst_off.max(0) as u32;
    let mut seen = HashSet::new();
    let mut work = vec![(addr_lo, off0)];
    while let Some((cur, off)) = work.pop() {
        if !seen.insert((cur, off)) || seen.len() > 32 {
            continue;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push((ov, off));
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            if let Some((next, k)) = peel_const_byte_offset_step(inst) {
                work.push((next, off + k));
            }
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(s) = read_op(inst, &val.src[0]) {
                        work.push((s, off));
                    }
                    continue;
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(s) = read_op(inst, &src[0]) {
                        work.push((s, off));
                    }
                    continue;
                }
                _ => {}
            }
            let pair = match (inst.name(), &inst.fields) {
                ("v_add_co_u32" | "v_add_nc_u32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    read_op(inst, &v.src[0]).zip(read_op(inst, &v.src[1]))
                }
                ("s_add_u32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    read_op(inst, &src[0]).zip(read_op(inst, &src[1]))
                }
                _ => None,
            };
            if let Some((a, b)) = pair {
                for (x, y) in [(a, b), (b, a)] {
                    if match_node_byte_offset(ir, st, x, inst_ptrs, load_cond, meets)
                        && let Some(extra) = match_tlas_base_with_off(
                            ir,
                            st,
                            y,
                            &tlas.tlas_lo_vals,
                            load_cond,
                            meets,
                        )
                    {
                        return Some(off + extra);
                    }
                }
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&cur)
            && site_blocks.contains(&pb)
        {
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push((arg, off));
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(super) enum TriNodeOff {
    Fixed(u32),
    /// Dynamic `52 + 4 * subtri` (or `cndmask(52, 52 + 4*subtri, subtri < 2)`) for `PrimitiveIndex`.
    PrimIdDynamic,
    /// `(blas_base << 8) + off` (BLAS header word, e.g. `+60` quantization/rotation header).
    BlasHeader(u32),
    /// `(blas_base << 8) + ((tri_ptr >> 3) << 6) + (12 * vtx_idx)` (triangle vertex position).
    VertexDynamic,
}

/// Matches `addr = (blas_base << 8) + ((tri_ptr >> 3) << 6) + off` (or `(blas_base << 8) + off`).
#[allow(clippy::too_many_arguments)]
pub(super) fn match_blas_tri_addr(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    addr_lo: Value,
    _addr_hi: Value,
    inst_off: i16,
    blas_bases: &HashSet<Value>,
    tri_ptrs: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<TriNodeOff> {
    if blas_bases.is_empty() {
        return None;
    }
    let is_blas_shl8 = |start: Value, meets: &mut crate::structure::Meets| -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(x) = work.pop() {
            if !seen.insert(x) || seen.len() > 16 {
                continue;
            }
            let (ov, new_ok) = guarded_vgpr_split(ir, st, x, load_cond, meets);
            if let Some(o) = ov {
                work.push(o);
            }
            if !new_ok {
                continue;
            }
            let Some(&s) = ir.def_inst.get(&x) else { continue };
            let si = ir.inst(s);
            if si.name() == "v_mov_b32"
                && let Fields::Valu(mv) = &si.fields
                && mv.src.len() == 1
                && let Some(ms) = read_op(si, &mv.src[0])
            {
                work.push(ms);
                continue;
            }
            if si.name() == "v_lshlrev_b64"
                && let Fields::Valu(sv) = &si.fields
                && sv.src.len() >= 2
                && const_u32(&sv.src[0]) == Some(8)
                && read_op_word(si, &sv.src[1], 0)
                    .is_some_and(|bv| in_set_guarded(ir, st, bv, blas_bases, load_cond, meets))
            {
                return true;
            }
        }
        false
    };

    let is_tri_node_base = |v: Value, meets: &mut crate::structure::Meets| -> bool {
        let v = ir.strip_mov(v);
        let Some(&s) = ir.def_inst.get(&v) else { return false };
        let si = ir.inst(s);
        if !matches!(si.name(), "v_add_co_u32" | "v_add_nc_u32") {
            return false;
        }
        let Fields::Valu(sv) = &si.fields else { return false };
        if sv.src.len() < 2 {
            return false;
        }
        let (Some(sa), Some(sb)) = (read_op(si, &sv.src[0]), read_op(si, &sv.src[1])) else {
            return false;
        };
        (is_blas_shl8(sa, meets) && match_node_byte_offset(ir, st, sb, tri_ptrs, load_cond, meets))
            || (is_blas_shl8(sb, meets) && match_node_byte_offset(ir, st, sa, tri_ptrs, load_cond, meets))
    };

    let is_mul12 = |v: Value| -> bool {
        let v = ir.strip_mov(v);
        let Some(&s) = ir.def_inst.get(&v) else { return false };
        let si = ir.inst(s);
        matches!(si.name(), "v_mul_u32_u24" | "v_mul_lo_u32")
            && matches!(&si.fields, Fields::Valu(sv) if sv.src.len() >= 2 && (const_u32(&sv.src[0]) == Some(12) || const_u32(&sv.src[1]) == Some(12)))
    };

    let mut seen = HashSet::new();
    let mut work = vec![(addr_lo, inst_off.max(0) as u32)];
    while let Some((base_lo, off)) = work.pop() {
        if !seen.insert((base_lo, off)) || seen.len() > 24 {
            continue;
        }
        let (ov, new_ok) = guarded_vgpr_split(ir, st, base_lo, load_cond, meets);
        if let Some(o) = ov {
            work.push((o, off));
        }
        if !new_ok {
            continue;
        }
        // Case 0: Direct BLAS header load `(blas_base << 8) + off` (e.g. offset 60).
        if is_blas_shl8(base_lo, meets) {
            return Some(TriNodeOff::BlasHeader(off));
        }

        let Some(&site) = ir.def_inst.get(&base_lo) else { continue };
        let inst = ir.inst(site);
        if let Some((next, k)) = peel_const_byte_offset_step(inst) {
            work.push((next, off + k));
        }
        if inst.name() == "v_mov_b32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() == 1
            && let Some(s) = read_op(inst, &val.src[0])
        {
            work.push((s, off));
            continue;
        }
        if !matches!(inst.name(), "v_add_co_u32" | "v_add_nc_u32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() < 2 {
            continue;
        }
        let (Some(a), Some(b)) = (read_op(inst, &v.src[0]), read_op(inst, &v.src[1])) else {
            continue;
        };

        // Case C: `v_add_co_u32(v_mul_u32_u24(12, vtx_idx), tri_node_base)` (triangle vertex fetch).
        if off == 0
            && ((is_mul12(a) && is_tri_node_base(b, meets))
                || (is_mul12(b) && is_tri_node_base(a, meets)))
        {
            return Some(TriNodeOff::VertexDynamic);
        }

        for (x, y) in [(a, b), (b, a)] {
            if !is_blas_shl8(x, meets) {
                continue;
            }
            // Case A: `y` is directly `((tri_ptr >> 3) << 6)` -> fixed byte offset `off`!
            if match_node_byte_offset(ir, st, y, tri_ptrs, load_cond, meets) {
                return Some(TriNodeOff::Fixed(off));
            }
            // Case B: `y` is `v_add_co_u32(subtri_off, (tri_ptr >> 3) << 6)` where
            //         `subtri_off` is `v_cndmask(52, v_lshl_add_u32(subtri, 2, 52), ...)` or `v_lshl_add_u32(subtri, 2, 52)`!
            let y = ir.strip_mov(y);
            if let Some(&ys) = ir.def_inst.get(&y) {
                let yi = ir.inst(ys);
                if matches!(yi.name(), "v_add_co_u32" | "v_add_nc_u32")
                    && let Fields::Valu(yv) = &yi.fields
                    && yv.src.len() >= 2
                    && let (Some(ya), Some(yb)) = (read_op(yi, &yv.src[0]), read_op(yi, &yv.src[1]))
                {
                    for (p1, p2) in [(ya, yb), (yb, ya)] {
                        if match_node_byte_offset(ir, st, p1, tri_ptrs, load_cond, meets)
                            && is_prim_id_subtri_offset(ir, p2)
                        {
                            return Some(TriNodeOff::PrimIdDynamic);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Checks if `v` is the primitive-index sub-triangle byte offset (`52 + 4 * (tri & 7)`
/// or `cndmask(52, 52 + 4 * subtri, 2 > subtri)`).
pub(super) fn is_prim_id_subtri_offset(ir: &IrIndex<'_>, v: Value) -> bool {
    let v = ir.strip_mov(v);
    let Some(&s) = ir.def_inst.get(&v) else { return false };
    let inst = ir.inst(s);
    match (inst.name(), &inst.fields) {
        ("v_lshl_add_u32", Fields::Valu(val))
            if val.src.len() >= 3
                && const_u32(&val.src[1]) == Some(2)
                && const_u32(&val.src[2]) == Some(52) =>
        {
            true
        }
        ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
            if const_u32(&val.src[0]) == Some(52)
                && let Some(r) = read_op(inst, &val.src[1])
            {
                return is_prim_id_subtri_offset(ir, r);
            }
            if const_u32(&val.src[1]) == Some(52)
                && let Some(r) = read_op(inst, &val.src[0])
            {
                return is_prim_id_subtri_offset(ir, r);
            }
            false
        }
        _ => false,
    }
}

/// Checks if `blas_base_val` explicitly flows into the address of any
/// `global_load_*` inside `allowed_blocks` that is NOT already in
/// `handled_loads` (e.g. vertex position or quantization scale fetch in
/// `CS_RaytraceVBuffer`).
pub(super) fn blas_base_has_unhandled_load(
    ir: &IrIndex<'_>,
    start: Value,
    handled_loads: &HashSet<Site>,
    allowed_blocks: &HashSet<usize>,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !allowed_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                // Ignore implicit old-dst VGPR reads (register reuse under guard)!
                let explicitly_read = ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg));
                if !explicitly_read {
                    continue;
                }
                if ui.name().starts_with("global_load_") {
                    if !handled_loads.contains(&u) {
                        if std::env::var("VICTORY_HW_RT_WHY").ok().as_deref() == Some("2") {
                            eprintln!(
                                "  HWRT-WHY2 unhandled BLAS load at B{}:{} ({:#x}) {}",
                                u.0, u.1, ui.machine.offset, ui.name()
                            );
                        }
                        return true;
                    }
                    continue;
                }
                // Only propagate pointer taint through integer/address-calculation/copy ops
                // (never through floating-point math when a dead address register merges with
                // a float on a disjoint control-flow path!).
                let is_addr_op = matches!(
                    ui.name(),
                    "v_mov_b32"
                        | "v_cndmask_b32"
                        | "v_lshlrev_b64"
                        | "v_lshrrev_b64"
                        | "v_lshlrev_b32"
                        | "v_lshrrev_b32"
                        | "v_add_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_add_nc_u32"
                        | "v_sub_co_u32"
                        | "v_sub_co_ci_u32"
                        | "v_sub_nc_u32"
                        | "v_add3_u32"
                        | "v_lshl_add_u32"
                        | "v_or_b32"
                        | "v_and_b32"
                        | "v_xor_b32"
                        | "v_and_or_b32"
                        | "v_or3_b32"
                        | "v_bfi_b32"
                        | "v_bfe_u32"
                );
                if !is_addr_op {
                    continue;
                }
                // Only propagate through vector data outputs (never scalar VCC/SCC carries!).
                for &(wreg, w) in &ui.writes {
                    if matches!(wreg, Reg::V(_)) {
                        work.push(w);
                    }
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if allowed_blocks.contains(&pb) && matches!(ir.p.blocks[pb].phis[pi].reg, Reg::V(_)) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Step 10: Dead Pre-Loop Setup Elimination
// ---------------------------------------------------------------------------

/// Marks pre-loop TLAS+48 root load and LDS stack-init `ds_write_b32` /
/// `v_mbcnt_lo_u32_b32` as dead when all their uses lie inside `loop_blocks`
/// (eliminating `SLOT_MEMORY`, LDS, and wave64 `v_mbcnt` from lifted shaders!).
pub(super) fn collect_dead_preloop_sites(
    ir: &IrIndex<'_>,
    tlas: &TlasInfo,
    header: usize,
    loop_blocks: &HashSet<usize>,
    dead_sites: &mut Vec<Site>,
) {
    // 1. Pre-loop `global_load_dword [TLAS + 48]` feeding `cur_node` PHI in `header`.
    for &lo_v in &tlas.tlas_lo_vals {
        let Some(uses) = ir.inst_uses.get(&lo_v) else { continue };
        for &u in uses {
            if loop_blocks.contains(&u.0) {
                continue;
            }
            let ui = ir.inst(u);
            if ui.name() == "s_or_b32"
                && let Fields::Sop { src, .. } = &ui.fields
                && src.iter().any(|o| const_u32(o) == Some(48))
                && let Some(or_w) = primary_write(ui)
            {
                // Follow `or_w` -> `v_mov_b32` -> `global_load_dword`!
                let mut cand = vec![or_w];
                let mut ci = 0;
                while ci < cand.len() {
                    let cv = cand[ci];
                    ci += 1;
                    if let Some(u2s) = ir.inst_uses.get(&cv) {
                        for &u2 in u2s {
                            if loop_blocks.contains(&u2.0) {
                                continue;
                            }
                            let u2i = ir.inst(u2);
                            if u2i.name() == "v_mov_b32"
                                && let Some(w2) = primary_write(u2i)
                                && !cand.contains(&w2)
                            {
                                cand.push(w2);
                            } else if u2i.name() == "global_load_dword"
                                && let Some(root_val) = primary_write(u2i)
                                && only_feeds_loop(ir, root_val, loop_blocks)
                            {
                                dead_sites.push(u2);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Pre-loop `ds_write_b32 v_sp, -1` and `v_mbcnt_lo_u32_b32` feeding `header` stack-ptr PHI!
    //    Look at all `header` PHIs whose entry value comes from `v_lshlrev_b32(..., 2, v_mbcnt)`!
    for phi in &ir.p.blocks[header].phis {
        let Some(entry_v) = ir.header_phi_entry_val(phi.value, loop_blocks) else {
            continue;
        };
        let sp = ir.strip_mov(entry_v);
        let Some(&shl_site) = ir.def_inst.get(&sp) else { continue };
        let shl_inst = ir.inst(shl_site);
        if shl_inst.name() != "v_lshlrev_b32" {
            continue;
        }
        let Fields::Valu(sv) = &shl_inst.fields else { continue };
        if sv.src.len() < 2 || const_u32(&sv.src[0]) != Some(2) {
            continue;
        }
        let Some(mb_v) = read_op(shl_inst, &sv.src[1]) else { continue };
        let Some(&mb_site) = ir.def_inst.get(&mb_v) else { continue };
        let mb_name = ir.inst(mb_site).name();
        // Wave32: `v_mbcnt_lo_u32_b32`; Wave64: `v_mbcnt_lo_u32_b32` -> `v_mbcnt_hi_u32_b32`.
        let mb_lo_pair = if mb_name == "v_mbcnt_lo_u32_b32" {
            None
        } else if mb_name == "v_mbcnt_hi_u32_b32" {
            if let Fields::Valu(mv) = &ir.inst(mb_site).fields
                && let Some(lo_op) = mv.src.get(1)
                && let Some(lo_v) = read_op(ir.inst(mb_site), lo_op)
                && let Some(&lo_site) = ir.def_inst.get(&lo_v)
                && ir.inst(lo_site).name() == "v_mbcnt_lo_u32_b32"
            {
                Some((lo_v, lo_site))
            } else {
                continue;
            }
        } else {
            continue;
        };
        // Helper: returns true if `v` has NO explicit instruction use outside `allowed_site` / `loop_blocks`
        // (ignoring implicit old-dst VGPR reads from guarded register reuse!).
        let only_explicitly_used_by = |v: Value, allowed_site: Site| -> bool {
            let inst_ok = ir.inst_uses.get(&v).is_none_or(|us| {
                us.iter().all(|&s| {
                    if s == allowed_site || loop_blocks.contains(&s.0) {
                        return true;
                    }
                    let ui = ir.inst(s);
                    !ui.reads
                        .iter()
                        .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                })
            });
            if !inst_ok {
                return false;
            }
            // Only allow PHI uses inside `loop_blocks` (or no PHI uses at all).
            ir.phi_uses
                .get(&v)
                .is_none_or(|ps| ps.iter().all(|&(pb, _)| loop_blocks.contains(&pb)))
        };

        // Check all uses of `sp` outside `loop_blocks`: if they are ONLY `ds_write_b32 sp, -1`
        // (and copies into `header`), mark the `ds_write_b32` dead!
        let mut ds_writes = Vec::new();
        let mut all_dead = true;
        if let Some(uses) = ir.inst_uses.get(&sp) {
            for &u in uses {
                if loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if !ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == sp && is_explicit_read(ui, reg))
                {
                    continue;
                }
                if ui.name() == "ds_write_b32"
                    && let Fields::Ds { data, .. } = &ui.fields
                    && data.first().and_then(|d| read_op(ui, d)).and_then(|dv| ir.const_val(dv)) == Some(u32::MAX)
                {
                    ds_writes.push(u);
                } else if ui.name() == "v_mov_b32"
                    && let Some(w) = primary_write(ui)
                    && only_feeds_loop(ir, w, loop_blocks)
                {
                    // Plain copy into the loop header.
                } else {
                    all_dead = false;
                }
            }
        }
        if all_dead && !ds_writes.is_empty() {
            dead_sites.extend(ds_writes);
            // Also check if `mb_v` has no other explicit uses outside `shl_site`!
            if only_explicitly_used_by(mb_v, shl_site) {
                dead_sites.push(mb_site);
                dead_sites.push(shl_site);
                if let Some((lo_v, lo_site)) = mb_lo_pair
                    && only_explicitly_used_by(lo_v, mb_site)
                {
                    dead_sites.push(lo_site);
                }
            }
        }
    }
}

/// Eliminates dead Template B pre-loop `v_writelane_b32` (wave-stack init) and
/// `v_mbcnt_lo/hi_u32_b32` instructions whose results are only used inside lifted loops.
pub(super) fn collect_dead_preloop_bvh32_sites(
    ir: &IrIndex<'_>,
    preloop_regs: &[Value],
    all_lifted_blocks: &HashSet<usize>,
    dead_sites: &mut HashMap<Site, u32>,
) {
    let mut visited = HashSet::new();
    let mut work: Vec<Value> = preloop_regs.to_vec();
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        let Some(&site) = ir.def_inst.get(&v) else {
            continue;
        };
        if all_lifted_blocks.contains(&site.0) {
            continue;
        }
        let inst = ir.inst(site);
        let name = inst.name();
        if !matches!(name, "v_writelane_b32" | "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") {
            continue;
        }
        // Only eliminate if every explicit use of `v` is inside `all_lifted_blocks` or an already-dead site!
        let only_dead = ir.inst_uses.get(&v).is_none_or(|us| {
            us.iter().all(|&u| {
                if all_lifted_blocks.contains(&u.0) || dead_sites.contains_key(&u) {
                    return true;
                }
                let ui = ir.inst(u);
                !ui.reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
            })
        }) && ir.phi_uses.get(&v).is_none_or(|ps| {
            ps.iter().all(|&(pb, _)| all_lifted_blocks.contains(&pb))
        });
        if only_dead {
            dead_sites.insert(site, 0);
            // For `v_writelane_b32` chain (`14 -> 13 -> 12`) or `v_mbcnt_hi -> v_mbcnt_lo`, follow inputs!
            for &(_, rv) in &inst.reads {
                work.push(rv);
            }
        }
    }
}

/// Returns true if every explicit transitive use of `start` is inside `loop_blocks`.
pub(super) fn only_feeds_loop(ir: &IrIndex<'_>, start: Value, loop_blocks: &HashSet<usize>) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if !ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                {
                    continue;
                }
                if ui.name() == "v_mov_b32"
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                } else {
                    return false;
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, _) in puses {
                if !loop_blocks.contains(&pb) {
                    return false;
                }
            }
        }
    }
    true
}

