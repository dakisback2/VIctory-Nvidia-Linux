//! Wave64-to-wave32 control-flow uniformity, barrier-safety verification, and
//! lane-uniform VGPR/guarded-`v_readfirstlane_b32` analysis for [`super`].

use std::collections::{HashMap, HashSet};

use super::LOCAL_WAVES;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Program, Reg, Value};
use crate::native::{NativeProgram, ResourceType, RootType};
use crate::resource::{Address, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(crate) fn all_lane_blocks(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
) -> Option<Vec<bool>> {
    all_lane_blocks_impl(p, st, waterfall_reads, false)
}

/// [`all_lane_blocks`] when all-lane LDS accesses are barrier-ordered: also discovers
/// wave-uniform branches in wave32 programs, including `v_cmp_*` on `ds_read_b32` at a
/// uniform address (such as `@lds[0]` tile-id broadcasts).
pub(crate) fn all_lane_blocks_ordered_lds(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
) -> Option<Vec<bool>> {
    all_lane_blocks_impl(p, st, waterfall_reads, true)
}

fn all_lane_blocks_impl(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
    ordered_lds: bool,
) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions_impl(p, st, waterfall_reads, ordered_lds)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions (including scalar-only `v_cmp_*`
/// whose inputs are proven wave-uniform). None with an indirect exit.
fn lane_regions(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
) -> Option<Vec<(usize, Vec<bool>)>> {
    lane_regions_impl(p, st, waterfall_reads, false)
}

/// Exact O(V + E) post-dominator tree over `succ` (virtual exit `n` connected to
/// every exitless block), matching the bitset fixed-point post-dominators 100%
/// identically including blocks that cannot reach any exit (infinite loops).
struct PostDom {
    n: usize,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl PostDom {
    fn build(succ: &[Vec<usize>]) -> Self {
        let n = succ.len();
        let exit = n;
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, s) in succ.iter().enumerate() {
            if s.is_empty() {
                rev[exit].push(b);
            } else {
                for &t in s {
                    rev[t].push(b);
                }
            }
        }
        // Reverse postorder from `exit` in the reverse CFG.
        let mut seen = vec![false; n + 1];
        let mut post = Vec::with_capacity(n + 1);
        let mut stack = vec![(exit, 0usize)];
        seen[exit] = true;
        while let Some(top) = stack.last_mut() {
            let (u, k) = *top;
            top.1 += 1;
            match rev[u].get(k) {
                Some(&v) if !seen[v] => {
                    seen[v] = true;
                    stack.push((v, 0));
                }
                Some(_) => {}
                None => {
                    post.push(u);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut rpo = vec![usize::MAX; n + 1];
        for (i, &u) in post.iter().enumerate() {
            rpo[u] = i;
        }
        // Cooper-Harvey-Kennedy immediate post-dominators on the reverse CFG.
        let mut ipdom = vec![usize::MAX; n + 1];
        ipdom[exit] = exit;
        let intersect = |ipdom: &[usize], mut a: usize, mut b: usize| -> usize {
            while a != b {
                while rpo[a] > rpo[b] {
                    a = ipdom[a];
                }
                while rpo[b] > rpo[a] {
                    b = ipdom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &post[1..] {
                let mut new_d = if succ[b].is_empty() { exit } else { usize::MAX };
                for &t in &succ[b] {
                    if ipdom[t] != usize::MAX {
                        new_d = if new_d == usize::MAX {
                            t
                        } else {
                            intersect(&ipdom, t, new_d)
                        };
                    }
                }
                if new_d != usize::MAX && ipdom[b] != new_d {
                    ipdom[b] = new_d;
                    changed = true;
                }
            }
        }
        // Euler tour on the `ipdom` tree for O(1) ancestry queries.
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &b in &post[1..] {
            let p = ipdom[b];
            if p != usize::MAX && p != b {
                children[p].push(b);
            }
        }
        let mut tin = vec![u32::MAX; n + 1];
        let mut tout = vec![0u32; n + 1];
        let mut timer = 0u32;
        let mut dfs = vec![(exit, 0usize)];
        tin[exit] = timer;
        timer += 1;
        while let Some((u, ci)) = dfs.last_mut() {
            let u = *u;
            if *ci < children[u].len() {
                let c = children[u][*ci];
                *ci += 1;
                tin[c] = timer;
                timer += 1;
                dfs.push((c, 0));
            } else {
                tout[u] = timer;
                dfs.pop();
            }
        }
        Self { n, tin, tout }
    }

    /// True iff `cand` strictly post-dominates `d` (matching `cand != d && pdom[d][cand]`).
    #[inline]
    fn strictly_postdom(&self, cand: usize, d: usize) -> bool {
        if cand == d {
            return false;
        }
        let td = self.tin[d];
        if td == u32::MAX {
            // `d` cannot reach any exit; bitset `pdom[d]` stays all-1s (`full`).
            return true;
        }
        let tc = self.tin[cand];
        cand < self.n && tc != u32::MAX && tc <= td && self.tout[d] <= self.tout[cand]
    }
}

fn lane_regions_impl(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
    ordered_lds: bool,
) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    let pdom = PostDom::build(&succ);
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let rpo = crate::ir::reverse_postorder(&p.blocks);
    let local_waves = LOCAL_WAVES.get();
    let mut uniform_cmps: HashSet<Value> = HashSet::new();
    let mut seen_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    loop {
        let mut regions: Vec<(usize, Vec<usize>, bool)> = Vec::new();
        for (d, e) in st.exits.iter().enumerate() {
            let LaneExit::Branch { when, .. } = *e else { continue };
            let uniform_branch = st.wide.contains(&d)
                || st.bools.support(when).iter().all(|a| match *a {
                    Atom::Uniform(_) => true,
                    Atom::Lane(v) => uniform_cmps.contains(&v),
                    _ => false,
                });
            if uniform_branch {
                continue; // a wave-wide or uniform branch: all lanes go the same way
            }
            // Blocks reachable from the lane branch before a strict post-dominator
            // of `d`. `d` itself is excluded from the stop condition (`b != d`) so
            // a divergent loop whose back edge returns to `d` (including a
            // self-loop or a loop latch) marks `d` and the whole loop body as
            // divergent rather than treating `d` as an all-lane block.
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen_stamp.fill(0);
                stamp = 1;
            }
            stack.clear();
            stack.extend(succ[d].iter().copied());
            let mut members = Vec::new();
            let mut has_self = false;
            while let Some(b) = stack.pop() {
                if seen_stamp[b] == stamp || pdom.strictly_postdom(b, d) {
                    continue;
                }
                seen_stamp[b] = stamp;
                members.push(b);
                if b == d {
                    has_self = true;
                }
                stack.extend(succ[b].iter().copied());
            }
            regions.push((d, members, has_self));
        }
        let materialize = |regions: Vec<(usize, Vec<usize>, bool)>| -> Vec<(usize, Vec<bool>)> {
            regions
                .into_iter()
                .map(|(d, members, _)| {
                    let mut mask = vec![false; n];
                    for b in members {
                        mask[b] = true;
                    }
                    (d, mask)
                })
                .collect()
        };
        if (!p.wave64 && !ordered_lds) || regions.is_empty() {
            return Some(materialize(regions));
        }
        let mut all = vec![true; n];
        for (_, members, _) in &regions {
            for &b in members {
                all[b] = false;
            }
        }
        // Monotone discovery of wave-uniform `v_cmp_*` (GFX10 has no scalar FP compare,
        // so uniform float tests compile to `v_cmp_* s[a:b], sX, const` + `s_and_b64 vcc, exec`,
        // and uniform loop counters often live in VGPRs such as `v37 = v45 + 1; v_cmp_lt_i32`).
        // With `ordered_lds`, also tracks barrier-ordered `ds_read_b32` at uniform addresses
        // (e.g. `@lds[0]` tile IDs).
        let is_pure_uniform_valu = |name: &str, v: &crate::gfx10::Valu| {
            v.dpp.is_none()
                && v.sdwa.is_none()
                && !name.starts_with("v_cmp")
                && !name.starts_with("v_cmpx")
                && !name.starts_with("v_mbcnt")
                && !name.contains("lane")
                && matches!(v.dst, Some(Operand::Vector { dwords: 1, .. }))
        };
        // Greatest fixed point of wave-uniform scalars, SCCs, and VGPRs over any block set
        // `scope`, computed in O(V + E) time via a reverse-dependency worklist.
        let discover_uniform = |scope: &[bool]| -> (HashSet<Value>, HashSet<Value>, HashSet<Value>) {
            let mut u_s: HashSet<Value> = p
                .inputs
                .iter()
                .filter(|&&(r, v)| matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(v))
                .map(|&(_, v)| v)
                .collect();
            let mut u_scc: HashSet<Value> = HashSet::new();
            let mut u_v: HashSet<Value> = HashSet::new();
            // Reverse edges: dep -> dependent values (kind: 0=scalar, 1=scc, 2=vgpr).
            let mut s_users: HashMap<Value, Vec<(u8, Value)>> = HashMap::new();
            let mut v_users: HashMap<Value, Vec<Value>> = HashMap::new();
            let mut drop_s: Vec<Value> = Vec::new();
            let mut drop_v: Vec<Value> = Vec::new();
            let mut s_defs: Vec<(Value, Vec<Value>)> = Vec::new();
            let mut scc_defs: Vec<(Value, Vec<Value>)> = Vec::new();
            let mut v_defs: Vec<(Value, Vec<Value>, Vec<Value>)> = Vec::new();
            for &b in &rpo {
                if !scope.get(b).copied().unwrap_or(false) {
                    continue;
                }
                let block = &p.blocks[b];
                let whole = block.preds.iter().all(|&q| scope.get(q).copied().unwrap_or(false));
                if whole {
                    for phi in &block.phis {
                        if matches!(phi.reg, Reg::S(c) if c != EXEC && c != EXEC + 1)
                            && !is_mask(phi.value)
                            && !phi.args.is_empty()
                        {
                            u_s.insert(phi.value);
                            s_defs.push((phi.value, phi.args.clone()));
                        } else if matches!(phi.reg, Reg::V(_)) && !phi.args.is_empty() {
                            u_v.insert(phi.value);
                            v_defs.push((phi.value, Vec::new(), phi.args.clone()));
                        }
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    let name = inst.name();
                    let unguarded = st
                        .guards
                        .get(b)
                        .and_then(|g| g.get(i))
                        .copied()
                        .flatten()
                        .is_none();
                    match &inst.fields {
                        Fields::Sop { .. } | Fields::Smem { .. } => {
                            let ok = inst.reads.iter().all(|&(r, v)| match r {
                                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                                Reg::S(_) => !is_mask(v),
                                Reg::Scc => !st.scc_some.contains_key(&v),
                                Reg::V(_) => false,
                            });
                            if ok {
                                let deps: Vec<Value> = inst
                                    .reads
                                    .iter()
                                    .filter(|&&(r, _)| !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) && r != Reg::Scc)
                                    .map(|&(_, v)| v)
                                    .collect();
                                for &(r, w) in &inst.writes {
                                    if matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(w) {
                                        u_s.insert(w);
                                        s_defs.push((w, deps.clone()));
                                    } else if r == Reg::Scc && !st.scc_some.contains_key(&w) {
                                        u_scc.insert(w);
                                        scc_defs.push((w, deps.clone()));
                                    }
                                }
                            }
                        }
                        Fields::Valu(v)
                            if !local_waves
                                && matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") =>
                        {
                            if let Some(Operand::Scalar { code, .. }) = v.dst
                                && let Some(w) = inst.write(Reg::S(code))
                                && !waterfall_reads.contains(&w)
                                && !is_mask(w)
                            {
                                u_s.insert(w);
                            }
                        }
                        Fields::Valu(v) if unguarded && is_pure_uniform_valu(name, v) => {
                            let mut s_deps = Vec::new();
                            let mut v_deps = Vec::new();
                            let mut ok = !v.src.is_empty();
                            for op in &v.src {
                                match *op {
                                    Operand::Vector { reg, dwords: 1 } => {
                                        if let Some(x) = inst.read(Reg::V(reg)) {
                                            v_deps.push(x);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    Operand::Scalar { code, dwords: 1 } if code != NULL => {
                                        if let Some(x) = inst.read(Reg::S(code)) && !is_mask(x) {
                                            s_deps.push(x);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    Operand::Literal(_) => {}
                                    Operand::Const(c) if c < 251 => {}
                                    _ => ok = false,
                                }
                            }
                            if ok
                                && let Some(Operand::Vector { reg, dwords: 1 }) = v.dst
                                && let Some(w) = inst.write(Reg::V(reg))
                            {
                                u_v.insert(w);
                                v_defs.push((w, s_deps, v_deps));
                            }
                        }
                        Fields::Ds {
                            dst: Some(Operand::Vector { reg: dreg, dwords: 1 }),
                            addr: Some(Operand::Vector { reg: areg, dwords: 1 }),
                            gds: false,
                            ..
                        } if ordered_lds && unguarded && name == "ds_read_b32" => {
                            if let Some(a) = inst.read(Reg::V(*areg))
                                && let Some(w) = inst.write(Reg::V(*dreg))
                            {
                                u_v.insert(w);
                                v_defs.push((w, Vec::new(), vec![a]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (w, deps) in s_defs {
                if deps.iter().any(|d| !u_s.contains(d)) {
                    if u_s.remove(&w) {
                        drop_s.push(w);
                    }
                } else {
                    for d in deps {
                        s_users.entry(d).or_default().push((0, w));
                    }
                }
            }
            for (w, deps) in scc_defs {
                if deps.iter().any(|d| !u_s.contains(d)) {
                    u_scc.remove(&w);
                } else {
                    for d in deps {
                        s_users.entry(d).or_default().push((1, w));
                    }
                }
            }
            for (w, sd, vd) in v_defs {
                if sd.iter().any(|d| !u_s.contains(d)) || vd.iter().any(|d| !u_v.contains(d)) {
                    if u_v.remove(&w) {
                        drop_v.push(w);
                    }
                } else {
                    for d in sd {
                        s_users.entry(d).or_default().push((2, w));
                    }
                    for d in vd {
                        v_users.entry(d).or_default().push(w);
                    }
                }
            }
            while !drop_s.is_empty() || !drop_v.is_empty() {
                while let Some(s) = drop_s.pop() {
                    if let Some(us) = s_users.get(&s) {
                        for &(kind, w) in us {
                            match kind {
                                0 if u_s.remove(&w) => drop_s.push(w),
                                1 => {
                                    u_scc.remove(&w);
                                }
                                2 if u_v.remove(&w) => drop_v.push(w),
                                _ => {}
                            }
                        }
                    }
                }
                while let Some(v) = drop_v.pop() {
                    if let Some(us) = v_users.get(&v) {
                        for &w in us {
                            if u_v.remove(&w) {
                                drop_v.push(w);
                            }
                        }
                    }
                }
            }
            (u_s, u_scc, u_v)
        };
        let cmp_is_uniform = |b: usize, i: usize, u_s: &HashSet<Value>, u_v: &HashSet<Value>| -> Option<Value> {
            let inst = &p.blocks[b].insts[i];
            let name = inst.name();
            let Fields::Valu(v) = &inst.fields else { return None };
            if !name.starts_with("v_cmp_") || v.dpp.is_some() || v.sdwa.is_some() || v.src.is_empty() {
                return None;
            }
            let unguarded = st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .copied()
                .flatten()
                .is_none();
            let all_uniform = v.src.iter().all(|op| match *op {
                Operand::Vector { reg, dwords: 1 } if unguarded => {
                    inst.read(Reg::V(reg)).is_some_and(|x| u_v.contains(&x))
                }
                Operand::Scalar { code, dwords: 1 } if code != NULL => inst
                    .read(Reg::S(code))
                    .is_some_and(|x| u_s.contains(&x) && !is_mask(x)),
                Operand::Literal(_) => true,
                Operand::Const(c) if c < 251 => true,
                _ => false,
            });
            if all_uniform
                && let Some(Operand::Scalar { code, .. }) = v.dst
                && let Some(lo) = inst.write(Reg::S(code))
            {
                Some(lo)
            } else {
                None
            }
        };
        let (uniform_scalars, _, uniform_vgprs) = discover_uniform(&all);
        let mut next_cmps = uniform_cmps.clone();
        for &b in &rpo {
            if !all[b] {
                continue;
            }
            for i in 0..p.blocks[b].insts.len() {
                if let Some(lo) = cmp_is_uniform(b, i, &uniform_scalars, &uniform_vgprs) {
                    next_cmps.insert(lo);
                }
            }
        }
        // Inductive check for isolated single-branch regions (e.g. a counted loop latch whose
        // VGPR counter increments inside the loop with no outer divergent branch covering it):
        // if no other divergent branch covers any block of `region`, then assuming `d` is uniform
        // makes `cand_all = all | region` all-lane; if `d`'s own branch condition is proven
        // wave-uniform under `cand_all`, induction over loop iterations proves `d` is uniform.
        if next_cmps.len() == uniform_cmps.len() {
            let mut cover = vec![0usize; n];
            for (_, members, _) in &regions {
                for &b in members {
                    cover[b] += 1;
                }
            }
            let mut cand_all = all.clone();
            for (d, members, has_self) in &regions {
                if !*has_self || !members.iter().all(|&b| cover[b] == 1) {
                    continue;
                }
                let LaneExit::Branch { when, .. } = st.exits[*d] else { continue };
                let sup = st.bools.support(when);
                if !sup.iter().any(|a| matches!(a, Atom::Lane(_))) {
                    continue;
                }
                for &b in members {
                    cand_all[b] = true;
                }
                let (u_s, u_scc, u_v) = discover_uniform(&cand_all);
                for &b in members {
                    cand_all[b] = all[b];
                }
                let mut cand_cmps = next_cmps.clone();
                for &b in members {
                    for i in 0..p.blocks[b].insts.len() {
                        if let Some(lo) = cmp_is_uniform(b, i, &u_s, &u_v) {
                            cand_cmps.insert(lo);
                        }
                    }
                }
                let branch_uniform = sup.iter().all(|a| match *a {
                    Atom::Uniform(u) => u_s.contains(&u) || u_scc.contains(&u),
                    Atom::Lane(v) => cand_cmps.contains(&v),
                    _ => false,
                });
                if branch_uniform {
                    for a in sup {
                        if let Atom::Lane(v) = a {
                            next_cmps.insert(v);
                        }
                    }
                }
            }
        }
        if next_cmps.len() == uniform_cmps.len() {
            return Some(materialize(regions));
        }
        uniform_cmps = next_cmps;
    }
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`super::take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(crate) fn branches_around(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
    needs: &[usize],
) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(p, st, waterfall_reads)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Static deadlock-freedom check for a wave-wide (`widen`) lowering of a single-wave64
/// compute program on a 32-lane host: verifies that
/// 1. Every widened branch sits in an all-lane block (`all_lane_blocks[b] == true`),
/// 2. No LDS access sits in a non-all-lane block, and
/// 3. Every non-widened uniform branch whose region contains any widened branch, barrier,
///    LDS access, or cross-lane op depends exclusively on scalars defined in all-lane
///    control flow (never on waterfall reads, non-all-lane definitions, or divergent PHIs).
pub(crate) fn wide_is_uniform_safe(
    p: &Program,
    st: &Structured,
    waterfall_reads: &[Value],
) -> bool {
    let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
    let Some(all) = all_lane_blocks(p, st, waterfall_reads) else {
        if why {
            eprintln!("WAVE64-SAFE reject: indirect exit");
        }
        return false;
    };
    let n = st.exits.len();
    if let Some(&b) = st.wide.iter().find(|&&b| !all.get(b).copied().unwrap_or(false)) {
        if why {
            eprintln!("WAVE64-SAFE reject: widened branch B{b} is not all-lane");
        }
        return false;
    }
    let mut sync_block = vec![false; n];
    let mut non_all_lds = false;
    for (b, blk) in p.blocks.iter().enumerate().take(n) {
        if st.wide.contains(&b) {
            sync_block[b] = true;
        }
        for inst in &blk.insts {
            let nm = inst.name();
            let is_lds = matches!(inst.fields, Fields::Ds { .. })
                && !(nm.starts_with("ds_swizzle") || nm.contains("permute"));
            if is_lds && !all[b] {
                non_all_lds = true;
            }
            if (is_lds && all[b])
                || nm == "s_barrier"
                || nm == "v_readlane_b32"
                || nm == "v_readfirstlane_b32"
                || nm.starts_with("v_permlane")
                || nm.starts_with("v_mbcnt")
                || nm.starts_with("s_bcnt")
                || nm.starts_with("s_ff1")
                || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
            {
                sync_block[b] = true;
            }
        }
    }
    // Post-dominators over `st.exits` to compute each uniform branch's region.
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return false,
        }
    }
    // Non-all-lane LDS accesses are safe iff strict `lds_meetings` separates reads from
    // writes across non-all-lane regions (so barriers are emitted ONLY at all-lane region
    // boundaries, never inside divergent blocks). Mark those all-lane meeting blocks as
    // `sync_block` so any enclosing uniform branch is verified below.
    if non_all_lds {
        let mut region: Vec<usize> = (0..n).collect();
        fn find(region: &mut [usize], mut b: usize) -> usize {
            while region[b] != b {
                region[b] = region[region[b]];
                b = region[b];
            }
            b
        }
        for b in 0..n {
            for &t in &succ[b] {
                if !all[b] && !all[t] {
                    let (x, y) = (find(&mut region, b), find(&mut region, t));
                    region[x] = y;
                }
            }
        }
        let mut reads = vec![false; n];
        let mut writes = vec![false; n];
        for (b, blk) in p.blocks.iter().enumerate().take(n) {
            if all[b] {
                continue;
            }
            let r = find(&mut region, b);
            for inst in &blk.insts {
                let nm = inst.name();
                if !matches!(inst.fields, Fields::Ds { .. })
                    || nm.starts_with("ds_swizzle")
                    || nm.contains("permute")
                {
                    continue;
                }
                if nm.starts_with("ds_read") {
                    reads[r] = true;
                } else {
                    writes[r] = true;
                }
            }
        }
        if (0..n).any(|r| reads[r] && writes[r]) {
            if why {
                eprintln!("WAVE64-SAFE reject: non-all-lane LDS region mixes reads and writes");
            }
            return false;
        }
        for b in 0..n {
            for &t in &succ[b] {
                if all[b] && !all[t] {
                    let r = find(&mut region, t);
                    if reads[r] || writes[r] {
                        sync_block[b] = true;
                    }
                } else if !all[b] && all[t] {
                    let r = find(&mut region, b);
                    if reads[r] || writes[r] {
                        sync_block[t] = true;
                    }
                }
            }
        }
    }
    let pdom = PostDom::build(&succ);
    // Record defining block, whether the definition is divergent (non-all-lane or PHI with
    // a non-all-lane predecessor), and its reads.
    let mut def_info: HashMap<Value, (usize, &'static str, bool)> = HashMap::new();
    let mut def_reads: HashMap<Value, Vec<(Reg, Value)>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate().take(n) {
        let phi_div = !all[b] || blk.preds.iter().any(|&q| !all.get(q).copied().unwrap_or(false));
        for phi in &blk.phis {
            def_info.insert(phi.value, (b, "phi", phi_div));
            def_reads.insert(phi.value, phi.args.iter().map(|&a| (phi.reg, a)).collect());
        }
        for inst in &blk.insts {
            for &(_, w) in &inst.writes {
                def_info.insert(w, (b, inst.name(), !all[b]));
                def_reads.insert(w, inst.reads.clone());
            }
        }
    }
    let wf: HashSet<Value> = waterfall_reads.iter().copied().collect();
    let mut seen_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        if st.wide.contains(&d) {
            continue;
        }
        let LaneExit::Branch { when, .. } = *e else {
            continue;
        };
        let sup = st.bools.support(when);
        if !sup.iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue;
        }
        // Does this uniform branch's region contain any all-lane sync/wide block?
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_stamp.fill(0);
            stamp = 1;
        }
        stack.clear();
        stack.extend(succ[d].iter().copied());
        let mut wraps_sync = false;
        while let Some(b) = stack.pop() {
            if seen_stamp[b] == stamp || pdom.strictly_postdom(b, d) {
                continue;
            }
            seen_stamp[b] = stamp;
            if all[b] && sync_block[b] {
                wraps_sync = true;
                break;
            }
            stack.extend(succ[b].iter().copied());
        }
        if !wraps_sync {
            continue;
        }
        // Trace all scalar/SCC dependencies of the branch condition.
        let mut work: Vec<Value> = sup
            .iter()
            .filter_map(|a| match *a {
                Atom::Uniform(v) => Some(v),
                _ => None,
            })
            .collect();
        let mut visited: HashSet<Value> = work.iter().copied().collect();
        while let Some(cur) = work.pop() {
            if wf.contains(&cur) {
                if why {
                    eprintln!("WAVE64-SAFE reject: uniform branch B{d} depends on waterfall read {:?}", cur);
                }
                return false;
            }
            let mut stop_at_vgprs = false;
            if let Some(&(db, nm, is_div)) = def_info.get(&cur) {
                if is_div {
                    if why {
                        eprintln!("WAVE64-SAFE reject: uniform branch B{d} depends on divergent {nm} at B{db} ({:?})", cur);
                    }
                    return false;
                }
                if nm == "v_readfirstlane_b32"
                    || nm == "v_readlane_b32"
                    || nm.starts_with("v_cmp_")
                    || nm.starts_with("v_cmpx_")
                {
                    // In an all-lane block, both halves exchange the read lane value or
                    // 64-bit ballot mask across LDS so both halves see identical scalars.
                    stop_at_vgprs = true;
                }
            }
            if let Some(rds) = def_reads.get(&cur) {
                for &(r, rv) in rds {
                    if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                        continue;
                    }
                    if stop_at_vgprs && matches!(r, Reg::V(_)) {
                        continue;
                    }
                    if visited.insert(rv) {
                        work.push(rv);
                    }
                }
            }
        }
    }
    true
}

/// Whether a descriptor source is wave-uniform and refers solely to a read-only SRV.
fn is_uniform_srv_source(
    src: &Source,
    native: &NativeProgram,
    scalar: &HashMap<Site, Address>,
) -> bool {
    match src {
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            !args.is_empty() && args.iter().all(|a| is_uniform_srv_source(a, native, scalar))
        }
        Source::Lanes { .. } | Source::LanePhi { .. } | Source::Fetched { .. } => false,
        Source::Constant(_) => false,
        Source::Built { address, .. } => {
            address.dynamic.is_none()
                && native.layout.get(address.param).is_some_and(|rp| {
                    native
                        .used
                        .iter()
                        .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
                        .is_some_and(|u| u.kind == ResourceType::Srv)
                })
        }
        Source::Loaded { load, first } => {
            let Some(a) = scalar.get(load) else {
                return false;
            };
            if a.dynamic.is_some() {
                return false;
            }
            let Some(rp) = native.layout.get(a.param) else {
                return false;
            };
            if rp.root != RootType::Table {
                return false;
            }
            let dword = (a.offset / 4) + u32::from(*first);
            native
                .used
                .iter()
                .filter(|u| {
                    u.root == RootType::Table
                        && u.user_data == rp.user_data
                        && u.table_offset_dwords <= dword
                })
                .max_by_key(|u| u.table_offset_dwords)
                .is_some_and(|u| u.kind == ResourceType::Srv)
        }
    }
}

struct ImpliesCache<'a> {
    st: &'a Structured,
    meets: crate::structure::Meets,
    direct: HashMap<(Bool, Bool), bool>,
}

impl<'a> ImpliesCache<'a> {
    fn new(st: &'a Structured) -> Self {
        Self {
            st,
            meets: crate::structure::Meets::default(),
            direct: HashMap::new(),
        }
    }

    fn direct_implies(&mut self, a: Bool, b: Bool) -> bool {
        if a == b || a == Bool::FALSE || b == Bool::TRUE {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        if let Some(&r) = self.direct.get(&(a, b)) {
            return r;
        }
        let r = !self.st.bools.meet_seen(&[(a, true), (b, false)], &mut self.meets);
        self.direct.insert((a, b), r);
        r
    }
}

/// Proves inductive upper bounds `phi_bool => G` for mask PHIs in loops (including
/// mutually inductive `(EXEC, saved_mask)` PHI pairs): if every incoming edge of every
/// PHI in a set `S` implies either `G` directly or some `p ∈ S`, then by induction over
/// loop iterations every `p ∈ S` implies `G` whenever the loop is entered.
fn mask_phi_bounds(p: &Program, st: &Structured, cache: &mut ImpliesCache<'_>) -> HashMap<Bool, Vec<Bool>> {
    let mut phis: Vec<(Bool, Vec<Bool>)> = Vec::new();
    let mut candidates: Vec<Bool> = Vec::new();
    let mut cand_seen: HashSet<Bool> = HashSet::new();
    for (bi, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            let Some(&pb) = st.masks.get(&phi.value) else {
                continue;
            };
            let Some(args) = phi
                .args
                .iter()
                .map(|a| st.masks.get(a).copied())
                .collect::<Option<Vec<Bool>>>()
            else {
                continue;
            };
            // Forward-edge masks (predecessors other than self/back-edges) are natural bounds.
            for (&pred, &m) in block.preds.iter().zip(&args) {
                if pred < bi
                    && m != pb
                    && m != Bool::TRUE
                    && m != Bool::FALSE
                    && cand_seen.insert(m)
                {
                    candidates.push(m);
                }
            }
            phis.push((pb, args));
        }
    }
    if phis.is_empty() || candidates.is_empty() {
        return HashMap::new();
    }
    let mut bounds: HashMap<Bool, Vec<Bool>> = HashMap::new();
    for g in candidates {
        let mut in_set: HashSet<Bool> = phis.iter().map(|&(pb, _)| pb).collect();
        loop {
            let mut removed = false;
            for &(pb, ref args) in &phis {
                if !in_set.contains(&pb) {
                    continue;
                }
                let ok = args.iter().all(|&m| {
                    cache.direct_implies(m, g)
                        || in_set.iter().any(|&q| cache.direct_implies(m, q))
                });
                if !ok {
                    in_set.remove(&pb);
                    removed = true;
                }
            }
            if !removed {
                break;
            }
        }
        for pb in in_set {
            bounds.entry(pb).or_default().push(g);
        }
    }
    bounds
}

/// Whether lane-mask `a` implies lane-mask `b` (`a => b`), either directly in `st.bools`
/// or through proven inductive loop-PHI bounds (`bounds`).
fn mask_implies(
    cache: &mut ImpliesCache<'_>,
    bounds: &HashMap<Bool, Vec<Bool>>,
    a: Bool,
    b: Bool,
) -> bool {
    if cache.direct_implies(a, b) {
        return true;
    }
    if bounds.is_empty() {
        return false;
    }
    let mut work = vec![a];
    let mut seen: HashSet<Bool> = HashSet::from([a]);
    while let Some(cur) = work.pop() {
        for (&pb, gs) in bounds {
            if cache.direct_implies(cur, pb) {
                for &g in gs {
                    if cache.direct_implies(g, b) {
                        return true;
                    }
                    if seen.insert(g) {
                        work.push(g);
                    }
                }
            }
        }
    }
    false
}

/// Whether a 1-block `if`-diamond `rb -> body -> merge` (with `rb`'s other successor being
/// `merge` and `body` jumping unconditionally to `merge`) is completely unobservable whenever
/// lane-mask `g` is false across all 64 lanes: every instruction in `body` either is a pure
/// local scalar ALU whose writes never leave `body`, or is a guarded vector/memory op whose
/// guard implies `g`, and every PHI at `merge` only merges VGPR values modified by guarded
/// ops in `body` (so when `g` is false, `body` leaves every register at its `rb` value).
fn diamond_dead_when_guard_false(
    p: &Program,
    st: &Structured,
    cache: &mut ImpliesCache<'_>,
    bounds: &HashMap<Bool, Vec<Bool>>,
    rb: usize,
    g: Bool,
) -> bool {
    let Exit::Branch { taken, not_taken } = p.blocks[rb].exit else {
        return false;
    };
    let (body, merge) = if matches!(p.blocks[not_taken].exit, Exit::Jump(m) if m == taken)
        && p.blocks[not_taken].preds == [rb]
    {
        (not_taken, taken)
    } else if matches!(p.blocks[taken].exit, Exit::Jump(m) if m == not_taken)
        && p.blocks[taken].preds == [rb]
    {
        (taken, not_taken)
    } else {
        return false;
    };
    let mut body_vgpr_writes: HashSet<Value> = HashSet::new();
    let mut body_local_scalars: HashSet<Value> = HashSet::new();
    for (bi, inst) in p.blocks[body].insts.iter().enumerate() {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. }
                if !matches!(name, "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
                    && !name.starts_with("s_cbranch")
                    && !name.starts_with("s_branch")
                    && !name.starts_with("s_setpc")
                    && !name.starts_with("s_swappc")
                    && !name.starts_with("s_call")
                    && !name.starts_with("s_rfe")
                    && inst.write(Reg::S(EXEC)).is_none()
                    && inst.write(Reg::S(EXEC + 1)).is_none() =>
            {
                for &(_, w) in &inst.writes {
                    body_local_scalars.insert(w);
                }
            }
            Fields::Valu(_)
                if (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_"))
                    && st.guards[body][bi].is_some_and(|m| mask_implies(cache, bounds, m, g))
                    && inst.writes.iter().all(|&(_, w)| {
                        st.masks
                            .get(&w)
                            .or_else(|| st.highs.get(&w).and_then(|lo| st.masks.get(lo)))
                            .copied()
                            .is_some_and(|m| mask_implies(cache, bounds, m, g))
                    }) =>
            {
                for &(_, w) in &inst.writes {
                    body_local_scalars.insert(w);
                }
            }
            Fields::Valu(_)
            | Fields::Buffer { .. }
            | Fields::Image { .. }
            | Fields::Flat { .. }
                if !name.starts_with("v_cmp")
                    && !name.starts_with("v_cmpx")
                    && !name.contains("lane")
                    && st.guards[body][bi].is_some_and(|m| mask_implies(cache, bounds, m, g)) =>
            {
                for &(reg, w) in &inst.writes {
                    if matches!(reg, Reg::V(_)) {
                        body_vgpr_writes.insert(w);
                    } else {
                        body_local_scalars.insert(w);
                    }
                }
            }
            _ => return false,
        }
    }
    // Every scalar written in `body` must stay dead outside `body` (no non-body uses, no PHIs).
    if !body_local_scalars.is_empty() {
        for (ob, oblock) in p.blocks.iter().enumerate() {
            if ob == body {
                continue;
            }
            for phi in &oblock.phis {
                if phi.args.iter().any(|a| body_local_scalars.contains(a)) {
                    return false;
                }
            }
            for inst in &oblock.insts {
                if inst.reads.iter().any(|r| body_local_scalars.contains(&r.1)) {
                    return false;
                }
            }
        }
    }
    // Every PHI at `merge` must merge only VGPRs whose `body` incoming value was written by
    // guarded VALU ops in `body` (or passed through unchanged from `rb`).
    let pos_rb = p.blocks[merge].preds.iter().position(|&q| q == rb);
    let pos_body = p.blocks[merge].preds.iter().position(|&q| q == body);
    let (Some(pos_rb), Some(pos_body)) = (pos_rb, pos_body) else {
        return false;
    };
    for phi in &p.blocks[merge].phis {
        let a_rb = phi.args[pos_rb];
        let a_body = phi.args[pos_body];
        if a_rb == a_body {
            continue;
        }
        if !matches!(phi.reg, Reg::V(_)) || !body_vgpr_writes.contains(&a_body) {
            return false;
        }
    }
    true
}

/// Whether `val` (the scalar destination of a guarded `v_readfirstlane_b32` in block `b`
/// under guard `g`) cannot be observed if `g` is false across the entire wave: every
/// transitive reader (without crossing a phi) is either a pure scalar ALU step (stopping
/// at any mask/SCC write proven identically zero whenever `g` is all-false), a guarded
/// vector/memory operation whose guard implies `g`, or a scalar branch over a 1-block
/// guarded diamond whose body is a no-op when `g` is all-false.
fn dead_when_guard_false(
    p: &Program,
    st: &Structured,
    cache: &mut ImpliesCache<'_>,
    bounds: &HashMap<Bool, Vec<Bool>>,
    _b: usize,
    g: Bool,
    val: Value,
) -> bool {
    let mut work = vec![val];
    let mut seen: HashSet<Value> = HashSet::from([val]);
    while let Some(v) = work.pop() {
        for (rb, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if phi.args.contains(&v) {
                    return false;
                }
            }
            for (ri, inst) in block.insts.iter().enumerate() {
                if !inst.reads.iter().any(|r| r.1 == v) {
                    continue;
                }
                let name = inst.name();
                let exec_implies_g = st.guards[rb][ri]
                    .is_some_and(|m| mask_implies(cache, bounds, m, g))
                    || inst
                        .read(Reg::S(EXEC))
                        .and_then(|e| st.masks.get(&e).copied())
                        .is_some_and(|m| mask_implies(cache, bounds, m, g));
                match &inst.fields {
                    Fields::Sopp { .. }
                        if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1")
                            && diamond_dead_when_guard_false(p, st, cache, bounds, rb, g) => {}
                    Fields::Sop { .. }
                        if !matches!(name, "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
                            && !name.starts_with("s_cbranch")
                            && !name.starts_with("s_branch")
                            && !name.starts_with("s_setpc")
                            && !name.starts_with("s_swappc")
                            && !name.starts_with("s_call")
                            && !name.starts_with("s_rfe")
                            && inst.write(Reg::S(EXEC)).is_none()
                            && inst.write(Reg::S(EXEC + 1)).is_none() =>
                    {
                        let primary_mask_zero = inst
                            .writes
                            .first()
                            .and_then(|&(_, w)| st.masks.get(&w).copied())
                            .is_some_and(|m| mask_implies(cache, bounds, m, g));
                        for &(reg, w) in &inst.writes {
                            let zero_when_g_false = st
                                .masks
                                .get(&w)
                                .or_else(|| st.highs.get(&w).and_then(|lo| st.masks.get(lo)))
                                .copied()
                                .is_some_and(|m| mask_implies(cache, bounds, m, g))
                                || (reg == Reg::Scc && primary_mask_zero);
                            if !zero_when_g_false && seen.insert(w) {
                                work.push(w);
                            }
                        }
                    }
                    Fields::Valu(_)
                        if (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_"))
                            && exec_implies_g
                            && inst.writes.iter().all(|&(_, w)| {
                                st.masks
                                    .get(&w)
                                    .or_else(|| st.highs.get(&w).and_then(|lo| st.masks.get(lo)))
                                    .copied()
                                    .is_some_and(|m| mask_implies(cache, bounds, m, g))
                            }) => {}
                    Fields::Valu(_)
                    | Fields::Buffer { .. }
                    | Fields::Image { .. }
                    | Fields::Flat { .. }
                        if !name.starts_with("v_cmp")
                            && !name.starts_with("v_cmpx")
                            && !name.contains("lane")
                            && exec_implies_g => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from a uniform address in ordered LDS or a read-only
/// SRV buffer. Also tracks guarded pure-VALU chains whose unguarded result is wave-uniform,
/// scalar-selected masks (`s_cselect_b64` of `EXEC`/`-1` vs `0`), and `v_readfirstlane_b32`
/// reads of them that are unobservable when their guard is false across the whole wave.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
pub(super) fn lane_uniform(
    p: &Program,
    st: &Structured,
    res: &Resources,
    native: &NativeProgram,
    all: &[bool],
    ordered_lds: bool,
) -> (
    HashSet<Value>,
    HashSet<Value>,
    HashSet<Value>,
    HashMap<Value, (Value, bool)>,
) {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let has_guarded_rfl = p.blocks.iter().enumerate().any(|(b, blk)| {
        blk.insts.iter().enumerate().any(|(i, inst)| {
            st.guards[b][i].is_some() && inst.name() == "v_readfirstlane_b32"
        })
    });
    let has_cselect_mask = p.blocks.iter().any(|blk| {
        blk.insts.iter().any(|inst| {
            inst.name() == "s_cselect_b64"
                && inst
                    .writes
                    .first()
                    .is_some_and(|w| st.masks.contains_key(&w.1))
        })
    });
    let mut cache = ImpliesCache::new(st);
    let phi_bounds = if has_guarded_rfl || has_cselect_mask {
        mask_phi_bounds(p, st, &mut cache)
    } else {
        HashMap::new()
    };
    // Greatest fixed point of non-mask scalar/SCC values proven identical across both
    // 32-lane host halves: excludes waterfall reads, non-all-lane lane reads, and PHIs
    // merged across divergent branches.
    let wf_reads: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    let mut scalar_defs: Vec<(Value, Vec<Value>)> = Vec::new();
    let mut uniform_scalars: HashSet<Value> = HashSet::new();
    for &(r, v) in &p.inputs {
        if matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(v) {
            uniform_scalars.insert(v);
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        let all_preds = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::S(c) if c != EXEC && c != EXEC + 1)
                && !is_mask(phi.value)
                && all.get(b).copied().unwrap_or(false)
                && all_preds
            {
                uniform_scalars.insert(phi.value);
                scalar_defs.push((phi.value, phi.args.clone()));
            }
        }
        for inst in &block.insts {
            let nm = inst.name();
            let in_all = all.get(b).copied().unwrap_or(false);
            let reads_scalar_only = inst.reads.iter().all(|&(r, v)| match r {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                Reg::S(_) => !is_mask(v),
                Reg::Scc => !st.scc_some.contains_key(&v),
                Reg::V(_) => false,
            });
            let is_all_lane_read =
                in_all && matches!(nm, "v_readfirstlane_b32" | "v_readlane_b32");
            let ok = match &inst.fields {
                Fields::Sop { .. } | Fields::Smem { .. } => reads_scalar_only,
                Fields::Valu(_) => is_all_lane_read,
                _ => false,
            };
            if !ok {
                continue;
            }
            let deps: Vec<Value> = if is_all_lane_read {
                Vec::new()
            } else {
                inst.reads
                    .iter()
                    .filter(|&&(r, _)| !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
                    .map(|&(_, v)| v)
                    .collect()
            };
            for &(r, w) in &inst.writes {
                if wf_reads.contains(&w) {
                    continue;
                }
                if (matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(w))
                    || (r == Reg::Scc && !st.scc_some.contains_key(&w))
                {
                    uniform_scalars.insert(w);
                    scalar_defs.push((w, deps.clone()));
                }
            }
        }
    }
    loop {
        let mut removed = false;
        for (w, deps) in &scalar_defs {
            if uniform_scalars.contains(w) && deps.iter().any(|d| !uniform_scalars.contains(d)) {
                uniform_scalars.remove(w);
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    let scalar_map: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let desc_map: HashMap<Site, &Source> = res
        .descriptors
        .iter()
        .filter(|d| d.role == Role::Resource)
        .map(|d| (d.site, &d.source))
        .collect();
    let mut same: HashSet<Value> = HashSet::new();
    let mut guarded: HashMap<Value, Bool> = HashMap::new();
    let mut guarded_masks: HashMap<Value, (Bool, Value, bool)> = HashMap::new();
    let mut guarded_firstlanes: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_mov_b64"
                && let Fields::Sop { src, .. } = &inst.fields
                && let Some(&Operand::Scalar { code, .. }) = src.first()
                && code != NULL
                && let Some(src_val) = inst.read(Reg::S(code))
                && let Some(&entry) = guarded_masks.get(&src_val)
                && let Some(&(_, dst)) = inst.writes.first()
                && st.masks.contains_key(&dst)
            {
                guarded_masks.insert(dst, entry);
                continue;
            }
            if name == "s_cselect_b64"
                && let Fields::Sop { src, .. } = &inst.fields
                && src.len() >= 2
                && let Some(scc_val) = inst.read(Reg::Scc)
                && uniform_scalars.contains(&scc_val)
                && let Some(&(_, dst)) = inst.writes.first()
                && st.masks.contains_key(&dst)
            {
                let exec_guard = inst
                    .read(Reg::S(EXEC))
                    .and_then(|e| st.masks.get(&e).copied())
                    .or(st.guards[b][i])
                    .unwrap_or(Bool::TRUE);
                let is_zero = |op: Operand| matches!(op, Operand::Const(128));
                let true_guard = |op: Operand| match op {
                    Operand::Const(193) => Some(Bool::TRUE),
                    Operand::Scalar { code, .. } if code == EXEC => Some(exec_guard),
                    _ => None,
                };
                if let Some(gd) = true_guard(src[0])
                    && is_zero(src[1])
                {
                    guarded_masks.insert(dst, (gd, scc_val, false));
                } else if is_zero(src[0])
                    && let Some(gd) = true_guard(src[1])
                {
                    guarded_masks.insert(dst, (gd, scc_val, true));
                }
                continue;
            }
            if let Some(g) = st.guards[b][i] {
                if !has_guarded_rfl {
                    continue;
                }
                if name == "v_readfirstlane_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(&Operand::Vector { reg, .. }) = v.src.first()
                    && let Some(x) = inst.read(Reg::V(reg))
                {
                    let gx_ok = guarded
                        .get(&x)
                        .is_some_and(|&gx| mask_implies(&mut cache, &phi_bounds, g, gx));
                    let dst_opt = inst.writes.first().map(|w| w.1);
                    let dead_ok = dst_opt.is_some_and(|dst| {
                        dead_when_guard_false(p, st, &mut cache, &phi_bounds, b, g, dst)
                    });
                    if gx_ok && dead_ok {
                        let dst = dst_opt.unwrap();
                        guarded_firstlanes.insert(dst);
                        uniform_scalars.insert(dst);
                        continue;
                    }
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                if v.dpp.is_some()
                    || v.sdwa.is_some()
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_cmpx")
                    || name.starts_with("v_cmp")
                    || name.contains("lane")
                    || !matches!(v.dst, Some(Operand::Vector { dwords: 1, .. }))
                {
                    continue;
                }
                let vwrites: Vec<Value> = inst
                    .writes
                    .iter()
                    .filter(|w| matches!(w.0, Reg::V(_)))
                    .map(|w| w.1)
                    .collect();
                if vwrites.len() != 1 {
                    continue;
                }
                let alike = v.src.iter().enumerate().all(|(idx, &op)| match op {
                    Operand::Vector { reg, dwords } => {
                        dwords == 1
                            && inst.read(Reg::V(reg)).is_some_and(|x| {
                                same.contains(&x)
                                    || guarded.get(&x).is_some_and(|&gx| {
                                        mask_implies(&mut cache, &phi_bounds, g, gx)
                                    })
                            })
                    }
                    Operand::Scalar { code, .. } if code != NULL => {
                        inst.read(Reg::S(code)).is_none_or(|x| {
                            uniform_scalars.contains(&x)
                                || same.contains(&x)
                                || (name == "v_cndmask_b32"
                                    && idx == 2
                                    && guarded_masks.get(&x).is_some_and(|&(gd, _, _)| {
                                        mask_implies(&mut cache, &phi_bounds, g, gd)
                                    }))
                        })
                    }
                    _ => true,
                });
                if alike {
                    guarded.insert(vwrites[0], g);
                }
                continue;
            }
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords: 1 }),
                    gds: false,
                    ..
                } if ordered_lds && name == "ds_read_b32" => {
                    if inst.read(Reg::V(*reg)).is_some_and(|a| same.contains(&a)) {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                Fields::Buffer {
                    addr: Operand::Vector { reg, .. },
                    soffset,
                    offen,
                    idxen,
                    lds: false,
                    tfe: false,
                    ..
                } if name.starts_with("buffer_load_") || name.starts_with("tbuffer_load_") => {
                    let idx_ok = !*idxen || inst.read(Reg::V(*reg)).is_some_and(|a| same.contains(&a));
                    let off_ok = !*offen
                        || inst
                            .read(Reg::V(*reg + u8::from(*idxen)))
                            .is_some_and(|a| same.contains(&a));
                    let soff_ok = match *soffset {
                        Operand::Scalar { code, .. } if code != NULL => {
                            inst.read(Reg::S(code)).is_none_or(|x| !is_mask(x) || same.contains(&x))
                        }
                        _ => true,
                    };
                    let srv_ok = desc_map
                        .get(&(b, i))
                        .is_some_and(|src| is_uniform_srv_source(src, native, &scalar_map));
                    if idx_ok && off_ok && soff_ok && srv_ok {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                _ => continue,
            };
            let exec_here = inst
                .read(Reg::S(EXEC))
                .and_then(|e| st.masks.get(&e).copied())
                .unwrap_or(Bool::TRUE);
            let alike = ops.iter().enumerate().all(|(idx, op)| match *op {
                Operand::Vector { reg, dwords } => {
                    // every dword of the operand the instruction reads (`reg..reg+dwords`)
                    let end = reg.saturating_add(dwords);
                    let read: Vec<Value> = inst
                        .reads
                        .iter()
                        .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && x < end))
                        .map(|r| r.1)
                        .collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values
                // or a scalar-selected mask over a superset of EXEC made it
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).is_none_or(|x| {
                        !is_mask(x)
                            || same.contains(&x)
                            || (name == "v_cndmask_b32"
                                && idx == 2
                                && guarded_masks.get(&x).is_some_and(|&(gd, _, _)| {
                                    mask_implies(&mut cache, &phi_bounds, exec_here, gd)
                                }))
                    })
                }
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    let (guarded_uniform, guarded_mask_scc) = if guarded_firstlanes.is_empty() {
        (HashSet::new(), HashMap::new())
    } else {
        (
            guarded.into_keys().collect(),
            guarded_masks
                .into_iter()
                .map(|(k, (_, scc, neg))| (k, (scc, neg)))
                .collect(),
        )
    };
    (same, guarded_uniform, guarded_firstlanes, guarded_mask_scc)
}

#[cfg(test)]
mod tests {
    use super::PostDom;

    fn reference_bitset_pdom(succ: &[Vec<usize>]) -> Vec<Vec<bool>> {
        let n = succ.len();
        let mut pdom = vec![vec![true; n]; n];
        for (b, s) in succ.iter().enumerate() {
            if s.is_empty() {
                pdom[b] = vec![false; n];
                pdom[b][b] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                if succ[b].is_empty() {
                    continue;
                }
                let mut next = vec![true; n];
                for &t in &succ[b] {
                    for k in 0..n {
                        next[k] &= pdom[t][k];
                    }
                }
                next[b] = true;
                if next != pdom[b] {
                    pdom[b] = next;
                    changed = true;
                }
            }
        }
        pdom
    }

    #[test]
    fn post_dom_matches_bitset_on_diamonds_loops_and_infinite_loops() {
        let graphs: &[(&str, Vec<Vec<usize>>)] = &[
            // 1. Simple diamond with single exit
            ("diamond", vec![vec![1, 2], vec![3], vec![3], vec![]]),
            // 2. Multi-exit branch (one arm returns early, one merges)
            ("multi_exit", vec![vec![1, 2], vec![3], vec![], vec![4], vec![]]),
            // 3. Reducible loop with preheader and exit
            ("reducible_loop", vec![vec![1], vec![2, 3], vec![1], vec![]]),
            // 4. Irreducible two-entry loop with exit
            (
                "irreducible_loop",
                vec![vec![1, 2], vec![2, 3], vec![1, 3], vec![]],
            ),
            // 5. Branch where one arm enters an exitless infinite loop and the other exits
            (
                "branch_to_inf_loop",
                vec![vec![1, 2], vec![1], vec![3], vec![]],
            ),
            // 6. Two-node exitless infinite loop reachable from entry, plus disconnected exit
            (
                "two_node_inf_loop",
                vec![vec![1, 3], vec![2], vec![1], vec![4], vec![]],
            ),
            // 7. Pure infinite loop (zero exits in whole graph)
            ("no_exits", vec![vec![1], vec![0]]),
            // 8. Complex nested diamond + loop + early return + infinite-loop side trap
            (
                "nested_mixed",
                vec![
                    vec![1, 2], // 0
                    vec![3, 4], // 1
                    vec![4, 5], // 2
                    vec![6],    // 3 -> trap
                    vec![7, 8], // 4 -> loop header
                    vec![],     // 5 -> early exit
                    vec![6],    // 6 -> self-loop trap
                    vec![4, 8], // 7 -> loop latch
                    vec![],     // 8 -> main exit
                ],
            ),
        ];

        for (name, succ) in graphs {
            let ref_pdom = reference_bitset_pdom(succ);
            let fast = PostDom::build(succ);
            for (d, row) in ref_pdom.iter().enumerate() {
                for (cand, &in_pdom) in row.iter().enumerate() {
                    let want = cand != d && in_pdom;
                    let got = fast.strictly_postdom(cand, d);
                    assert_eq!(
                        got, want,
                        "PostDom mismatch on {name}: cand={cand}, d={d} (got={got}, want={want})"
                    );
                }
            }
        }
    }
}
