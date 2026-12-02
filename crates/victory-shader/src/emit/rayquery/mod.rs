//! Hardware DXR 1.1 `RayQuery` lifting for GFX10 BVH traversal loops
//! (`VICTORY_HW_RT=1`).
//!
//! Console ray-tracing compute shaders expand HLSL `RayQuery::TraceRayInline` /
//! `Proceed` into explicit BVH traversal loops built around
//! `image_bvh64_intersect_ray` (Template A: per-lane stack traversal) or
//! `image_bvh_intersect_ray` (Template B: wave-shared TLAS + per-lane BLAS).
//!
//! When `VICTORY_HW_RT=1` is active, this module recognizes those traversal
//! loops before lowering, extracts each query's TLAS table binding, ray
//! parameters (`Origin`, `Direction`, `TMin`, `TMax`), `InstanceMask`,
//! `RAY_FLAG_*`, optional inlined non-opaque candidate callback subgraph, and
//! all candidate/committed attribute loads, and replaces the software traversal
//! loop with native SM 6.6 DXIL `RayQuery` instructions executed on the host
//! GPU's RT cores.
//!
//! Any query whose pattern cannot be verified completely (every live-out value
//! and every post-loop BVH memory load accounted for) is left untouched so it
//! safely falls back to the software `intersect.rs` lowering.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::super::shader::{SLOT_TLAS_BASE, SLOT_TLAS_MAX, rq_op};
use super::{Bin, Fields, Inst, Lower, Operand, Parts, Reg, Site, Stop, Term, V, Val, Why, pred};
use crate::ir::{EXEC, Program, Value};
use crate::native::{HwStage, RootType};
use crate::structure::{Atom, Bool, LaneExit};

mod attrs;
mod callback;
mod detect;
mod emit;
#[cfg(test)]
mod tests;

use attrs::*;
use callback::*;
use detect::*;

/// DXR `RAY_FLAG_*` bit definitions (matches HLSL / D3D12).
pub(super) mod ray_flag {
    pub const NONE: u32 = 0x00;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
}

/// Whether diagnostic lifting logs are enabled (`VICTORY_HW_RT_WHY=1`).
fn why_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_WHY").is_some_and(|v| v != "0"))
}

/// Ray TMin operand.
#[derive(Debug, Clone, Copy)]
pub(super) enum TMin {
    Zero,
    Value(Value),
}

/// Instance inclusion mask operand (low 8 bits).
#[derive(Debug, Clone, Copy)]
pub(super) enum InstanceMask {
    Const(u8),
    /// Dynamic mask already in bits 7:0.
    Value(Value),
    /// Dynamic mask shifted into bits 31:24 (`val >> 24`).
    ValueShr24(Value),
}

/// Where the query's TLAS handle comes from.
#[derive(Debug, Clone, Copy)]
pub(super) enum TlasSource {
    /// Fixed entry in a descriptor table `(table_root_slot, table_dword)`,
    /// bound via a direct root `RaytracingAccelerationStructure` SRV at `tlas_slot`.
    RootTable {
        tlas_slot: u8,
    },
    /// Dynamic descriptor in `ResourceDescriptorHeap[]` at byte offset `byte_off`
    /// (`index = (byte_off + const_off) >> 5`).
    Heap {
        const_off: u32,
        dynamic: Option<Value>,
    },
}

/// How an `Atom::Lane(v)` defined inside the skipped BVH traversal before a
/// non-opaque candidate callback is materialized inside the callback.
#[derive(Debug, Clone, Copy)]
pub(super) enum PreboundLane {
    Const(bool),
    CandFrontFace,
}

/// How a lifted query's live-out SSA value is materialized after `Proceed()`.
#[derive(Debug, Clone, Copy)]
pub(super) enum LiveOutKind {
    CommittedRayT,
    CommittedHitSentinel,
    CommittedBaryU,
    CommittedBaryV,
    CommittedFrontFace,
    IterOverflowZero,
    /// Provably dead outside the loop (only referenced by non-pruned dead SSA PHIs).
    DeadZero,
    /// Index into `Query::accumulators`.
    Accumulator(usize),
}

/// A user-level loop-carried accumulator updated inside a non-opaque candidate
/// callback (e.g. closest translucent/water/front-face distance).
#[derive(Debug, Clone)]
pub(super) struct Accumulator {
    /// Header PHI value in `H`.
    pub header_phi: Value,
    /// All in-loop copies/PHIs of `header_phi` (outside callback) that should
    /// resolve to the `proceed_hdr` PHI inside the callback.
    pub in_loop_vals: Vec<Value>,
    /// Value flowing out of the callback into `tri_commit_merge` / back-edge.
    pub next_val: Value,
    /// Additional SSA values inside `L` (e.g. post-`tri_commit_merge` copies)
    /// that resolve to this accumulator outside `L`.
    pub out_vals: Vec<Value>,
}

/// An inlined non-opaque candidate callback subgraph inside a lifted BVH loop.
#[derive(Debug, Clone)]
pub(super) struct Callback {
    /// Whether the callback is a separate multi-block CFG starting at
    /// `blocks[0]` and merging at `merge_block`, or an inline guarded slice
    /// `(inline_block, start_inst..end_inst)` inside a single block.
    pub kind: CallbackKind,
    /// SSA value of `v_t` (candidate ray T) read inside the callback.
    pub cand_t: Value,
    /// SSA value of `v_inv_d = rcp(denom)` (if read inside the callback).
    pub cand_inv_d: Option<Value>,
    /// SSA values of candidate barycentrics `u` and `v` (if computed before callback).
    pub cand_u: Option<Value>,
    pub cand_v: Option<Value>,
    /// SSA value of candidate front face `0xfe`/`0xff` (if computed before callback).
    pub cand_ff: Option<Value>,
    /// SSA values of `cur_tri`, `cur_inst`, `v_flags` read inside the callback.
    pub cand_tris: Vec<Value>,
    pub cand_insts: Vec<Value>,
    pub cand_flags: Vec<Value>,
    /// SSA value of `v_tmax_old` (current committed T) read inside the callback.
    pub committed_t_old: Value,
    /// SSA values of previous committed hit state read inside the callback.
    pub committed_tri_old: Option<Value>,
    pub committed_inst_old: Option<Value>,
    pub committed_u_old: Option<Value>,
    pub committed_v_old: Option<Value>,
    pub committed_ff_old: Option<Value>,
    /// Instruction inside the callback that conditionally selects `v_t` vs
    /// `v_tmax_old` (or `cur_tri` vs `hit_tri_old`) to decide commit!
    pub commit_decision: CommitDecision,
    /// Whether committing a non-opaque hit also aborts traversal (`v_state = 0`).
    pub abort_on_commit: bool,
    /// `Atom::Lane(v)` values defined in `L \ callback` that must be pre-bound
    /// so guards/branches/masks inside the callback don't refer to skipped
    /// traversal blocks.
    pub prebound_lanes: Vec<(Value, PreboundLane)>,
    /// `Atom::Phi(id)` mask-PHI values defined in `L \ callback` that must be
    /// pre-bound to `true` inside the callback.
    pub prebound_mask_phis: Vec<Value>,
    /// Implicit old-dst VGPR reads on guarded instructions inside the callback
    /// whose defining sites are in `L \ callback` (bound to 0 so `Lower::write`
    /// never sees a missing value).
    pub dead_old_dsts: Vec<Value>,
    /// Read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    /// explicitly read inside the callback, mapped to the `outer_header` PHI or
    /// pre-loop value they carry into the callback.
    pub forwarded_in_loop_vals: Vec<(Value, Value)>,
}

#[derive(Debug, Clone)]
pub(super) enum CallbackKind {
    /// Separate blocks in RPO order, ending by branching to `merge_block`.
    Blocks {
        blocks: Vec<usize>,
        merge_block: usize,
    },
    /// Straight-line predicated instructions in a single IR block.
    Inline {
        block: usize,
        start: usize,
        end: usize,
    },
}

/// How the candidate callback decides whether to commit the candidate triangle.
#[derive(Debug, Clone, Copy)]
pub(super) enum CommitDecision {
    /// Always commit (`Proceed` body unconditionally commits).
    Always,
    /// Never commit (side-effect-only callback).
    Never,
    /// Commit when lane mask `mask_val` is `true` (if `!invert`) or `false` (if `invert`).
    Mask { mask_val: Value, invert: bool },
}

/// Which `RayQuery` handle(s) back an attribute load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttrSource {
    /// Single lifted query index in `Plan::query_list`.
    Single(usize),
    /// Cross-query merge index in `Plan::merged_queries` (e.g. Near + Far TLAS
    /// queries converging at a shared post-loop attribute block).
    Merged(usize),
}

/// A `global_load_dword*` replaced by a DXIL `RayQuery` attribute intrinsic.
#[derive(Debug, Clone, Copy)]
pub(super) struct AttrLoad {
    /// Query or cross-query merge backing this attribute load.
    pub source: AttrSource,
    /// Whether this load reads a candidate attribute (inside callback) or committed attribute.
    pub candidate: bool,
    pub kind: AttrKind,
}

/// A CFG merge block joining the committed hit outputs of 2+ lifted queries
/// (e.g. Near TLAS hit vs Far TLAS fallback hit).
#[derive(Debug, Clone)]
pub(super) struct MergedQuery {
    /// IR block where the queries' committed hit state merges.
    pub merge_block: usize,
    /// Sorted, deduplicated indices into `Plan::query_list`.
    pub queries: Vec<usize>,
    /// For each predecessor slot `n` of `p.blocks[merge_block].preds`:
    /// `Some(qidx)` if that edge carries hits from `qidx`, or `None` for a miss/unreachable edge.
    pub pred_query: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttrKind {
    InstanceId,
    InstanceContribution,
    InstanceIndex,
    GeometryIndexShl8,
    PrimitiveIndex,
    ObjToWorldRow(u8),
    /// Constant 32-bit replacement (e.g. RDNA2 `triangle_id` = `0x04040404`,
    /// unquantized BLAS header word = `0x00ffffff`).
    ConstU32(u32),
    /// Synthetic triangle vertex (`0` = origin, `1`/`2` = Duff orthonormal
    /// basis vectors `(t1, t2)` whose cross product faces `-ObjectRayDir * ff`)
    /// for shaders that fetch BLAS triangle vertices solely to compute a
    /// geometric normal (e.g. `CS_RaytraceVBuffer_*` screen-space normal test).
    SynthTriVertex(u8),
}

/// One lifted BVH traversal loop.
#[derive(Debug, Clone)]
pub(super) struct Query {
    /// Loop header IR block `H`.
    pub header: usize,
    /// Loop latch IR block `T` (unique predecessor of `exit` inside the loop
    /// whose `tail` is wired to `done_blk`/`merge_blk`).
    pub latch: usize,
    /// Single exit IR block `E` outside the loop.
    pub exit: usize,
    /// All IR blocks belonging to the natural loop (including `header` and `latch`).
    pub loop_blocks: HashSet<usize>,
    /// Predecessors of `header` outside `loop_blocks`.
    pub entry_preds: Vec<usize>,
    /// Where the TLAS acceleration structure handle comes from.
    pub tlas: TlasSource,
    /// Ray input values (either `header` PHIs or loop-invariant values defined before `H`).
    pub origin_vals: [Value; 3],
    pub dir_vals: [Value; 3],
    pub tmax_val: Value,
    /// Optional per-lane active mask (Template B wave-shared loops: lanes with 0 bit
    /// skip `TraceRayInline` and preserve their pre-loop initial values).
    pub active_mask: Option<Value>,
    /// Initial `TMin`.
    pub tmin: TMin,
    /// `InstanceMask`.
    pub instance_mask: InstanceMask,
    /// Constant `RAY_FLAG_*` bits passed to `allocateRayQuery`.
    pub const_ray_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` value passed to `TraceRayInline`.
    pub dyn_ray_flags: Option<Value>,
    /// Optional non-opaque candidate callback subgraph.
    pub callback: Option<Callback>,
    /// User loop-carried accumulators updated inside `callback`.
    pub accumulators: Vec<Accumulator>,
    /// Every SSA value defined inside `loop_blocks` that is used outside
    /// `loop_blocks` (in `exit` PHIs or later instructions), mapped to how it
    /// is materialized from the `RayQuery`, plus its optional pre-loop initial
    /// value (`header_phi`) preserved for inactive lanes when `active_mask` is set.
    pub live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
}

/// Complete lifting plan computed before `Lower::new` / `Lower::run`.
#[derive(Default)]
pub(super) struct Plan {
    /// All lifted queries in program order.
    pub query_list: Vec<Query>,
    /// Lookup by loop header block `H` -> index into `query_list`.
    pub by_header: HashMap<usize, usize>,
    /// All blocks in `L \ {H}` for every lifted query (skipped by `Lower::run`
    /// and excluded from wave64/LDS analysis; callback blocks are lowered
    /// explicitly inside `emit_ray_query`).
    pub skipped_blocks: HashSet<usize>,
    /// Blocks inside lifted queries that are actually lowered (callback blocks)
    /// — NOT skipped from wave64/LDS analysis!
    pub callback_blocks: HashSet<usize>,
    /// Instructions outside `skipped_blocks` that become dead once the BVH
    /// loops are lifted (TLAS+48 root load -> 0 or 1, pre-loop stack init
    /// `ds_write_b32`/`v_writelane_b32`/`v_mbcnt` -> 0, dead `[instance + 60]`
    /// BLAS base loads -> 0).
    pub dead_sites: HashMap<Site, u32>,
    /// `global_load_dword*` sites (in callbacks or post-loop) replaced with
    /// DXIL `RayQuery` attribute getters.
    pub attr_loads: HashMap<Site, AttrLoad>,
    /// Cross-query post-loop merge blocks whose committed attributes are
    /// dispatched dynamically by a merge-block selector PHI.
    pub merged_queries: Vec<MergedQuery>,
    /// Lookup by IR merge block -> indices into `merged_queries`.
    pub merged_by_block: HashMap<usize, Vec<usize>>,
    /// Unique `(tlas_slot, table_root_slot, table_dword)` bindings to declare.
    pub tlas_bindings: Vec<(u8, u8, u32)>,
}

impl Plan {
    pub(super) fn is_active(&self) -> bool {
        !self.query_list.is_empty()
    }

    /// Whether an instruction at `(b, i)` is completely eliminated (either in
    /// a non-callback skipped loop block, or in `dead_sites`, or a replaced
    /// `attr_load`). Used by `Lower::new` so lifted software BVH loops don't
    /// poison wave64/LDS/barrier detection.
    pub(super) fn is_eliminated(&self, b: usize, i: usize) -> bool {
        if self.dead_sites.contains_key(&(b, i)) || self.attr_loads.contains_key(&(b, i)) {
            return true;
        }
        if self.by_header.contains_key(&b) {
            return true;
        }
        self.skipped_blocks.contains(&b) && !self.callback_blocks.contains(&b)
    }
}

// ---------------------------------------------------------------------------
// SSA & IR Analysis Helpers
// ---------------------------------------------------------------------------

struct IrIndex<'a> {
    p: &'a Program,
    /// Defining instruction `(block, inst_idx)` for non-PHI SSA values.
    def_inst: HashMap<Value, Site>,
    /// Defining PHI `(block, phi_idx)` for PHI SSA values.
    def_phi: HashMap<Value, (usize, usize)>,
    /// Block defining each value (inst or PHI).
    def_block: HashMap<Value, usize>,
    /// All instruction uses `(block, inst_idx)` of each SSA value.
    inst_uses: HashMap<Value, Vec<Site>>,
    /// All PHI uses `(block, phi_idx)` of each SSA value.
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    rpo: Vec<usize>,
    idom: Vec<usize>,
    dom_tin: Vec<u32>,
    dom_tout: Vec<u32>,
}

impl<'a> IrIndex<'a> {
    fn build(p: &'a Program) -> Self {
        let mut def_inst = HashMap::new();
        let mut def_phi = HashMap::new();
        let mut def_block = HashMap::new();
        let mut inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
                def_block.insert(phi.value, b);
                for &arg in &phi.args {
                    phi_uses.entry(arg).or_default().push((b, pi));
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (b, ii));
                    def_block.insert(w, b);
                }
                for &(_, r) in &inst.reads {
                    inst_uses.entry(r).or_default().push((b, ii));
                }
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            rpo[b] = idx;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &rpo);
        let n = p.blocks.len();
        let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &order {
            let d = idom[b];
            if d != b && d < n {
                dom_children[d].push(b);
            }
        }
        let mut dom_tin = vec![u32::MAX; n];
        let mut dom_tout = vec![0u32; n];
        if let Some(&root) = order.first() {
            let mut timer = 0u32;
            let mut stack = vec![(root, 0usize)];
            dom_tin[root] = timer;
            timer += 1;
            while let Some((u, ci)) = stack.last_mut() {
                let u = *u;
                if *ci < dom_children[u].len() {
                    let c = dom_children[u][*ci];
                    *ci += 1;
                    dom_tin[c] = timer;
                    timer += 1;
                    stack.push((c, 0));
                } else {
                    dom_tout[u] = timer;
                    stack.pop();
                }
            }
        }
        Self {
            p,
            def_inst,
            def_phi,
            def_block,
            inst_uses,
            phi_uses,
            rpo,
            idom,
            dom_tin,
            dom_tout,
        }
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        let ta = self.dom_tin.get(a).copied().unwrap_or(u32::MAX);
        let tb = self.dom_tin.get(b).copied().unwrap_or(u32::MAX);
        ta != u32::MAX && tb != u32::MAX && ta <= tb && self.dom_tout[b] <= self.dom_tout[a]
    }

    fn inst(&self, site: Site) -> &'a Inst {
        &self.p.blocks[site.0].insts[site.1]
    }

    /// Computes the natural loop for header `h` (union of all back-edges `u -> h`
    /// where `h` dominates `u`).
    fn natural_loop(&self, h: usize) -> Option<HashSet<usize>> {
        let mut back_edges = Vec::new();
        for &pred in &self.p.blocks[h].preds {
            if self.dominates(h, pred) {
                back_edges.push(pred);
            }
        }
        if back_edges.is_empty() {
            return None;
        }
        let mut body = HashSet::new();
        body.insert(h);
        let mut work = Vec::new();
        for u in back_edges {
            if body.insert(u) {
                work.push(u);
            }
        }
        while let Some(b) = work.pop() {
            for &pred in &self.p.blocks[b].preds {
                if body.insert(pred) {
                    work.push(pred);
                }
            }
        }
        Some(body)
    }

    /// Finds the innermost natural loop containing `target_block`.
    fn innermost_loop_containing(&self, target_block: usize) -> Option<(usize, HashSet<usize>)> {
        if self.rpo.get(target_block).copied().unwrap_or(usize::MAX) == usize::MAX {
            return None;
        }
        let mut best: Option<(usize, HashSet<usize>)> = None;
        let mut h = target_block;
        loop {
            if let Some(body) = self.natural_loop(h)
                && body.contains(&target_block)
            {
                let better = best
                    .as_ref()
                    .is_none_or(|(_, prev)| body.len() < prev.len());
                if better {
                    best = Some((h, body));
                }
            }
            let next = self.idom[h];
            if next == h || next == usize::MAX {
                break;
            }
            h = next;
        }
        best
    }

    /// Follows plain `v_mov_b32` / `s_mov_b32` copies backward (up to 16 hops).
    fn strip_mov(&self, mut v: Value) -> Value {
        for _ in 0..16 {
            let Some(&site) = self.def_inst.get(&v) else {
                break;
            };
            let inst = self.inst(site);
            let next = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    read_op(inst, &val.src[0])
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    read_op(inst, &src[0])
                }
                _ => None,
            };
            match next {
                Some(n) if n != v => v = n,
                _ => break,
            }
        }
        v
    }

    /// Resolves a value to a constant `u32` if defined by a move or bit-reverse
    /// of an inline constant or literal.
    fn const_val(&self, v: Value) -> Option<u32> {
        let v = self.strip_mov(v);
        let site = *self.def_inst.get(&v)?;
        let inst = self.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => const_u32(&val.src[0]),
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => const_u32(&src[0]),
            ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => Some((*imm as i16 as i32) as u32),
            ("s_brev_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                const_u32(&src[0]).map(u32::reverse_bits)
            }
            _ => None,
        }
    }

    /// Traces a value inside `loop_blocks` back to a `Phi` in `header` (following
    /// `v_mov_b32`, `s_mov_b32`, `v_cndmask_b32` where one arm is the PHI, and
    /// forward incoming edges of inner-loop / merge PHIs inside `loop_blocks`).
    fn trace_to_header_phi(&self, start: Value, header: usize, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let mut visited = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !visited.insert(v) || visited.len() > 64 {
                continue;
            }
            if let Some(&(b, pi)) = self.def_phi.get(&v) {
                if b == header {
                    return Some(v);
                }
                if loop_blocks.contains(&b) {
                    let blk = &self.p.blocks[b];
                    let phi = &blk.phis[pi];
                    // Follow forward edges (`rpo[pred] < rpo[b]`) so inner-loop PHIs
                    // trace cleanly back to outer-loop `header` PHIs!
                    for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                        if self.rpo[pred] < self.rpo[b] {
                            work.push(arg);
                        }
                    }
                }
                continue;
            }
            let Some(&site) = self.def_inst.get(&v) else {
                continue;
            };
            if !loop_blocks.contains(&site.0) {
                continue;
            }
            let inst = self.inst(site);
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(a) = read_op(inst, &val.src[0]) {
                        work.push(a);
                    }
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(a) = read_op(inst, &src[0]) {
                        work.push(a);
                    }
                }
                ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
                    // Push src1 first so src0 (usually the carried PHI before TLAS reset) pops first.
                    if let Some(b) = read_op(inst, &val.src[1]) {
                        work.push(b);
                    }
                    if let Some(a) = read_op(inst, &val.src[0]) {
                        work.push(a);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Traces a ray input operand (`origin[c]`, `dir[c]`, `tmax`) to either a
    /// `header` PHI (`is_phi = true`) or a loop-invariant value defined outside
    /// `loop_blocks` (`is_phi = false`).
    fn trace_ray_input(&self, v: Value, header: usize, loop_blocks: &HashSet<usize>) -> Option<(Value, bool)> {
        if let Some(hp) = self.trace_to_header_phi(v, header, loop_blocks) {
            return Some((hp, true));
        }
        let s = self.strip_mov(v);
        if !self.def_block.get(&s).is_some_and(|b| loop_blocks.contains(b)) {
            return Some((s, false));
        }
        None
    }

    /// Returns the incoming value(s) of a PHI at `header` from predecessors
    /// outside `loop_blocks`.
    fn header_phi_entry_val(&self, phi_val: Value, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let &(b, pi) = self.def_phi.get(&phi_val)?;
        let block = &self.p.blocks[b];
        let phi = &block.phis[pi];
        let mut entry = None;
        for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
            if !loop_blocks.contains(&pred) {
                match entry {
                    None => entry = Some(arg),
                    Some(prev) if prev == arg => {}
                    Some(_) => return Some(phi_val), // multi-pred: read PHI itself
                }
            }
        }
        entry
    }
}

/// Decodes an integer constant from an instruction operand.
fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(k) => Some(k),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c - 192))) as u32),
        Operand::Const(240) => Some(0.5f32.to_bits()),
        Operand::Const(241) => Some((-0.5f32).to_bits()),
        Operand::Const(242) => Some(1.0f32.to_bits()),
        Operand::Const(243) => Some((-1.0f32).to_bits()),
        Operand::Const(244) => Some(2.0f32.to_bits()),
        Operand::Const(245) => Some((-2.0f32).to_bits()),
        Operand::Const(246) => Some(4.0f32.to_bits()),
        Operand::Const(247) => Some((-4.0f32).to_bits()),
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        _ => None,
    }
}

/// Reads the SSA `Value` corresponding to source operand `op` of `inst` (word `word`).
fn read_op_word(inst: &Inst, op: &Operand, word: u8) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != crate::gfx10::NULL => {
            inst.read(Reg::S(code + word))
        }
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg + word)),
        _ => None,
    }
}

fn read_op(inst: &Inst, op: &Operand) -> Option<Value> {
    read_op_word(inst, op, 0)
}

/// Returns the first written SSA value of `inst` (ignoring SCC/EXEC side-writes if a data reg is written).
fn primary_write(inst: &Inst) -> Option<Value> {
    match &inst.fields {
        Fields::Valu(v) => match v.dst {
            Some(Operand::Vector { reg, .. }) => inst.write(Reg::V(reg)),
            Some(Operand::Scalar { code, .. }) if code != crate::gfx10::NULL => {
                inst.write(Reg::S(code))
            }
            _ => None,
        },
        Fields::Sop { dst, .. } => match dst {
            Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL => {
                inst.write(Reg::S(*code))
            }
            _ => None,
        },
        Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } => inst.write(Reg::V(*reg)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Main Analysis Entry Point
// ---------------------------------------------------------------------------

/// Analyzes `parts` and builds a [`Plan`] lifting every fully-verified BVH
/// traversal loop into DXIL `RayQuery`.
pub(super) fn analyze(parts: &Parts<'_>) -> Plan {
    let mut plan = Plan::default();
    if !super::super::hw_rt()
        || parts.native.stage != HwStage::Cs
        || parts.res.bvh.is_empty()
    {
        return plan;
    }

    let ir = IrIndex::build(parts.p);
    let why = why_enabled();

    // Collect all `image_bvh64_intersect_ray`, `image_bvh_intersect_ray`, and `global_load_*` sites.
    let mut bvh64_sites: Vec<Site> = Vec::new();
    let mut bvh32_sites: Vec<Site> = Vec::new();
    let mut all_global_loads: Vec<Site> = Vec::new();
    for (b, block) in parts.p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if name == "image_bvh64_intersect_ray" {
                bvh64_sites.push((b, i));
            } else if name == "image_bvh_intersect_ray" {
                bvh32_sites.push((b, i));
            } else if name.starts_with("global_load_") {
                all_global_loads.push((b, i));
            }
        }
    }

    // Phase 1: Run structural analysis (Steps 1..7) on every `bvh64` site AND
    // every outer `bvh32` loop pair to collect all non-overlapping candidate loops!
    let mut candidates: Vec<LoopCandidate> = Vec::new();
    let mut claimed_blocks: HashSet<usize> = HashSet::new();
    for bvh_site in bvh64_sites {
        match analyze_bvh64_structure(parts, &ir, bvh_site, &claimed_blocks) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                if why {
                    let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh64 at B{}:{} ({off:#x}): {reason}",
                        bvh_site.0, bvh_site.1
                    );
                }
            }
        }
    }

    // For Template B (`image_bvh_intersect_ray`), first process every outer loop
    // (whose innermost natural loop contains exactly 2 `image_bvh_intersect_ray` sites).
    let mut bvh32_outer_candidates: Vec<(Site, usize, HashSet<usize>)> = Vec::new();
    let mut bvh32_other: Vec<Site> = Vec::new();
    for bvh_site in bvh32_sites {
        if let Some((h, body)) = ir.innermost_loop_containing(bvh_site.0) {
            let cnt = body
                .iter()
                .flat_map(|&b| parts.p.blocks[b].insts.iter())
                .filter(|i| i.name().starts_with("image_bvh"))
                .count();
            if cnt == 2 {
                bvh32_outer_candidates.push((bvh_site, h, body));
                continue;
            }
        }
        bvh32_other.push(bvh_site);
    }
    for (outer_bvh, outer_header, outer_blocks) in bvh32_outer_candidates {
        match analyze_bvh32_structure(
            parts,
            &ir,
            outer_bvh,
            outer_header,
            outer_blocks,
            &claimed_blocks,
        ) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                if why {
                    let off = parts.p.blocks[outer_bvh.0].insts[outer_bvh.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): {reason}",
                        outer_bvh.0, outer_bvh.1
                    );
                }
            }
        }
    }
    if why {
        for bvh_site in bvh32_other {
            if !claimed_blocks.contains(&bvh_site.0) {
                let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                eprintln!(
                    "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): orphan inner/unpaired bvh32",
                    bvh_site.0, bvh_site.1
                );
            }
        }
    }

    // Phase 2: Fixed-point live-out & attribute verification (Steps 8..9) across
    // all active candidates simultaneously!
    // Analyzing sequentially when Q0 feeds into Q1's software loop caused Q1's
    // own dead `kind != 4` merge PHIs to falsely flag scratch VGPRs as live out
    // of Q0. By ignoring OTHER active candidates' non-callback loop blocks
    // (while still seeding their actual lifted inputs!) and dropping any
    // candidate that fails verification until fixed-point, we stay 100% sound
    // AND lift multi-query shaders completely!
    let mut active: Vec<bool> = vec![true; candidates.len()];
    let mut final_results: Vec<Option<FinalizedCandidate>> = (0..candidates.len()).map(|_| None).collect();
    let mut skip_reasons: Vec<Option<String>> = vec![None; candidates.len()];

    // Precompute per-candidate non-callback loop blocks and lifted entry seeds ONCE
    // before the fixed-point loop (instead of recomputing them O(Q^2) times!).
    let cand_meta: Vec<(Vec<usize>, Vec<(Value, usize)>)> = candidates
        .iter()
        .map(|other| {
            let cb_blocks: HashSet<usize> = match &other.tri_info.callback {
                Some(cb) => match &cb.kind {
                    CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
                    CallbackKind::Inline { .. } => HashSet::new(),
                },
                None => HashSet::new(),
            };
            let non_cb_blocks: Vec<usize> = other
                .loop_blocks
                .iter()
                .copied()
                .filter(|b| !cb_blocks.contains(b))
                .collect();
            let mut seeds: Vec<(Value, usize)> = Vec::new();
            let seed_input = |out: &mut Vec<(Value, usize)>, v: Value| {
                if ir.def_phi.get(&v).is_some_and(|&(b, _)| b == other.header) {
                    if let Some(ev) = ir.header_phi_entry_val(v, &other.loop_blocks) {
                        out.push((ev, other.header));
                    } else {
                        for &ep in &other.entry_preds {
                            if let Some(pos) = parts.p.blocks[other.header]
                                .preds
                                .iter()
                                .position(|&x| x == ep)
                                && let Some(&(_, pi)) = ir.def_phi.get(&v)
                            {
                                out.push((parts.p.blocks[other.header].phis[pi].args[pos], ep));
                            }
                        }
                    }
                } else {
                    out.push((v, other.header));
                }
            };
            for c in 0..3 {
                seed_input(&mut seeds, other.origin_vals[c]);
                seed_input(&mut seeds, other.dir_vals[c]);
            }
            seed_input(&mut seeds, other.tmax_val);
            if let TMin::Value(v) = other.tri_info.tmin {
                seeds.push((v, other.header));
            }
            match other.inst_block_info.mask {
                InstanceMask::Const(_) => {}
                InstanceMask::Value(v) | InstanceMask::ValueShr24(v) => {
                    seeds.push((v, other.header));
                }
            }
            if let Some(df) = other.inst_block_info.dyn_ray_flags {
                seeds.push((df, other.header));
            }
            if let TlasKind::Heap {
                dynamic: Some(v), ..
            } = other.tlas_info.kind
            {
                seeds.push((v, other.header));
            }
            if let Some(cb) = &other.tri_info.callback {
                let cb_sites_set: HashSet<Site> = callback_sites(parts.p, cb).into_iter().collect();
                for phi in &parts.p.blocks[other.header].phis {
                    if matches!(phi.reg, Reg::V(_))
                        && other.tri_info.flags_phi != Some(phi.value)
                    {
                        let expanded = expand_forward_in_loop(
                            &ir,
                            phi.value,
                            other.header,
                            &other.loop_blocks,
                        );
                        let explicitly_read_in_cb = expanded.iter().any(|&v| {
                            ir.inst_uses.get(&v).is_some_and(|us| {
                                us.iter().any(|&u| {
                                    cb_sites_set.contains(&u)
                                        && ir.inst(u).reads.iter().any(|&(reg, rv)| {
                                            rv == v && is_explicit_read(ir.inst(u), reg)
                                        })
                                })
                            })
                        });
                        if explicitly_read_in_cb {
                            seed_input(&mut seeds, phi.value);
                        }
                    }
                }
                for &(_, src_v) in &cb.forwarded_in_loop_vals {
                    seed_input(&mut seeds, src_v);
                }
            }
            if other.active_mask.is_some() {
                for hp in [
                    other.tri_info.hit_tri_phi,
                    other.tri_info.hit_inst_phi,
                    other.tri_info.hit_u_phi,
                    other.tri_info.hit_v_phi,
                    other.tri_info.hit_ff_phi,
                ]
                .into_iter()
                .flatten()
                {
                    seed_input(&mut seeds, hp);
                }
            }
            (non_cb_blocks, seeds)
        })
        .collect();

    let mut meets = crate::structure::Meets::default();
    loop {
        let mut dropped_any = false;
        for idx in 0..candidates.len() {
            if !active[idx] {
                continue;
            }
            // Build `other_skipped`, `other_dead_sites`, and `other_seeds` from all OTHER active candidates.
            let mut other_skipped: HashSet<usize> = HashSet::new();
            let mut other_dead_sites: HashSet<Site> = HashSet::new();
            let mut other_seeds: Vec<(Value, usize)> = Vec::new();
            for (j, other) in candidates.iter().enumerate() {
                if j == idx || !active[j] {
                    continue;
                }
                let (ref non_cb_blocks, ref seeds) = cand_meta[j];
                other_skipped.extend(non_cb_blocks.iter().copied());
                other_dead_sites.extend(other.bvh32_preloop_dead.iter().copied());
                other_seeds.extend_from_slice(seeds);
            }

            match finalize_candidate(
                parts,
                &ir,
                &candidates[idx],
                &other_skipped,
                &other_dead_sites,
                &other_seeds,
                &all_global_loads,
                &mut meets,
            ) {
                Ok(fin) => {
                    final_results[idx] = Some(fin);
                }
                Err(reason) => {
                    active[idx] = false;
                    final_results[idx] = None;
                    skip_reasons[idx] = Some(reason);
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }

    // Phase 3: Assign TLAS root SRV slots & populate `Plan` for all surviving candidates.
    let mut tlas_slot_map: BTreeMap<(u8, u32), u8> = BTreeMap::new();
    let mut next_tlas_slot = SLOT_TLAS_BASE;
    let mut all_lifted_blocks: HashSet<usize> = HashSet::new();
    let mut surviving_bvh32: Vec<(usize, Option<Site>, Vec<Value>)> = Vec::new();
    let mut surviving_meta: Vec<SurvivingMeta> = Vec::new();

    for (idx, cand) in candidates.into_iter().enumerate() {
        let tag = if cand.is_bvh32 { "bvh32" } else { "bvh64" };
        let Some(mut fin) = final_results[idx].take() else {
            if why {
                let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                let reason = skip_reasons[idx].as_deref().unwrap_or("skipped");
                eprintln!(
                    "HWRT-SKIP {tag} at B{}:{} ({off:#x}): {reason}",
                    cand.bvh_site.0, cand.bvh_site.1
                );
            }
            continue;
        };

        let tlas = match cand.tlas_info.kind {
            TlasKind::Table(table) => {
                let tlas_slot = if let Some(&slot) = tlas_slot_map.get(&table) {
                    slot
                } else {
                    if next_tlas_slot > SLOT_TLAS_MAX {
                        if why {
                            let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                            eprintln!(
                                "HWRT-SKIP {tag} at B{}:{} ({off:#x}): exceeded maximum TLAS root SRV slots (12)",
                                cand.bvh_site.0, cand.bvh_site.1
                            );
                        }
                        continue;
                    }
                    let slot = next_tlas_slot;
                    next_tlas_slot += 1;
                    tlas_slot_map.insert(table, slot);
                    slot
                };
                TlasSource::RootTable { tlas_slot }
            }
            TlasKind::Heap { const_off, dynamic } => {
                fin.dead_sites.push((cand.tlas_info.load_site, 0));
                TlasSource::Heap { const_off, dynamic }
            }
        };

        let qidx = plan.query_list.len();
        all_lifted_blocks.extend(cand.loop_blocks.iter().copied());
        if cand.is_bvh32 {
            surviving_bvh32.push((cand.header, cand.tlas_root_load, cand.bvh32_preloop_regs));
        }

        let query = Query {
            header: cand.header,
            latch: cand.latch,
            exit: cand.exit,
            loop_blocks: cand.loop_blocks,
            entry_preds: cand.entry_preds,
            tlas,
            origin_vals: cand.origin_vals,
            dir_vals: cand.dir_vals,
            tmax_val: cand.tmax_val,
            active_mask: cand.active_mask,
            tmin: cand.tri_info.tmin,
            instance_mask: cand.inst_block_info.mask,
            const_ray_flags: cand.const_ray_flags,
            dyn_ray_flags: cand.inst_block_info.dyn_ray_flags,
            callback: cand.tri_info.callback,
            accumulators: fin.accumulators,
            live_outs: fin.live_outs,
        };

        if why {
            eprintln!(
                "HWRT-LIFT {tag} Q{qidx}: header=B{} latch=B{} exit=B{} tlas={:?} flags={:#x} mask={:?} active={} cb={} live_outs={} attrs={} dead={}",
                query.header,
                query.latch,
                query.exit,
                query.tlas,
                query.const_ray_flags,
                query.instance_mask,
                query.active_mask.is_some(),
                query.callback.is_some(),
                query.live_outs.len(),
                fin.attr_loads.len(),
                fin.dead_sites.len(),
            );
        }

        plan.by_header.insert(query.header, qidx);
        for &b in &query.loop_blocks {
            if b != query.header {
                plan.skipped_blocks.insert(b);
            }
        }
        if let Some(cb) = &query.callback {
            match &cb.kind {
                CallbackKind::Blocks { blocks, .. } => {
                    plan.callback_blocks.extend(blocks.iter().copied());
                }
                CallbackKind::Inline { .. } => {}
            }
        }
        for (site, val) in fin.dead_sites {
            plan.dead_sites.insert(site, val);
        }
        for (site, mut al) in fin.attr_loads {
            al.source = AttrSource::Single(qidx);
            plan.attr_loads.insert(site, al);
        }
        surviving_meta.push(SurvivingMeta {
            tlas_shr8_lo_vals: cand.tlas_info.tlas_shr8_lo_vals,
            tlas_lo_vals: cand.tlas_info.tlas_lo_vals,
            committed_inst_vals: fin.committed_inst_vals,
            committed_tri_vals: fin.committed_tri_vals,
        });
        plan.query_list.push(query);
    }

    // Phase 4: Cross-query merged post-loop committed attribute loads
    // (e.g. Near + Far TLAS queries converging at a shared merge block `B_merge`).
    if plan.query_list.len() >= 2 {
        find_merged_attr_loads(parts, &ir, &surviving_meta, &mut plan, &mut meets, why);
    }

    // Final cross-query pre-loop cleanup for Template B (`s_load_dword [TLAS+48]` -> 1,
    // plus pre-loop `v_writelane_b32` and `v_mbcnt` shared across multiple lifted queries!).
    for (_hdr, root_load, preloop_regs) in surviving_bvh32 {
        if let Some(rl) = root_load {
            plan.dead_sites.insert(rl, 1);
        }
        collect_dead_preloop_bvh32_sites(&ir, &preloop_regs, &all_lifted_blocks, &mut plan.dead_sites);
    }

    plan.tlas_bindings = tlas_slot_map
        .into_iter()
        .map(|((table_slot, table_dword), tlas_slot)| (tlas_slot, table_slot, table_dword))
        .collect();
    plan.tlas_bindings.sort_unstable();
    plan
}

