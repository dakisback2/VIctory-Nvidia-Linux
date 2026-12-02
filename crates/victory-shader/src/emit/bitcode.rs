//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;

pub mod census;
pub(crate) mod opt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

/// What the lowering made an instruction for, where it says so (counted by
/// [`census`], nothing else reads it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tag {
    /// The select that keeps a register's old value in lanes a guard masks.
    Guard,
    /// An index clamp the translation adds (the console has none).
    Clamp,
    /// The iteration counter and limit test the translation adds to a loop.
    Counter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: HashMap<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: HashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: HashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// See [`Tag`]: by instruction.
    tags: HashMap<u32, Tag>,
}

/// One unique-slot same-block wave64 half-wave LDS exchange (`exchange_halves`
/// or `exchange_halves2`), eligible for same-block barrier batching.
#[derive(Debug, Clone)]
pub struct ExchangeSite {
    pub block: usize,
    pub stores: Vec<u32>,
    pub read_barrier: u32,
    pub loads: Vec<u32>,
    pub trail_barrier: u32,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, c.clone())) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push((ty, c.clone()));
        self.const_ids.insert((ty, c), i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The raw IEEE-754 bits of an `f32` constant; `None` for anything else.
    pub fn float_k(&self, v: V) -> Option<u32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            _ => None,
        }
    }

    /// Resizes an array global (e.g. thread-group shared memory) and updates
    /// every `Op::Gep` indexing it.
    pub fn resize_array_global(&mut self, g: V, new_len: u32) {
        let V::Global(gi) = g else { return };
        let (old_arr, space) = {
            let glob = &self.globals[gi as usize];
            (glob.ty, glob.space)
        };
        let TypeDef::Array(old_len, elem) = self.types[old_arr.0 as usize] else {
            return;
        };
        if old_len == new_len {
            return;
        }
        let new_arr = self.array(new_len, elem);
        let new_ptr = self.ptr_in(new_arr, space);
        self.globals[gi as usize].ty = new_arr;
        self.globals[gi as usize].ptr = new_ptr;
        for inst in &mut self.insts {
            if let Op::Gep(ty, base, _) = &mut inst.op
                && *base == g
            {
                *ty = new_arr;
            }
        }
    }

    /// Batches independent unique-slot same-block wave64 half-wave LDS exchanges
    /// under a single shared `read_barrier` (and shared `trail_barrier` when in
    /// a loop). Must run before [`Self::prune_exchange_barriers`]; returns the
    /// set of deleted `trail_barrier` instruction IDs so callers remove them
    /// from the trailing-barrier candidate list.
    pub fn batch_exchange_barriers(
        &mut self,
        sites: &[ExchangeSite],
    ) -> std::collections::HashSet<u32> {
        let mut dropped_trails = std::collections::HashSet::new();
        if sites.len() < 2 {
            return dropped_trails;
        }
        let effects = self.effects();
        let barrier_fn = self.func_ids.get("dx.op.barrier").copied();
        let discard_fn = self.func_ids.get("dx.op.discard").copied();
        let mut by_block: std::collections::BTreeMap<usize, Vec<&ExchangeSite>> =
            std::collections::BTreeMap::new();
        for s in sites {
            by_block.entry(s.block).or_default().push(s);
        }
        let is_pure = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Call(f, _) => effects[*f as usize] == opt::Effect::Pure,
                _ => false,
            }
        };
        let is_pure_or_lanes = |m: &Self, id: u32| -> bool {
            is_pure(m, id)
                || matches!(&m.insts[id as usize].op, Op::Call(f, _) if effects[*f as usize] == opt::Effect::Lanes)
        };
        for (b, mut group) in by_block {
            if group.len() < 2 {
                continue;
            }
            let pos_map = |body: &[u32]| -> HashMap<u32, usize> {
                body.iter().enumerate().map(|(k, &id)| (id, k)).collect()
            };
            let mut pos = pos_map(&self.blocks[b].body);
            group.retain(|s| pos.contains_key(&s.read_barrier));
            if group.len() < 2 {
                continue;
            }
            group.sort_by_key(|s| pos[&s.read_barrier]);

            let mut leader = group[0];
            for &cur in &group[1..] {
                let (Some(&l_read_pos), Some(&c_read_pos)) =
                    (pos.get(&leader.read_barrier), pos.get(&cur.read_barrier))
                else {
                    leader = cur;
                    continue;
                };
                // Keep batching local (<= 48 insts) so we never hoist exchange
                // loads across large ALU spans and inflate VGPR live ranges.
                const MAX_EXCHANGE_BATCH_SPAN: usize = 48;
                if c_read_pos <= l_read_pos || c_read_pos - l_read_pos > MAX_EXCHANGE_BATCH_SPAN {
                    leader = cur;
                    continue;
                }
                // Check for any external barrier or discard between `leader.read_barrier`
                // and `cur.read_barrier` (leader's own `trail_barrier` is allowed).
                let blocked_between = self.blocks[b].body[l_read_pos + 1..c_read_pos]
                    .iter()
                    .any(|&id| {
                        if id == leader.trail_barrier {
                            return false;
                        }
                        matches!(
                            &self.insts[id as usize].op,
                            Op::Call(f, _) if Some(*f) == barrier_fn || Some(*f) == discard_fn
                        )
                    });
                if blocked_between {
                    leader = cur;
                    continue;
                }
                // Compute transitive backward slice of `cur.stores` after `leader.read_barrier`.
                let mut hoist_set: std::collections::HashSet<u32> = Default::default();
                let mut work: Vec<u32> = Vec::new();
                let mut ok = true;
                for &st in &cur.stores {
                    if let Some(&p) = pos.get(&st)
                        && p > l_read_pos
                        && p < c_read_pos
                    {
                        if hoist_set.insert(st) {
                            work.push(st);
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                while ok && let Some(u) = work.pop() {
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if !ok {
                            return;
                        }
                        if let V::Inst(dep) = v
                            && let Some(&dp) = pos.get(&dep)
                            && dp > l_read_pos
                        {
                            if dp >= c_read_pos {
                                ok = false;
                                return;
                            }
                            if !cur.stores.contains(&dep) && !is_pure_or_lanes(self, dep) {
                                ok = false;
                                return;
                            }
                            if hoist_set.insert(dep) {
                                work.push(dep);
                            }
                        }
                    });
                }
                if !ok {
                    leader = cur;
                    continue;
                }
                // Compute transitive backward slice of `cur.loads` after `leader.read_barrier`.
                let mut load_set: std::collections::HashSet<u32> = Default::default();
                work.clear();
                for &ld in &cur.loads {
                    if let Some(&p) = pos.get(&ld)
                        && p > c_read_pos
                    {
                        if load_set.insert(ld) {
                            work.push(ld);
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                while ok && let Some(u) = work.pop() {
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if !ok {
                            return;
                        }
                        if let V::Inst(dep) = v
                            && let Some(&dp) = pos.get(&dep)
                            && dp > l_read_pos
                            && !hoist_set.contains(&dep)
                        {
                            if !is_pure(self, dep) {
                                ok = false;
                                return;
                            }
                            if load_set.insert(dep) {
                                work.push(dep);
                            }
                        }
                    });
                }
                if !ok {
                    leader = cur;
                    continue;
                }

                // Merge `cur` into `leader`: hoist `hoist_set` before `leader.read_barrier`,
                // hoist `load_set` immediately after `leader.read_barrier`, and delete both
                // `cur.read_barrier` and `cur.trail_barrier`.
                let mut hoist_ordered: Vec<u32> = hoist_set.iter().copied().collect();
                hoist_ordered.sort_by_key(|id| pos[id]);
                let mut load_ordered: Vec<u32> = load_set.iter().copied().collect();
                load_ordered.sort_by_key(|id| pos[id]);

                let old = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old.len());
                for id in old {
                    if id == leader.read_barrier {
                        new_body.extend_from_slice(&hoist_ordered);
                        new_body.push(id);
                        new_body.extend_from_slice(&load_ordered);
                    } else if id == cur.read_barrier
                        || id == cur.trail_barrier
                        || hoist_set.contains(&id)
                        || load_set.contains(&id)
                    {
                        continue;
                    } else {
                        new_body.push(id);
                    }
                }
                self.blocks[b].body = new_body;
                dropped_trails.insert(cur.trail_barrier);
                pos = pos_map(&self.blocks[b].body);
            }
        }
        dropped_trails
    }

    /// Removes trailing LDS-reuse barriers from unique-slot wave64 half-wave
    /// exchanges whenever no barrier-free CFG path can reach the site's store
    /// again. Each candidate is `(store_block, store_inst, barrier_block, barrier_inst)`.
    /// Only mandatory group-sync barriers (`mode & 1 != 0`, excluding all
    /// candidates) terminate the reachability search, so all removable
    /// barriers may be deleted simultaneously without invalidating each other.
    pub fn prune_exchange_barriers(&mut self, candidates: &[(usize, u32, usize, u32)]) -> usize {
        if candidates.is_empty() {
            return 0;
        }
        let barrier_fn = self.func_ids.get("dx.op.barrier").copied();
        let Some(barrier_fn) = barrier_fn else {
            return 0;
        };
        let cand_set: std::collections::HashSet<u32> =
            candidates.iter().map(|&(_, _, _, b)| b).collect();
        let is_mandatory_sync = |inst_id: u32| -> bool {
            if cand_set.contains(&inst_id) {
                return false;
            }
            let Op::Call(f, args) = &self.insts[inst_id as usize].op else {
                return false;
            };
            *f == barrier_fn
                && args
                    .get(1)
                    .and_then(|&v| self.int_value(v))
                    .is_some_and(|m| m & 1 != 0)
        };
        let n = self.blocks.len();
        let mut to_remove: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut visited = vec![false; n];
        let mut stack = Vec::new();
        for &(_store_block, store_inst, barrier_block, barrier_inst) in candidates {
            let Some(pos) = self.blocks[barrier_block]
                .body
                .iter()
                .position(|&id| id == barrier_inst)
            else {
                continue;
            };
            let mut reachable = false;
            let mut synced_in_block = false;
            for &id in &self.blocks[barrier_block].body[pos + 1..] {
                if id == store_inst {
                    reachable = true;
                    break;
                }
                if is_mandatory_sync(id) {
                    synced_in_block = true;
                    break;
                }
            }
            if !reachable && !synced_in_block {
                visited.fill(false);
                stack.clear();
                for &s in successors(self.blocks[barrier_block].term).iter() {
                    if !visited[s] {
                        visited[s] = true;
                        stack.push(s);
                    }
                }
                while let Some(b) = stack.pop() {
                    let mut synced = false;
                    for &id in &self.blocks[b].body {
                        if id == store_inst {
                            reachable = true;
                            break;
                        }
                        if is_mandatory_sync(id) {
                            synced = true;
                            break;
                        }
                    }
                    if reachable {
                        break;
                    }
                    if !synced {
                        for &s in successors(self.blocks[b].term).iter() {
                            if !visited[s] {
                                visited[s] = true;
                                stack.push(s);
                            }
                        }
                    }
                }
            }
            if !reachable {
                to_remove.insert(barrier_inst);
            }
        }
        if to_remove.is_empty() {
            return 0;
        }
        let mut removed = 0;
        for block in &mut self.blocks {
            let before = block.body.len();
            block.body.retain(|id| !to_remove.contains(id));
            removed += before - block.body.len();
        }
        removed
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// Notes what instruction `v` is for (see [`Tag`]); only when modules
    /// are counted.
    pub fn tag(&mut self, v: V, tag: Tag) {
        if let V::Inst(i) = v
            && census::enabled()
        {
            self.tags.insert(i, tag);
        }
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    /// Instruction ID of the most recently appended instruction in `block`.
    pub fn last_inst(&self, block: usize) -> u32 {
        *self.blocks[block]
            .body
            .last()
            .expect("block has at least one instruction")
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Gives every loop header one back edge: where several blocks branch
    /// back to a header (an edge to a block not after them in reverse
    /// postorder), they branch to a new latch instead, which branches to the
    /// header; the header's phis take those blocks' values through phis of
    /// the latch. DXC's loops always have one latch. vkd3d-proton's
    /// dxil-spirv asserts on a header with two back edges (and without
    /// asserts recursed without end), and under Proton the NVIDIA driver's
    /// SPIR-V compiler died on the compute pipelines of such programs as the
    /// title loaded into the world. From kroeeee-eeee/VIctory-Linux-Proton-
    /// Wine-7900XT-XTX f5c30ef. (The new latch has two or more
    /// predecessors, so `write`'s folding of empty latches leaves it be.)
    pub fn single_latches(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }
        let succs = |m: &Self, b: usize| successors(m.blocks[b].term);
        // Reverse postorder from the entry, as `write` lays blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(self, b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![usize::MAX; n];
        for (i, &b) in post.iter().enumerate() {
            pos[b] = i;
        }
        // Each header's back-edge sources, in layout order.
        let mut back: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &b in &post {
            for &s in succs(self, b).iter() {
                if pos[s] <= pos[b] && !back.get(&s).is_some_and(|v| v.contains(&b)) {
                    back.entry(s).or_default().push(b);
                }
            }
        }
        for (header, sources) in back {
            if sources.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            for &src in &sources {
                let swap = |t: usize| if t == header { latch } else { t };
                self.blocks[src].term = match self.blocks[src].term {
                    Some(Term::Br(t)) => Some(Term::Br(swap(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, swap(t), swap(f))),
                    other => other,
                };
            }
            for phi in self.blocks[header].phis.clone() {
                let ty = self.insts[phi as usize].ty;
                let Op::Phi(incoming) = self.insts[phi as usize].op.clone() else {
                    continue;
                };
                let (from_back, mut kept): (Vec<_>, Vec<_>) =
                    incoming.into_iter().partition(|&(_, b)| sources.contains(&b));
                if from_back.is_empty() {
                    continue;
                }
                let joined = self.phi(latch, ty);
                self.set_phi(joined, from_back);
                kept.push((joined, latch));
                self.insts[phi as usize].op = Op::Phi(kept);
            }
            self.blocks[latch].term = Some(Term::Br(header));
        }
    }

    /// Moves a mesh program's vertex output stores (`dx.op.storeVertexOutput.*`)
    /// from where the console exports them (the end of the program, under the
    /// export's condition) to where the values they store are made, and returns
    /// how many moved.
    ///
    /// The console holds what it exports in its registers until the export;
    /// NVIDIA's compiler does the same with the stores at the end, which in
    /// the title's mesh programs takes 206 to 255 registers a thread (17%
    /// occupancy). Storing each channel where its value is made frees the
    /// register immediately (79 to 143 registers, -24% mesh GPU time on NVIDIA).
    ///
    /// Caller must ensure `threads[0] <= mesh.max_vertices`, so every lane writes
    /// only its own in-bounds vertex (never observed by another lane or by a
    /// culled vertex). Stores never precede `setMeshOutputCounts` or
    /// `flattenedThreadIdInGroup` in block 0, and are never hoisted into a loop.
    pub fn hoist_vertex_stores(&mut self) -> usize {
        self.hoist_output_stores(true)
    }

    /// Moves a vertex shader's output stores (`dx.op.storeOutput.*`) from the
    /// console's export block to where the values they store are made, freeing
    /// output attribute registers early on NVIDIA (`ASTORE`).
    pub fn hoist_vs_output_stores(&mut self) -> usize {
        self.hoist_output_stores(false)
    }

    fn hoist_output_stores(&mut self, mesh: bool) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let named = |m: &Self, name: &str| m.func_ids.get(name).copied();
        let store_names = if mesh {
            ["dx.op.storeVertexOutput.f32", "dx.op.storeVertexOutput.i32"]
        } else {
            ["dx.op.storeOutput.f32", "dx.op.storeOutput.i32"]
        };
        let stores: Vec<u32> = store_names.iter().filter_map(|n| named(self, n)).collect();
        if stores.is_empty() {
            return 0;
        }
        fn call_of(m: &Module, i: u32) -> Option<(u32, &[V])> {
            match &m.insts[i as usize].op {
                Op::Call(f, args) => Some((*f, args.as_slice())),
                _ => None,
            }
        }
        let (flat, floor_entry): (Option<u32>, usize) = if mesh {
            let (Some(counts), Some(flat)) = (
                named(self, "dx.op.setMeshOutputCounts"),
                named(self, "dx.op.flattenedThreadIdInGroup.i32"),
            ) else {
                return 0;
            };
            let mut counted = false;
            let mut floor = None::<usize>;
            for (k, &i) in self.blocks[0].body.iter().enumerate() {
                if let Some((f, _)) = call_of(self, i)
                    && (f == counts || f == flat)
                {
                    if f == counts {
                        counted = true;
                    }
                    floor = Some(floor.map_or(k, |x| x.max(k)));
                }
            }
            if !counted {
                return 0;
            }
            let Some(floor) = floor else {
                return 0;
            };
            (Some(flat), floor + 1)
        } else {
            (None, 0)
        };
        let pure_calls: Vec<u32> = ["dx.op.legacyF16ToF32", "dx.op.legacyF32ToF16"]
            .iter()
            .filter_map(|n| named(self, n))
            .collect();
        let reached = self.reached();
        // Where each reachable instruction is: (block, index in body), phis at usize::MAX.
        let mut at: HashMap<u32, (usize, usize)> = HashMap::new();
        let mut preds = vec![Vec::new(); self.blocks.len()];
        let mut uses = vec![0u32; self.insts.len()];
        let expected_args = if mesh { 6 } else { 5 };
        let mut found: Vec<(usize, usize, u32, Vec<V>)> = Vec::new();
        let mut channels: HashMap<(V, V, V), usize> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
            for &i in &blk.phis {
                at.insert(i, (b, usize::MAX));
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            for (k, &i) in blk.body.iter().enumerate() {
                at.insert(i, (b, k));
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
                if let Some((f, args)) = call_of(self, i)
                    && stores.contains(&f)
                    && args.len() == expected_args
                {
                    *channels.entry((args[1], args[2], args[3])).or_default() += 1;
                    found.push((b, k, i, args.to_vec()));
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }
        let is_entry_flat = |m: &Self, v: V| match (flat, v) {
            (Some(flat_f), V::Inst(i)) => {
                call_of(m, i).is_some_and(|(f, _)| f == flat_f)
                    && at.get(&i).is_some_and(|&(fb, k)| fb == 0 && k < floor_entry)
            }
            _ => false,
        };
        // Blocks on a cycle: reachable from one of their successors.
        let mut cycle_cache: Vec<Option<bool>> = vec![None; self.blocks.len()];
        let mut on_cycle = |m: &Self, b: usize| -> bool {
            if let Some(c) = cycle_cache[b] {
                return c;
            }
            let mut seen = vec![false; m.blocks.len()];
            let mut work: Vec<usize> = successors(m.blocks[b].term).to_vec();
            let mut hit = false;
            while let Some(x) = work.pop() {
                if x == b {
                    hit = true;
                    break;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    work.extend(successors(m.blocks[x].term).iter());
                }
            }
            cycle_cache[b] = Some(hit);
            hit
        };
        // Insertions before body index k of block b (k = len: at the end).
        let mut inserts: std::collections::BTreeMap<(usize, usize), Vec<u32>> =
            std::collections::BTreeMap::new();
        let mut removed: std::collections::HashSet<u32> = Default::default();
        let mut moved = 0;
        for (b, k_store, store, args) in found {
            if channels[&(args[1], args[2], args[3])] != 1 {
                continue;
            }
            if !args[..4].iter().all(|a| matches!(a, V::Const(_))) {
                continue;
            }
            if mesh && !is_entry_flat(self, args[5]) {
                continue;
            }
            // The conversion from the stored value back to the one value it is made of.
            let mut chain: Vec<u32> = Vec::new();
            let mut roots: Vec<V> = Vec::new();
            let mut work = vec![args[4]];
            while let Some(v) = work.pop() {
                let V::Inst(i) = v else { continue };
                if chain.contains(&i) || roots.contains(&v) {
                    continue;
                }
                let local = at.get(&i).is_some_and(|&(bb, k)| bb == b && k != usize::MAX);
                let pure = match &self.insts[i as usize].op {
                    Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                    Op::Cast(..) | Op::Extract(..) => true,
                    Op::Call(f, _) => pure_calls.contains(f),
                    _ => false,
                };
                if local && pure {
                    chain.push(i);
                    for_each_operand(&self.insts[i as usize].op, |o| work.push(o));
                } else if mesh && is_entry_flat(self, v) {
                } else {
                    roots.push(v);
                }
            }
            if roots.len() != 1 {
                continue;
            }
            chain.sort_by_key(|i| at[i].1);
            // Where the value is final: (value, block, insert before index).
            let mut places: Vec<(V, usize, usize)> = Vec::new();
            #[allow(clippy::too_many_arguments)]
            fn plan(
                m: &Module,
                v: V,
                depth: u32,
                at: &HashMap<u32, (usize, usize)>,
                floor_entry: usize,
                preds: &[Vec<usize>],
                on_cycle: &mut dyn FnMut(&Module, usize) -> bool,
                out: &mut Vec<(V, usize, usize)>,
            ) -> bool {
                let V::Inst(i) = v else { return false };
                let Some(&(b, k)) = at.get(&i) else {
                    return false;
                };
                if k != usize::MAX {
                    if on_cycle(m, b) {
                        return false;
                    }
                    let pos = if b == 0 {
                        (k + 1).max(floor_entry)
                    } else {
                        k + 1
                    };
                    out.push((v, b, pos));
                    return true;
                }
                let Op::Phi(inc) = &m.insts[i as usize].op else {
                    return false;
                };
                if depth == 0 || on_cycle(m, b) || inc.len() != preds[b].len() {
                    return false;
                }
                let made: Vec<&(V, usize)> = inc
                    .iter()
                    .filter(|(x, _)| !matches!(x, V::Const(_)))
                    .collect();
                let direct = |from: usize| matches!(m.blocks[from].term, Some(Term::Br(t)) if t == b);
                let end_of = |from: usize| {
                    let end = m.blocks[from].body.len();
                    if from == 0 {
                        end.max(floor_entry)
                    } else {
                        end
                    }
                };
                if made.len() != 1 {
                    // Several made values (or all constants): each is stored on its own
                    // direct edge, after its making when its edge's block makes it, else
                    // at the edge's end.
                    if !inc.iter().all(|&(_, from)| direct(from) && !on_cycle(m, from)) {
                        return false;
                    }
                    for &(x, from) in inc {
                        let k = match x {
                            V::Inst(i) => match at.get(&i) {
                                Some(&(bb, k)) if bb == from && k != usize::MAX => {
                                    if from == 0 {
                                        (k + 1).max(floor_entry)
                                    } else {
                                        k + 1
                                    }
                                }
                                _ => end_of(from),
                            },
                            _ => end_of(from),
                        };
                        out.push((x, from, k));
                    }
                    return true;
                }
                for &(x, from) in inc {
                    if let V::Const(_) = x {
                        if !direct(from) || on_cycle(m, from) {
                            return false;
                        }
                        out.push((x, from, end_of(from)));
                    }
                }
                plan(m, made[0].0, depth - 1, at, floor_entry, preds, on_cycle, out)
            }
            if !plan(
                self,
                roots[0],
                4,
                &at,
                floor_entry,
                &preds,
                &mut on_cycle,
                &mut places,
            ) {
                continue;
            }
            // Skip pure no-op moves within the same block.
            let earliest_orig = chain.first().map_or(k_store, |c| at[c].1);
            if places.len() == 1 && places[0].1 == b && places[0].2 >= earliest_orig {
                continue;
            }
            // Emit a copy of the conversion chain and store at each planned site.
            for (value, pb, pk) in places {
                let mut map: HashMap<V, V> = HashMap::new();
                map.insert(roots[0], value);
                let mut made = Vec::with_capacity(chain.len() + 1);
                for &c in &chain {
                    let inst = self.insts[c as usize].clone();
                    let op = map_operands(&inst.op, |o| *map.get(&o).unwrap_or(&o));
                    let n = self.insts.len() as u32;
                    self.insts.push(Inst { ty: inst.ty, op });
                    map.insert(V::Inst(c), V::Inst(n));
                    made.push(n);
                }
                let inst = self.insts[store as usize].clone();
                let op = map_operands(&inst.op, |o| *map.get(&o).unwrap_or(&o));
                let n = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op });
                made.push(n);
                inserts.entry((pb, pk)).or_default().extend(made);
            }
            fn drop_inst(
                i: u32,
                removed: &mut std::collections::HashSet<u32>,
                insts: &[Inst],
                uses: &mut [u32],
            ) {
                removed.insert(i);
                for_each_operand(&insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] = uses[j as usize].saturating_sub(1);
                    }
                });
            }
            drop_inst(store, &mut removed, &self.insts, &mut uses);
            // Later links first: a conversion only dropped links read goes too.
            for &c in chain.iter().rev() {
                if uses[c as usize] == 0 {
                    drop_inst(c, &mut removed, &self.insts, &mut uses);
                }
            }
            moved += 1;
        }
        if moved == 0 {
            return 0;
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            let old = std::mem::take(&mut blk.body);
            let mut body = Vec::with_capacity(old.len());
            for (k, &i) in old.iter().enumerate() {
                if let Some(add) = inserts.get(&(b, k)) {
                    body.extend(add);
                }
                if !removed.contains(&i) {
                    body.push(i);
                }
            }
            if let Some(add) = inserts.get(&(b, old.len())) {
                body.extend(add);
            }
            blk.body = body;
        }
        moved
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    pub fn write(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.iter().all(|&i| !live[i as usize]) && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// `op` with every value it reads replaced by `f` of it.
fn map_operands(op: &Op, mut f: impl FnMut(V) -> V) -> Op {
    match op {
        Op::Bin(b, x, y) => Op::Bin(*b, f(*x), f(*y)),
        Op::Cmp(p, x, y) => Op::Cmp(*p, f(*x), f(*y)),
        Op::Store(x, y) => Op::Store(f(*x), f(*y)),
        Op::AtomicRmw(r, x, y) => Op::AtomicRmw(*r, f(*x), f(*y)),
        Op::Cast(c, v) => Op::Cast(*c, f(*v)),
        Op::Extract(v, k) => Op::Extract(f(*v), *k),
        Op::Load(v) => Op::Load(f(*v)),
        Op::Select(a, b, c) => Op::Select(f(*a), f(*b), f(*c)),
        Op::CmpXchg(a, b, c) => Op::CmpXchg(f(*a), f(*b), f(*c)),
        Op::Call(g, args) => Op::Call(*g, args.iter().map(|&a| f(a)).collect()),
        Op::Phi(inc) => Op::Phi(inc.iter().map(|&(v, b)| (f(v), b)).collect()),
        Op::Gep(t, p, idx) => Op::Gep(*t, f(*p), idx.iter().map(|&i| f(i)).collect()),
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        self.cur |= v << self.bits;
        self.bits += width;
        while self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A loop whose header two blocks branch back to gets one latch they both
    /// branch to; the header's phi takes their values through the latch's
    /// phi, and the module still writes. A loop with one latch is left as is.
    #[test]
    fn two_back_edges_share_one_latch() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let _ = void;
        let (entry, head, body, left, right, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let zero = m.i32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let ten = m.i32(10);
        m.terminate(entry, Term::Br(head));
        let p = m.phi(head, i32t);
        m.terminate(head, Term::Br(body));
        let odd = m.cmp(body, pred::IULT, p, ten);
        m.terminate(body, Term::CondBr(odd, left, right));
        let x = m.bin(left, Bin::Add, p, one);
        m.terminate(left, Term::Br(head));
        let y = m.bin(right, Bin::Add, p, two);
        let again = m.cmp(right, pred::IULT, y, ten);
        m.terminate(right, Term::CondBr(again, head, exit));
        m.set_phi(p, vec![(zero, entry), (x, left), (y, right)]);
        let _ = m.call(exit, f, vec![y, p]);
        m.terminate(exit, Term::Ret);

        let blocks = m.blocks.len();
        m.single_latches();
        assert_eq!(m.blocks.len(), blocks + 1, "one latch added");
        let latch = blocks;
        let to_head: Vec<usize> =
            (0..m.blocks.len()).filter(|&b| successors(m.blocks[b].term).contains(&head)).collect();
        assert_eq!(to_head, vec![entry, latch], "the header's predecessors: the entry and the latch");
        assert!(successors(m.blocks[left].term).contains(&latch));
        assert!(successors(m.blocks[right].term).contains(&latch));
        let V::Inst(pi) = p else { panic!() };
        let Op::Phi(incoming) = &m.insts[pi as usize].op else { panic!() };
        assert_eq!(incoming.len(), 2);
        assert!(incoming.contains(&(zero, entry)));
        let joined = incoming.iter().find(|&&(_, b)| b == latch).expect("a value from the latch").0;
        let V::Inst(ji) = joined else { panic!() };
        let Op::Phi(from_back) = &m.insts[ji as usize].op else { panic!("the latch's value is a phi") };
        assert_eq!(from_back, &vec![(x, left), (y, right)]);
        assert!(!m.write().is_empty());

        let mut one_latch = synthetic(4, 2, 2);
        let before = one_latch.blocks.len();
        one_latch.single_latches();
        assert_eq!(one_latch.blocks.len(), before, "a single-latch loop is not touched");
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        let _ = m.call(exit, f, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in &b.body {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }

    #[test]
    fn prune_exchange_barriers_respects_loops_and_mandatory_syncs() {
        let make_barrier = |m: &mut Module| {
            let void = m.void();
            let i32_t = m.int(32);
            let fty = m.func_ty(void, vec![i32_t, i32_t]);
            let bfn = m.function("dx.op.barrier", fty, None, false);
            let arr = m.array(4, i32_t);
            let g = m.global("lds", arr, 3);
            (bfn, g)
        };

        // Case 1: straight-line exchange — trailing barrier is unreachable from
        // store and must be pruned.
        let mut m = Module::default();
        let (bfn, g) = make_barrier(&mut m);
        let bb0 = m.new_block();
        let zero = m.i32(0);
        let ptr = m.element(bb0, g, zero);
        m.store(bb0, ptr, zero);
        let store_id = m.last_inst(bb0);
        let op = m.i32(80);
        let mode = m.i32(9);
        m.call(bb0, bfn, vec![op, mode]); // mandatory read barrier
        m.call(bb0, bfn, vec![op, mode]); // trailing reuse barrier
        let trail_id = m.last_inst(bb0);
        m.terminate(bb0, Term::Ret);
        assert_eq!(m.prune_exchange_barriers(&[(bb0, store_id, bb0, trail_id)]), 1);
        assert!(!m.blocks[bb0].body.contains(&trail_id));

        // Case 2: loop with one exchange — read barrier precedes trailing barrier,
        // so the back-edge reaches store without hitting a mandatory barrier -> MUST keep!
        let mut m = Module::default();
        let (bfn, g) = make_barrier(&mut m);
        let entry = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(body));
        let zero = m.i32(0);
        let ptr = m.element(body, g, zero);
        m.store(body, ptr, zero);
        let store_id = m.last_inst(body);
        let op = m.i32(80);
        let mode = m.i32(9);
        m.call(body, bfn, vec![op, mode]); // mandatory read barrier (before trail)
        m.call(body, bfn, vec![op, mode]); // trailing reuse barrier
        let trail_id = m.last_inst(body);
        let cond = m.bool(true);
        m.terminate(body, Term::CondBr(cond, body, exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(m.prune_exchange_barriers(&[(body, store_id, body, trail_id)]), 0);
        assert!(m.blocks[body].body.contains(&trail_id));

        // Case 3: loop where a second mandatory barrier runs after the trailing
        // barrier before the back-edge -> back-edge cannot reach store without
        // passing a mandatory barrier -> trailing barrier MUST be pruned.
        let mut m = Module::default();
        let (bfn, g) = make_barrier(&mut m);
        let entry = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(body));
        let zero = m.i32(0);
        let ptr = m.element(body, g, zero);
        m.store(body, ptr, zero);
        let store_id = m.last_inst(body);
        let op = m.i32(80);
        let mode = m.i32(9);
        m.call(body, bfn, vec![op, mode]); // exchange 1 read barrier
        m.call(body, bfn, vec![op, mode]); // exchange 1 trailing barrier
        let trail1 = m.last_inst(body);
        m.call(body, bfn, vec![op, mode]); // exchange 2 mandatory read barrier
        let cond = m.bool(true);
        m.terminate(body, Term::CondBr(cond, body, exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(m.prune_exchange_barriers(&[(body, store_id, body, trail1)]), 1);
        assert!(!m.blocks[body].body.contains(&trail1));
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// The written bytes are pinned to what the writer produced before the
    /// worklist and the reused record buffers.
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_916, 0x9586_730c_f953_4a45),
            ((128, 256, 32), 295_952, 0x89e5_de2d_64f0_8785),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    /// A mesh program's shape for [`Module::hoist_vertex_stores`]: the entry
    /// sets the output counts and reads the thread index, then branches on
    /// `c` to `work` (which makes `v`, and with `two_made` also `w` on the
    /// other side) or `skip`; the merge has phi(v, 0 or w); the export block
    /// (under a second condition) stores the phi's high half, converted, to
    /// channel 0 and `v`'s low bits to channel 1 (twice with `twice`).
    fn mesh_shape(two_made: bool, twice: bool) -> (Module, [usize; 5]) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let counts_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        let counts = m.function("dx.op.setMeshOutputCounts", counts_ty, Some(Attr::NoUnwind), false);
        let flat_ty = m.func_ty(i32t, vec![i32t]);
        let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", flat_ty, Some(Attr::ReadNone), false);
        let half_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let half = m.function("dx.op.legacyF16ToF32", half_ty, Some(Attr::ReadNone), false);
        let i8t = m.int(8);
        let store_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let store = m.function("dx.op.storeVertexOutput.f32", store_ty, Some(Attr::NoUnwind), false);
        let store_i_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t, i32t]);
        let store_i = m.function("dx.op.storeVertexOutput.i32", store_i_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (work, skip, merge, export, done) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let k = |m: &mut Module, x: u32| m.i32(x);
        let (c168, c128) = (k(&mut m, 168), k(&mut m, 128));
        m.call(entry, counts, vec![c168, c128, c128]);
        let c96 = k(&mut m, 96);
        let t = m.call(entry, flat, vec![c96]);
        let one = k(&mut m, 1);
        let c = m.cmp(entry, pred::EQ, t, one);
        m.terminate(entry, Term::CondBr(c, work, skip));
        let v = m.bin(work, Bin::Mul, t, t);
        m.terminate(work, Term::Br(merge));
        let other = if two_made { m.bin(skip, Bin::Add, t, one) } else { k(&mut m, 0) };
        m.terminate(skip, Term::Br(merge));
        let p = m.phi(merge, i32t);
        m.set_phi(p, vec![(v, work), (other, skip)]);
        let d = m.cmp(merge, pred::IULT, p, c128);
        m.terminate(merge, Term::CondBr(d, export, done));
        let c16 = k(&mut m, 16);
        let hi = m.bin(export, Bin::LShr, p, c16);
        let c131 = k(&mut m, 131);
        let h = m.call(export, half, vec![c131, hi]);
        let (c171, z) = (k(&mut m, 171), k(&mut m, 0));
        let (ch0, ch1) = (m.i8(0), m.i8(1));
        m.call(export, store, vec![c171, z, z, ch0, h, t]);
        let mask = k(&mut m, 0xff);
        let low = m.bin(export, Bin::And, v, mask);
        m.call(export, store_i, vec![c171, one, z, ch1, low, t]);
        if twice {
            m.call(export, store_i, vec![c171, one, z, ch1, low, t]);
        }
        m.terminate(export, Term::Br(done));
        m.terminate(done, Term::Ret);
        (m, [work, skip, merge, export, done])
    }

    fn stores_in(m: &Module, b: usize) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &m.insts[i as usize].op,
                    Op::Call(f, _)
                        if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput")
                            || m.funcs[*f as usize].name.starts_with("dx.op.storeOutput")
                )
            })
            .count()
    }

    #[test]
    fn vertex_stores_move_to_their_values() {
        let (mut m, [work, skip, _, export, _]) = mesh_shape(false, false);
        assert_eq!(m.hoist_vertex_stores(), 2);
        // Channel 0 (the phi's half): after `v` in work, the constant's on the skip edge;
        // channel 1 (`v`'s low bits): after `v` in work.
        assert_eq!(stores_in(&m, work), 2);
        assert_eq!(stores_in(&m, skip), 1);
        assert_eq!(stores_in(&m, export), 0);
        // The conversions only the stores read went with them.
        assert!(m.blocks[export].body.is_empty(), "{:?}", m.blocks[export].body);
        // The moved store follows the value it stores.
        let body = &m.blocks[work].body;
        let v = body
            .iter()
            .position(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Mul, ..)))
            .unwrap();
        let first_store = body
            .iter()
            .position(|&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput"))
            })
            .unwrap();
        assert!(v < first_store);
        let _ = m.write();
    }

    #[test]
    fn vertex_stores_stay_when_moving_is_not_sure() {
        // Two made values into the phi: each stored on its edge, after its making.
        let (mut m, [work, skip, _, export, _]) = mesh_shape(true, false);
        assert_eq!(m.hoist_vertex_stores(), 2);
        assert_eq!((stores_in(&m, work), stores_in(&m, skip), stores_in(&m, export)), (2, 1, 0));
        let skip_body = &m.blocks[skip].body;
        let made = skip_body
            .iter()
            .position(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..)))
            .unwrap();
        let stored = skip_body
            .iter()
            .position(|&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput"))
            })
            .unwrap();
        assert!(made < stored);
        let _ = m.write();
        // A channel stored twice: it stays (channel 0 still moves).
        let (mut m, [work, skip, _, export, _]) = mesh_shape(false, true);
        assert_eq!(m.hoist_vertex_stores(), 1);
        assert_eq!((stores_in(&m, work), stores_in(&m, skip), stores_in(&m, export)), (1, 1, 2));
        let _ = m.write();
    }

    #[test]
    fn vs_output_stores_move_and_never_enter_loops() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let void = m.void();
        let load_ty = m.func_ty(i32t, vec![i32t]);
        let load = m.function("dx.op.loadInput.i32", load_ty, Some(Attr::ReadNone), false);
        let store_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
        let store = m.function("dx.op.storeOutput.i32", store_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let (entry, loop_b, export) = (m.new_block(), m.new_block(), m.new_block());
        let (z, one, c5) = (m.i32(0), m.i32(1), m.i32(5));
        let ch0 = m.i8(0);
        let ch1 = m.i8(1);
        let x = m.call(entry, load, vec![z]);
        let v_entry = m.bin(entry, Bin::Add, x, one);
        m.terminate(entry, Term::Br(loop_b));
        let v_loop = m.bin(loop_b, Bin::Mul, v_entry, v_entry);
        let cond = m.cmp(loop_b, pred::NE, v_loop, z);
        m.terminate(loop_b, Term::CondBr(cond, loop_b, export));
        // Channel 0 comes from entry (hoists); channel 1 comes from loop_b (must stay!).
        m.call(export, store, vec![c5, z, z, ch0, v_entry]);
        m.call(export, store, vec![c5, z, z, ch1, v_loop]);
        m.terminate(export, Term::Ret);
        assert_eq!(m.hoist_vs_output_stores(), 1);
        assert_eq!((stores_in(&m, entry), stores_in(&m, loop_b), stores_in(&m, export)), (1, 0, 1));
        let _ = m.write();
    }

    #[test]
    fn batch_exchange_barriers_merges_independent_and_respects_deps() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let bar_ty = m.func_ty(void, vec![i32t]);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let lds_ty = m.array(8, i32t);
        let lds = m.global("lds", lds_ty, 3);
        let bb = m.new_block();
        let mode = m.i32(9);

        let emit_site = |m: &mut Module, slot: u32, val: V| -> (ExchangeSite, V) {
            let k_slot = m.i32(slot);
            let k_next = m.i32(slot + 1);
            let p_st = m.element(bb, lds, k_slot);
            m.store(bb, p_st, val);
            let st = m.last_inst(bb);
            m.call(bb, bar_fn, vec![mode]);
            let rb = m.last_inst(bb);
            let p0 = m.element(bb, lds, k_slot);
            let p1 = m.element(bb, lds, k_next);
            let lo = m.load(bb, p0);
            let hi = m.load(bb, p1);
            m.call(bb, bar_fn, vec![mode]);
            let tb = m.last_inst(bb);
            let (V::Inst(lo_id), V::Inst(hi_id)) = (lo, hi) else { unreachable!() };
            let site = ExchangeSite {
                block: bb,
                stores: vec![st],
                read_barrier: rb,
                loads: vec![lo_id, hi_id],
                trail_barrier: tb,
            };
            (site, lo)
        };

        // Site 1 & Site 2 are independent (both pure) -> merge into 1 barrier pair!
        let (k11, k20, k2, k1) = (m.i32(11), m.i32(20), m.i32(2), m.i32(1));
        let (s1, lo1) = emit_site(&mut m, 0, k11);
        let v2 = m.bin(bb, Bin::Add, k20, k2);
        let (s2, _lo2) = emit_site(&mut m, 2, v2);
        // Site 3 depends on `lo1` (load from Site 1) -> MUST NOT merge into Site 1!
        let v3 = m.bin(bb, Bin::Xor, lo1, k1);
        let (s3, _lo3) = emit_site(&mut m, 4, v3);
        // Site 4 is independent of Site 3, but separated by >48 ALU insts
        // (`MAX_EXCHANGE_BATCH_SPAN = 48`) -> MUST NOT hoist across the large ALU span!
        let mut pad = k11;
        for step in 1..=50u32 {
            let ks = m.i32(step);
            pad = m.bin(bb, Bin::Add, pad, ks);
        }
        let (s4, _lo4) = emit_site(&mut m, 6, pad);
        m.terminate(bb, Term::Ret);

        let dropped = m.batch_exchange_barriers(&[s1.clone(), s2.clone(), s3.clone(), s4.clone()]);
        assert!(dropped.contains(&s2.trail_barrier), "independent site 2 must merge into site 1");
        assert!(!dropped.contains(&s3.trail_barrier), "dependent site 3 must keep its own barriers");
        assert!(
            !dropped.contains(&s4.trail_barrier),
            "site 4 past MAX_EXCHANGE_BATCH_SPAN must not hoist across large ALU span"
        );

        let V::Func(bar_id) = bar_fn else { unreachable!() };
        let bar_count = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == bar_id))
            .count();
        // 8 original barriers - 2 dropped from site 2 = 6 barriers remaining.
        assert_eq!(bar_count, 6);
        let _ = m.write();
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let m = synthetic(regs, stages, read);
            let bytes = m.write();
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "write {regs} regs x {stages} stages ({} insts): {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }
}
