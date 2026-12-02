//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// Fast non-cryptographic hasher for integer/enum keys inside [`Module::merge`].
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The passes that run when nothing says which: every pass including [`WIDE`]
/// (cuts RTX 5080 `GPU_busy` by ~1.1-2.0 ms across gameplay draw buckets and
/// halves scalar `rawBufferLoad` counts across top shaders).
pub const DEFAULT: u32 = ALL;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// DXR 1.1 inline raytracing (`RayQuery`).
    pub raytracing_tier_1_1: bool,
}

/// Inline small argument list for [`Key::Call`] and [`Key::Gep`]: avoids
/// heap `Vec` allocation + clone on 99%+ of DXIL intrinsics and GEPs.
#[derive(Debug, Clone)]
enum SmallArgs {
    Inline([V; 6], u8),
    Heap(Box<[V]>),
}

impl SmallArgs {
    fn from_slice(args: &[V]) -> Self {
        if args.len() <= 6 {
            let mut buf = [V::Inst(0); 6];
            buf[..args.len()].copy_from_slice(args);
            Self::Inline(buf, args.len() as u8)
        } else {
            Self::Heap(args.into())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[V] {
        match self {
            Self::Inline(buf, len) => &buf[..usize::from(*len)],
            Self::Heap(boxed) => boxed,
        }
    }
}

impl PartialEq for SmallArgs {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SmallArgs {}

impl Hash for SmallArgs {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, SmallArgs),
    Gep(Ty, V, SmallArgs),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    number: Vec<usize>,
}

impl Tree {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        let na = self.number[a];
        if na == usize::MAX || self.number[b] == usize::MAX {
            return false;
        }
        while self.number[b] > na {
            b = self.idom[b];
        }
        a == b
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: FxMap<V, bool>,
    compares: FxMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

/// Exact static IEEE-754 `f32` value properties tracked across SSA values in [`Module::merge`].
/// Every bit is guaranteed sound across all 2^32 bit patterns (including `-0.0`, `±Inf`, and `NaN`).
const F_NONNEG: u8 = 1 << 0; // sign bit is guaranteed 0 (cannot be negative or -0.0)
const F_FINITE: u8 = 1 << 1; // exponent != 0xff (cannot be ±Inf or NaN)
const F_NONZERO: u8 = 1 << 2; // magnitude bits != 0 (cannot be +0.0 or -0.0)
const F_BOUNDED: u8 = 1 << 3; // finite with |x| <= 2^59 (sum/product/fmad of two cannot overflow f32)
const F_UNIT: u8 = 1 << 4; // finite with |x| <= 1.0 (closed under multiplication)
/// Sign bit is guaranteed 0 without relying on any `max_min`/`legacy_mul`
/// zero-sign guard (invariant under simultaneous zero-sign stripping).
const F_STRICT_NONNEG: u8 = 1 << 5;
const F_SMALL: u8 = 1 << 6; // finite with |x| <= 2^16 = 65536.0
const F_MEDIUM: u8 = 1 << 7; // finite with |x| <= 2^29 = 536_870_912.0
const F_ALL: u8 = F_NONNEG | F_FINITE | F_NONZERO | F_BOUNDED | F_UNIT | F_STRICT_NONNEG | F_SMALL | F_MEDIUM;

fn f32_const_props(bits: u32) -> u8 {
    let mag = bits & 0x7FFF_FFFF;
    let mut p = 0u8;
    if bits & 0x8000_0000 == 0 {
        p |= F_NONNEG | F_STRICT_NONNEG;
    }
    if (bits & 0x7F80_0000) != 0x7F80_0000 {
        p |= F_FINITE;
    }
    if mag != 0 {
        p |= F_NONZERO;
    }
    // 2^59 = 0x5D00_0000, 2^29 = 0x4E00_0000, 2^16 = 0x4780_0000, 1.0 = 0x3F80_0000.
    if mag <= 0x5D00_0000 {
        p |= F_BOUNDED | F_FINITE;
    }
    if mag <= 0x4E00_0000 {
        p |= F_MEDIUM | F_BOUNDED | F_FINITE;
    }
    if mag <= 0x4780_0000 {
        p |= F_SMALL | F_MEDIUM | F_BOUNDED | F_FINITE;
    }
    if mag <= 0x3F80_0000 {
        p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED | F_FINITE;
    }
    p
}

/// Exact IEEE-754 binary16 -> binary32 bit conversion for non-NaN half values.
fn f16_to_f32_bits_non_nan(h: u32) -> Option<u32> {
    let h = h & 0xFFFF;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let frac = h & 0x3FF;
    if exp == 31 {
        return (frac == 0).then_some(sign | 0x7F80_0000);
    }
    if exp == 0 {
        if frac == 0 {
            return Some(sign);
        }
        let shift = frac.leading_zeros() - 21;
        let exp32 = 113 - shift;
        let mant32 = (frac << (shift + 13)) & 0x007F_FFFF;
        return Some(sign | (exp32 << 23) | mant32);
    }
    Some(sign | ((exp + 112) << 23) | (frac << 13))
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
            let mut post_changed = false;
            if passes & REUSE != 0 {
                post_changed |= self.hoist_handles();
            }
            if passes & LOADS != 0 {
                post_changed |= self.coalesce_raw_buffer_loads();
            }
            if post_changed {
                let _ = self.merge(passes);
            }
            if passes & (FOLD | FACTS) == (FOLD | FACTS) && self.rebranch_guarded_clusters() {
                let _ = self.merge(passes);
                let _ = self.prune();
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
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
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
            number,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// Exact static 32-bit known-bits analysis: returns `(known_zeros, known_ones)`
    /// such that `(known_zeros & known_ones) == 0`, `(runtime_v & known_zeros) == 0`,
    /// and `(runtime_v & known_ones) == known_ones` for every 32-bit integer value `v`.
    fn known_bits(&self, v: V, depth: u32) -> (u32, u32) {
        if let Some((bits, k)) = self.int_k(v) {
            if bits == 32 {
                let u = k as u32;
                return (!u, u);
            }
            return (0, 0);
        }
        if depth == 0 || self.int_bits(self.type_of(v)) != Some(32) {
            return (0, 0);
        }
        let V::Inst(i) = v else { return (0, 0) };
        let hi_zeros_for_max = |m: u32| -> u32 {
            let lz = m.leading_zeros();
            if lz == 32 {
                !0u32
            } else if lz == 0 {
                0
            } else {
                !0u32 << (32 - lz)
            }
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                (za | zb, oa & ob)
            }
            Op::Bin(Bin::Or, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                (za & zb, oa | ob)
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                ((za & zb) | (oa & ob), (za & ob) | (oa & zb))
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((32, s)) = self.int_k(*b)
                    && s < 32
                {
                    let s = s as u32;
                    let (za, oa) = self.known_bits(*a, depth - 1);
                    if s == 0 {
                        (za, oa)
                    } else {
                        ((za << s) | ((1u32 << s) - 1), oa << s)
                    }
                } else {
                    (0, 0)
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((32, s)) = self.int_k(*b)
                    && s < 32
                {
                    let s = s as u32;
                    let (za, oa) = self.known_bits(*a, depth - 1);
                    if s == 0 {
                        (za, oa)
                    } else {
                        let hi = !((1u32 << (32 - s)) - 1);
                        ((za >> s) | hi, oa >> s)
                    }
                } else {
                    (0, 0)
                }
            }
            Op::Bin(Bin::AShr, a, b) => {
                if let Some((32, s)) = self.int_k(*b)
                    && s < 32
                {
                    let s = s as u32;
                    let (za, oa) = self.known_bits(*a, depth - 1);
                    if s == 0 {
                        (za, oa)
                    } else {
                        let hi = !((1u32 << (32 - s)) - 1);
                        if za & 0x8000_0000 != 0 {
                            ((za >> s) | hi, oa >> s)
                        } else if oa & 0x8000_0000 != 0 {
                            (za >> s, (oa >> s) | hi)
                        } else {
                            (za >> s, oa >> s)
                        }
                    }
                } else {
                    (0, 0)
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                let n = ((za | oa) & (zb | ob)).trailing_ones();
                let lo_mask = if n == 32 { !0u32 } else { (1u32 << n) - 1 };
                let lo_val = oa.wrapping_add(ob) & lo_mask;
                let mut z = !lo_val & lo_mask;
                if let Some(sum_max) = (!za).checked_add(!zb) {
                    z |= hi_zeros_for_max(sum_max);
                }
                (z, lo_val)
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                let n = ((za | oa) & (zb | ob)).trailing_ones();
                let lo_mask = if n == 32 { !0u32 } else { (1u32 << n) - 1 };
                let lo_val = oa.wrapping_sub(ob) & lo_mask;
                (!lo_val & lo_mask, lo_val)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (za, oa) = self.known_bits(*a, depth - 1);
                let (zb, ob) = self.known_bits(*b, depth - 1);
                let n = ((za | oa) & (zb | ob)).trailing_ones();
                let lo_mask = if n == 32 { !0u32 } else { (1u32 << n) - 1 };
                let lo_val = oa.wrapping_mul(ob) & lo_mask;
                let tz = (za.trailing_ones() + zb.trailing_ones()).min(32);
                let tz_mask = if tz == 32 { !0u32 } else { (1u32 << tz) - 1 };
                let mut z = (!lo_val & lo_mask) | tz_mask;
                let prod_max = u64::from(!za) * u64::from(!zb);
                if prod_max <= u64::from(u32::MAX) {
                    z |= hi_zeros_for_max(prod_max as u32);
                }
                (z, lo_val)
            }
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((32, d)) = self.int_k(*b)
                    && d > 0
                {
                    let (za, _) = self.known_bits(*a, depth - 1);
                    (hi_zeros_for_max((!za) / (d as u32)), 0)
                } else {
                    (0, 0)
                }
            }
            Op::Bin(Bin::URem, _, b) => {
                if let Some((32, d)) = self.int_k(*b)
                    && d > 0
                {
                    (hi_zeros_for_max((d as u32) - 1), 0)
                } else {
                    (0, 0)
                }
            }
            Op::Select(_, t, f) => {
                let (zt, ot) = self.known_bits(*t, depth - 1);
                let (zf, of) = self.known_bits(*f, depth - 1);
                (zt & zf, ot & of)
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => (!((1u32 << bits) - 1), 0),
                _ => (0, 0),
            },
            Op::Call(fn_id, args) => match self.funcs[*fn_id as usize].name.as_str() {
                "dx.op.legacyF32ToF16" => (0xFFFF_0000, 0),
                "dx.op.waveGetLaneIndex" => (!0x7Fu32, 0),
                "dx.op.unaryBits.i32"
                    if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, k)| k == 31) =>
                {
                    (!0x3Fu32, 0)
                }
                "dx.op.binary.i32" if args.len() == 3 => {
                    match self.int_k(args[0]).map(|(_, k)| k) {
                        Some(40) => {
                            let (za, _) = self.known_bits(args[1], depth - 1);
                            let (zb, _) = self.known_bits(args[2], depth - 1);
                            (hi_zeros_for_max((!za).min(!zb)), 0)
                        }
                        Some(39) => {
                            let (za, _) = self.known_bits(args[1], depth - 1);
                            let (zb, _) = self.known_bits(args[2], depth - 1);
                            (hi_zeros_for_max((!za).max(!zb)), 0)
                        }
                        _ => (0, 0),
                    }
                }
                _ => (0, 0),
            },
            _ => (0, 0),
        }
    }

    /// Exact static knowledge of the low 4 bits (`0xF`) of integer value `v`:
    /// returns `(known_mask, known_val)` such that `(runtime_v & known_mask) == known_val`.
    pub(crate) fn known_low_bits(&self, v: V, depth: u32) -> (u32, u32) {
        let (z, o) = self.known_bits(v, depth);
        ((z | o) & 0xF, o & 0xF)
    }

    /// True if integer value `v` is guaranteed to have at least one bit set
    /// within `keep_mask` (used to fold `(x | non_zero) & mask == 0` -> `false`).
    fn int_nonzero(&self, v: V, keep_mask: u64) -> bool {
        if let Some((_, k)) = self.int_k(v) {
            return (k & keep_mask) != 0;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) => {
                self.int_nonzero(a, keep_mask) || self.int_nonzero(b, keep_mask)
            }
            Op::Bin(Bin::And, a, b) => {
                if let Some((_, m)) = self.int_k(b) {
                    self.int_nonzero(a, keep_mask & m)
                } else if let Some((_, m)) = self.int_k(a) {
                    self.int_nonzero(b, keep_mask & m)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Exact static float properties of `v` using `fprops` (for `V::Inst`) or
    /// bit-inspection (for `Const::Float`).
    fn f32_prop(&self, v: V, fprops: &[u8]) -> u8 {
        match v {
            V::Inst(i) => fprops.get(i as usize).copied().unwrap_or(0),
            _ => self.float_k(v).map_or(0, f32_const_props),
        }
    }

    /// True if `v` is an `fcmp oeq` comparing `target` against `±0.0`.
    fn is_oeq_zero(&self, v: V, target: V) -> bool {
        let V::Inst(ci) = v else { return false };
        let Op::Cmp(pred::OEQ, a, b) = self.insts[ci as usize].op else {
            return false;
        };
        let is_z = |x: V| self.float_k(x).is_some_and(|bits| bits & 0x7FFF_FFFF == 0);
        (a == target && is_z(b)) || (b == target && is_z(a))
    }

    /// Recognizes a lowered `legacy_mul(a, b)` select:
    /// `select(cond, +0.0, fmul(a, b))` where `cond` tests `a == 0 || b == 0`
    /// (or a single `a == 0` / `b == 0` after the other operand folded non-zero).
    /// Returns `(fmul_v, a, b)`.
    fn legacy_mul_parts(&self, v: V) -> Option<(V, V, V)> {
        let V::Inst(si) = v else { return None };
        let Op::Select(cond, t, f) = self.insts[si as usize].op else {
            return None;
        };
        if self.float_k(t) != Some(0) {
            return None;
        }
        let V::Inst(mi) = f else { return None };
        if self.types[self.insts[mi as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else {
            return None;
        };
        let ok = if self.is_oeq_zero(cond, a) || self.is_oeq_zero(cond, b) {
            true
        } else if let V::Inst(oi) = cond
            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
        {
            (self.is_oeq_zero(x, a) && self.is_oeq_zero(y, b))
                || (self.is_oeq_zero(x, b) && self.is_oeq_zero(y, a))
        } else {
            false
        };
        ok.then_some((f, a, b))
    }

    /// Strips a zero-sign-only guard (`max_min` -> `FMax`/`FMin`, or
    /// `legacy_mul` -> `fmul` when `0 * Inf`/`0 * NaN` is impossible) for
    /// consumers whose output cannot distinguish `+0.0` from `-0.0`.
    fn strip_zero_sign(&self, v: V, fprops: &[u8]) -> Option<V> {
        if let Some((fminmax, _, _, _)) = self.max_min_parts(v) {
            return Some(fminmax);
        }
        if let Some((mul_v, ma, mb)) = self.legacy_mul_parts(v)
            && self.legacy_mul_sign_only(ma, mb, fprops)
        {
            return Some(mul_v);
        }
        None
    }

    /// True when `legacy_mul(a, b)` can differ from IEEE `fmul(a, b)` AT MOST
    /// by the sign of zero (`+0.0` vs `-0.0`), i.e., `0 * Inf` and `0 * NaN`
    /// are statically impossible.
    fn legacy_mul_sign_only(&self, a: V, b: V, fprops: &[u8]) -> bool {
        let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
        let fin_nz = F_FINITE | F_NONZERO;
        (pa & pb & F_FINITE) != 0 || (pa & fin_nz) == fin_nz || (pb & fin_nz) == fin_nz
    }

    /// True when `legacy_mul(a, b)` is bit-for-bit identical to IEEE `fmul(a, b)`
    /// across all possible runtime values of `a` and `b`.
    fn legacy_mul_exact(&self, a: V, b: V, fprops: &[u8]) -> bool {
        if a == b {
            return true;
        }
        let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
        let nonneg_fin = F_NONNEG | F_FINITE;
        let pos_fin_nz = F_NONNEG | F_FINITE | F_NONZERO;
        (pa & pb & F_NONZERO) != 0
            || ((pa & nonneg_fin) == nonneg_fin && (pb & nonneg_fin) == nonneg_fin)
            || ((pa & F_NONNEG) != 0 && (pb & pos_fin_nz) == pos_fin_nz)
            || ((pb & F_NONNEG) != 0 && (pa & pos_fin_nz) == pos_fin_nz)
    }

    /// Recognizes a lowered `max_min(max, a, b)` select:
    /// `select(((bitcast(a) | bitcast(b)) & 0x7fffffff) == 0, signed_zero, FMax/FMin(a, b))`.
    /// Returns `(fminmax_v, a, b, is_max)`.
    fn max_min_parts(&self, v: V) -> Option<(V, V, V, bool)> {
        let V::Inst(si) = v else { return None };
        let Op::Select(cond, _t, f) = self.insts[si as usize].op else {
            return None;
        };
        let V::Inst(fi) = f else { return None };
        let Op::Call(fn_id, args) = &self.insts[fi as usize].op else {
            return None;
        };
        if self.funcs[*fn_id as usize].name != "dx.op.binary.f32" || args.len() != 3 {
            return None;
        }
        let is_max = match self.int_k(args[0]) {
            Some((_, 35)) => true,
            Some((_, 36)) => false,
            _ => return None,
        };
        let (a, b) = (args[1], args[2]);
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(pred::EQ, mag, z) = self.insts[ci as usize].op else {
            return None;
        };
        if !self.int_k(z).is_some_and(|(_, k)| k == 0) {
            return None;
        }
        let V::Inst(mi) = mag else { return None };
        let Op::Bin(Bin::And, either, mask_v) = self.insts[mi as usize].op else {
            return None;
        };
        let either = if self.int_k(mask_v).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
            either
        } else if self.int_k(either).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
            mask_v
        } else {
            return None;
        };
        let bitcast_of = |x: V, target: V| -> bool {
            if let V::Inst(bi) = x
                && let Op::Cast(Cast::Bitcast, src) = self.insts[bi as usize].op
                && src == target
            {
                return true;
            }
            self.float_k(target)
                .zip(self.int_k(x))
                .is_some_and(|(fb, (_, ik))| fb == ik as u32)
        };
        let is_zero_const = |x: V| self.float_k(x).is_some_and(|bits| bits & 0x7FFF_FFFF == 0);
        let ok = if (bitcast_of(either, a) && (a == b || is_zero_const(b)))
            || (bitcast_of(either, b) && is_zero_const(a))
        {
            true
        } else if let V::Inst(oi) = either
            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
        {
            (bitcast_of(x, a) && bitcast_of(y, b)) || (bitcast_of(x, b) && bitcast_of(y, a))
        } else {
            false
        };
        ok.then_some((f, a, b, is_max))
    }

    /// Recognizes a finite constant clamp `FMax(FMin(x, hi), lo)` or
    /// `FMin(FMax(x, lo), hi)` (including `max_min` wrappers) and returns exact
    /// properties implied by `[lo, hi]` across all 2^32 inputs of `x` (including
    /// `NaN` and `±Inf`, since DXIL `FMax`/`FMin` are IEEE `maxNum`/`minNum`).
    fn clamp_range_props(&self, a: V, b: V, is_max: bool) -> u8 {
        let fin = |v: V| {
            self.float_k(v)
                .filter(|&bits| (bits & 0x7F80_0000) != 0x7F80_0000)
                .map(|bits| (bits, f32::from_bits(bits)))
        };
        let (outer_bits, outer_f, inner) = if let Some((bits, f)) = fin(b) {
            (bits, f, a)
        } else if let Some((bits, f)) = fin(a) {
            (bits, f, b)
        } else {
            return 0;
        };
        let inner_call = if let Some((fmm, _, _, inner_is_max)) = self.max_min_parts(inner) {
            Some((fmm, inner_is_max, true))
        } else {
            Some((inner, !is_max, false))
        };
        let Some((V::Inst(ii), inner_is_max, inner_was_maxmin)) = inner_call else {
            return 0;
        };
        if inner_is_max == is_max {
            return 0;
        }
        let Op::Call(fn_id, args) = &self.insts[ii as usize].op else {
            return 0;
        };
        if self.funcs[*fn_id as usize].name != "dx.op.binary.f32" || args.len() != 3 {
            return 0;
        }
        let want_op = if is_max { 36 } else { 35 };
        if !self.int_k(args[0]).is_some_and(|(_, k)| k == want_op) {
            return 0;
        }
        let Some((inner_bits, inner_f)) = fin(args[1]).or_else(|| fin(args[2])) else {
            return 0;
        };
        let (lo_f, hi_f, lo_bits) = if is_max {
            (outer_f, inner_f, outer_bits)
        } else {
            (inner_f, outer_f, inner_bits)
        };
        if lo_f > hi_f {
            return 0;
        }
        let mut p = F_FINITE;
        let max_abs = lo_f.abs().max(hi_f.abs());
        if max_abs <= 5.764_607_5e17 {
            p |= F_BOUNDED;
        }
        if max_abs <= 536_870_912.0 {
            p |= F_MEDIUM;
        }
        if max_abs <= 65536.0 {
            p |= F_SMALL;
        }
        if max_abs <= 1.0 {
            p |= F_UNIT;
        }
        if lo_f > 0.0 {
            p |= F_NONNEG | F_STRICT_NONNEG | F_NONZERO;
        } else if hi_f < 0.0 {
            p |= F_NONZERO;
        } else if !is_max && inner_was_maxmin && lo_bits & 0x8000_0000 == 0 {
            // `FMin(max_min(true, x, +0.0), hi)` with `hi >= 0`: `max_min` already
            // resolved `(-0.0, +0.0) -> +0.0` and `hi` is non-negative.
            if outer_bits & 0x8000_0000 == 0 {
                p |= F_NONNEG;
            }
        }
        p
    }

    /// Exact strict positive normal lower bound (`Some(lb)` with `lb >= 2^-126`,
    /// never negative, never `±0.0`, never subnormal under GPU FTZ, never `NaN`)
    /// for `f32` value `v`. Strictly monotone in `fprops`.
    /// Note: callers that require a finite upper bound must also check `F_FINITE`.
    fn f32_min_pos(&self, v: V, fprops: &[u8], depth: u32) -> Option<f32> {
        if let Some(bits) = self.float_k(v) {
            // Normal finite positive constant: `2^-126` (`0x0080_0000`) .. `< +Inf` (`0x7F80_0000`).
            if bits & 0x8000_0000 == 0 && (0x0080_0000..0x7F80_0000).contains(&bits) {
                return Some(f32::from_bits(bits));
            }
            return None;
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(xi) = v else { return None };
        let nf = F_NONNEG | F_FINITE;
        match &self.insts[xi as usize].op {
            Op::Call(fn_id, args) => {
                let name = self.funcs[*fn_id as usize].name.as_str();
                if name == "dx.op.binary.f32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 35)
                {
                    // `FMax(a, b)` is `maxNum`: if either input is provably `>= lb > 0`
                    // (hence non-NaN), the output is `>= lb` even if the other is `NaN`.
                    match (
                        self.f32_min_pos(args[1], fprops, depth - 1),
                        self.f32_min_pos(args[2], fprops, depth - 1),
                    ) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    }
                } else if name == "dx.op.unary.f32" && args.len() == 2 {
                    match self.int_k(args[0]).map(|(_, k)| k) {
                        Some(24) => {
                            // `Sqrt(x)` for `x >= lb >= 2^-126` yields `>= sqrt(lb) >= 2^-63`
                            // (conservative 0.999 factor covers any 1-ULP GPU approximation).
                            self.f32_min_pos(args[1], fprops, depth - 1)
                                .map(|lb| (lb.sqrt() * 0.999).max(f32::MIN_POSITIVE))
                        }
                        Some(21) => {
                            let px = self.f32_prop(args[1], fprops);
                            if (px & nf) == nf {
                                Some(1.0)
                            } else if px & F_UNIT != 0 {
                                Some(0.5)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else if name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                {
                    // `FMad(a, b, c)` with `a, b >= 0` finite (or `a == b` finite -> `a*a >= 0`)
                    // and `c >= lb > 0`: `a*b + c >= lb`.
                    let (pa, pb) = (
                        self.f32_prop(args[1], fprops),
                        self.f32_prop(args[2], fprops),
                    );
                    if ((pa & nf) == nf && (pb & nf) == nf)
                        || (args[1] == args[2] && (pa & F_FINITE) != 0)
                    {
                        self.f32_min_pos(args[3], fprops, depth - 1)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (self.f32_prop(*a, fprops), self.f32_prop(*b, fprops));
                let lb_a = if (pb & nf) == nf {
                    self.f32_min_pos(*a, fprops, depth - 1)
                } else {
                    None
                };
                let lb_b = if (pa & nf) == nf {
                    self.f32_min_pos(*b, fprops, depth - 1)
                } else {
                    None
                };
                match (lb_a, lb_b) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (Some(x), None) => Some(x),
                    (None, Some(y)) => Some(y),
                    (None, None) => None,
                }
            }
            Op::Select(_, t, f) => {
                let lt = self.f32_min_pos(*t, fprops, depth - 1)?;
                let lf = self.f32_min_pos(*f, fprops, depth - 1)?;
                Some(lt.min(lf))
            }
            _ => None,
        }
    }

    /// Exact `f32` properties of an `i32` value interpreted as raw IEEE-754 bits
    /// (follows bitcasts from `f32`, integer bit-constants, `select` muxes, and
    /// sign-clearing `And` / non-zero `Or` bit operations). Strictly monotone in `fprops`.
    fn i32_as_f32_prop(&self, v: V, fprops: &[u8], depth: u32) -> u8 {
        if let Some((32, bits)) = self.int_k(v) {
            return f32_const_props(bits as u32);
        }
        let V::Inst(xi) = v else { return 0 };
        match self.insts[xi as usize].op {
            Op::Cast(Cast::Bitcast, src)
                if self.types[self.type_of(src).0 as usize] == TypeDef::Float =>
            {
                self.f32_prop(src, fprops)
            }
            Op::Select(_, t, f) if depth > 0 => {
                self.i32_as_f32_prop(t, fprops, depth - 1)
                    & self.i32_as_f32_prop(f, fprops, depth - 1)
            }
            Op::Bin(op, a, b) => {
                let mut p = 0u8;
                if op == Bin::And
                    && (self.int_k(a).is_some_and(|(_, k)| k & 0x8000_0000 == 0)
                        || self.int_k(b).is_some_and(|(_, k)| k & 0x8000_0000 == 0))
                {
                    p |= F_NONNEG | F_STRICT_NONNEG;
                }
                if op == Bin::Or
                    && (self.int_k(a).is_some_and(|(_, k)| k & 0x7FFF_FFFF != 0)
                        || self.int_k(b).is_some_and(|(_, k)| k & 0x7FFF_FFFF != 0))
                {
                    p |= F_NONZERO;
                }
                p
            }
            _ => 0,
        }
    }

    /// Evaluates exact `f32` properties for instruction `i` from `fprops`.
    fn eval_f32_prop(&self, i: u32, fprops: &[u8]) -> u8 {
        let inst = &self.insts[i as usize];
        if self.types[inst.ty.0 as usize] != TypeDef::Float {
            return 0;
        }
        match &inst.op {
            Op::Cast(Cast::UiToFp, x) => {
                let mut p = F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_BOUNDED;
                let ub = self.max_u32_bound(*x, 4);
                if ub <= 536_870_912 {
                    p |= F_MEDIUM;
                }
                if ub <= 65536 {
                    p |= F_SMALL;
                }
                if ub <= 1 {
                    p |= F_UNIT;
                }
                p
            }
            Op::Cast(Cast::SiToFp, _) => F_FINITE | F_BOUNDED,
            Op::Cast(Cast::Bitcast, x) => {
                if self.types[self.type_of(*x).0 as usize] == TypeDef::Float {
                    return self.f32_prop(*x, fprops);
                }
                self.i32_as_f32_prop(*x, fprops, 4)
            }
            Op::Call(fn_id, args) => {
                let name = self.funcs[*fn_id as usize].name.as_str();
                if name == "dx.op.legacyF16ToF32" && args.len() == 2 {
                    let (z, _) = self.known_bits(args[1], 4);
                    let mut p = 0u8;
                    // If at least one of the 5 f16 exponent bits (0x7C00) is known 0,
                    // the half cannot be Inf or NaN -> |val| <= 65504 <= 2^16, and sign
                    // bit 0 is IEEE-exact (no NaN sign canonicalization ambiguity).
                    if z & 0x7C00 != 0 {
                        p |= F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL;
                        if z & 0x8000 != 0 {
                            p |= F_NONNEG | F_STRICT_NONNEG;
                        }
                    }
                    p
                } else if name == "dx.op.unary.f32" && args.len() == 2 {
                    let px = self.f32_prop(args[1], fprops);
                    match self.int_k(args[0]).map(|(_, k)| k) {
                        Some(6) => {
                            F_NONNEG
                                | F_STRICT_NONNEG
                                | (px & (F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT))
                        }
                        Some(7) => {
                            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT
                        }
                        Some(22) if px & F_FINITE != 0 => {
                            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT
                        }
                        Some(24) if px & (F_NONNEG | F_FINITE) == (F_NONNEG | F_FINITE) => {
                            let mut p = F_NONNEG | F_FINITE | (px & (F_NONZERO | F_STRICT_NONNEG));
                            // `sqrt(2^59) = 2^29.5 > 2^29`, so `F_BOUNDED` stays `F_BOUNDED` only.
                            if px & F_BOUNDED != 0 {
                                p |= F_BOUNDED;
                            }
                            // `sqrt(2^29) = 2^14.5 <= 2^16`.
                            if px & F_MEDIUM != 0 {
                                p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                            }
                            if px & F_UNIT != 0 {
                                p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED;
                            }
                            p
                        }
                        Some(21) => {
                            let is_neg_nonneg = if let V::Inst(si) = args[1]
                                && let Op::Bin(Bin::Sub, z, x) = self.insts[si as usize].op
                                && self.float_k(z) == Some(0x8000_0000)
                            {
                                (self.f32_prop(x, fprops) & (F_NONNEG | F_FINITE))
                                    == (F_NONNEG | F_FINITE)
                            } else {
                                false
                            };
                            if is_neg_nonneg {
                                // `exp2(-x)` for finite `x >= 0` is in `[+0.0, 1.0]`.
                                F_NONNEG
                                    | F_STRICT_NONNEG
                                    | F_FINITE
                                    | F_BOUNDED
                                    | F_MEDIUM
                                    | F_SMALL
                                    | F_UNIT
                            } else if px & F_UNIT != 0 {
                                F_NONNEG
                                    | F_STRICT_NONNEG
                                    | F_FINITE
                                    | F_NONZERO
                                    | F_BOUNDED
                                    | F_MEDIUM
                                    | F_SMALL
                            } else if (px & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE) {
                                F_NONNEG | F_STRICT_NONNEG | F_NONZERO
                            } else if px & F_FINITE != 0 {
                                F_NONNEG | F_STRICT_NONNEG
                            } else {
                                0
                            }
                        }
                        Some(23) if px & F_FINITE != 0 => {
                            // `log2(x)` for finite normal `x >= lb >= 2^-126`: in `[-126, 128]`.
                            if let Some(lb) = self.f32_min_pos(args[1], fprops, 4) {
                                let mut p = F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL;
                                if lb >= 1.0 {
                                    p |= F_NONNEG | F_STRICT_NONNEG;
                                }
                                p
                            } else {
                                0
                            }
                        }
                        Some(25) => {
                            let mut p = 0u8;
                            if (px & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE) {
                                p |= F_NONNEG | F_NONZERO | (px & F_STRICT_NONNEG);
                            }
                            // FTZ-safe normal positive lower bound `x >= lb >= 2^-126`:
                            // `rsqrt(x) <= 1 / sqrt(lb)` is finite (even if `x == +Inf` -> `+0.0`).
                            if let Some(lb) = self.f32_min_pos(args[1], fprops, 4) {
                                p |= F_NONNEG | F_STRICT_NONNEG | F_FINITE;
                                if px & F_FINITE != 0 {
                                    p |= F_NONZERO;
                                }
                                // 2^-116 -> rsqrt <= 2^58 < 2^59 (`F_BOUNDED`).
                                if lb >= f32::from_bits(0x0580_0000) {
                                    p |= F_BOUNDED;
                                }
                                // 2^-56 -> rsqrt <= 2^28 < 2^29 (`F_MEDIUM`).
                                if lb >= f32::from_bits(0x2380_0000) {
                                    p |= F_MEDIUM | F_BOUNDED;
                                }
                                // 2^-30 -> rsqrt <= 2^15 < 2^16 (`F_SMALL`).
                                if lb >= f32::from_bits(0x3080_0000) {
                                    p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                                }
                                if lb >= 1.0 {
                                    p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED;
                                }
                            }
                            p
                        }
                        Some(12 | 13) if px & F_FINITE != 0 => {
                            F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT
                        }
                        Some(26..=29) if px & F_FINITE != 0 => {
                            F_FINITE
                                | (px & (F_NONNEG | F_STRICT_NONNEG | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT))
                        }
                        _ => 0,
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    let (pa, pb) = (self.f32_prop(args[1], fprops), self.f32_prop(args[2], fprops));
                    match self.int_k(args[0]).map(|(_, k)| k) {
                        Some(35) => {
                            // FMax
                            let pos_fin_nz = F_NONNEG | F_FINITE | F_NONZERO;
                            let mut p = (pa & pb) | self.clamp_range_props(args[1], args[2], true);
                            if (pa & pos_fin_nz) == pos_fin_nz || (pb & pos_fin_nz) == pos_fin_nz {
                                p |= F_NONNEG | F_STRICT_NONNEG | F_NONZERO;
                            }
                            p
                        }
                        Some(36) => {
                            // FMin
                            let mut p = (pa & pb) | self.clamp_range_props(args[1], args[2], false);
                            let nonneg_fin = F_NONNEG | F_FINITE;
                            if (pa & F_NONNEG != 0 && (pb & nonneg_fin) == nonneg_fin)
                                || (pb & F_NONNEG != 0 && (pa & nonneg_fin) == nonneg_fin)
                            {
                                p |= F_NONNEG | F_FINITE;
                                if (pa & pb & F_STRICT_NONNEG) != 0 {
                                    p |= F_STRICT_NONNEG;
                                }
                                if (pa | pb) & F_BOUNDED != 0 {
                                    p |= F_BOUNDED;
                                }
                                if (pa | pb) & F_MEDIUM != 0 {
                                    p |= F_MEDIUM | F_BOUNDED;
                                }
                                if (pa | pb) & F_SMALL != 0 {
                                    p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                                }
                                if (pa | pb) & F_UNIT != 0 {
                                    p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED;
                                }
                            }
                            p
                        }
                        _ => 0,
                    }
                } else if name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                {
                    let (pa, pb, pc) = (
                        self.f32_prop(args[1], fprops),
                        self.f32_prop(args[2], fprops),
                        self.f32_prop(args[3], fprops),
                    );
                    let mut p = 0u8;
                    if (pa & pb & pc & F_BOUNDED) != 0 {
                        p |= F_FINITE;
                        if (pa & pb & pc & F_MEDIUM) != 0 {
                            p |= F_BOUNDED;
                        }
                        if (pa & pb & pc & F_UNIT) != 0 {
                            p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                        } else if ((pa & F_UNIT != 0 && pb & F_SMALL != 0)
                            || (pb & F_UNIT != 0 && pa & F_SMALL != 0))
                            && (pc & F_SMALL) != 0
                        {
                            p |= F_MEDIUM | F_BOUNDED;
                        }
                    }
                    let nf = F_NONNEG | F_FINITE;
                    let sq = args[1] == args[2] && (pa & F_FINITE) != 0;
                    if (sq || ((pa & nf) == nf && (pb & nf) == nf)) && (pc & nf) == nf {
                        p |= F_NONNEG;
                        if (pc & F_STRICT_NONNEG) != 0 && (sq || (pa & pb & F_STRICT_NONNEG) != 0) {
                            p |= F_STRICT_NONNEG;
                        }
                        if (pc & F_NONZERO) != 0 {
                            p |= F_NONZERO;
                        }
                    }
                    p
                } else {
                    0
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (self.f32_prop(*a, fprops), self.f32_prop(*b, fprops));
                let mut p = 0u8;
                if (pa & pb & F_BOUNDED) != 0 {
                    p |= F_FINITE;
                    if (pa & pb & F_MEDIUM) != 0 {
                        p |= F_BOUNDED;
                    }
                    if (pa & pb & F_SMALL) != 0 {
                        p |= F_MEDIUM | F_BOUNDED;
                    }
                    if (pa & pb & F_UNIT) != 0 {
                        p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                    }
                }
                let nf = F_NONNEG | F_FINITE;
                if (pa & nf) == nf && (pb & nf) == nf {
                    p |= F_NONNEG;
                    if (pa & pb & F_STRICT_NONNEG) != 0 {
                        p |= F_STRICT_NONNEG;
                    }
                    if (pa | pb) & F_NONZERO != 0 {
                        p |= F_NONZERO;
                    }
                }
                p
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (pa, pb) = (self.f32_prop(*a, fprops), self.f32_prop(*b, fprops));
                // IEEE float negation (`-0.0 - x`) flips sign only, preserving
                // finiteness, non-zero magnitude, and magnitude bounds.
                if self.float_k(*a) == Some(0x8000_0000) {
                    return pb & (F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM | F_SMALL | F_UNIT);
                }
                let mut p = 0u8;
                if (pa & pb & F_BOUNDED) != 0 {
                    p |= F_FINITE;
                    if (pa & pb & F_MEDIUM) != 0 {
                        p |= F_BOUNDED;
                    }
                    if (pa & pb & F_SMALL) != 0 {
                        p |= F_MEDIUM | F_BOUNDED;
                    }
                    if (pa & pb & F_UNIT) != 0 {
                        p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                    }
                }
                p
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (pa, pb) = (self.f32_prop(*a, fprops), self.f32_prop(*b, fprops));
                let mut p = 0u8;
                if ((pa & F_UNIT) != 0 && (pb & F_FINITE) != 0)
                    || ((pb & F_UNIT) != 0 && (pa & F_FINITE) != 0)
                {
                    p |= F_FINITE;
                }
                if (pa & pb & F_BOUNDED) != 0 {
                    p |= F_FINITE;
                    if (pa & pb & F_MEDIUM) != 0 || (pa & F_UNIT) != 0 || (pb & F_UNIT) != 0 {
                        p |= F_BOUNDED;
                    }
                    if ((pa & F_UNIT) != 0 && (pb & F_MEDIUM) != 0)
                        || ((pb & F_UNIT) != 0 && (pa & F_MEDIUM) != 0)
                    {
                        p |= F_MEDIUM | F_BOUNDED;
                    }
                    if ((pa & F_UNIT) != 0 && (pb & F_SMALL) != 0)
                        || ((pb & F_UNIT) != 0 && (pa & F_SMALL) != 0)
                    {
                        p |= F_SMALL | F_MEDIUM | F_BOUNDED;
                    }
                    if (pa & pb & F_UNIT) != 0 {
                        p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED;
                    }
                }
                let nf = F_NONNEG | F_FINITE;
                if a == b && (pa & F_FINITE) != 0 {
                    p |= F_NONNEG | F_STRICT_NONNEG;
                } else if (pa & nf) == nf && (pb & nf) == nf {
                    p |= F_NONNEG;
                    if (pa & pb & F_STRICT_NONNEG) != 0 {
                        p |= F_STRICT_NONNEG;
                    }
                }
                p
            }
            Op::Bin(Bin::SDiv, a, b) => {
                // Float `a / b`: finite constant `|a| >= 1e-18` divided by `F_BOUNDED`
                // (`|b| <= 1e18`) yields `|a / b| >= 1e-36 > 2^-126` (non-zero even
                // under GPU FTZ, or `±Inf` when `b == ±0.0`).
                let (pa, pb) = (self.f32_prop(*a, fprops), self.f32_prop(*b, fprops));
                let mut p = 0u8;
                if let Some(bits) = self.float_k(*a) {
                    let mag = bits & 0x7FFF_FFFF;
                    // `0x21B8_77BB` ≈ 1e-18, `0x7F80_0000` = +Inf.
                    if (0x21B8_77BB..0x7F80_0000).contains(&mag) {
                        if pb & F_BOUNDED != 0 {
                            p |= F_NONZERO;
                        }
                        if bits & 0x8000_0000 == 0
                            && (pb & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE)
                        {
                            p |= F_NONNEG | (pb & F_STRICT_NONNEG);
                        }
                    }
                }
                // FTZ-safe normal positive denominator `b >= lb >= 2^-126`:
                // guarantees `a / b` cannot divide by zero (or subnormal flushed to zero).
                if let Some(lb) = self.f32_min_pos(*b, fprops, 4) {
                    if (pa & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE) {
                        p |= F_NONNEG | (pa & F_STRICT_NONNEG);
                    }
                    if pa & F_UNIT != 0 {
                        // `|a| <= 1.0`: `|a / b| <= 1.0 / lb` (with 2x-16x ULP safety margin).
                        if lb >= f32::from_bits(0x0180_0000) {
                            // lb >= 2^-124 -> <= 2^124 < 2^128
                            p |= F_FINITE;
                        }
                        if lb >= f32::from_bits(0x2280_0000) {
                            // lb >= 2^-58 -> <= 2^58 < 2^59
                            p |= F_BOUNDED | F_FINITE;
                        }
                        if lb >= f32::from_bits(0x3180_0000) {
                            // lb >= 2^-28 -> <= 2^28 < 2^29
                            p |= F_MEDIUM | F_BOUNDED | F_FINITE;
                        }
                        if lb >= f32::from_bits(0x3800_0000) {
                            // lb >= 2^-15 -> <= 2^15 < 2^16
                            p |= F_SMALL | F_MEDIUM | F_BOUNDED | F_FINITE;
                        }
                        if lb >= 1.0 {
                            p |= F_UNIT | F_SMALL | F_MEDIUM | F_BOUNDED | F_FINITE;
                        }
                    } else if pa & F_BOUNDED != 0 && lb >= f32::from_bits(0x2200_0000) {
                        // `|a| <= 2^59`, `lb >= 2^-59` -> `|a / b| <= 2^118 < 2^128`.
                        p |= F_FINITE;
                        if pa & F_SMALL != 0 && lb >= f32::from_bits(0x2A80_0000) {
                            // `|a| <= 2^16`, `lb >= 2^-42` -> `|a / b| <= 2^58 < 2^59`.
                            p |= F_BOUNDED;
                            if lb >= f32::from_bits(0x3980_0000) {
                                // `lb >= 2^-12` -> `|a / b| <= 2^28 < 2^29`.
                                p |= F_MEDIUM;
                            }
                        } else if pa & F_MEDIUM != 0 && lb >= f32::from_bits(0x3100_0000) {
                            // `|a| <= 2^29`, `lb >= 2^-29` -> `|a / b| <= 2^58 < 2^59`.
                            p |= F_BOUNDED;
                        }
                    }
                }
                p
            }
            Op::Select(_, t, f) => {
                let mut p = self.f32_prop(*t, fprops) & self.f32_prop(*f, fprops);
                // `max_min(true, a, b)` resolves `(-0.0, +0.0) -> +0.0`, so whenever
                // either operand is finite non-negative (e.g. `+0.0`), the result is `F_NONNEG`
                // (not `F_STRICT_NONNEG`, since stripping `max_min` would drop the sign guard).
                if let Some((_, a, b, true)) = self.max_min_parts(V::Inst(i)) {
                    let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
                    let nf = F_NONNEG | F_FINITE;
                    if (pa & nf) == nf || (pb & nf) == nf {
                        p |= F_NONNEG;
                        if (pa & pb & F_FINITE) != 0 {
                            p |= F_FINITE;
                            if (pa & pb & F_BOUNDED) != 0 {
                                p |= F_BOUNDED;
                            }
                            if (pa & pb & F_MEDIUM) != 0 {
                                p |= F_MEDIUM;
                            }
                            if (pa & pb & F_SMALL) != 0 {
                                p |= F_SMALL;
                            }
                            if (pa & pb & F_UNIT) != 0 {
                                p |= F_UNIT;
                            }
                        }
                    }
                }
                p
            }
            Op::Phi(inc) => {
                let mut acc = F_ALL;
                let mut any = false;
                for &(v, _) in inc {
                    if v == V::Inst(i) {
                        continue;
                    }
                    acc &= self.f32_prop(v, fprops);
                    any = true;
                }
                if any { acc } else { 0 }
            }
            _ => 0,
        }
    }

    /// Computes exact backward liveness + zero-sign observability (`need_zero_sign[i]`):
    /// `need_zero_sign[i] == false` proves that no reachable side-effecting instruction
    /// can observe the difference between `+0.0` and `-0.0` in `V::Inst(i)`.
    /// Every condition that suppresses `zsign` when `nz == true` depends only on
    /// constants or `F_NONZERO` (both invariant under zero-sign stripping), so
    /// simultaneous replacement of all `!need_zero_sign` `max_min` / `legacy_mul`
    /// instructions is strictly bit-exact.
    fn compute_need_zero_sign(
        &self,
        order: &[usize],
        repl: &[Option<V>],
        effects: &[Effect],
        fprops: &[u8],
    ) -> Vec<bool> {
        let n = self.insts.len();
        let mut live = vec![false; n];
        let mut zsign = vec![false; n];

        let mark_live = |v: V, live: &mut [bool]| -> bool {
            if let V::Inst(u) = resolve(repl, v)
                && !live[u as usize]
            {
                live[u as usize] = true;
                return true;
            }
            false
        };
        let mark_z = |v: V, live: &mut [bool], zsign: &mut [bool]| -> bool {
            let mut ch = false;
            if let V::Inst(u) = resolve(repl, v) {
                if !live[u as usize] {
                    live[u as usize] = true;
                    ch = true;
                }
                if !zsign[u as usize] {
                    zsign[u as usize] = true;
                    ch = true;
                }
            }
            ch
        };

        // Seed roots: terminators and instructions with write/side effects.
        for &b in order {
            let blk = &self.blocks[b];
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark_live(c, &mut live);
            }
            for &id in &blk.body {
                if repl[id as usize].is_some() {
                    continue;
                }
                if self.class(effects, id) == Effect::Writes {
                    live[id as usize] = true;
                    zsign[id as usize] = true;
                }
            }
        }

        let is_neg_zero = |v: V| self.float_k(v) == Some(0x8000_0000);
        let is_neg_fin_const = |v: V| {
            self.float_k(v).is_some_and(|bits| {
                let f = f32::from_bits(bits);
                f.is_finite() && f < 0.0
            })
        };

        let mut converged = false;
        for _ in 0..16 {
            let mut ch = false;
            for &b in order.iter().rev() {
                let blk = &self.blocks[b];
                for &id in blk.body.iter().rev().chain(blk.phis.iter().rev()) {
                    let idx = id as usize;
                    if repl[idx].is_some() || !live[idx] {
                        continue;
                    }
                    let nz = zsign[idx];
                    let ty = self.insts[idx].ty;
                    let is_float = self.types[ty.0 as usize] == TypeDef::Float;

                    // Special case 1: `max_min` with dead zero sign only keeps its `FMax/FMin` alive.
                    if !nz
                        && let Some((fminmax, _, _, _)) = self.max_min_parts(V::Inst(id))
                    {
                        ch |= mark_live(fminmax, &mut live);
                        continue;
                    }
                    // Special case 2: `legacy_mul` with dead zero sign and `legacy_mul_sign_only`
                    // only keeps its `fmul` alive.
                    if !nz
                        && let Some((mul_v, ma, mb)) = self.legacy_mul_parts(V::Inst(id))
                        && self.legacy_mul_sign_only(ma, mb, fprops)
                    {
                        ch |= mark_live(mul_v, &mut live);
                        continue;
                    }
                    // Special case 3: remaining `legacy_mul` (`select(cond, +0.0, fmul)`):
                    // if `legacy_mul_exact` will strip the select into `fmul`, propagate `nz`
                    // through `fmul`; otherwise `legacy_mul` overrides `±0.0` with `+0.0` itself.
                    if let Some((mul_v, ma, mb)) = self.legacy_mul_parts(V::Inst(id)) {
                        if let Op::Select(c, t, f) = self.insts[idx].op {
                            ch |= mark_live(c, &mut live);
                            ch |= mark_live(t, &mut live);
                            ch |= mark_live(f, &mut live);
                            if nz && self.legacy_mul_exact(ma, mb, fprops) {
                                ch |= mark_z(mul_v, &mut live, &mut zsign);
                            }
                        }
                        continue;
                    }

                    match &self.insts[idx].op {
                        Op::Cmp(p, a, b) if *p <= pred::TRUE => {
                            ch |= mark_live(*a, &mut live);
                            ch |= mark_live(*b, &mut live);
                        }
                        Op::Cast(Cast::FpToUi | Cast::FpToSi, x) => {
                            ch |= mark_live(*x, &mut live);
                        }
                        Op::Cast(Cast::Bitcast, x)
                            if is_float
                                && self.types[self.type_of(*x).0 as usize] == TypeDef::Float =>
                        {
                            ch |= mark_live(*x, &mut live);
                            if nz {
                                ch |= mark_z(*x, &mut live, &mut zsign);
                            }
                        }
                        Op::Bin(Bin::Add, a, b) if is_float => {
                            ch |= mark_live(*a, &mut live);
                            ch |= mark_live(*b, &mut live);
                            if nz {
                                let (ra, rb) = (resolve(repl, *a), resolve(repl, *b));
                                if (self.f32_prop(rb, fprops) & (F_STRICT_NONNEG | F_NONZERO)) == 0
                                {
                                    ch |= mark_z(*a, &mut live, &mut zsign);
                                }
                                if (self.f32_prop(ra, fprops) & (F_STRICT_NONNEG | F_NONZERO)) == 0
                                {
                                    ch |= mark_z(*b, &mut live, &mut zsign);
                                }
                            }
                        }
                        Op::Bin(Bin::Sub, a, b) if is_float => {
                            ch |= mark_live(*a, &mut live);
                            ch |= mark_live(*b, &mut live);
                            if nz {
                                let (ra, rb) = (resolve(repl, *a), resolve(repl, *b));
                                if (self.f32_prop(rb, fprops) & F_NONZERO) == 0 && !is_neg_zero(rb)
                                {
                                    ch |= mark_z(*a, &mut live, &mut zsign);
                                }
                                if (self.f32_prop(ra, fprops) & (F_STRICT_NONNEG | F_NONZERO)) == 0
                                {
                                    ch |= mark_z(*b, &mut live, &mut zsign);
                                }
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) if is_float => {
                            ch |= mark_live(*a, &mut live);
                            ch |= mark_live(*b, &mut live);
                            if nz {
                                ch |= mark_z(*a, &mut live, &mut zsign);
                                ch |= mark_z(*b, &mut live, &mut zsign);
                            }
                        }
                        Op::Bin(Bin::SDiv, a, b) if is_float => {
                            ch |= mark_live(*a, &mut live);
                            if nz {
                                ch |= mark_z(*a, &mut live, &mut zsign);
                            }
                            // `x / +0.0` vs `x / -0.0` gives `+Inf` vs `-Inf`.
                            ch |= mark_z(*b, &mut live, &mut zsign);
                        }
                        Op::Select(c, t, f) if is_float => {
                            ch |= mark_live(*c, &mut live);
                            ch |= mark_live(*t, &mut live);
                            ch |= mark_live(*f, &mut live);
                            if nz {
                                ch |= mark_z(*t, &mut live, &mut zsign);
                                ch |= mark_z(*f, &mut live, &mut zsign);
                            }
                        }
                        Op::Phi(inc) if is_float => {
                            for &(v, _) in inc {
                                ch |= mark_live(v, &mut live);
                                if nz {
                                    ch |= mark_z(v, &mut live, &mut zsign);
                                }
                            }
                        }
                        Op::Call(fn_id, args) => {
                            let name = self.funcs[*fn_id as usize].name.as_str();
                            if name == "dx.op.unary.f32" && args.len() == 2 {
                                ch |= mark_live(args[0], &mut live);
                                ch |= mark_live(args[1], &mut live);
                                match self.int_k(args[0]).map(|(_, k)| k) {
                                    Some(6 | 7 | 13 | 21 | 22 | 23) => {}
                                    Some(12 | 24 | 26..=29) => {
                                        if nz {
                                            ch |= mark_z(args[1], &mut live, &mut zsign);
                                        }
                                    }
                                    _ => {
                                        ch |= mark_z(args[1], &mut live, &mut zsign);
                                    }
                                }
                            } else if name == "dx.op.binary.f32" && args.len() == 3 {
                                ch |= mark_live(args[0], &mut live);
                                ch |= mark_live(args[1], &mut live);
                                ch |= mark_live(args[2], &mut live);
                                match self.int_k(args[0]).map(|(_, k)| k) {
                                    Some(35) => {
                                        if nz {
                                            let pos_fin_nz = F_NONNEG | F_FINITE | F_NONZERO;
                                            let (ra, rb) =
                                                (resolve(repl, args[1]), resolve(repl, args[2]));
                                            if (self.f32_prop(rb, fprops) & pos_fin_nz)
                                                != pos_fin_nz
                                            {
                                                ch |= mark_z(args[1], &mut live, &mut zsign);
                                            }
                                            if (self.f32_prop(ra, fprops) & pos_fin_nz)
                                                != pos_fin_nz
                                            {
                                                ch |= mark_z(args[2], &mut live, &mut zsign);
                                            }
                                        }
                                    }
                                    Some(36) => {
                                        if nz {
                                            let (ra, rb) =
                                                (resolve(repl, args[1]), resolve(repl, args[2]));
                                            if !is_neg_fin_const(rb) {
                                                ch |= mark_z(args[1], &mut live, &mut zsign);
                                            }
                                            if !is_neg_fin_const(ra) {
                                                ch |= mark_z(args[2], &mut live, &mut zsign);
                                            }
                                        }
                                    }
                                    _ => {
                                        ch |= mark_z(args[1], &mut live, &mut zsign);
                                        ch |= mark_z(args[2], &mut live, &mut zsign);
                                    }
                                }
                            } else if name == "dx.op.tertiary.f32"
                                && args.len() == 4
                                && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                            {
                                for &a in args {
                                    ch |= mark_live(a, &mut live);
                                }
                                if nz {
                                    let (ra, rb, rc) = (
                                        resolve(repl, args[1]),
                                        resolve(repl, args[2]),
                                        resolve(repl, args[3]),
                                    );
                                    if (self.f32_prop(rc, fprops) & (F_STRICT_NONNEG | F_NONZERO))
                                        == 0
                                    {
                                        ch |= mark_z(args[1], &mut live, &mut zsign);
                                        ch |= mark_z(args[2], &mut live, &mut zsign);
                                    }
                                    if ra != rb
                                        && (self.f32_prop(ra, fprops)
                                            & self.f32_prop(rb, fprops)
                                            & F_STRICT_NONNEG)
                                            == 0
                                    {
                                        ch |= mark_z(args[3], &mut live, &mut zsign);
                                    }
                                }
                            } else if name.starts_with("dx.op.sample")
                                || name.starts_with("dx.op.textureGather")
                                || name.starts_with("dx.op.calculateLOD")
                            {
                                // Texture coordinates, LOD, bias, clamp, and comparison
                                // references treat `+0.0` and `-0.0` identically.
                                for &a in args {
                                    ch |= mark_live(a, &mut live);
                                }
                            } else {
                                for &a in args {
                                    ch |= mark_z(a, &mut live, &mut zsign);
                                }
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                ch |= mark_z(v, &mut live, &mut zsign);
                            });
                        }
                    }
                }
            }
            if !ch {
                converged = true;
                break;
            }
        }
        if !converged {
            return vec![true; n];
        }
        zsign
    }

    /// Computes exact `f32` properties over `order` using a monotone greatest
    /// fixpoint for loop-carried `f32` phis (falls back to single-pass RPO if
    /// not converged within 8 iterations).
    fn compute_f32_props(&self, order: &[usize], repl: &[Option<V>]) -> Vec<u8> {
        let mut fprops = vec![0u8; self.insts.len()];
        // Seed every reachable `f32` instruction (both phis and loop-body defs
        // feeding backedges) with `F_ALL` so monotone greatest-fixpoint iteration
        // preserves invariants across loops (`p = phi(init, f(p))`).
        for &b in order {
            let blk = &self.blocks[b];
            for &id in blk.phis.iter().chain(&blk.body) {
                if repl[id as usize].is_none()
                    && self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Float
                {
                    fprops[id as usize] = F_ALL;
                }
            }
        }
        for _ in 0..8 {
            let mut ch = false;
            for &b in order {
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_none() {
                        let v = self.eval_f32_prop(p, &fprops);
                        if fprops[p as usize] != v {
                            fprops[p as usize] = v;
                            ch = true;
                        }
                    }
                }
                for &i in &self.blocks[b].body {
                    if repl[i as usize].is_none() {
                        let v = self.eval_f32_prop(i, &fprops);
                        if fprops[i as usize] != v {
                            fprops[i as usize] = v;
                            ch = true;
                        }
                    }
                }
            }
            if !ch {
                return fprops;
            }
        }
        // Conservative fallback if a deeply nested cycle did not converge.
        fprops.fill(0);
        for &b in order {
            for &p in &self.blocks[b].phis {
                if repl[p as usize].is_none() {
                    fprops[p as usize] = self.eval_f32_prop(p, &fprops);
                }
            }
            for &i in &self.blocks[b].body {
                if repl[i as usize].is_none() {
                    fprops[i as usize] = self.eval_f32_prop(i, &fprops);
                }
            }
        }
        fprops
    }

    /// Jointly promotes reachable `i32` phis and `i32` selects whose data
    /// operands are all bitcasted `f32` values / integer constants / other
    /// promoted candidates AND whose live users are all bitcasts to `f32` /
    /// other promoted candidates into native `f32` phis and selects. Bit-exact
    /// for all 2^32 bit patterns; eliminates round-trip bitcasts and preserves
    /// `f32` value-range and zero-sign analyses across merges and guarded selects.
    fn promote_float_values(&mut self, order: &[usize]) -> bool {
        let Some(f32_ty) = self.type_ids.get(&TypeDef::Float).copied().map(Ty) else {
            return false;
        };
        let n = self.insts.len();
        let mut cand_idx = vec![u32::MAX; n];
        let mut in_term = vec![false; n];
        let mut cands = Vec::new();
        for &b in order {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                let inst = &self.insts[p as usize];
                if self.types[inst.ty.0 as usize] == TypeDef::Int(32)
                    && let Op::Phi(inc) = &inst.op
                    && !inc.is_empty()
                {
                    cand_idx[p as usize] = cands.len() as u32;
                    cands.push(p);
                }
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                if self.types[inst.ty.0 as usize] == TypeDef::Int(32)
                    && matches!(inst.op, Op::Select(..))
                {
                    cand_idx[i as usize] = cands.len() as u32;
                    cands.push(i);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                in_term[c as usize] = true;
            }
        }
        if cands.is_empty() {
            return false;
        }
        let nc = cands.len();
        // Flat CSR of users for candidate instructions only (2 allocations total).
        let mut user_off = vec![0u32; nc + 1];
        for &b in order {
            let blk = &self.blocks[b];
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        let ci = cand_idx[u as usize];
                        if ci != u32::MAX {
                            user_off[ci as usize + 1] += 1;
                        }
                    }
                });
            }
        }
        for i in 0..nc {
            user_off[i + 1] += user_off[i];
        }
        let total_uses = user_off[nc] as usize;
        let mut user_data = vec![0u32; total_uses];
        let mut cur_off = user_off[..nc].to_vec();
        for &b in order {
            let blk = &self.blocks[b];
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        let ci = cand_idx[u as usize];
                        if ci != u32::MAX {
                            let pos = cur_off[ci as usize] as usize;
                            user_data[pos] = id;
                            cur_off[ci as usize] += 1;
                        }
                    }
                });
            }
        }
        let mut is_cand = vec![false; n];
        for &p in &cands {
            is_cand[p as usize] = true;
        }
        let users_of = |p: u32| -> &[u32] {
            let ci = cand_idx[p as usize] as usize;
            &user_data[user_off[ci] as usize..user_off[ci + 1] as usize]
        };
        let operand_ok = |m: &Self, is_cand: &[bool], v: V| match v {
            V::Const(ci) => matches!(m.consts[ci as usize].1, Const::Int(_) | Const::Undef),
            V::Inst(vi) if is_cand[vi as usize] => true,
            V::Inst(vi) => matches!(
                m.insts[vi as usize].op,
                Op::Cast(Cast::Bitcast, src)
                    if m.types[m.type_of(src).0 as usize] == TypeDef::Float
            ),
            _ => false,
        };
        let check_cand = |m: &Self, is_cand: &[bool], p: u32| -> bool {
            let inc_ok = match &m.insts[p as usize].op {
                Op::Phi(inc) => inc.iter().all(|&(v, _)| operand_ok(m, is_cand, v)),
                Op::Select(_, t, f) => {
                    operand_ok(m, is_cand, *t) && operand_ok(m, is_cand, *f)
                }
                _ => false,
            };
            if !inc_ok {
                return false;
            }
            users_of(p).iter().all(|&u| {
                is_cand[u as usize]
                    || (matches!(m.insts[u as usize].op, Op::Cast(Cast::Bitcast, _))
                        && m.types[m.insts[u as usize].ty.0 as usize] == TypeDef::Float)
            })
        };
        // Iteratively drop candidates whose data operands or users cannot
        // operate on native `f32`.
        loop {
            let mut dropped = false;
            for &p in &cands {
                if !is_cand[p as usize] {
                    continue;
                }
                if in_term[p as usize] || users_of(p).is_empty() || !check_cand(self, &is_cand, p)
                {
                    is_cand[p as usize] = false;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }
        // Keep only candidates that actually reach a `bitcast(-> f32)` user (excludes
        // dead phi cycles and pure-integer constant selects).
        let mut reaches_use = vec![false; n];
        for &p in &cands {
            if is_cand[p as usize] && users_of(p).iter().any(|&u| !is_cand[u as usize]) {
                reaches_use[p as usize] = true;
            }
        }
        loop {
            let mut ch = false;
            for &p in &cands {
                if is_cand[p as usize]
                    && !reaches_use[p as usize]
                    && users_of(p).iter().any(|&u| reaches_use[u as usize])
                {
                    reaches_use[p as usize] = true;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        for &p in &cands {
            if is_cand[p as usize] && !reaches_use[p as usize] {
                is_cand[p as usize] = false;
            }
        }
        // Re-check incoming/users after pruning dead cycles.
        loop {
            let mut dropped = false;
            for &p in &cands {
                if !is_cand[p as usize] {
                    continue;
                }
                if !check_cand(self, &is_cand, p) {
                    is_cand[p as usize] = false;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }
        let promoted: Vec<u32> = cands.into_iter().filter(|&p| is_cand[p as usize]).collect();
        if promoted.is_empty() {
            return false;
        }
        let f32_undef = self.undef(f32_ty);
        let map_val = |m: &mut Self, v: V| match v {
            V::Const(ci) => match m.consts[ci as usize].1 {
                Const::Int(bits) => m.f32(bits as u32),
                Const::Undef => f32_undef,
                _ => unreachable!(),
            },
            V::Inst(vi) if is_cand[vi as usize] => V::Inst(vi),
            V::Inst(vi) => match m.insts[vi as usize].op {
                Op::Cast(Cast::Bitcast, src) => src,
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        for &p in &promoted {
            match self.insts[p as usize].op.clone() {
                Op::Phi(old_inc) => {
                    let new_inc: Vec<(V, usize)> = old_inc
                        .into_iter()
                        .map(|(v, from)| (map_val(self, v), from))
                        .collect();
                    self.insts[p as usize].ty = f32_ty;
                    self.insts[p as usize].op = Op::Phi(new_inc);
                }
                Op::Select(c, t, f) => {
                    let nt = map_val(self, t);
                    let nf = map_val(self, f);
                    self.insts[p as usize].ty = f32_ty;
                    self.insts[p as usize].op = Op::Select(c, nt, nf);
                }
                _ => {}
            }
        }
        true
    }

    /// Bitcasts a constant or an opposite-direction `Cast::Bitcast` operand to `ty`.
    fn bitcast_to(&mut self, v: V, ty: Ty) -> Option<V> {
        if let V::Inst(k) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[k as usize].op
            && self.type_of(z) == ty
        {
            return Some(z);
        }
        let V::Const(ci) = v else { return None };
        let from = self.type_of(v);
        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
        match self.consts[ci as usize].1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                Some(self.f32(bits as u32))
            }
            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                Some(self.int_const(ty, i64::from(bits as i32)))
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// If `v` is the unsigned magnitude bits of an `f32` value `f` (either
    /// `bitcast(f) & 0x7FFF_FFFF`, or `bitcast(f)` where `f` is `F_NONNEG`),
    /// returns `Some(f)`.
    fn f32_abs_of(&self, v: V, fprops: &[u8]) -> Option<V> {
        let V::Inst(vi) = v else { return None };
        match self.insts[vi as usize].op {
            Op::Cast(Cast::Bitcast, f)
                if self.types[self.type_of(f).0 as usize] == TypeDef::Float
                    && (self.f32_prop(f, fprops) & F_NONNEG) != 0 =>
            {
                Some(f)
            }
            Op::Bin(Bin::And, a, b) => {
                let bv = if self.int_k(b).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
                    a
                } else if self.int_k(a).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
                    b
                } else {
                    return None;
                };
                if let V::Inst(bi) = bv
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[bi as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    Some(f)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// If `v` is `xor(x, true)` (1-bit logical negation), returns `Some(x)`.
    fn bool_not_of(&self, v: V) -> Option<V> {
        let V::Inst(vi) = v else { return None };
        let Op::Bin(Bin::Xor, a, b) = self.insts[vi as usize].op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(
        &mut self,
        i: u32,
        fprops: &[u8],
        uses: &[u32],
        zsign: &[bool],
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN). However, adding
                // a non-`-0.0` value (or subtracting a non-zero value) erases the
                // sign of zero, collapsing `v_mad_legacy_f32`/`v_mac_legacy_f32`
                // whenever `0 * Inf`/`0 * NaN` cannot occur.
                if self.types[ty.0 as usize] == TypeDef::Float {
                    if op == Bin::Add {
                        let mut na = a;
                        let mut nb = b;
                        if (self.f32_prop(nb, fprops) & (F_NONNEG | F_NONZERO)) != 0
                            && let Some(s) = self.strip_zero_sign(na, fprops)
                        {
                            na = s;
                        }
                        if (self.f32_prop(na, fprops) & (F_NONNEG | F_NONZERO)) != 0
                            && let Some(s) = self.strip_zero_sign(nb, fprops)
                        {
                            nb = s;
                        }
                        if na != a || nb != b {
                            self.insts[i as usize].op = Op::Bin(Bin::Add, na, nb);
                            *changed = true;
                        }
                    } else if op == Bin::Sub {
                        let mut na = a;
                        let mut nb = b;
                        if ((self.f32_prop(nb, fprops) & F_NONZERO) != 0
                            || self.float_k(nb) == Some(0x8000_0000))
                            && let Some(s) = self.strip_zero_sign(na, fprops)
                        {
                            na = s;
                        }
                        if (self.f32_prop(na, fprops) & (F_NONNEG | F_NONZERO)) != 0
                            && let Some(s) = self.strip_zero_sign(nb, fprops)
                        {
                            nb = s;
                        }
                        if na != a || nb != b {
                            self.insts[i as usize].op = Op::Bin(Bin::Sub, na, nb);
                            *changed = true;
                        }
                    }
                    return None;
                }
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    _ => {}
                }
                // Exact 32-bit known-bits folding: eliminates redundant masks
                // (e.g. `legacyF32ToF16(x) & 0xFFFF`, `(x >> 16) & 0xFFFF`) and
                // collapses aligned cbuffer component extracts (`((idx << 4) >> 2) & 3 -> 0`).
                if bits == 32 {
                    match op {
                        Bin::And => {
                            let (za, oa) = self.known_bits(a, 6);
                            let (zb, ob) = self.known_bits(b, 6);
                            if (za | zb | (oa & ob)) == !0 {
                                return Some(self.k(ty, 32, u64::from(oa & ob)));
                            }
                            if let Some(k) = kb
                                && (za | (k as u32)) == !0
                            {
                                return Some(a);
                            }
                            if let Some(k) = ka
                                && (zb | (k as u32)) == !0
                            {
                                return Some(b);
                            }
                        }
                        Bin::Or => {
                            let (za, oa) = self.known_bits(a, 6);
                            let (zb, ob) = self.known_bits(b, 6);
                            if ((za & zb) | (oa | ob)) == !0 {
                                return Some(self.k(ty, 32, u64::from(oa | ob)));
                            }
                            if let Some(k) = kb
                                && (oa & (k as u32)) == (k as u32)
                            {
                                return Some(a);
                            }
                            if let Some(k) = ka
                                && (ob & (k as u32)) == (k as u32)
                            {
                                return Some(b);
                            }
                        }
                        Bin::Shl | Bin::LShr | Bin::AShr if kb.is_some_and(|s| s < 32) => {
                            let (zr, or) = self.known_bits(V::Inst(i), 6);
                            if (zr | or) == !0 {
                                return Some(self.k(ty, 32, u64::from(or)));
                            }
                        }
                        _ => {}
                    }
                }
                // Associative constant re-folding: `(x op k1) op k2 -> x op (k1 op k2)`
                // (folds `xor(xor(c, true), true) -> c`, stacked masks, stacked offsets).
                if matches!(op, Bin::Add | Bin::And | Bin::Or | Bin::Xor) {
                    let (inner_v, k2) = match (ka, kb) {
                        (None, Some(k)) => (a, k),
                        (Some(k), None) => (b, k),
                        _ => return None,
                    };
                    if let V::Inst(ii) = inner_v
                        && let Op::Bin(op1, x, y) = self.insts[ii as usize].op
                        && op1 == op
                    {
                        let (base, k1) = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, k))) => (x, k),
                            (Some((_, k)), None) => (y, k),
                            _ => return None,
                        };
                        let combined = match op {
                            Bin::Add => k1.wrapping_add(k2),
                            Bin::And => k1 & k2,
                            Bin::Or => k1 | k2,
                            Bin::Xor => k1 ^ k2,
                            _ => unreachable!(),
                        };
                        let kc = self.k(ty, bits, combined);
                        self.insts[i as usize].op = Op::Bin(op, base, kc);
                        *changed = true;
                        return self.simplify(i, fprops, uses, zsign, changed);
                    }
                }
                None
            }
            Op::Cmp(p, mut a, mut b) if p <= pred::TRUE => {
                // Float comparisons treat `+0.0` and `-0.0` identically across all predicates.
                let na = self.strip_zero_sign(a, fprops).unwrap_or(a);
                let nb = self.strip_zero_sign(b, fprops).unwrap_or(b);
                if na != a || nb != b {
                    a = na;
                    b = nb;
                    self.insts[i as usize].op = Op::Cmp(p, a, b);
                    *changed = true;
                }
                let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
                // Non-zero float compared against ±0.0 (`legacy_mul` checks).
                let is_z = |v: V| self.float_k(v).is_some_and(|bits| bits & 0x7FFF_FFFF == 0);
                if p == pred::OEQ
                    && ((is_z(b) && (pa & F_NONZERO) != 0) || (is_z(a) && (pb & F_NONZERO) != 0))
                {
                    return Some(self.bool(false));
                }
                if p == pred::UNE
                    && ((is_z(b) && (pa & F_NONZERO) != 0) || (is_z(a) && (pb & F_NONZERO) != 0))
                {
                    return Some(self.bool(true));
                }
                // Finite values are never NaN: `ord` is true, `uno` is false, and `x op x` folds.
                if (pa & pb & F_FINITE) != 0 {
                    if p == pred::UNO {
                        return Some(self.bool(false));
                    }
                    if p == pred::ORD {
                        return Some(self.bool(true));
                    }
                    if a == b {
                        return Some(self.bool(p & 1 != 0));
                    }
                } else if a == b {
                    if matches!(p, pred::UEQ | pred::UGE | pred::ULE) {
                        return Some(self.bool(true));
                    }
                    if matches!(p, pred::OGT | pred::OLT | pred::ONE) {
                        return Some(self.bool(false));
                    }
                }
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // Finite `f32` bit-magnitude comparisons (`nan_guard`, `is_nan_f32`):
                // `abs = bitcast(f) & 0x7FFF_FFFF` is strictly `<= max_mag < 0x7F80_0000`.
                let max_mag_of = |v: V| -> Option<u64> {
                    let f = self.f32_abs_of(v, fprops)?;
                    let fp = self.f32_prop(f, fprops);
                    if fp & F_UNIT != 0 {
                        Some(0x3F80_0000)
                    } else if fp & F_SMALL != 0 {
                        Some(0x4780_0000)
                    } else if fp & F_MEDIUM != 0 {
                        Some(0x4E00_0000)
                    } else if fp & F_BOUNDED != 0 {
                        Some(0x5D00_0000)
                    } else if fp & F_FINITE != 0 {
                        Some(0x7F7F_FFFF)
                    } else {
                        None
                    }
                };
                if let (Some(max_mag), Some((32, k))) = (max_mag_of(a), self.int_k(b))
                    && k > max_mag
                {
                    match p {
                        pred::IUGT | pred::IUGE | pred::EQ => return Some(self.bool(false)),
                        pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                        _ => {}
                    }
                }
                if let (Some((32, k)), Some(max_mag)) = (self.int_k(a), max_mag_of(b))
                    && k > max_mag
                {
                    match p {
                        pred::IULT | pred::IULE | pred::EQ => return Some(self.bool(false)),
                        pred::IUGT | pred::IUGE | pred::NE => return Some(self.bool(true)),
                        _ => {}
                    }
                }
                // Exact 32-bit known-bits integer comparison folding:
                // catches bit contradictions (`(idx << 3) >> 2 & 3 == 1` -> `false`)
                // and disjoint unsigned ranges (`(x & 0xFF) < 256` -> `true`).
                if self.int_bits(self.type_of(a)) == Some(32) {
                    let (za, oa) = self.known_bits(a, 6);
                    let (zb, ob) = self.known_bits(b, 6);
                    if ((oa & zb) | (za & ob)) != 0 {
                        match p {
                            pred::EQ => return Some(self.bool(false)),
                            pred::NE => return Some(self.bool(true)),
                            _ => {}
                        }
                    }
                    let (a_min, a_max, b_min, b_max) = (oa, !za, ob, !zb);
                    if a_max < b_min {
                        match p {
                            pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                            pred::IUGT | pred::IUGE | pred::EQ => return Some(self.bool(false)),
                            _ => {}
                        }
                    } else if a_max <= b_min {
                        match p {
                            pred::IULE => return Some(self.bool(true)),
                            pred::IUGT => return Some(self.bool(false)),
                            _ => {}
                        }
                    }
                    if a_min > b_max {
                        match p {
                            pred::IUGT | pred::IUGE | pred::NE => return Some(self.bool(true)),
                            pred::IULT | pred::IULE | pred::EQ => return Some(self.bool(false)),
                            _ => {}
                        }
                    } else if a_min >= b_max {
                        match p {
                            pred::IUGE => return Some(self.bool(true)),
                            pred::IULT => return Some(self.bool(false)),
                            _ => {}
                        }
                    }
                }
                // `(x | k) & m == 0` / `(x | k) == 0` is always false when `(k & m) != 0`
                // (e.g. `max_min` when one operand becomes a non-zero constant after folding).
                if matches!(p, pred::EQ | pred::NE)
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && self.int_nonzero(a, !0)
                {
                    return Some(self.bool(p == pred::NE));
                }
                // `cmp(select(c, k1, k2), k3)` / `cmp(k3, select(c, k1, k2))` collapses
                // `v_cndmask_b32(0, 1, c) != 0` / `s_cselect_b32(-1, 0, c) == 0` directly to `c` / `!c`.
                if let (V::Inst(si), Some((bits, kb))) = (a, self.int_k(b))
                    && let Op::Select(sc, st, sf) = self.insts[si as usize].op
                    && let (Some((_, kt)), Some((_, kf))) = (self.int_k(st), self.int_k(sf))
                {
                    match (holds(kt, kb, bits), holds(kf, kb, bits)) {
                        (true, true) => return Some(self.bool(true)),
                        (false, false) => return Some(self.bool(false)),
                        (true, false) => return Some(sc),
                        (false, true) => {
                            let yes = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, sc, yes);
                            *changed = true;
                            return self.simplify(i, fprops, uses, zsign, changed);
                        }
                    }
                }
                if let (Some((bits, ka)), V::Inst(si)) = (self.int_k(a), b)
                    && let Op::Select(sc, st, sf) = self.insts[si as usize].op
                    && let (Some((_, kt)), Some((_, kf))) = (self.int_k(st), self.int_k(sf))
                {
                    match (holds(ka, kt, bits), holds(ka, kf, bits)) {
                        (true, true) => return Some(self.bool(true)),
                        (false, false) => return Some(self.bool(false)),
                        (true, false) => return Some(sc),
                        (false, true) => {
                            let yes = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, sc, yes);
                            *changed = true;
                            return self.simplify(i, fprops, uses, zsign, changed);
                        }
                    }
                }
                // A bit widened and tested against 0 or 1 is the bit (or its negation).
                if matches!(p, pred::EQ | pred::NE)
                    && let Some((_, kb)) = self.int_k(b)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    if kb > 1 {
                        return Some(self.bool(p == pred::NE));
                    }
                    let want_true = (p == pred::NE) ^ (kb == 1);
                    if want_true {
                        return Some(x);
                    }
                    let yes = self.bool(true);
                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
                    *changed = true;
                    return self.simplify(i, fprops, uses, zsign, changed);
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                // `select(!c, t, f)` -> `select(c, f, t)`: eliminates boolean negations
                // and exposes nested same-condition select collapsing below.
                while let Some(c2) = self.bool_not_of(c) {
                    c = c2;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // `max_min(a, b)` when `(-0.0, +0.0)` cannot occur (both non-negative,
                // either non-zero, or `a == b`), OR when no live consumer can observe
                // the sign of zero: identically `FMax/FMin(a, b)`.
                let zero_sign_dead = !zsign.get(i as usize).copied().unwrap_or(true);
                if let Some((fminmax, a, b, _)) = self.max_min_parts(V::Inst(i)) {
                    let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
                    if zero_sign_dead
                        || a == b
                        || (pa & pb & F_NONNEG) != 0
                        || ((pa | pb) & F_NONZERO) != 0
                    {
                        return Some(fminmax);
                    }
                }
                // `legacy_mul(a, b)` when bit-exact identical to IEEE `a * b`, OR
                // when `0 * Inf`/`0 * NaN` cannot occur and zero sign is unobservable.
                if let Some((mul_v, a, b)) = self.legacy_mul_parts(V::Inst(i)) {
                    if self.legacy_mul_exact(a, b, fprops)
                        || (zero_sign_dead && self.legacy_mul_sign_only(a, b, fprops))
                    {
                        return Some(mul_v);
                    }
                    // 1-finite exact simplification: if `a` is `F_FINITE`, `b == 0`
                    // can never produce `0 * Inf`/`0 * NaN`, only `-0.0` vs `+0.0`.
                    // When zero sign is dead or both operands are `F_STRICT_NONNEG`,
                    // drop the redundant `b == 0` arm from `or(a == 0, b == 0)` (or
                    // fold a single-arm `a == 0` when `b` is `F_FINITE`).
                    let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
                    let nonneg_ok = zero_sign_dead || (pa & pb & F_STRICT_NONNEG) != 0;
                    if nonneg_ok {
                        if let V::Inst(oi) = c
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            if self.is_oeq_zero(x, a) && self.is_oeq_zero(y, b) {
                                if (pa & F_FINITE) != 0 {
                                    c = x;
                                    inner = true;
                                } else if (pb & F_FINITE) != 0 {
                                    c = y;
                                    inner = true;
                                }
                            } else if self.is_oeq_zero(x, b) && self.is_oeq_zero(y, a) {
                                if (pa & F_FINITE) != 0 {
                                    c = y;
                                    inner = true;
                                } else if (pb & F_FINITE) != 0 {
                                    c = x;
                                    inner = true;
                                }
                            }
                        }
                        if (self.is_oeq_zero(c, a) && (pb & F_FINITE) != 0)
                            || (self.is_oeq_zero(c, b) && (pa & F_FINITE) != 0)
                        {
                            return Some(mul_v);
                        }
                    }
                }
                if self.int_bits(ty) == Some(1) {
                    let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if kt == Some(0) && kf == Some(1) {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, fprops, uses, zsign, changed);
                    }
                    if kt == Some(1) || t == c {
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, fprops, uses, zsign, changed);
                    }
                    if kf == Some(0) || f == c {
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, fprops, uses, zsign, changed);
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // `bitcast(select(c, bitcast(a), bitcast(b)))` -> `select(c, a, b)`:
                        // bit-exact because LLVM/DXIL `select` copies bits without NaN canonicalization.
                        // Only rewrite single-use selects so we never duplicate a select.
                        if let V::Inst(si) = x
                            && uses.get(si as usize).copied().unwrap_or(0) == 1
                            && let Op::Select(sc, st, sf) = self.insts[si as usize].op
                            && let Some(nt) = self.bitcast_to(st, ty)
                            && let Some(nf) = self.bitcast_to(sf, ty)
                        {
                            if !self.tags.contains_key(&i)
                                && let Some(&tag) = self.tags.get(&si)
                            {
                                self.tags.insert(i, tag);
                            }
                            self.insts[i as usize].op = Op::Select(sc, nt, nf);
                            *changed = true;
                            return self.simplify(i, fprops, uses, zsign, changed);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    Cast::FpToUi | Cast::FpToSi => {
                        // Both `+0.0` and `-0.0` convert to integer `0`.
                        if let Some(nx) = self.strip_zero_sign(x, fprops) {
                            self.insts[i as usize].op = Op::Cast(op, nx);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(fn_id, ref args) => {
                let name = self.funcs[fn_id as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 {
                    let op_code = self.int_k(args[0]).map(|(_, k)| k);
                    let x = args[1];
                    let px = self.f32_prop(x, fprops);
                    let zero_sign_dead = !zsign.get(i as usize).copied().unwrap_or(true);
                    match op_code {
                        Some(6) => {
                            // `FAbs` does not propagate `zsign` to `x`, so when `zsign[i]`
                            // holds, require `F_STRICT_NONNEG` (invariant under simultaneous
                            // zero-sign stripping of `x`).
                            if (px & F_STRICT_NONNEG) != 0
                                || (zero_sign_dead && (px & F_NONNEG) != 0)
                            {
                                return Some(x);
                            }
                            if let Some(nx) = self.strip_zero_sign(x, fprops) {
                                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                    args[1] = nx;
                                }
                                *changed = true;
                            }
                        }
                        Some(7) => {
                            // Same as `FAbs`: `Saturate` clears `-0.0 -> +0.0` and does not
                            // propagate `zsign` to `x`, so when `zsign[i]` holds, require
                            // `F_STRICT_NONNEG | F_UNIT`.
                            if (px & (F_STRICT_NONNEG | F_UNIT)) == (F_STRICT_NONNEG | F_UNIT)
                                || (zero_sign_dead
                                    && (px & (F_NONNEG | F_UNIT)) == (F_NONNEG | F_UNIT))
                            {
                                return Some(x);
                            }
                            if let Some(nx) = self.strip_zero_sign(x, fprops) {
                                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                    args[1] = nx;
                                }
                                *changed = true;
                            }
                        }
                        // `Cos(13)`, `Exp(21)`, `Frac(22)`, `Log(23)` all produce
                        // identical results for `+0.0` and `-0.0`.
                        Some(13 | 21 | 22 | 23) => {
                            if let Some(nx) = self.strip_zero_sign(x, fprops) {
                                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                    args[1] = nx;
                                }
                                *changed = true;
                            }
                        }
                        _ => {}
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    let op_code = self.int_k(args[0]).map(|(_, k)| k);
                    let (a, b) = (args[1], args[2]);
                    let (pa, pb) = (self.f32_prop(a, fprops), self.f32_prop(b, fprops));
                    let (mut na, mut nb) = (a, b);
                    match op_code {
                        Some(35) => {
                            // `FMax(a, b)` exact identities:
                            if a == b && (pa & F_FINITE) != 0 {
                                return Some(a);
                            }
                            if self.float_k(b) == Some(0)
                                && (pa & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE)
                            {
                                return Some(a);
                            }
                            if self.float_k(a) == Some(0)
                                && (pb & (F_NONNEG | F_FINITE)) == (F_NONNEG | F_FINITE)
                            {
                                return Some(b);
                            }
                            // `FMax(a, b)`: a strictly positive finite other operand
                            // always beats both `+0.0` and `-0.0`.
                            let pos_fin_nz = F_NONNEG | F_FINITE | F_NONZERO;
                            if (pb & pos_fin_nz) == pos_fin_nz
                                && let Some(s) = self.strip_zero_sign(a, fprops)
                            {
                                na = s;
                            }
                            if (pa & pos_fin_nz) == pos_fin_nz
                                && let Some(s) = self.strip_zero_sign(b, fprops)
                            {
                                nb = s;
                            }
                        }
                        Some(36) => {
                            // `FMin(a, b)` exact identities:
                            if a == b && (pa & F_FINITE) != 0 {
                                return Some(a);
                            }
                            let one_bits = 1.0f32.to_bits();
                            if self.float_k(b) == Some(one_bits) && (pa & F_UNIT) != 0 {
                                return Some(a);
                            }
                            if self.float_k(a) == Some(one_bits) && (pb & F_UNIT) != 0 {
                                return Some(b);
                            }
                            // `FMin(a, b)`: a strictly negative finite constant other
                            // operand always beats both `+0.0` and `-0.0`.
                            let is_neg_fin = |v: V| {
                                self.float_k(v).is_some_and(|bits| {
                                    let f = f32::from_bits(bits);
                                    f.is_finite() && f < 0.0
                                })
                            };
                            if is_neg_fin(b)
                                && let Some(s) = self.strip_zero_sign(a, fprops)
                            {
                                na = s;
                            }
                            if is_neg_fin(a)
                                && let Some(s) = self.strip_zero_sign(b, fprops)
                            {
                                nb = s;
                            }
                        }
                        _ => {}
                    }
                    if na != a || nb != b {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[1] = na;
                            args[2] = nb;
                        }
                        *changed = true;
                    }
                } else if name == "dx.op.binary.i32" && args.len() == 3 {
                    let op_code = self.int_k(args[0]).map(|(_, k)| k);
                    let (a, b) = (args[1], args[2]);
                    if matches!(op_code, Some(37..=40)) {
                        if a == b {
                            return Some(a);
                        }
                        if let (Some((32, ka)), Some((32, kb))) = (self.int_k(a), self.int_k(b)) {
                            let (ua, ub) = (ka as u32, kb as u32);
                            let (sa, sb) = (ua as i32, ub as i32);
                            let r = match op_code {
                                Some(37) => sa.max(sb) as u32,
                                Some(38) => sa.min(sb) as u32,
                                Some(39) => ua.max(ub),
                                _ => ua.min(ub),
                            };
                            return Some(self.k(ty, 32, u64::from(r)));
                        }
                        match op_code {
                            Some(40) => {
                                // `UMin(a, b)`: eliminates redundant view-heap clamps
                                // whenever `max_u32_bound(a) <= min_u32(b)`!
                                let ma = self.max_u32_bound(a, 6);
                                let mb = self.max_u32_bound(b, 6);
                                let (_, oa) = self.known_bits(a, 6);
                                let (_, ob) = self.known_bits(b, 6);
                                if ma <= ob {
                                    return Some(a);
                                }
                                if mb <= oa {
                                    return Some(b);
                                }
                            }
                            Some(39) => {
                                // `UMax(a, b)`
                                let ma = self.max_u32_bound(a, 6);
                                let mb = self.max_u32_bound(b, 6);
                                let (_, oa) = self.known_bits(a, 6);
                                let (_, ob) = self.known_bits(b, 6);
                                if ma <= ob {
                                    return Some(b);
                                }
                                if mb <= oa {
                                    return Some(a);
                                }
                            }
                            Some(37) => {
                                // `IMax(a, b)`
                                let is_s = |v: V, want: i32| {
                                    self.int_k(v)
                                        .is_some_and(|(bits, k)| bits == 32 && (k as u32 as i32) == want)
                                };
                                if is_s(b, i32::MIN) || is_s(a, i32::MAX) {
                                    return Some(a);
                                }
                                if is_s(a, i32::MIN) || is_s(b, i32::MAX) {
                                    return Some(b);
                                }
                            }
                            Some(38) => {
                                // `IMin(a, b)`
                                let is_s = |v: V, want: i32| {
                                    self.int_k(v)
                                        .is_some_and(|(bits, k)| bits == 32 && (k as u32 as i32) == want)
                                };
                                if is_s(b, i32::MAX) || is_s(a, i32::MIN) {
                                    return Some(a);
                                }
                                if is_s(a, i32::MAX) || is_s(b, i32::MIN) {
                                    return Some(b);
                                }
                            }
                            _ => {}
                        }
                    }
                } else if name == "dx.op.legacyF16ToF32" && args.len() == 2 {
                    if let Some((32, k)) = self.int_k(args[1])
                        && let Some(bits) = f16_to_f32_bits_non_nan(k as u32)
                    {
                        return Some(self.f32(bits));
                    }
                } else if name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                {
                    // `FMad(a, b, c) = a * b + c`:
                    // - If `c` cannot be `-0.0` (`F_NONNEG | F_NONZERO`), `a` and `b`
                    //   can differ by zero sign without affecting `a * b + c`.
                    // - If `a * b` cannot be `-0.0` (`a == b` or both `F_NONNEG`),
                    //   `c` can differ by zero sign without affecting `a * b + c`.
                    let (a, b, c) = (args[1], args[2], args[3]);
                    let (mut na, mut nb, mut nc) = (a, b, c);
                    let pc = self.f32_prop(c, fprops);
                    if (pc & (F_NONNEG | F_NONZERO)) != 0 {
                        if let Some(s) = self.strip_zero_sign(a, fprops) {
                            na = s;
                        }
                        if let Some(s) = self.strip_zero_sign(b, fprops) {
                            nb = s;
                        }
                    }
                    let (pa, pb) = (self.f32_prop(na, fprops), self.f32_prop(nb, fprops));
                    if (na == nb || (pa & pb & F_NONNEG) != 0)
                        && let Some(s) = self.strip_zero_sign(c, fprops)
                    {
                        nc = s;
                    }
                    if na != a || nb != b || nc != c {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[1] = na;
                            args[2] = nb;
                            args[3] = nc;
                        }
                        *changed = true;
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, SmallArgs::from_slice(args)),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, SmallArgs::from_slice(idx)),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Promote `i32` phis and selects that carry exclusively bitcasted `f32`
        // values into native `f32` before running value-range and zero-sign analyses.
        if passes & FOLD != 0 && self.promote_float_values(&tree.order) {
            changed = true;
        }
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // Exact static `f32` value properties, use counts, and backward zero-sign
        // observability across reachable blocks.
        let (mut fprops, uses, zsign) = if passes & FOLD != 0 {
            let mut uses = vec![0u32; self.insts.len()];
            for &b in &tree.order {
                let blk = &self.blocks[b];
                for &id in blk.phis.iter().chain(&blk.body) {
                    if repl[id as usize].is_some() {
                        continue;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = resolve(&repl, v) {
                            uses[u as usize] = uses[u as usize].saturating_add(1);
                        }
                    });
                }
                if let Some(Term::CondBr(c, ..)) = blk.term
                    && let V::Inst(u) = resolve(&repl, c)
                {
                    uses[u as usize] = uses[u as usize].saturating_add(1);
                }
            }
            let mut fprops = self.compute_f32_props(&tree.order, &repl);
            // Before populating `known`, strip zero-sign-only guards from the
            // inputs of single-use `fmul`s owned by non-eliminated `legacy_mul`
            // selects (`legacy_mul` forces `+0.0` on any `±0.0` input anyway).
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if repl[id as usize].is_some() {
                        continue;
                    }
                    if let Some((V::Inst(mi), ma, mb)) = self.legacy_mul_parts(V::Inst(id))
                        && uses.get(mi as usize).copied().unwrap_or(0) == 1
                        && !self.legacy_mul_exact(ma, mb, &fprops)
                    {
                        let nma = self.strip_zero_sign(ma, &fprops).unwrap_or(ma);
                        let nmb = self.strip_zero_sign(mb, &fprops).unwrap_or(mb);
                        if nma != ma || nmb != mb {
                            self.insts[mi as usize].op = Op::Bin(Bin::Mul, nma, nmb);
                            fprops[mi as usize] = self.eval_f32_prop(mi, &fprops);
                            changed = true;
                        }
                    }
                }
            }
            let zsign = self.compute_need_zero_sign(&tree.order, &repl, &effects, &fprops);
            (fprops, uses, zsign)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: FxMap<Key, V> = FxMap::default();
        // The reads of the block being walked since the last aliasing write,
        // split by memory domain (global memory, LDS, active-lane queries).
        let mut read_mem: FxMap<Key, V> = FxMap::default();
        let mut read_lds: FxMap<Key, V> = FxMap::default();
        let mut read_lanes: FxMap<Key, V> = FxMap::default();
        let mut joins: FxMap<Vec<(usize, V)>, V> = FxMap::default();
        let mut join_key: Vec<(usize, V)> = Vec::new();
        let mut facts = Facts::default();
        let mut added_keys: Vec<Key> = Vec::new();
        let mut learned = Learned::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(k0, b0, c0) => {
                    for k in added_keys.drain(k0..) {
                        known.remove(&k);
                    }
                    for v in learned.bits.drain(b0..) {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares.drain(c0..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let k0 = added_keys.len();
            let b0 = learned.bits.len();
            let c0 = learned.compares.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read_mem.clear();
            read_lds.clear();
            read_lanes.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    join_key.clear();
                    join_key.extend(incoming.iter().map(|&(v, from)| (from, resolve(&repl, v))));
                    join_key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    join_key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&join_key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(join_key.clone(), V::Inst(p));
                        }
                    }
                }
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = 0usize;
            for idx in 0..body.len() {
                let i = body[idx];
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0 {
                    if let Some(v) = self.simplify(i, &fprops, &uses, &zsign, &mut changed) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    fprops[i as usize] = self.eval_f32_prop(i, &fprops);
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added_keys.push(key);
                }
                // Reads of memory, LDS, and wave operations (the same lanes run
                // the whole block): the block's own earlier one while no aliasing
                // write stands between them.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    let table = if class == Effect::Lanes {
                        &mut read_lanes
                    } else if matches!(self.insts[i as usize].op, Op::Load(_)) {
                        &mut read_lds
                    } else {
                        &mut read_mem
                    };
                    if let Some(&first) = table.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    table.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    match &self.insts[i as usize].op {
                        Op::Store(..) => read_lds.clear(),
                        Op::AtomicRmw(..) | Op::CmpXchg(..) => read_lds.clear(),
                        Op::Call(f, _) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            if name.starts_with("dx.op.storeOutput")
                                || name.starts_with("dx.op.storeVertexOutput")
                                || name.starts_with("dx.op.storePrimitiveOutput")
                                || name == "dx.op.emitIndices"
                            {
                                // Stage output writes never alias global memory, LDS, or lanes.
                            } else if name == "dx.op.discard" {
                                read_lanes.clear();
                            } else if name == "dx.op.barrier" {
                                read_mem.clear();
                                read_lds.clear();
                                read_lanes.clear();
                            } else if name.starts_with("dx.op.bufferStore")
                                || name.starts_with("dx.op.rawBufferStore")
                                || name.starts_with("dx.op.textureStore")
                                || name.starts_with("dx.op.atomic")
                            {
                                read_mem.clear();
                            } else {
                                read_mem.clear();
                                read_lds.clear();
                                read_lanes.clear();
                            }
                        }
                        _ => {
                            read_mem.clear();
                            read_lds.clear();
                            read_lanes.clear();
                        }
                    }
                }
                body[kept] = i;
                kept += 1;
            }
            body.truncate(kept);
            self.blocks[b].body = body;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = known_bit(&facts, resolve(&repl, c));
                if passes & FOLD != 0
                    && t != f
                    && let V::Inst(ci) = c
                    && uses.get(ci as usize).copied().unwrap_or(0) == 1
                    && let Some(c2) = self.bool_not_of(c)
                {
                    c = known_bit(&facts, resolve(&repl, c2));
                    std::mem::swap(&mut t, &mut f);
                    changed = true;
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(k0, b0, c0));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(crate) fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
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
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Computes which reachable blocks lie on any CFG cycle (both reducible and
    /// irreducible loops) in O(V + E) using iterative Tarjan SCC.
    fn blocks_on_cycle(&self, tree: &Tree) -> Vec<bool> {
        let n = self.blocks.len();
        let mut on_cycle = vec![false; n];
        let mut index = vec![u32::MAX; n];
        let mut low = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut scc_stack: Vec<usize> = Vec::new();
        let mut next_idx = 0u32;
        for &start in &tree.order {
            if index[start] != u32::MAX {
                continue;
            }
            let mut dfs: Vec<(usize, usize)> = vec![(start, 0)];
            index[start] = next_idx;
            low[start] = next_idx;
            next_idx += 1;
            scc_stack.push(start);
            on_stack[start] = true;
            while let Some((v, k)) = dfs.last_mut() {
                let v = *v;
                let succs = successors(self.blocks[v].term);
                if *k < succs.len() {
                    let w = succs[*k];
                    *k += 1;
                    if w == v {
                        on_cycle[v] = true;
                    }
                    if tree.number[w] == usize::MAX {
                        continue;
                    }
                    if index[w] == u32::MAX {
                        index[w] = next_idx;
                        low[w] = next_idx;
                        next_idx += 1;
                        scc_stack.push(w);
                        on_stack[w] = true;
                        dfs.push((w, 0));
                    } else if on_stack[w] {
                        low[v] = low[v].min(index[w]);
                    }
                } else {
                    if low[v] == index[v] {
                        let mut members = Vec::new();
                        while let Some(w) = scc_stack.pop() {
                            on_stack[w] = false;
                            members.push(w);
                            if w == v {
                                break;
                            }
                        }
                        if members.len() > 1 {
                            for w in members {
                                on_cycle[w] = true;
                            }
                        }
                    }
                    dfs.pop();
                    if let Some(&(parent, _)) = dfs.last() {
                        low[parent] = low[parent].min(low[v]);
                    }
                }
            }
        }
        on_cycle
    }

    /// Hoists loop-invariant descriptor handles (`createHandleFromHeap`,
    /// `createHandleFromBinding`, `annotateHandle`) and their pure feeder chains
    /// out of loops (`on_cycle` blocks) into the nearest non-cycle dominator.
    ///
    /// Strictly bounded to at most 4 hoisted handle roots per target preheader
    /// and never hoists across non-loop sibling branches (hoisting 20–40
    /// sibling handles to entry stretches descriptor live ranges across the
    /// whole shader and triggers Blackwell SM VGPR occupancy cliffs).
    fn hoist_handles(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        let on_cycle = self.blocks_on_cycle(&tree);
        if !on_cycle.iter().any(|&c| c) {
            return false;
        }
        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        let mut is_phi = vec![false; n_insts];
        let mut pos_in_blk = vec![0usize; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
                is_phi[p as usize] = true;
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_block[i as usize] = b;
                pos_in_blk[i as usize] = pos;
            }
        }
        let is_handle_op = |m: &Self, i: u32| -> bool {
            let Op::Call(f, _) = &m.insts[i as usize].op else {
                return false;
            };
            matches!(
                m.funcs[*f as usize].name.as_str(),
                "dx.op.createHandleFromHeap"
                    | "dx.op.createHandleFromBinding"
                    | "dx.op.annotateHandle"
            )
        };
        let is_hoistable_feeder = |m: &Self, i: u32| -> bool {
            let inst = &m.insts[i as usize];
            match &inst.op {
                Op::Bin(op, ..) => {
                    m.int_bits(inst.ty).is_some()
                        && !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
                }
                Op::Cast(..) | Op::Extract(..) => true,
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    if matches!(
                        name,
                        "dx.op.createHandleFromHeap"
                            | "dx.op.createHandleFromBinding"
                            | "dx.op.annotateHandle"
                    ) || name.starts_with("dx.op.cbufferLoadLegacy")
                    {
                        true
                    } else if name == "dx.op.binary.i32" && args.len() == 3 {
                        m.int_k(args[0])
                            .is_some_and(|(_, k)| (37..=40).contains(&k))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };

        // Find top-level loop handle roots (`annotateHandle`, or `createHandleFrom*`
        // not solely feeding an `annotateHandle` in a cycle block) inside cycles.
        let mut fed_to_annotate = vec![false; n_insts];
        for &b in &tree.order {
            if !on_cycle[b] {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(u)) = args.get(1)
                {
                    fed_to_annotate[u as usize] = true;
                }
            }
        }
        let mut loop_roots: Vec<(u32, usize)> = Vec::new();
        for &b in &tree.order {
            if !on_cycle[b] {
                continue;
            }
            for &i in &self.blocks[b].body {
                if is_handle_op(self, i) && !fed_to_annotate[i as usize] {
                    loop_roots.push((i, b));
                }
            }
        }
        if loop_roots.is_empty() {
            return false;
        }

        let mut dom_depth = vec![0usize; self.blocks.len()];
        for &b in &tree.order[1..] {
            dom_depth[b] = dom_depth[tree.idom[b]] + 1;
        }

        const MAX_HOISTED_HANDLES_PER_PREHEADER: usize = 4;
        let mut hoisted_per_target = vec![0usize; self.blocks.len()];
        let mut moved = vec![false; n_insts];
        let mut any_changed = false;

        for (root, root_b) in loop_roots {
            if moved[root as usize] {
                continue;
            }
            // Collect the backward slice of in-cycle hoistable instructions feeding `root`.
            let mut slice: Vec<u32> = Vec::new();
            let mut in_slice: std::collections::HashSet<u32> = Default::default();
            let mut work = vec![root];
            in_slice.insert(root);
            let mut ok = true;
            let mut req_dom = 0usize;
            while ok && let Some(i) = work.pop() {
                slice.push(i);
                let ib = def_block[i as usize];
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if !ok {
                        return;
                    }
                    if let V::Inst(u) = v {
                        let db = def_block[u as usize];
                        if db == usize::MAX || !tree.dominates(db, ib) {
                            ok = false;
                            return;
                        }
                        if on_cycle[db] {
                            if is_phi[u as usize] || !is_hoistable_feeder(self, u) {
                                ok = false;
                                return;
                            }
                            if in_slice.insert(u) {
                                work.push(u);
                            }
                        } else if dom_depth[db] > dom_depth[req_dom] {
                            req_dom = db;
                        }
                    }
                });
            }
            if !ok || on_cycle[req_dom] {
                continue;
            }
            // Find the nearest non-cycle dominator of `root_b` dominated by `req_dom`.
            let mut target = tree.idom[root_b];
            while target != req_dom && on_cycle[target] {
                target = tree.idom[target];
            }
            if on_cycle[target] || !tree.dominates(req_dom, target) {
                continue;
            }
            if hoisted_per_target[target] >= MAX_HOISTED_HANDLES_PER_PREHEADER {
                continue;
            }
            // Verify every instruction in `slice` is dominated by `target` (or already moved).
            if slice
                .iter()
                .any(|&i| !moved[i as usize] && !tree.dominates(target, def_block[i as usize]))
            {
                continue;
            }
            // Order slice in dominance / original program order so defs precede uses.
            slice.sort_by_key(|&i| (tree.number[def_block[i as usize]], pos_in_blk[i as usize]));
            for i in slice {
                if !moved[i as usize] {
                    moved[i as usize] = true;
                    self.blocks[target].body.push(i);
                    def_block[i as usize] = target;
                    any_changed = true;
                }
            }
            hoisted_per_target[target] += 1;
        }
        if any_changed {
            for &b in &tree.order {
                if on_cycle[b] {
                    self.blocks[b].body.retain(|&i| !moved[i as usize]);
                }
            }
        }
        any_changed
    }

    /// Conservative upper bound on the unsigned 32-bit runtime value of `v`.
    fn max_u32_bound(&self, v: V, depth: u32) -> u32 {
        if self.int_bits(self.type_of(v)) != Some(32) {
            return u32::MAX;
        }
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(i) = v else { return u32::MAX };
        let kb_max = !self.known_bits(v, depth).0;
        let rec = match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.max_u32_bound(*a, depth - 1)
                    .min(self.max_u32_bound(*b, depth - 1))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, s)) = self.int_k(*b)
                    && (1..32).contains(&s)
                {
                    self.max_u32_bound(*a, depth - 1) >> (s as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add | Bin::Or, a, b) => self
                .max_u32_bound(*a, depth - 1)
                .saturating_add(self.max_u32_bound(*b, depth - 1)),
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((32, d)) = self.int_k(*b)
                    && d > 0
                {
                    self.max_u32_bound(*a, depth - 1) / (d as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::URem, _, b) => {
                if let Some((32, d)) = self.int_k(*b)
                    && d > 0
                {
                    (d as u32) - 1
                } else {
                    u32::MAX
                }
            }
            Op::Select(_, t, f) => self
                .max_u32_bound(*t, depth - 1)
                .max(self.max_u32_bound(*f, depth - 1)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => (1u32 << bits) - 1,
                _ => u32::MAX,
            },
            Op::Call(fn_id, args) => match self.funcs[*fn_id as usize].name.as_str() {
                "dx.op.legacyF32ToF16" => 0xFFFF,
                "dx.op.waveGetLaneIndex" => 127,
                "dx.op.unaryBits.i32"
                    if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, k)| k == 31) =>
                {
                    32
                }
                "dx.op.binary.i32" if args.len() == 3 => {
                    match self.int_k(args[0]).map(|(_, k)| k) {
                        Some(40) => self
                            .max_u32_bound(args[1], depth - 1)
                            .min(self.max_u32_bound(args[2], depth - 1)),
                        Some(39) => self
                            .max_u32_bound(args[1], depth - 1)
                            .max(self.max_u32_bound(args[2], depth - 1)),
                        _ => u32::MAX,
                    }
                }
                _ => u32::MAX,
            },
            _ => u32::MAX,
        };
        kb_max.min(rec)
    }

    /// Decomposes a 32-bit byte offset into `(optional_base, constant_offset)`.
    fn decompose_byte_addr(&self, v: V) -> (Option<V>, u32) {
        if let Some((32, k)) = self.int_k(v) {
            return (None, k as u32);
        }
        let V::Inst(i) = v else { return (Some(v), 0) };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some((32, k)) = self.int_k(b) {
                    (Some(a), k as u32)
                } else if let Some((32, k)) = self.int_k(a) {
                    (Some(b), k as u32)
                } else {
                    (Some(v), 0)
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                let try_or = |base: V, k: u64| -> Option<(Option<V>, u32)> {
                    if k < 16 {
                        let ku = k as u32;
                        let (m, val) = self.known_low_bits(base, 8);
                        if (m & ku) == ku && (val & ku) == 0 {
                            return Some((Some(base), ku));
                        }
                    }
                    None
                };
                if let Some((32, k)) = self.int_k(b)
                    && let Some(r) = try_or(a, k)
                {
                    return r;
                }
                if let Some((32, k)) = self.int_k(a)
                    && let Some(r) = try_or(b, k)
                {
                    return r;
                }
                (Some(v), 0)
            }
            _ => (Some(v), 0),
        }
    }

    /// True when `base + k0, base + k0 + 4, ..., base + k0 + 4*(n-1)` can never
    /// wrap modulo 2^32 for any runtime value of `base` (`n` in `2..=4`).
    fn is_raw_load_wrap_free(&self, base: Option<V>, k0: u32, n: u32) -> bool {
        let span = 4 * (n - 1);
        let Some(b) = base else {
            return k0.checked_add(span).is_some();
        };
        let (mask, val) = self.known_low_bits(b, 8);
        if (mask & 0xF) == 0xF {
            let r = val.wrapping_add(k0) & 0xF;
            if r + span <= 12 {
                return true;
            }
        }
        if n == 2 && (mask & 0x7) == 0x7 && (val.wrapping_add(k0) & 0x7) == 0 {
            return true;
        }
        k0 <= u32::MAX - span && self.max_u32_bound(b, 6) <= u32::MAX - k0 - span
    }

    /// Coalesces same-block consecutive scalar `dx.op.rawBufferLoad.{f32,i32}`
    /// (`mask = 1`, `elementOffset = undef`, `align >= 4`) sharing the same
    /// handle and provably wrap-free contiguous `+4`-byte offsets into a single
    /// vector load (`mask = 3 / 7 / 15`) with no intervening aliasing global write.
    fn coalesce_raw_buffer_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let raw_fns: Vec<u32> = ["dx.op.rawBufferLoad.f32", "dx.op.rawBufferLoad.i32"]
            .iter()
            .filter_map(|n| self.func_ids.get(*n).copied())
            .collect();
        if raw_fns.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let n_insts = self.insts.len();

        // Collect all users of every rawBufferLoad across reachable blocks so we
        // only coalesce loads whose ONLY users are `Extract(_, 0)`.
        let mut only_extract0 = vec![true; n_insts];
        let mut extract_users: Vec<Vec<u32>> = vec![Vec::new(); n_insts];
        let mut def_pos = vec![(usize::MAX, usize::MAX); n_insts];
        let mut earliest_use_in_def_block = vec![usize::MAX; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_pos[p as usize] = (b, usize::MAX);
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                def_pos[i as usize] = (b, pos);
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        only_extract0[u as usize] = false;
                    }
                });
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(u), 0) => {
                        extract_users[*u as usize].push(i);
                        if def_pos[*u as usize].0 == b {
                            earliest_use_in_def_block[*u as usize] =
                                earliest_use_in_def_block[*u as usize].min(pos);
                        }
                    }
                    op => {
                        for_each_operand(op, |v| {
                            if let V::Inst(u) = v {
                                only_extract0[u as usize] = false;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                only_extract0[c as usize] = false;
            }
        }

        let aliases_global_mem = |m: &Self, i: u32| -> bool {
            if m.class(&effects, i) != Effect::Writes {
                return false;
            }
            match &m.insts[i as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    !(name.starts_with("dx.op.storeOutput")
                        || name.starts_with("dx.op.storeVertexOutput")
                        || name.starts_with("dx.op.storePrimitiveOutput")
                        || name == "dx.op.emitIndices")
                }
                _ => true,
            }
        };

        let mut any_changed = false;
        let i8_t = self.int(8);
        let mask_vals = [
            self.int_const(i8_t, 1),
            self.int_const(i8_t, 3),
            self.int_const(i8_t, 7),
            self.int_const(i8_t, 15),
        ];

        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached || self.blocks[b].body.len() < 2 {
                continue;
            }
            // Split block into segments separated by global-memory-aliasing writes.
            let body_len = self.blocks[b].body.len();
            let mut seg_start = 0usize;
            let mut remove_set: std::collections::HashSet<u32> = Default::default();
            let mut move_before: std::collections::BTreeMap<usize, Vec<u32>> = Default::default();
            let mut moved_ids: std::collections::HashSet<u32> = Default::default();

            while seg_start < body_len {
                let mut seg_end = seg_start;
                while seg_end < body_len && !aliases_global_mem(self, self.blocks[b].body[seg_end])
                {
                    seg_end += 1;
                }
                if seg_end > seg_start + 1 {
                    // Group scalar rawBufferLoads in `seg_start..seg_end` by `(fn, handle, align, base)`.
                    let mut groups: HashMap<(u32, V, u32, Option<V>), Vec<(u32, u32, usize)>> =
                        HashMap::new();
                    for pos in seg_start..seg_end {
                        let i = self.blocks[b].body[pos];
                        if !only_extract0[i as usize] || extract_users[i as usize].is_empty() {
                            continue;
                        }
                        let Op::Call(f, args) = &self.insts[i as usize].op else {
                            continue;
                        };
                        if !raw_fns.contains(f) || args.len() != 6 {
                            continue;
                        }
                        if self.int_k(args[0]) != Some((32, 139))
                            || self.int_k(args[4]) != Some((8, 1))
                        {
                            continue;
                        }
                        let is_undef = matches!(
                            args[3],
                            V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                        );
                        let Some((32, align)) = self.int_k(args[5]) else {
                            continue;
                        };
                        if !is_undef || align < 4 {
                            continue;
                        }
                        let (base, off) = self.decompose_byte_addr(args[2]);
                        groups
                            .entry((*f, args[1], align as u32, base))
                            .or_default()
                            .push((off, i, pos));
                    }
                    let mut group_list: Vec<((u32, V, u32, Option<V>), Vec<(u32, u32, usize)>)> =
                        groups.into_iter().filter(|(_, v)| v.len() >= 2).collect();
                    group_list.sort_by_key(|(_, v)| v[0].2);

                    for ((_, _, _, base), mut entries) in group_list {
                        entries.sort_by_key(|&(off, _, pos)| (off, pos));
                        entries.dedup_by_key(|e| e.0);
                        let mut idx = 0usize;
                        while idx + 1 < entries.len() {
                            let (off0, load0, pos0) = entries[idx];
                            const MAX_COALESCE_SPAN: usize = 24;
                            // Find maximal locally-clustered consecutive run of 2..=4 dwords (`+4` stride).
                            let mut run_len = 1usize;
                            let mut run_min_pos = pos0;
                            let mut run_max_pos = pos0;
                            while run_len < 4
                                && idx + run_len < entries.len()
                                && entries[idx + run_len].0 == off0.wrapping_add(4 * run_len as u32)
                                && self.is_raw_load_wrap_free(base, off0, (run_len + 1) as u32)
                            {
                                let next_pos = entries[idx + run_len].2;
                                let next_min = run_min_pos.min(next_pos);
                                let next_max = run_max_pos.max(next_pos);
                                if next_max - next_min > MAX_COALESCE_SPAN {
                                    break;
                                }
                                run_min_pos = next_min;
                                run_max_pos = next_max;
                                run_len += 1;
                            }
                            if run_len < 2 {
                                idx += 1;
                                continue;
                            }
                            let run = &entries[idx..idx + run_len];
                            let min_pos = run.iter().map(|e| e.2).min().unwrap();
                            let earliest_use = run[1..]
                                .iter()
                                .map(|e| earliest_use_in_def_block[e.1 as usize])
                                .min()
                                .unwrap();
                            let mut can_place = pos0 < earliest_use;
                            let mut need_move = false;
                            if !can_place {
                                // Check if `load0`'s operands are all available before `min_pos`.
                                let mut ops_ok = true;
                                for_each_operand(&self.insts[load0 as usize].op, |v| {
                                    if let V::Inst(u) = v {
                                        let (ub, up) = def_pos[u as usize];
                                        if ub == b && up != usize::MAX && up >= min_pos {
                                            ops_ok = false;
                                        }
                                    }
                                });
                                if ops_ok {
                                    can_place = true;
                                    need_move = true;
                                }
                            }
                            if !can_place {
                                idx += 1;
                                continue;
                            }
                            // Widen `load0`'s mask to `(1 << run_len) - 1`, rewrite extracts, drop `run[1..]`.
                            if let Op::Call(_, args) = &mut self.insts[load0 as usize].op {
                                args[4] = mask_vals[run_len - 1];
                            }
                            if need_move {
                                moved_ids.insert(load0);
                                move_before.entry(min_pos).or_default().push(load0);
                            }
                            for (lane, &(_, load_k, _)) in run.iter().enumerate().skip(1) {
                                remove_set.insert(load_k);
                                for &ex_id in &extract_users[load_k as usize] {
                                    self.insts[ex_id as usize].op =
                                        Op::Extract(V::Inst(load0), lane as u32);
                                }
                            }
                            any_changed = true;
                            idx += run_len;
                        }
                    }
                }
                seg_start = seg_end + 1;
            }
            if !remove_set.is_empty() || !move_before.is_empty() {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old.len());
                for (pos, i) in old.into_iter().enumerate() {
                    if let Some(add) = move_before.get(&pos) {
                        new_body.extend_from_slice(add);
                    }
                    if !remove_set.contains(&i) && !moved_ids.contains(&i) {
                        new_body.push(i);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }
        any_changed
    }

    /// Re-branches large single-condition guarded `select(g, t, f)` clusters
    /// (typically produced by wave64-on-wave32 skip removal or single-wave LDS
    /// branch widening) into `if (g) { ... }`:
    /// - Skips expensive predicated texture/buffer reads and ALU when a warp has
    ///   all lanes `g == false`.
    /// - Eliminates all interior `select(g, t, f)` instructions inside `then_b`
    ///   and frees the old (`f`) values across the cluster, slashing VGPR pressure.
    ///
    /// Strictly 100% bit-exact: only wraps contiguous spans containing pure ops
    /// and explicit-LOD/non-derivative global reads (never barriers, LDS loads,
    /// wave/quad ops, implicit-LOD samples, or side-effecting writes).
    fn rebranch_guarded_clusters(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let is_allowed = |m: &Self, i: u32| -> bool {
            match &m.insts[i as usize].op {
                Op::Bin(..)
                | Op::Cast(..)
                | Op::Cmp(..)
                | Op::Select(..)
                | Op::Extract(..)
                | Op::Gep(..) => true,
                Op::Call(f, _) => match effects[*f as usize] {
                    Effect::Pure => true,
                    Effect::Reads => {
                        let name = m.funcs[*f as usize].name.as_str();
                        name.starts_with("dx.op.rawBufferLoad")
                            || name.starts_with("dx.op.bufferLoad")
                            || name.starts_with("dx.op.textureLoad")
                            || name.starts_with("dx.op.sampleLevel")
                            || name.starts_with("dx.op.sampleGrad")
                            || name.starts_with("dx.op.sampleCmpLevelZero")
                            || name.starts_with("dx.op.textureGather")
                    }
                    _ => false,
                },
                _ => false,
            }
        };
        let is_expensive_read = |m: &Self, i: u32| -> bool {
            matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if effects[*f as usize] == Effect::Reads
            )
        };
        let is_pure_hoistable = |m: &Self, i: u32| -> bool {
            let inst = &m.insts[i as usize];
            match &inst.op {
                Op::Bin(op, ..) => {
                    if matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) {
                        matches!(
                            m.types[inst.ty.0 as usize],
                            TypeDef::Float | TypeDef::Double
                        )
                    } else {
                        true
                    }
                }
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                _ => false,
            }
        };
        let as_guarded = |m: &Self, i: u32, g: V| -> Option<(V, Option<V>)> {
            let inst = &m.insts[i as usize];
            match inst.op {
                Op::Select(cg, t, f) if cg == g => Some((t, Some(f))),
                Op::Bin(Bin::And, a, b) if m.types[inst.ty.0 as usize] == TypeDef::Int(1) => {
                    if a == g {
                        Some((b, None))
                    } else if b == g {
                        Some((a, None))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        struct Plan {
            score: usize,
            start: usize,
            end: usize,
            cond: V,
            hoisted: Vec<bool>,
            sunk: Vec<bool>,
            false_pre: Vec<bool>,
            is_g_sel: Vec<bool>,
            needs_phi: Vec<bool>,
        }

        let mut any_changed = false;
        // Cap total splits per module so pathological shaders stay fast.
        let mut splits = 0usize;
        let mut reached = self.reached();
        let n_init = self.insts.len();
        let mut def_block = vec![usize::MAX; n_init];
        for (ob, blk) in self.blocks.iter().enumerate() {
            if !reached[ob] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = ob;
            }
        }
        // `ext_use[u]` is true iff `u` is used outside `def_block[u].body`
        // (i.e. in another reachable block, in `def_block[u].phis`, or in `def_block[u].term`).
        let mut ext_use = vec![false; n_init];
        for (ob, blk) in self.blocks.iter().enumerate() {
            if !reached[ob] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        ext_use[u as usize] = true;
                    }
                });
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v && def_block[u as usize] != ob {
                        ext_use[u as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                ext_use[c as usize] = true;
            }
        }
        // Reusable scratch map: cleared after every processed block so per-block cost is O(|b|).
        let mut pos_in_b = vec![usize::MAX; n_init];
        let mut work_blocks: Vec<usize> = (0..self.blocks.len()).collect();
        let mut wi = 0usize;

        while wi < work_blocks.len() && splits < 96 {
            let b = work_blocks[wi];
            wi += 1;
            if !reached[b] || self.blocks[b].body.len() < 12 {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            let total_sels = self.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(self.insts[i as usize].op, Op::Select(..)))
                .count();
            if total_sels < 4 {
                continue;
            }

            if pos_in_b.len() < self.insts.len() {
                pos_in_b.resize(self.insts.len(), usize::MAX);
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                pos_in_b[i as usize] = pos;
            }
            // Compute `last_use_in_b[pos]` in O(|b|) using precomputed `ext_use`:
            // `usize::MAX` if used in `b.phis`, `b.term`, or any other reachable block.
            let mut last_use_in_b = vec![0usize; body_len];
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                if ext_use[i as usize] {
                    last_use_in_b[pos] = usize::MAX;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v
                        && pos_in_b[u as usize] != usize::MAX
                    {
                        let slot = &mut last_use_in_b[pos_in_b[u as usize]];
                        if *slot < pos {
                            *slot = pos;
                        }
                    }
                });
            }

            let mut best: Option<Plan> = None;
            let mut seg_start = 0usize;
            while seg_start < body_len {
                let mut seg_end = seg_start;
                while seg_end < body_len && is_allowed(self, self.blocks[b].body[seg_end]) {
                    seg_end += 1;
                }
                if seg_end >= seg_start + 8 {
                    let mut cond_sels: HashMap<V, Vec<usize>> = HashMap::new();
                    for pos in seg_start..seg_end {
                        let id = self.blocks[b].body[pos];
                        if let Op::Select(g, ..) = self.insts[id as usize].op
                            && matches!(g, V::Inst(_))
                        {
                            cond_sels.entry(g).or_default().push(pos);
                        }
                    }
                    let mut cond_list: Vec<(V, Vec<usize>)> = cond_sels
                        .into_iter()
                        .filter(|(_, v)| v.len() >= 4)
                        .collect();
                    cond_list.sort_by(|a, b| {
                        b.1.len().cmp(&a.1.len()).then_with(|| a.1[0].cmp(&b.1[0]))
                    });

                    for (g, sel_positions) in cond_list {
                        let g_pos = match g {
                            V::Inst(gi) => pos_in_b[gi as usize],
                            _ => usize::MAX,
                        };
                        let first_sel = sel_positions[0];
                        if g_pos != usize::MAX && g_pos >= first_sel {
                            continue;
                        }
                        let end = *sel_positions.last().unwrap();
                        let mut start = first_sel;
                        let min_start = if g_pos != usize::MAX {
                            seg_start.max(g_pos + 1)
                        } else {
                            seg_start
                        };
                        while start > min_start && last_use_in_b[start - 1] <= end {
                            start -= 1;
                        }
                        let span = end - start + 1;

                        // Step 1: Forward classification over `[start..=end]`.
                        // - `is_g_sel`: guarded by `g` (`select(g, t, f)` or `i1 and(g, x)`).
                        // - `can_hoist`: pure & depends only on `< start` / `can_hoist`.
                        // - `can_sink`: pure & depends only on `< start` / `can_hoist` / `is_g_sel` / `can_sink`.
                        let mut is_g_sel = vec![false; span];
                        let mut can_hoist = vec![false; span];
                        let mut can_sink = vec![false; span];
                        for pos in start..=end {
                            let id = self.blocks[b].body[pos];
                            let off = pos - start;
                            if as_guarded(self, id, g).is_some() {
                                is_g_sel[off] = true;
                                continue;
                            }
                            if is_pure_hoistable(self, id) {
                                let mut ch = true;
                                let mut cs = true;
                                for_each_operand(&self.insts[id as usize].op, |v| {
                                    if let V::Inst(u) = v {
                                        let up = pos_in_b[u as usize];
                                        if up != usize::MAX && up >= start && up <= end {
                                            let uo = up - start;
                                            if !can_hoist[uo] {
                                                ch = false;
                                                if !is_g_sel[uo] && !can_sink[uo] {
                                                    cs = false;
                                                }
                                            }
                                        }
                                    }
                                });
                                can_hoist[off] = ch;
                                can_sink[off] = cs;
                            }
                        }

                        // Step 2: Classify every escaping non-guarded instruction as
                        // `hoisted` (into `pre_b`) or `sunk` (into `merge_b`), and
                        // ensure every guarded `f` arm is available before `CondBr`.
                        let mut hoisted = vec![false; span];
                        let mut sunk = vec![false; span];
                        let mut false_pre = vec![false; span];
                        let mut needs_phi = vec![false; span];
                        let mut hoist_work: Vec<usize> = Vec::new();
                        let mut sink_work: Vec<usize> = Vec::new();
                        let mut false_pre_work: Vec<usize> = Vec::new();
                        let mut closed = true;

                        for (pos, &lu) in last_use_in_b
                            .iter()
                            .enumerate()
                            .take(end + 1)
                            .skip(start)
                        {
                            let off = pos - start;
                            if is_g_sel[off] {
                                if lu > end {
                                    needs_phi[off] = true;
                                }
                                let id = self.blocks[b].body[pos];
                                let (_, f) = as_guarded(self, id, g).unwrap();
                                if let Some(V::Inst(fu)) = f {
                                    let fp = pos_in_b[fu as usize];
                                    if fp != usize::MAX && fp >= start && fp <= end {
                                        let fo = fp - start;
                                        if !is_g_sel[fo] {
                                            if can_hoist[fo] {
                                                hoist_work.push(fp);
                                            } else if can_sink[fo] {
                                                false_pre_work.push(fp);
                                            } else {
                                                closed = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                            } else if lu > end {
                                if can_hoist[off] {
                                    hoist_work.push(pos);
                                } else if can_sink[off] {
                                    sink_work.push(pos);
                                } else {
                                    closed = false;
                                    break;
                                }
                            }
                        }
                        if !closed {
                            continue;
                        }
                        while let Some(fp) = false_pre_work.pop() {
                            let fo = fp - start;
                            if false_pre[fo] || hoisted[fo] {
                                continue;
                            }
                            false_pre[fo] = true;
                            let id = self.blocks[b].body[fp];
                            // Only clone zero-cost bitcasts into `pre_b` (never clone ALU
                            // into `pre_b`, which extends live ranges across the branch).
                            if !matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)) {
                                closed = false;
                                break;
                            }
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let up = pos_in_b[u as usize];
                                    if up != usize::MAX && up >= start && up <= end {
                                        let uo = up - start;
                                        if is_g_sel[uo] {
                                            // Resolved via `false_repl` in `pre_b`.
                                        } else if can_hoist[uo] {
                                            hoist_work.push(up);
                                        } else {
                                            false_pre_work.push(up);
                                        }
                                    }
                                }
                            });
                        }
                        if !closed {
                            continue;
                        }
                        while let Some(sp) = sink_work.pop() {
                            let so = sp - start;
                            if sunk[so] || hoisted[so] {
                                continue;
                            }
                            sunk[so] = true;
                            let id = self.blocks[b].body[sp];
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let up = pos_in_b[u as usize];
                                    if up != usize::MAX && up >= start && up <= end {
                                        let uo = up - start;
                                        if is_g_sel[uo] {
                                            needs_phi[uo] = true;
                                        } else if can_hoist[uo] {
                                            hoist_work.push(up);
                                        } else {
                                            sink_work.push(up);
                                        }
                                    }
                                }
                            });
                        }
                        while let Some(hp) = hoist_work.pop() {
                            let ho = hp - start;
                            if hoisted[ho] {
                                continue;
                            }
                            hoisted[ho] = true;
                            let id = self.blocks[b].body[hp];
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let up = pos_in_b[u as usize];
                                    if up != usize::MAX && up >= start && up <= end {
                                        hoist_work.push(up);
                                    }
                                }
                            });
                        }

                        // Step 3: Profitability check.
                        let mut n_sels = 0usize;
                        let mut n_reads = 0usize;
                        let mut n_work = 0usize;
                        let mut n_live_outs = 0usize;
                        for pos in start..=end {
                            let off = pos - start;
                            if hoisted[off] || sunk[off] {
                                continue;
                            }
                            n_work += 1;
                            let id = self.blocks[b].body[pos];
                            if is_expensive_read(self, id) {
                                n_reads += 1;
                            }
                            if is_g_sel[off] {
                                n_sels += 1;
                                if needs_phi[off] {
                                    n_live_outs += 1;
                                }
                            }
                        }
                        // Strictly require >= 4 skipped memory reads and <= 16 live-out PHIs:
                        // never split pure-ALU clusters (divergent BRA/BSSY/BSYNC overhead
                        // outweighs predicated ALU) and never emit 40..128-PHI live-range
                        // bombs that trigger Blackwell SM VGPR occupancy cliffs.
                        if n_live_outs == 0 || n_live_outs > 16 {
                            continue;
                        }
                        let profitable = n_reads >= 4
                            && n_sels >= 4
                            && n_sels >= n_live_outs * 2
                            && n_work >= n_live_outs * 3;
                        if !profitable {
                            continue;
                        }
                        let score = n_reads * 20 + n_work + n_sels;
                        if best.as_ref().is_none_or(|p| score > p.score) {
                            best = Some(Plan {
                                score,
                                start,
                                end,
                                cond: g,
                                hoisted,
                                sunk,
                                false_pre,
                                is_g_sel,
                                needs_phi,
                            });
                        }
                    }
                }
                seg_start = seg_end + 1;
            }

            let Some(plan) = best else {
                for &i in &self.blocks[b].body {
                    pos_in_b[i as usize] = usize::MAX;
                }
                continue;
            };
            let Plan {
                start,
                end,
                cond: g,
                hoisted,
                sunk,
                false_pre,
                is_g_sel,
                needs_phi,
                ..
            } = plan;
            let span = end - start + 1;

            // Compute which `sunk` instructions are also consumed inside `then_b`
            // (so we keep the original in `then_b` and clone a pure copy in `merge_b`).
            let mut used_in_then = vec![false; span];
            for pos in (start..=end).rev() {
                let off = pos - start;
                if hoisted[off] {
                    continue;
                }
                if !sunk[off] || used_in_then[off] {
                    let id = self.blocks[b].body[pos];
                    if is_g_sel[off] {
                        let (t, _) = as_guarded(self, id, g).unwrap();
                        if let V::Inst(tu) = t {
                            let tp = pos_in_b[tu as usize];
                            if tp != usize::MAX && tp >= start && tp <= end {
                                used_in_then[tp - start] = true;
                            }
                        }
                    } else {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = v {
                                let up = pos_in_b[u as usize];
                                if up != usize::MAX && up >= start && up <= end {
                                    used_in_then[up - start] = true;
                                }
                            }
                        });
                    }
                }
            }

            // Perform the 100% bit-exact CFG split: `b` -> `CondBr(g, then_b, merge_b)`.
            let orig_term = self.blocks[b].term;
            let orig_body = std::mem::take(&mut self.blocks[b].body);
            let then_b = self.new_block();
            let merge_b = self.new_block();

            // Update successor blocks' phi predecessor references: `b -> merge_b`.
            for &succ in successors(orig_term).iter() {
                for &p in &self.blocks[succ].phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (_, from) in inc.iter_mut() {
                            if *from == b {
                                *from = merge_b;
                            }
                        }
                    }
                }
            }

            // Build `b` (`pre_b`): `[..start]` + hoisted pure instructions (+ `false_pre`
            // clones appended during the forward walk below).
            let mut pre_body = Vec::with_capacity(start + span);
            pre_body.extend_from_slice(&orig_body[..start]);
            for (off, &is_h) in hoisted.iter().enumerate() {
                if is_h {
                    pre_body.push(orig_body[start + off]);
                }
            }

            // Build `then_b`, collect `live_outs` (for `merge_b` phis), and collect `sunk`.
            let mut then_repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut false_repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut out_repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut then_body = Vec::with_capacity(span);
            let mut live_outs: Vec<(u32, V, V)> = Vec::new();
            let mut sunk_list: Vec<(u32, bool)> = Vec::new(); // `(orig_id, also_in_then)`

            for (pos, &id) in orig_body.iter().enumerate().take(end + 1).skip(start) {
                let off = pos - start;
                if hoisted[off] {
                    continue;
                }
                if is_g_sel[off] {
                    let (t, f) = as_guarded(self, id, g).unwrap();
                    let t_res = resolve(&then_repl, t);
                    let f_res = match f {
                        Some(fv) => resolve(&false_repl, fv),
                        None => self.bool(false),
                    };
                    then_repl[id as usize] = Some(t_res);
                    false_repl[id as usize] = Some(f_res);
                    if needs_phi[off] {
                        live_outs.push((id, t_res, f_res));
                    }
                    continue;
                }
                // If `false_pre[off]` is needed to materialize the `g == false` arm of a
                // later guarded select, emit a pure clone in `pre_body` using `false_repl`
                // BEFORE `self.insts[id]` is remapped for `then_b`.
                if false_pre[off] {
                    let ty = self.insts[id as usize].ty;
                    let mut f_op = self.insts[id as usize].op.clone();
                    map_operands(&mut f_op, |v| resolve(&false_repl, v));
                    let f_clone_id = self.insts.len() as u32;
                    self.insts.push(super::Inst { ty, op: f_op });
                    false_repl.resize(self.insts.len(), None);
                    false_repl[id as usize] = Some(V::Inst(f_clone_id));
                    out_repl.resize(self.insts.len(), None);
                    then_repl.resize(self.insts.len(), None);
                    pre_body.push(f_clone_id);
                }
                if sunk[off] {
                    let also_then = used_in_then[off];
                    sunk_list.push((id, also_then));
                    if !also_then {
                        continue;
                    }
                }
                // Inside `then_b`: remap operands through `then_repl`.
                // Note: if `sunk && also_then`, keep the original `op` for cloning below
                // by cloning BEFORE rewriting `self.insts[id]`.
                if sunk[off] {
                    let ty = self.insts[id as usize].ty;
                    let orig_op = self.insts[id as usize].op.clone();
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&then_repl, v));
                    then_body.push(id);
                    // Allocate the `merge_b` clone with the un-remapped `orig_op`;
                    // we will remap its operands with `out_repl` after phis are created.
                    let clone_id = self.insts.len() as u32;
                    self.insts.push(super::Inst { ty, op: orig_op });
                    out_repl.resize(self.insts.len(), None);
                    false_repl.resize(self.insts.len(), None);
                    then_repl.resize(self.insts.len(), None);
                    out_repl[id as usize] = Some(V::Inst(clone_id));
                } else {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&then_repl, v));
                    then_body.push(id);
                }
            }
            self.blocks[b].body = pre_body;
            self.blocks[b].term = Some(Term::CondBr(g, then_b, merge_b));
            self.blocks[then_b].body = then_body;
            self.blocks[then_b].term = Some(Term::Br(merge_b));

            // Create `merge_b` phis for every live-out guarded select.
            for &(sel_id, t_res, f_res) in &live_outs {
                let ty = self.insts[sel_id as usize].ty;
                let phi = self.phi(merge_b, ty);
                self.set_phi(phi, vec![(t_res, then_b), (f_res, b)]);
                out_repl.resize(self.insts.len(), None);
                out_repl[sel_id as usize] = Some(phi);
            }

            // Build `merge_b.body`: sunk pure instructions (remapped via `out_repl`) + tail.
            let mut merge_body = Vec::with_capacity(sunk_list.len() + orig_body.len() - end - 1);
            for &(orig_id, also_then) in &sunk_list {
                let target_id = if also_then {
                    match out_repl[orig_id as usize] {
                        Some(V::Inst(cid)) => cid,
                        _ => unreachable!(),
                    }
                } else {
                    orig_id
                };
                map_operands(&mut self.insts[target_id as usize].op, |v| {
                    resolve(&out_repl, v)
                });
                merge_body.push(target_id);
            }
            merge_body.extend_from_slice(&orig_body[end + 1..]);
            self.blocks[merge_b].body = merge_body;
            self.blocks[merge_b].term = orig_term;

            // Rewrite all external uses of live-out selects and cloned sunk insts
            // across every block except `then_b` (and never `merge_b.phis`, which
            // were just constructed from `then_repl`/`false_repl`).
            let n_blocks = self.blocks.len();
            for ob in 0..n_blocks {
                if ob == then_b {
                    continue;
                }
                if ob != merge_b {
                    let phis_len = self.blocks[ob].phis.len();
                    for pi in 0..phis_len {
                        let p = self.blocks[ob].phis[pi];
                        map_operands(&mut self.insts[p as usize].op, |v| resolve(&out_repl, v));
                    }
                }
                let blen = self.blocks[ob].body.len();
                for bi in 0..blen {
                    let id = self.blocks[ob].body[bi];
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&out_repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[ob].term {
                    self.blocks[ob].term = Some(Term::CondBr(resolve(&out_repl, c), t, f));
                }
            }

            // Clear reusable `pos_in_b` entries for `orig_body` and update
            // `reached`, `def_block`, and `ext_use` incrementally for `b`, `then_b`, `merge_b`.
            for &id in &orig_body {
                pos_in_b[id as usize] = usize::MAX;
            }
            reached.resize(self.blocks.len(), true);
            def_block.resize(self.insts.len(), usize::MAX);
            ext_use.resize(self.insts.len(), false);
            for &(sel_id, _, _) in &live_outs {
                if let Some(V::Inst(phi_id)) = out_repl[sel_id as usize] {
                    ext_use[phi_id as usize] = ext_use[sel_id as usize];
                }
            }
            for &(orig_id, also_then) in &sunk_list {
                if also_then && let Some(V::Inst(cid)) = out_repl[orig_id as usize] {
                    ext_use[cid as usize] = ext_use[orig_id as usize];
                }
            }
            for blk_id in [b, then_b, merge_b] {
                for &id in self.blocks[blk_id]
                    .phis
                    .iter()
                    .chain(&self.blocks[blk_id].body)
                {
                    def_block[id as usize] = blk_id;
                }
            }
            for blk_id in [b, then_b, merge_b] {
                for &p in &self.blocks[blk_id].phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        if let V::Inst(u) = v {
                            ext_use[u as usize] = true;
                        }
                    });
                }
                for &id in &self.blocks[blk_id].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v && def_block[u as usize] != blk_id {
                            ext_use[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[blk_id].term {
                    ext_use[c as usize] = true;
                }
            }

            // Re-queue `merge_b` and `b` for additional independent clusters.
            work_blocks.push(merge_b);
            if start >= 12 {
                work_blocks.push(b);
            }
            splits += 1;
            any_changed = true;
        }
        any_changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name == "allocateRayQuery" || name.starts_with("rayQuery_") {
                    u.raytracing_tier_1_1 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn folds_nonzero_or_and_same_operand_float_guards() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_fmax = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let fmax = m.function("dx.op.binary.f32", ty_fmax, Some(Attr::ReadNone), false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let bb = m.new_block();
        let x = m.call(bb, rd_i, vec![]);
        let one = m.i32(1);
        let three = m.i32(3);
        let seven = m.i32(7);
        let nine = m.i32(9);
        let op_fmax = m.i32(35);
        let zero_i = m.i32(0);
        let nz = m.bin(bb, Bin::Or, x, one);
        let masked = m.bin(bb, Bin::And, nz, three);
        let eq0 = m.cmp(bb, pred::EQ, masked, zero_i);
        let sel_i = m.select(bb, eq0, seven, nine);
        m.call(bb, wr_i, vec![sel_i]);

        // Post-CSE `select((bitcast(f) & 0x7fffffff) == 0, f, FMax(f, f))` -> `FMax(f, f)`
        let f = m.call(bb, rd_f, vec![]);
        let zero_f = m.f32(0);
        let f_bits = m.cast(bb, Cast::Bitcast, f, i32_t);
        let mag_mask = m.i32(0x7FFF_FFFF);
        let f_mag = m.bin(bb, Bin::And, f_bits, mag_mask);
        let mag_eq0 = m.cmp(bb, pred::EQ, f_mag, zero_i);
        let fm = m.call(bb, fmax, vec![op_fmax, f, f]);
        let sel_max = m.select(bb, mag_eq0, f, fm);
        m.call(bb, wr_f, vec![sel_max]);

        // Post-CSE `select(f==0, +0.0, f*f)` -> `f*f`
        let f_eq0 = m.cmp(bb, pred::OEQ, f, zero_f);
        let sq = m.bin(bb, Bin::Mul, f, f);
        let sel_sq = m.select(bb, f_eq0, zero_f, sq);
        m.call(bb, wr_f, vec![sel_sq]);
        m.terminate(bb, Term::Ret);

        m.optimise(FOLD | DEAD);
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "all three redundant selects should fold away");
    }

    #[test]
    fn exact_f32_props_fold_safe_legacy_mul_and_keep_unsafe() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_fmax = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let fmax = m.function("dx.op.binary.f32", ty_fmax, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let bb = m.new_block();

        let make_legacy = |m: &mut Module, a: V, b: V| -> V {
            let z = m.f32(0);
            let az = m.cmp(bb, pred::OEQ, a, z);
            let bz = m.cmp(bb, pred::OEQ, b, z);
            let or = m.bin(bb, Bin::Or, az, bz);
            let mul = m.bin(bb, Bin::Mul, a, b);
            m.select(bb, or, z, mul)
        };

        let x = m.call(bb, rd_f, vec![]);
        let y = m.call(bb, rd_f, vec![]);
        let op_abs = m.i32(6);
        let op_sat = m.i32(7);
        let op_fmax = m.i32(35);
        let zero_i = m.i32(0);
        let mag_mask = m.i32(0x7FFF_FFFF);
        let k_neg2 = m.f32((-2.0f32).to_bits());
        let k_pos1 = m.f32(1.0f32.to_bits());
        let k_neg0 = m.f32(0x8000_0000);

        // 1. SAFE: `v_mad_legacy_f32(x, -2.0, 1.0)` — finite non-zero const factor + non-`-0.0` addend -> folds.
        let lm1 = make_legacy(&mut m, x, k_neg2);
        let mad_safe = m.bin(bb, Bin::Add, lm1, k_pos1);
        m.call(bb, wr_f, vec![mad_safe]);

        // 2. SAFE: `saturate(legacy_mul(x, -2.0))` -> folds.
        let lm2 = make_legacy(&mut m, x, k_neg2);
        let sat_safe = m.call(bb, unary, vec![op_sat, lm2]);
        m.call(bb, wr_f, vec![sat_safe]);

        // 3. SAFE: `max_min(abs(x), saturate(y))` — both F_NONNEG -> folds.
        let ax = m.call(bb, unary, vec![op_abs, x]);
        let sy = m.call(bb, unary, vec![op_sat, y]);
        let ia = m.cast(bb, Cast::Bitcast, ax, i32_t);
        let ib = m.cast(bb, Cast::Bitcast, sy, i32_t);
        let or_ab = m.bin(bb, Bin::Or, ia, ib);
        let mag = m.bin(bb, Bin::And, or_ab, mag_mask);
        let eq0 = m.cmp(bb, pred::EQ, mag, zero_i);
        let sign = m.bin(bb, Bin::And, ia, ib);
        let signed_z = m.cast(bb, Cast::Bitcast, sign, f32_t);
        let fm = m.call(bb, fmax, vec![op_fmax, ax, sy]);
        let sel_mm = m.select(bb, eq0, signed_z, fm);
        m.call(bb, wr_f, vec![sel_mm]);

        // 4. UNSAFE (must stay): `legacy_mul(x, -2.0) + (-0.0)` differs at `x = +0.0` (`+0.0` vs `-0.0`).
        let lm_unsafe1 = make_legacy(&mut m, x, k_neg2);
        let mad_unsafe = m.bin(bb, Bin::Add, lm_unsafe1, k_neg0);
        m.call(bb, wr_f, vec![mad_unsafe]);

        // 5. UNSAFE (must stay): `legacy_mul(x, y)` with unknown operands (`0 * Inf` / `0 * NaN`).
        let lm_unsafe2 = make_legacy(&mut m, x, y);
        m.call(bb, wr_f, vec![lm_unsafe2]);

        // 6. Single-use `bitcast(select(c, bitcast(x), bitcast(y)))` -> 1 select, 0 bitcasts;
        //    multi-use `bitcast(select(...))` must NOT duplicate the select.
        let cond = m.cmp(bb, pred::OLT, x, y);
        let bx = m.cast(bb, Cast::Bitcast, x, i32_t);
        let by = m.cast(bb, Cast::Bitcast, y, i32_t);
        let s_one = m.select(bb, cond, bx, by);
        let f_one = m.cast(bb, Cast::Bitcast, s_one, f32_t);
        m.call(bb, wr_f, vec![f_one]);
        let cond2 = m.cmp(bb, pred::OGT, x, y);
        let s_two = m.select(bb, cond2, bx, by);
        let f_two = m.cast(bb, Cast::Bitcast, s_two, f32_t);
        m.call(bb, wr_i, vec![s_two]);
        m.call(bb, wr_f, vec![f_two]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        // Kept: lm_unsafe1, lm_unsafe2, s_one (as f32), s_two (as i32, not duplicated) = 4 selects.
        assert_eq!(selects, 4, "safe legacy_mul/max_min must fold; unsafe & single/multi selects must stay exact");
    }

    #[test]
    fn strip_zero_sign_fmad_cmp_cast_and_known_low_bits() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_tert = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let i1_t = m.int(1);
        let ty_wr_b = m.func_ty(void, vec![i1_t]);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let tert = m.function("dx.op.tertiary.f32", ty_tert, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let wr_b = m.function("wr_b", ty_wr_b, None, false);
        let bb = m.new_block();

        // Check `known_low_bits` on `(dyn << 4) + 8`, `(dyn * 16) | 4`, `dyn & !15`.
        let dyn_i = m.call(bb, rd_i, vec![]);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c16 = m.i32(16);
        let mask16 = m.i32(!15u32);
        let shl4 = m.bin(bb, Bin::Shl, dyn_i, c4);
        let shl4_p8 = m.bin(bb, Bin::Add, shl4, c8);
        let mul16 = m.bin(bb, Bin::Mul, dyn_i, c16);
        let mul16_or4 = m.bin(bb, Bin::Or, mul16, c4);
        let aligned = m.bin(bb, Bin::And, dyn_i, mask16);
        assert_eq!(m.known_low_bits(shl4_p8, 8), (0xF, 8));
        assert_eq!(m.known_low_bits(mul16_or4, 8), (0xF, 4));
        assert_eq!(m.known_low_bits(aligned, 8), (0xF, 0));
        assert_eq!(m.known_low_bits(dyn_i, 8), (0, 0));

        let make_legacy = |m: &mut Module, a: V, b: V| -> V {
            let z = m.f32(0);
            let az = m.cmp(bb, pred::OEQ, a, z);
            let bz = m.cmp(bb, pred::OEQ, b, z);
            let or = m.bin(bb, Bin::Or, az, bz);
            let mul = m.bin(bb, Bin::Mul, a, b);
            m.select(bb, or, z, mul)
        };
        let make_max_min = |m: &mut Module, a: V, b: V| -> V {
            let op_fmax = m.i32(35);
            let zero_i = m.i32(0);
            let mag_mask = m.i32(0x7FFF_FFFF);
            let ia = m.cast(bb, Cast::Bitcast, a, i32_t);
            let ib = m.cast(bb, Cast::Bitcast, b, i32_t);
            let or_ab = m.bin(bb, Bin::Or, ia, ib);
            let mag = m.bin(bb, Bin::And, or_ab, mag_mask);
            let eq0 = m.cmp(bb, pred::EQ, mag, zero_i);
            let sign = m.bin(bb, Bin::And, ia, ib);
            let signed_z = m.cast(bb, Cast::Bitcast, sign, f32_t);
            let fm = m.call(bb, bin, vec![op_fmax, a, b]);
            m.select(bb, eq0, signed_z, fm)
        };

        let x = m.call(bb, rd_f, vec![]);
        let y = m.call(bb, rd_f, vec![]);
        let k_neg2 = m.f32((-2.0f32).to_bits());
        let k_pos1 = m.f32(1.0f32.to_bits());
        let k_neg0 = m.f32(0x8000_0000);
        let op_fmad = m.i32(46);
        let op_cos = m.i32(13);
        let op_exp = m.i32(21);
        let op_sqrt = m.i32(24);
        let op_rsqrt = m.i32(25);
        let op_sat = m.i32(7);
        let op_fmax = m.i32(35);

        // 1. SAFE: `FMad(legacy_mul(x, -2.0), y, 1.0)` -> strips `legacy_mul`.
        let lm1 = make_legacy(&mut m, x, k_neg2);
        let fmad1 = m.call(bb, tert, vec![op_fmad, lm1, y, k_pos1]);
        m.call(bb, wr_f, vec![fmad1]);

        // 2. SAFE: `FMad(x, x, max_min(x, y))` -> `x * x` cannot be `-0.0`, strips `max_min`.
        let mm1 = make_max_min(&mut m, x, y);
        let fmad2 = m.call(bb, tert, vec![op_fmad, x, x, mm1]);
        m.call(bb, wr_f, vec![fmad2]);

        // 3. SAFE: `fcmp olt(max_min(x, y), 1.0)` -> strips `max_min`.
        let mm2 = make_max_min(&mut m, x, y);
        let cmp1 = m.cmp(bb, pred::OLT, mm2, k_pos1);
        m.call(bb, wr_b, vec![cmp1]);

        // 4. SAFE: `fptosi(legacy_mul(x, -2.0))` -> strips `legacy_mul`.
        let lm2 = make_legacy(&mut m, x, k_neg2);
        let i1 = m.cast(bb, Cast::FpToSi, lm2, i32_t);
        m.call(bb, wr_i, vec![i1]);

        // 5. SAFE: `cos(max_min(x, y))` and `FMax(legacy_mul(x, -2.0), 1.0)` -> both strip.
        let mm3 = make_max_min(&mut m, x, y);
        let c_res = m.call(bb, unary, vec![op_cos, mm3]);
        m.call(bb, wr_f, vec![c_res]);
        let lm3 = make_legacy(&mut m, x, k_neg2);
        let fm_res = m.call(bb, bin, vec![op_fmax, lm3, k_pos1]);
        m.call(bb, wr_f, vec![fm_res]);

        // 6. SAFE: `legacy_mul(rsqrt(sat(x)), exp(sat(y)))` -> both `F_NONZERO` -> folds!
        let sx = m.call(bb, unary, vec![op_sat, x]);
        let sy = m.call(bb, unary, vec![op_sat, y]);
        let rsq = m.call(bb, unary, vec![op_rsqrt, sx]);
        let ex = m.call(bb, unary, vec![op_exp, sy]);
        let lm4 = make_legacy(&mut m, rsq, ex);
        m.call(bb, wr_f, vec![lm4]);

        // 7. UNSAFE (must stay): `sqrt(max_min(x, y))` (`sqrt(-0.0) = -0.0`) and `FMad(lm, y, -0.0)`.
        let mm_u = make_max_min(&mut m, x, y);
        let sq_u = m.call(bb, unary, vec![op_sqrt, mm_u]);
        m.call(bb, wr_f, vec![sq_u]);
        let lm_u = make_legacy(&mut m, x, k_neg2);
        let fmad_u = m.call(bb, tert, vec![op_fmad, lm_u, y, k_neg0]);
        m.call(bb, wr_f, vec![fmad_u]);

        // 8. SAFE deep tree: `saturate(max_min(max_min(max_min(x, y), x), y) + 0.0)`
        //    -> backward `zsign` collapses ALL 3 nested `max_min` guards!
        let d1 = make_max_min(&mut m, x, y);
        let d2 = make_max_min(&mut m, d1, x);
        let d3 = make_max_min(&mut m, d2, y);
        let d_add = m.bin(bb, Bin::Add, d3, y);
        let d_sat = m.call(bb, unary, vec![op_sat, d_add]);
        m.call(bb, wr_f, vec![d_sat]);

        // 9. Interaction check: `max_min(x, +0.0) + max_min(y, +0.0)` written directly
        //    to output (`zsign == true`): at most ONE operand may strip (leaving `(-0.0) + (+0.0) = +0.0`),
        //    never BOTH (which would yield `-0.0` at `x = -0.0, y = -0.0`).
        let k_pos0 = m.f32(0);
        let u_a = make_max_min(&mut m, x, k_pos0);
        let u_b = make_max_min(&mut m, y, k_pos0);
        let u_sum = m.bin(bb, Bin::Add, u_a, u_b);
        m.call(bb, wr_f, vec![u_sum]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 3, "sq_u, fmad_u, and at least one side of Add(max_min, max_min) must remain");
    }

    #[test]
    fn promote_float_phis_and_fixpoint_fprops() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let i1_t = m.int(1);
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);

        let entry = m.new_block();
        let then_b = m.new_block();
        let else_b = m.new_block();
        let loop_b = m.new_block();
        let exit = m.new_block();

        let op_sat = m.i32(7);
        let half_bits = m.i32(0.5f32.to_bits());
        let x = m.call(entry, rd_f, vec![]);
        let c0 = m.call(entry, rd_b, vec![]);
        m.terminate(entry, Term::CondBr(c0, then_b, else_b));

        // Diamond producing an `i32` phi of exclusively bitcasted `f32` + const bits,
        // and a mixed int/float `i32` phi (used as integer) that must stay `i32`.
        let s1 = m.call(then_b, unary, vec![op_sat, x]);
        let b1 = m.cast(then_b, Cast::Bitcast, s1, i32_t);
        m.terminate(then_b, Term::Br(loop_b));
        m.terminate(else_b, Term::Br(loop_b));

        let p_flt = m.phi(loop_b, i32_t);
        let p_mix = m.phi(loop_b, i32_t);
        let f_cur = m.cast(loop_b, Cast::Bitcast, p_flt, f32_t);
        // Loop-carried `f32` bitcast phi: stays in [0, 1] (`F_NONNEG | F_FINITE | F_UNIT`),
        // so `saturate(f_cur * f_cur)` collapses completely via greatest-fixpoint `fprops`!
        let f_sq = m.bin(loop_b, Bin::Mul, f_cur, f_cur);
        let b_sq = m.cast(loop_b, Cast::Bitcast, f_sq, i32_t);
        m.set_phi(p_flt, vec![(b1, then_b), (half_bits, else_b), (b_sq, loop_b)]);
        m.set_phi(p_mix, vec![(b1, then_b), (half_bits, else_b), (b_sq, loop_b)]);
        let cont = m.call(loop_b, rd_b, vec![]);
        m.terminate(loop_b, Term::CondBr(cont, loop_b, exit));

        let f_out = m.cast(exit, Cast::Bitcast, p_flt, f32_t);
        let sat_redundant = m.call(exit, unary, vec![op_sat, f_out]);
        m.call(exit, wr_f, vec![sat_redundant]);
        m.call(exit, wr_i, vec![p_mix]);
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let V::Inst(pf) = p_flt else { unreachable!() };
        let V::Inst(pm) = p_mix else { unreachable!() };
        assert_eq!(m.types[m.insts[pf as usize].ty.0 as usize], TypeDef::Float);
        assert_eq!(m.types[m.insts[pm as usize].ty.0 as usize], TypeDef::Int(32));
        // Redundant `saturate` in `exit` must be folded away (proving loop fixpoint `fprops`).
        let V::Func(unary_id) = unary else { unreachable!() };
        let exit_sat = m.blocks[exit].body.iter().any(|&id| {
            matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == unary_id)
        });
        assert!(!exit_sat, "promoted loop f32 phi must preserve [0,1] fixpoint fprops");
        let _ = m.write();
    }

    #[test]
    fn finite_clamp_and_nan_guard_folds() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let i1_t = m.int(1);
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_b = m.func_ty(void, vec![i1_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_b = m.function("wr_b", ty_wr_b, None, false);
        let bb = m.new_block();

        let x = m.call(bb, rd_f, vec![]);
        let (op_fmax, op_fmin, op_sat) = (m.i32(35), m.i32(36), m.i32(7));
        let (k0, k_pos, k1, k10, k_neg2) = (
            m.f32(0.0f32.to_bits()),
            m.f32(0.25f32.to_bits()),
            m.f32(1.0f32.to_bits()),
            m.f32(10.0f32.to_bits()),
            m.f32((-2.0f32).to_bits()),
        );
        let mask_abs = m.i32(0x7FFF_FFFF);
        let inf_bits = m.i32(0x7F80_0000);

        // 1. Positive unit clamp `c = FMin(FMax(x, 0.25), 1.0)` is `F_NONNEG | F_FINITE | F_UNIT`:
        //    - `nan_guard` (`(bitcast(c) & 0x7fffffff) > 0x7f800000`) folds to `false`
        //    - `Saturate(c)`, `FMax(c, +0.0)`, `FMin(c, 1.0)`, `FMax(c, c)` all fold to `c`
        //    - `fcmp uno(c, c)` -> `false`
        let lo = m.call(bb, bin, vec![op_fmax, x, k_pos]);
        let cl = m.call(bb, bin, vec![op_fmin, lo, k1]);
        let cl_bits = m.cast(bb, Cast::Bitcast, cl, i32_t);
        let cl_abs = m.bin(bb, Bin::And, cl_bits, mask_abs);
        let cl_nan = m.cmp(bb, pred::IUGT, cl_abs, inf_bits);
        let cl_guarded = m.select(bb, cl_nan, k0, cl);
        let cl_sat = m.call(bb, unary, vec![op_sat, cl_guarded]);
        let cl_fmax0 = m.call(bb, bin, vec![op_fmax, cl_sat, k0]);
        let cl_fmin1 = m.call(bb, bin, vec![op_fmin, cl_fmax0, k1]);
        let cl_self = m.call(bb, bin, vec![op_fmax, cl_fmin1, cl_fmin1]);
        let cl_uno = m.cmp(bb, pred::UNO, cl_self, cl_self);
        m.call(bb, wr_f, vec![cl_self]);
        m.call(bb, wr_b, vec![cl_uno]);

        // 1b. Bare `[+0.0, 1.0]` clamp can still produce `-0.0` from `FMax(-0.0, +0.0)`,
        //     so its `nan_guard` and `FMin(_, 1.0)` fold, while `Saturate` must stay!
        let lo0 = m.call(bb, bin, vec![op_fmax, x, k0]);
        let cl0 = m.call(bb, bin, vec![op_fmin, lo0, k1]);
        let cl0_sat = m.call(bb, unary, vec![op_sat, cl0]);
        m.call(bb, wr_f, vec![cl0_sat]);

        // 2. Signed clamp `FMax(FMin(x, 10.0), -2.0)` is `F_FINITE | F_BOUNDED` (not `F_NONNEG`):
        //    `nan_guard` folds, so 0 selects remain for it.
        let s_hi = m.call(bb, bin, vec![op_fmin, x, k10]);
        let s_cl = m.call(bb, bin, vec![op_fmax, s_hi, k_neg2]);
        let s_bits = m.cast(bb, Cast::Bitcast, s_cl, i32_t);
        let s_abs = m.bin(bb, Bin::And, s_bits, mask_abs);
        let s_nan = m.cmp(bb, pred::IUGT, s_abs, inf_bits);
        let s_guarded = m.select(bb, s_nan, k0, s_cl);
        m.call(bb, wr_f, vec![s_guarded]);

        // 3. Unclamped `x` may be NaN: its `nan_guard` MUST remain.
        let x_bits = m.cast(bb, Cast::Bitcast, x, i32_t);
        let x_abs = m.bin(bb, Bin::And, x_bits, mask_abs);
        let x_nan = m.cmp(bb, pred::IUGT, x_abs, inf_bits);
        let x_guarded = m.select(bb, x_nan, k0, x);
        m.call(bb, wr_f, vec![x_guarded]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        let V::Func(unary_id) = unary else { unreachable!() };
        let V::Func(bin_id) = bin else { unreachable!() };
        let unary_calls = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == unary_id))
            .count();
        let bin_calls = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == bin_id))
            .count();
        assert_eq!(selects, 1, "only unclamped x's nan_guard select may remain");
        assert_eq!(unary_calls, 1, "[0.25,1] saturate folds; bare [0,1] saturate stays for -0.0");
        assert_eq!(bin_calls, 6, "only the three original FMax/FMin clamp pairs may remain");
        let _ = m.write();
    }

    #[test]
    fn bool_select_xor_condbr_and_sample_zsign() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let i1_t = m.int(1);
        let void = m.void();
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_sample = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_b = m.func_ty(void, vec![i1_t]);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let sample = m.function(
            "dx.op.sampleLevel.f32",
            ty_sample,
            Some(Attr::ReadOnly),
            false,
        );
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_b = m.function("wr_b", ty_wr_b, None, false);

        let entry = m.new_block();
        let b_true = m.new_block();
        let b_false = m.new_block();

        let (yes, no) = (m.bool(true), m.bool(false));
        let c = m.call(entry, rd_b, vec![]);
        let d = m.call(entry, rd_b, vec![]);
        let a = m.call(entry, rd_i, vec![]);
        let b = m.call(entry, rd_i, vec![]);
        let e = m.call(entry, rd_i, vec![]);

        // 1. `select(!c, a, select(c, e, b))` -> flips `!c`, collapses inner select -> `select(c, b, a)`.
        let nc = m.bin(entry, Bin::Xor, c, yes);
        let inner = m.select(entry, c, e, b);
        let outer = m.select(entry, nc, a, inner);
        m.call(entry, wr_i, vec![outer]);

        // 2. `i1` selects: `select(c, false, true)` -> `xor(c, true)`, `select(c, true, d)` -> `or`,
        //    `select(c, d, false)` -> `and`, and `xor(xor(c, true), true)` -> `c`.
        let s_not = m.select(entry, c, no, yes);
        let double_not = m.bin(entry, Bin::Xor, s_not, yes);
        let s_or = m.select(entry, c, yes, d);
        let s_and = m.select(entry, c, d, no);
        m.call(entry, wr_b, vec![double_not]);
        m.call(entry, wr_b, vec![s_or]);
        m.call(entry, wr_b, vec![s_and]);

        // 3. `dx.op.sampleLevel` ignores zero-sign, so `max_min` guard on its UV strips!
        let fx = m.call(entry, rd_f, vec![]);
        let fy = m.call(entry, rd_f, vec![]);
        let ia = m.cast(entry, Cast::Bitcast, fx, i32_t);
        let ib = m.cast(entry, Cast::Bitcast, fy, i32_t);
        let or_ab = m.bin(entry, Bin::Or, ia, ib);
        let mag_mask = m.i32(0x7FFF_FFFF);
        let zero_i = m.i32(0);
        let op_fmax = m.i32(35);
        let op_sample = m.i32(62);
        let mag = m.bin(entry, Bin::And, or_ab, mag_mask);
        let eq0 = m.cmp(entry, pred::EQ, mag, zero_i);
        let sign = m.bin(entry, Bin::And, ia, ib);
        let sz = m.cast(entry, Cast::Bitcast, sign, f32_t);
        let fm = m.call(entry, bin, vec![op_fmax, fx, fy]);
        let mm = m.select(entry, eq0, sz, fm);
        let sampled = m.call(entry, sample, vec![op_sample, mm, fy]);
        m.call(entry, wr_f, vec![sampled]);

        // 4. Single-use `CondBr(!d, b_true, b_false)` flips to `CondBr(d, b_false, b_true)`.
        let nd = m.bin(entry, Bin::Xor, d, yes);
        m.terminate(entry, Term::CondBr(nd, b_true, b_false));
        m.call(b_true, wr_i, vec![a]);
        m.terminate(b_true, Term::Ret);
        m.call(b_false, wr_i, vec![b]);
        m.terminate(b_false, Term::Ret);

        m.optimise(ALL);
        // Only the 1 collapsed `select(c, b, a)` should remain in `entry`.
        let entry_selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(entry_selects, 1, "i1 selects, inner select, and sample max_min must collapse");
        assert!(
            matches!(m.blocks[entry].term, Some(Term::CondBr(c_got, t_got, f_got)) if c_got == d && t_got == b_false && f_got == b_true),
            "single-use negated CondBr must flip"
        );
        let _ = m.write();
    }

    #[test]
    fn non_aliasing_loads_split() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let i8_t = m.int(8);
        let void = m.void();
        let arr_t = m.array(4, i32_t);
        let lds = m.global("lds", arr_t, 3);
        let ty_raw_load = m.func_ty(i32_t, vec![i32_t, i32_t]);
        let ty_raw_store = m.func_ty(void, vec![i32_t, i32_t]);
        let ty_out_store = m.func_ty(void, vec![i32_t, i32_t, i32_t, i8_t, i32_t, i32_t]);
        let ty_wave_all = m.func_ty(i32_t, vec![i32_t, i32_t]);
        let ty_discard = m.func_ty(void, vec![i32_t]);
        let ty_barrier = m.func_ty(void, vec![i32_t, i32_t]);
        let ty_wr = m.func_ty(void, vec![i32_t]);
        let raw_load = m.function(
            "dx.op.rawBufferLoad.i32",
            ty_raw_load,
            Some(Attr::ReadOnly),
            false,
        );
        let raw_store = m.function("dx.op.rawBufferStore.i32", ty_raw_store, None, false);
        let out_store = m.function("dx.op.storeVertexOutput.i32", ty_out_store, None, false);
        let wave_all = m.function("dx.op.waveActiveAllEqual.i32", ty_wave_all, None, false);
        let discard = m.function("dx.op.discard", ty_discard, None, false);
        let barrier = m.function("dx.op.barrier", ty_barrier, None, false);
        let wr = m.function("wr", ty_wr, None, false);

        let bb = m.new_block();
        let (z, one, c8) = (m.i32(0), m.i32(1), m.i8(0));
        let ptr = m.element(bb, lds, z);

        // Global load reused across LDS store and `storeVertexOutput`, invalidated by `rawBufferStore`.
        let g1 = m.call(bb, raw_load, vec![z, z]);
        m.store(bb, ptr, g1);
        m.call(bb, out_store, vec![z, z, z, c8, g1, z]);
        let g2 = m.call(bb, raw_load, vec![z, z]); // deduped with g1!
        m.call(bb, raw_store, vec![z, g2]);
        let g3 = m.call(bb, raw_load, vec![z, z]); // NOT deduped (after rawBufferStore)!

        // LDS load reused across `rawBufferStore`, invalidated by `barrier`.
        let l1 = m.load(bb, ptr);
        m.call(bb, raw_store, vec![one, l1]);
        let l2 = m.load(bb, ptr); // deduped with l1!
        m.call(bb, barrier, vec![z, one]);
        let l3 = m.load(bb, ptr); // NOT deduped (after barrier)!

        // Wave op reused across LDS/global stores, invalidated by `discard`.
        let w1 = m.call(bb, wave_all, vec![z, g3]);
        m.store(bb, ptr, w1);
        let w2 = m.call(bb, wave_all, vec![z, g3]); // deduped with w1!
        m.call(bb, discard, vec![z]);
        let w3 = m.call(bb, wave_all, vec![z, g3]); // NOT deduped (after discard)!

        let s1 = m.bin(bb, Bin::Add, g2, g3);
        let s2 = m.bin(bb, Bin::Add, l2, l3);
        let s3 = m.bin(bb, Bin::Add, w2, w3);
        let s4 = m.bin(bb, Bin::Add, s1, s2);
        let s5 = m.bin(bb, Bin::Add, s4, s3);
        m.call(bb, wr, vec![s5]);
        m.terminate(bb, Term::Ret);

        m.optimise(LOADS | DEAD);
        let count = |pred_fn: &dyn Fn(&Op) -> bool| {
            m.blocks[bb]
                .body
                .iter()
                .filter(|&&id| pred_fn(&m.insts[id as usize].op))
                .count()
        };
        let V::Func(raw_load_id) = raw_load else { unreachable!() };
        let V::Func(wave_all_id) = wave_all else { unreachable!() };
        assert_eq!(count(&|op| matches!(op, Op::Call(f, _) if *f == raw_load_id)), 2);
        assert_eq!(count(&|op| matches!(op, Op::Load(_))), 2);
        assert_eq!(count(&|op| matches!(op, Op::Call(f, _) if *f == wave_all_id)), 2);
        let _ = m.write();
    }

    #[test]
    fn saturate_and_fabs_never_leak_neg_zero_across_max_min_strip() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let bb = m.new_block();

        let (op_abs, op_sat, op_cos, op_fmax) = (m.i32(6), m.i32(7), m.i32(13), m.i32(35));
        let k0 = m.f32(0.0f32.to_bits());
        let zero_i = m.i32(0);
        let mag_mask = m.i32(0x7FFF_FFFF);
        let raw = m.call(bb, rd_f, vec![]);
        // `a_unit = cos(raw)` is `F_FINITE | F_BOUNDED | F_UNIT` (can be negative or `-0.0`
        // if we negate `sat(raw)`). Use `a_unit = -0.0 - saturate(raw)` so `a_unit` is
        // `F_FINITE | F_BOUNDED | F_UNIT` and takes `-0.0` when `raw <= 0.0`!
        let sat_raw = m.call(bb, unary, vec![op_sat, raw]);
        let k_neg0 = m.f32(0x8000_0000);
        let a_unit = m.bin(bb, Bin::Sub, k_neg0, sat_raw);

        let make_max_min = |m: &mut Module, a: V, b: V| -> V {
            let ia = m.cast(bb, Cast::Bitcast, a, i32_t);
            let ib = m.cast(bb, Cast::Bitcast, b, i32_t);
            let or_ab = m.bin(bb, Bin::Or, ia, ib);
            let mag = m.bin(bb, Bin::And, or_ab, mag_mask);
            let eq0 = m.cmp(bb, pred::EQ, mag, zero_i);
            let sign = m.bin(bb, Bin::And, ia, ib);
            let sz = m.cast(bb, Cast::Bitcast, sign, f32_t);
            let fm = m.call(bb, bin, vec![op_fmax, a, b]);
            m.select(bb, eq0, sz, fm)
        };

        // 1. `bitcast(Saturate(max_min(true, a_unit, +0.0)))` (`zsign` true on `Saturate`):
        //    `max_min` strips to bare `FMax(a_unit, +0.0)`, so `Saturate` MUST stay to clamp
        //    `-0.0 -> +0.0`!
        let mm1 = make_max_min(&mut m, a_unit, k0);
        let s1 = m.call(bb, unary, vec![op_sat, mm1]);
        let b1 = m.cast(bb, Cast::Bitcast, s1, i32_t);
        m.call(bb, wr_i, vec![b1]);

        // 2. `bitcast(FAbs(max_min(true, a_unit, +0.0)))` (`zsign` true on `FAbs`):
        //    `max_min` strips to bare `FMax(a_unit, +0.0)`, so `FAbs` MUST stay!
        let mm2 = make_max_min(&mut m, a_unit, k0);
        let a2 = m.call(bb, unary, vec![op_abs, mm2]);
        let b2 = m.cast(bb, Cast::Bitcast, a2, i32_t);
        m.call(bb, wr_i, vec![b2]);

        // 3. `cos(Saturate(max_min(true, a_unit, +0.0)))` (`zsign` false on `Saturate`):
        //    both `max_min` AND `Saturate` safely collapse, leaving only `cos(FMax(a_unit, +0.0))`!
        let mm3 = make_max_min(&mut m, a_unit, k0);
        let s3 = m.call(bb, unary, vec![op_sat, mm3]);
        let c3 = m.call(bb, unary, vec![op_cos, s3]);
        m.call(bb, wr_f, vec![c3]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);

        let V::Func(unary_id) = unary else { unreachable!() };
        let count_unary = |code: u64| {
            m.blocks[bb]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&m.insts[id as usize].op, Op::Call(f, args)
                        if *f == unary_id && m.int_k(args[0]) == Some((32, code)))
                })
                .count()
        };
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "all three max_min guards strip under Saturate/FAbs");
        // `sat_raw` + `s1` remain (2); `s3` folds away because `cos` ignores zero-sign!
        assert_eq!(count_unary(7), 2, "zsign-sensitive Saturate must remain; zsign-dead one folds");
        assert_eq!(count_unary(6), 1, "zsign-sensitive FAbs must remain after max_min strips");
        let _ = m.write();
    }

    #[test]
    fn promote_float_selects_and_i32_select_fprops() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let i1_t = m.int(1);
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);

        let entry = m.new_block();
        let loop_b = m.new_block();
        let exit = m.new_block();
        let x = m.call(entry, rd_f, vec![]);
        let c = m.call(entry, rd_b, vec![]);
        let (op_sat, op_fmax, op_fmin) = (m.i32(7), m.i32(35), m.i32(36));
        let k_q = m.f32(0.25f32.to_bits());
        let k_1 = m.f32(1.0f32.to_bits());
        let k_half = m.i32(0.5f32.to_bits());
        let lo = m.call(entry, bin, vec![op_fmax, x, k_q]);
        let cl = m.call(entry, bin, vec![op_fmin, lo, k_1]);
        let cl_i = m.cast(entry, Cast::Bitcast, cl, i32_t);

        // 1. Multi-use float-only `i32` select feeding a loop `i32` phi:
        //    joint fixed-point must promote BOTH select and phi to `f32`.
        let sel_flt = m.select(entry, c, cl_i, k_half);
        // 2. Mixed-use `i32` select (used as raw `i32` AND `bitcast(_, f32)`):
        //    must stay `i32`, while `i32_as_f32_prop` still folds `saturate(bitcast(sel_mix))`!
        let sel_mix = m.select(entry, c, cl_i, k_half);
        m.terminate(entry, Term::Br(loop_b));

        let phi_f = m.phi(loop_b, i32_t);
        let f_cur = m.cast(loop_b, Cast::Bitcast, phi_f, f32_t);
        let f_sq = m.bin(loop_b, Bin::Mul, f_cur, f_cur);
        let b_sq = m.cast(loop_b, Cast::Bitcast, f_sq, i32_t);
        m.set_phi(phi_f, vec![(sel_flt, entry), (b_sq, loop_b)]);
        let cont = m.call(loop_b, rd_b, vec![]);
        m.terminate(loop_b, Term::CondBr(cont, loop_b, exit));

        let f_from_sel = m.cast(exit, Cast::Bitcast, sel_flt, f32_t);
        let f_from_phi = m.cast(exit, Cast::Bitcast, phi_f, f32_t);
        let f_from_mix = m.cast(exit, Cast::Bitcast, sel_mix, f32_t);
        let sat_mix = m.call(exit, unary, vec![op_sat, f_from_mix]);
        let sum = m.bin(exit, Bin::Add, f_from_sel, f_from_phi);
        m.call(exit, wr_f, vec![sum]);
        m.call(exit, wr_f, vec![sat_mix]);
        m.call(exit, wr_i, vec![sel_mix]);
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let V::Inst(sf) = sel_flt else { unreachable!() };
        let V::Inst(sm) = sel_mix else { unreachable!() };
        let V::Inst(pf) = phi_f else { unreachable!() };
        assert_eq!(m.types[m.insts[sf as usize].ty.0 as usize], TypeDef::Float);
        assert_eq!(m.types[m.insts[pf as usize].ty.0 as usize], TypeDef::Float);
        assert_eq!(m.types[m.insts[sm as usize].ty.0 as usize], TypeDef::Int(32));
        let V::Func(unary_id) = unary else { unreachable!() };
        let any_sat = m.blocks[exit].body.iter().any(|&id| {
            matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == unary_id)
        });
        assert!(!any_sat, "i32_as_f32_prop must fold Saturate on bitcast(mixed i32 select)");
        let _ = m.write();
    }

    #[test]
    fn legacy_mul_one_finite_exact_folds() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_unary = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let unary = m.function("dx.op.unary.f32", ty_unary, Some(Attr::ReadNone), false);
        let bin = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let bb = m.new_block();

        let x = m.call(bb, rd_f, vec![]);
        let y = m.call(bb, rd_f, vec![]);
        let (op_cos, op_fmax, op_fmin) = (m.i32(13), m.i32(35), m.i32(36));
        let (k0, k_neg1, k_pos1) = (
            m.f32(0.0f32.to_bits()),
            m.f32((-1.0f32).to_bits()),
            m.f32(1.0f32.to_bits()),
        );
        // `fin_a` is finite in `[-1.0, 1.0]` (`F_FINITE`, NOT nonneg).
        let lo_a = m.call(bb, bin, vec![op_fmax, x, k_neg1]);
        let fin_a = m.call(bb, bin, vec![op_fmin, lo_a, k_pos1]);

        let make_legacy = |m: &mut Module, a: V, b: V| {
            let za = m.cmp(bb, pred::OEQ, a, k0);
            let zb = m.cmp(bb, pred::OEQ, b, k0);
            let z = m.bin(bb, Bin::Or, za, zb);
            let prod = m.bin(bb, Bin::Mul, a, b);
            m.select(bb, z, k0, prod)
        };

        // 1. `zsign`-dead (`cos`): `fin_a` is `F_FINITE`, `y` unknown -> `or(fin_a==0, y==0)` drops `y==0` arm!
        let lm_dead = make_legacy(&mut m, fin_a, y);
        let c1 = m.call(bb, unary, vec![op_cos, lm_dead]);
        m.call(bb, wr_f, vec![c1]);

        // 2. `zsign`-live (`wr_f` directly): `fin_a` can be negative (`-0.0`), so `or(fin_a==0, y==0)` MUST stay!
        let lm_live = make_legacy(&mut m, fin_a, y);
        m.call(bb, wr_f, vec![lm_live]);

        // 3. Single-arm `select(y == 0, +0.0, fin_a * y)` under `cos` (`zsign`-dead):
        //    because `fin_a` is `F_FINITE`, `y == 0` guard folds completely to `fin_a * y`!
        let zy = m.cmp(bb, pred::OEQ, y, k0);
        let prod3 = m.bin(bb, Bin::Mul, fin_a, y);
        let lm_single = m.select(bb, zy, k0, prod3);
        let c3 = m.call(bb, unary, vec![op_cos, lm_single]);
        m.call(bb, wr_f, vec![c3]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);

        let ors = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        let selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(ors, 1, "zsign-dead 1-finite legacy_mul must drop redundant y==0 Or; zsign-live keeps it");
        assert_eq!(selects, 2, "single-arm 1-finite legacy_mul under zsign-dead must collapse completely");
        let _ = m.write();
    }

    #[test]
    fn hoist_handles_licm_bounded_and_no_sibling_hoist() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let i1_t = m.int(1);
        let void = m.void();
        let i8_t = m.int(8);
        let p_i8 = m.ptr_in(i8_t, 0);
        let handle_t = m.named_struct("dx.types.Handle", vec![p_i8]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32_t, i32_t]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_bin = m.func_ty(i32_t, vec![i32_t, i32_t, i32_t]);
        let ty_hdl = m.func_ty(handle_t, vec![i32_t, i32_t, i1_t]);
        let ty_ann = m.func_ty(handle_t, vec![i32_t, handle_t, props_t]);
        let ty_use = m.func_ty(void, vec![handle_t]);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let bin_i = m.function("dx.op.binary.i32", ty_bin, Some(Attr::ReadNone), false);
        let mk_hdl = m.function("dx.op.createHandleFromHeap", ty_hdl, Some(Attr::ReadNone), false);
        let ann = m.function("dx.op.annotateHandle", ty_ann, Some(Attr::ReadNone), false);
        let use_h = m.function("use_h", ty_use, None, false);

        let entry = m.new_block();
        let then_b = m.new_block();
        let else_b = m.new_block();
        let loop_b = m.new_block();
        let exit = m.new_block();

        let idx = m.call(entry, rd_i, vec![]);
        let cond = m.call(entry, rd_b, vec![]);
        let (op_umin, op_hdl, op_ann) = (m.i32(40), m.i32(218), m.i32(216));
        let limit = m.i32(999_999);
        let no = m.bool(false);
        let (p0, p1) = (m.i32(11), m.i32(0));
        let props = m.aggregate(props_t, &[p0, p1]);
        m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        // Sibling branches: must NOT hoist across sibling branches into `entry`
        // (prevents VGPR occupancy cliffs when 20-40 handles stay live across entry).
        let c1 = m.call(then_b, bin_i, vec![op_umin, idx, limit]);
        let h1 = m.call(then_b, mk_hdl, vec![op_hdl, c1, no]);
        let a1 = m.call(then_b, ann, vec![op_ann, h1, props]);
        m.call(then_b, use_h, vec![a1]);
        let k7 = m.i32(7);
        let h_only = m.call(then_b, mk_hdl, vec![op_hdl, k7, no]);
        m.call(then_b, use_h, vec![h_only]);
        m.terminate(then_b, Term::Br(loop_b));

        let c2 = m.call(else_b, bin_i, vec![op_umin, idx, limit]);
        let h2 = m.call(else_b, mk_hdl, vec![op_hdl, c2, no]);
        let a2 = m.call(else_b, ann, vec![op_ann, h2, props]);
        m.call(else_b, use_h, vec![a2]);
        m.terminate(else_b, Term::Br(loop_b));

        // 6 distinct loop-invariant handles inside `loop_b`: only the first 4 hoist
        // to `entry` (occupancy cap = 4 per preheader), leaving 2 in `loop_b`.
        for slot in 9..15u32 {
            let ks = m.i32(slot);
            let hl = m.call(loop_b, mk_hdl, vec![op_hdl, ks, no]);
            let al = m.call(loop_b, ann, vec![op_ann, hl, props]);
            m.call(loop_b, use_h, vec![al]);
        }
        let cont = m.call(loop_b, rd_b, vec![]);
        m.terminate(loop_b, Term::CondBr(cont, loop_b, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let V::Func(hdl_id) = mk_hdl else { unreachable!() };
        let count_hdl = |blk: usize| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == hdl_id))
                .count()
        };
        assert_eq!(count_hdl(entry), 4, "at most 4 loop-invariant handles hoist into entry");
        assert_eq!(count_hdl(loop_b), 2, "handles past preheader cap stay in loop_b");
        assert_eq!(count_hdl(then_b), 2, "sibling-branch handles stay local in then_b");
        assert_eq!(count_hdl(else_b), 1, "sibling-branch handle stays local in else_b");
        let _ = m.write();
    }

    #[test]
    fn coalesce_raw_buffer_loads_wrap_safe_and_alias_safe() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let i8_t = m.int(8);
        let f32_t = m.float();
        let void = m.void();
        let p_i8 = m.ptr_in(i8_t, 0);
        let handle_t = m.named_struct("dx.types.Handle", vec![p_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32_t, f32_t, f32_t, f32_t, i32_t]);
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_h = m.func_ty(handle_t, vec![]);
        let ty_load = m.func_ty(res_ret, vec![i32_t, handle_t, i32_t, i32_t, i8_t, i32_t]);
        let ty_store = m.func_ty(void, vec![i32_t, handle_t, i32_t, i32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_h = m.function("rd_h", ty_rd_h, None, false);
        let raw_load = m.function("dx.op.rawBufferLoad.f32", ty_load, Some(Attr::ReadOnly), false);
        let raw_store = m.function("dx.op.rawBufferStore.f32", ty_store, None, false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let lds_ty = m.array(4, i32_t);
        let lds = m.global("lds", lds_ty, 3);

        let bb = m.new_block();
        let h = m.call(bb, rd_h, vec![]);
        let raw_idx = m.call(bb, rd_i, vec![]);
        let (op_load, op_store) = (m.i32(139), m.i32(140));
        let (undef, mask1, align4) = (m.undef(i32_t), m.int_const(i8_t, 1), m.i32(4));
        let (k0, k4, k8, k12) = (m.i32(0), m.i32(4), m.i32(8), m.i32(12));

        // 1. 16-byte aligned base `(raw_idx << 4)` + 0/+4/+8/+12 with an unrelated LDS store
        //    in between: wrap-free & non-aliasing -> coalesces 4 scalar loads into 1 (`mask = 15`)!
        let base16 = m.bin(bb, Bin::Shl, raw_idx, k4);
        let l0 = m.call(bb, raw_load, vec![op_load, h, base16, undef, mask1, align4]);
        let p_lds = m.element(bb, lds, k0);
        m.store(bb, p_lds, raw_idx);
        let a4 = m.bin(bb, Bin::Add, base16, k4);
        let a8 = m.bin(bb, Bin::Add, base16, k8);
        let a12 = m.bin(bb, Bin::Add, base16, k12);
        let l1 = m.call(bb, raw_load, vec![op_load, h, a4, undef, mask1, align4]);
        let l2 = m.call(bb, raw_load, vec![op_load, h, a8, undef, mask1, align4]);
        let l3 = m.call(bb, raw_load, vec![op_load, h, a12, undef, mask1, align4]);
        let (e0, e1, e2, e3) = (
            m.extract(bb, l0, 0),
            m.extract(bb, l1, 0),
            m.extract(bb, l2, 0),
            m.extract(bb, l3, 0),
        );
        let s01 = m.bin(bb, Bin::Add, e0, e1);
        let s23 = m.bin(bb, Bin::Add, e2, e3);
        let s_all = m.bin(bb, Bin::Add, s01, s23);
        m.call(bb, wr_f, vec![s_all]);

        // 2. Unaligned `raw_idx` and `raw_idx + 4` can wrap at `raw_idx = 0xFFFF_FFFC` -> MUST NOT coalesce!
        let u0 = m.call(bb, raw_load, vec![op_load, h, raw_idx, undef, mask1, align4]);
        let u_addr = m.bin(bb, Bin::Add, raw_idx, k4);
        let u1 = m.call(bb, raw_load, vec![op_load, h, u_addr, undef, mask1, align4]);
        let ue0 = m.extract(bb, u0, 0);
        let ue1 = m.extract(bb, u1, 0);
        let u_sum = m.bin(bb, Bin::Add, ue0, ue1);
        m.call(bb, wr_f, vec![u_sum]);

        // 3. Intervening `rawBufferStore` aliases global memory -> MUST NOT coalesce across it!
        let b0 = m.call(bb, raw_load, vec![op_load, h, k0, undef, mask1, align4]);
        m.call(bb, raw_store, vec![op_store, h, k4, undef, s_all]);
        let b1 = m.call(bb, raw_load, vec![op_load, h, k4, undef, mask1, align4]);
        let be0 = m.extract(bb, b0, 0);
        let be1 = m.extract(bb, b1, 0);
        let b_sum = m.bin(bb, Bin::Add, be0, be1);
        m.call(bb, wr_f, vec![b_sum]);

        // 4. Two contiguous 16-byte-aligned scalar loads separated by >24 ALU insts
        //    (`MAX_COALESCE_SPAN = 24`) -> MUST NOT coalesce across the long live range!
        let k16 = m.i32(16);
        let k20 = m.i32(20);
        let far_a0 = m.bin(bb, Bin::Add, base16, k16);
        let f0 = m.call(bb, raw_load, vec![op_load, h, far_a0, undef, mask1, align4]);
        let mut pad = raw_idx;
        for step in 1..=26u32 {
            let ks = m.i32(step);
            pad = m.bin(bb, Bin::Xor, pad, ks);
        }
        let far_a1 = m.bin(bb, Bin::Add, base16, k20);
        let f1 = m.call(bb, raw_load, vec![op_load, h, far_a1, undef, mask1, align4]);
        let fe0 = m.extract(bb, f0, 0);
        let fe1 = m.extract(bb, f1, 0);
        let pad_f = m.cast(bb, Cast::Bitcast, pad, f32_t);
        let f_sum = m.bin(bb, Bin::Add, fe0, fe1);
        let f_out = m.bin(bb, Bin::Add, f_sum, pad_f);
        m.call(bb, wr_f, vec![f_out]);

        m.terminate(bb, Term::Ret);
        m.optimise(LOADS | DEAD);

        let V::Func(load_id) = raw_load else { unreachable!() };
        let loads: Vec<u64> = m.blocks[bb]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if *f == load_id => m.int_k(args[4]).map(|(_, k)| k),
                _ => None,
            })
            .collect();
        // 1 coalesced vec4 (mask=15) + 2 unaligned (mask=1,1) + 2 separated by rawBufferStore (mask=1,1)
        // + 2 separated by >24 ALU span (mask=1,1).
        assert_eq!(loads, vec![15, 1, 1, 1, 1, 1, 1]);
        let _ = m.write();
    }

    #[test]
    fn known_bits_umin_clamp_cmp_select_and_f16_folds() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let i1_t = m.int(1);
        let f32_t = m.float();
        let void = m.void();
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_bin_i = m.func_ty(i32_t, vec![i32_t, i32_t, i32_t]);
        let ty_unary_i = m.func_ty(i32_t, vec![i32_t, i32_t]);
        let ty_f32_f16 = m.func_ty(i32_t, vec![i32_t, f32_t]);
        let ty_f16_f32 = m.func_ty(f32_t, vec![i32_t, i32_t]);
        let ty_unary_f = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin_f = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let ty_wr_b = m.func_ty(void, vec![i1_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);

        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let bin_i = m.function("dx.op.binary.i32", ty_bin_i, Some(Attr::ReadNone), false);
        let unary_bits_i = m.function("dx.op.unaryBits.i32", ty_unary_i, Some(Attr::ReadNone), false);
        let unary_i = m.function("dx.op.unary.i32", ty_unary_i, Some(Attr::ReadNone), false);
        let f32_to_f16 = m.function("dx.op.legacyF32ToF16", ty_f32_f16, Some(Attr::ReadNone), false);
        let f16_to_f32 = m.function("dx.op.legacyF16ToF32", ty_f16_f32, Some(Attr::ReadNone), false);
        let unary_f = m.function("dx.op.unary.f32", ty_unary_f, Some(Attr::ReadNone), false);
        let bin_f = m.function("dx.op.binary.f32", ty_bin_f, Some(Attr::ReadNone), false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);
        let wr_b = m.function("wr_b", ty_wr_b, None, false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);

        let bb = m.new_block();
        let idx = m.call(bb, rd_i, vec![]);
        let cond = m.call(bb, rd_b, vec![]);
        let rf = m.call(bb, rd_f, vec![]);
        let (k0, k1, k2, k3, k4, k5, k7, k8, k9, k16) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(7),
            m.i32(8),
            m.i32(9),
            m.i32(16),
        );
        let (k50, k100, k_3f, k_ff, k_ffff, k_3fff, k_7fff, k_lim) = (
            m.i32(50),
            m.i32(100),
            m.i32(0x3F),
            m.i32(0xFF),
            m.i32(0xFFFF),
            m.i32(0x3FFF),
            m.i32(0x7FFF),
            m.i32(999_999),
        );
        let (k_imin, k_imax) = (m.i32(i32::MIN as u32), m.i32(i32::MAX as u32));
        let (op_imax, op_imin, op_umax, op_umin) = (m.i32(37), m.i32(38), m.i32(39), m.i32(40));
        let (op_bfrev, op_cntbits) = (m.i32(30), m.i32(31));
        let (op_f32_f16, op_f16_f32, op_fabs, op_sat, op_sqrt) = (
            m.i32(130),
            m.i32(131),
            m.i32(6),
            m.i32(7),
            m.i32(24),
        );
        let (op_fmax, op_fmin) = (m.i32(35), m.i32(36));
        let k_f0 = m.f32(0.0f32.to_bits());
        let k_f1 = m.f32(1.0f32.to_bits());
        let k_f_2p59 = m.f32(0x5D00_0000);
        let k_f_2p29 = m.f32(0x4E00_0000);
        let k_i_4e10 = m.i32(0x4E10_0000);
        let k_i_5d00_1 = m.i32(0x5D00_0001);
        let k_i_4780_1 = m.i32(0x4780_0001);

        // 1. Known-bits `Bin` & `Cmp` folds:
        //    - `((idx << 4) >> 2) & 3` -> 0
        //    - `(((idx << 3) >> 2) & 3) == 1` -> false
        //    - `legacyF32ToF16(rf) & 0xFFFF` -> `legacyF32ToF16(rf)`
        //    - `(idx >> 16) & 0xFFFF` -> `idx >> 16`
        //    - `(idx & 0xFF) >> 8` -> 0
        let shl4 = m.bin(bb, Bin::Shl, idx, k4);
        let shr4_2 = m.bin(bb, Bin::LShr, shl4, k2);
        let aligned_lane = m.bin(bb, Bin::And, shr4_2, k3);
        let w_aligned = m.call(bb, wr_i, vec![aligned_lane]);

        let shl3 = m.bin(bb, Bin::Shl, idx, k3);
        let shr3_2 = m.bin(bb, Bin::LShr, shl3, k2);
        let even_lane = m.bin(bb, Bin::And, shr3_2, k3);
        let odd_cmp = m.cmp(bb, pred::EQ, even_lane, k1);
        let w_odd = m.call(bb, wr_b, vec![odd_cmp]);

        let h16 = m.call(bb, f32_to_f16, vec![op_f32_f16, rf]);
        let h16_masked = m.bin(bb, Bin::And, h16, k_ffff);
        let w_h16 = m.call(bb, wr_i, vec![h16_masked]);

        let hi16 = m.bin(bb, Bin::LShr, idx, k16);
        let hi16_masked = m.bin(bb, Bin::And, hi16, k_ffff);
        let w_hi16 = m.call(bb, wr_i, vec![hi16_masked]);

        let lo8 = m.bin(bb, Bin::And, idx, k_ff);
        let zero_hi = m.bin(bb, Bin::LShr, lo8, k8);
        let w_zero_hi = m.call(bb, wr_i, vec![zero_hi]);

        // 2. `dx.op.binary.i32` (`UMin`/`UMax`/`IMin`/`IMax`) folds:
        //    - `UMin(idx & 0xFFFF, 999_999)` -> `idx & 0xFFFF`
        //    - `UMin((idx & 0xFF) + 16, 999_999)` -> `(idx & 0xFF) + 16`
        //    - `UMin(idx, 999_999)` -> KEPT (unbounded!)
        //    - `UMax(idx | 100, 50)` -> `idx | 100`
        //    - `IMin(idx, i32::MAX)` -> `idx`
        //    - `IMax(idx, i32::MIN)` -> `idx`
        let idx16 = m.bin(bb, Bin::And, idx, k_ffff);
        let clmp1 = m.call(bb, bin_i, vec![op_umin, idx16, k_lim]);
        let w_clmp1 = m.call(bb, wr_i, vec![clmp1]);

        let lo8_plus = m.bin(bb, Bin::Add, lo8, k16);
        let clmp2 = m.call(bb, bin_i, vec![op_umin, lo8_plus, k_lim]);
        let w_clmp2 = m.call(bb, wr_i, vec![clmp2]);

        let clmp_kept = m.call(bb, bin_i, vec![op_umin, idx, k_lim]);
        let w_clmp_kept = m.call(bb, wr_i, vec![clmp_kept]);

        let ge100 = m.bin(bb, Bin::Or, idx, k100);
        let umax_fold = m.call(bb, bin_i, vec![op_umax, ge100, k50]);
        let w_umax = m.call(bb, wr_i, vec![umax_fold]);

        let imin_fold = m.call(bb, bin_i, vec![op_imin, idx, k_imax]);
        let w_imin = m.call(bb, wr_i, vec![imin_fold]);

        let imax_fold = m.call(bb, bin_i, vec![op_imax, idx, k_imin]);
        let w_imax = m.call(bb, wr_i, vec![imax_fold]);

        // 3. `Cmp(p, select(c, k1, k2), k3)` & `Cmp(EQ/NE, zext(i1), k)` folds:
        let sel_59 = m.select(bb, cond, k5, k9);
        let cmp_sel_c = m.cmp(bb, pred::NE, sel_59, k9);
        let cmp_sel_f = m.cmp(bb, pred::EQ, sel_59, k7);
        let w_sel_c = m.call(bb, wr_b, vec![cmp_sel_c]);
        let w_sel_f = m.call(bb, wr_b, vec![cmp_sel_f]);

        let z_c = m.cast(bb, Cast::ZExt, cond, i32_t);
        let cmp_z_c = m.cmp(bb, pred::NE, z_c, k0);
        let cmp_z_f = m.cmp(bb, pred::EQ, z_c, k2);
        let w_z_c = m.call(bb, wr_b, vec![cmp_z_c]);
        let w_z_f = m.call(bb, wr_b, vec![cmp_z_f]);

        // 4. `dx.op.legacyF16ToF32` exact non-NaN constant fold (NaN stays unfolded!):
        let (k_h1, k_hsub, k_hnan) = (m.i32(0x3C00), m.i32(0x0001), m.i32(0x7E00));
        let hf_1 = m.call(bb, f16_to_f32, vec![op_f16_f32, k_h1]);
        let hf_sub = m.call(bb, f16_to_f32, vec![op_f16_f32, k_hsub]);
        let hf_nan = m.call(bb, f16_to_f32, vec![op_f16_f32, k_hnan]);
        let w_hf1 = m.call(bb, wr_f, vec![hf_1]);
        let w_hfsub = m.call(bb, wr_f, vec![hf_sub]);
        let w_hfnan = m.call(bb, wr_f, vec![hf_nan]);

        // 5. 4-tier `fprops` hierarchy:
        //    - 4-stage `Saturate` sum `(((s0 + s1) + s2) + s3)` stays `F_FINITE | F_NONNEG`
        //      and folds `legacy_mul(sum4, sum4)` -> `sum4 * sum4`.
        //    - `legacyF16ToF32(idx & 0x3FFF)` gets `F_NONNEG | F_FINITE | F_SMALL`
        //      and folds `legacy_mul(hf_fin, hf_fin)` -> `hf_fin * hf_fin`.
        //    - Unbounded `legacy_mul(rf, rf)` MUST keep its zero-guard select!
        let make_legacy = |m: &mut Module, a: V, b: V| {
            let za = m.cmp(bb, pred::OEQ, a, k_f0);
            let zb = m.cmp(bb, pred::OEQ, b, k_f0);
            let z = m.bin(bb, Bin::Or, za, zb);
            let prod = m.bin(bb, Bin::Mul, a, b);
            m.select(bb, z, k_f0, prod)
        };
        let s0 = m.call(bb, unary_f, vec![op_sat, rf]);
        let rf2 = m.call(bb, rd_f, vec![]);
        let s1 = m.call(bb, unary_f, vec![op_sat, rf2]);
        let sum2 = m.bin(bb, Bin::Add, s0, s1);
        let sum3 = m.bin(bb, Bin::Add, sum2, s0);
        let sum4 = m.bin(bb, Bin::Add, sum3, s1);
        let lm_sum4 = make_legacy(&mut m, sum4, sum4);
        m.call(bb, wr_f, vec![lm_sum4]);

        let fin_half_bits = m.bin(bb, Bin::And, idx, k_3fff);
        let hf_fin = m.call(bb, f16_to_f32, vec![op_f16_f32, fin_half_bits]);
        let lm_hf = make_legacy(&mut m, hf_fin, hf_fin);
        m.call(bb, wr_f, vec![lm_hf]);

        let lm_raw = make_legacy(&mut m, rf, rf2);
        m.call(bb, wr_f, vec![lm_raw]);

        // 6. Soundness regressions:
        //    - `sqrt(F_BOUNDED)` (`<= 2^29.5`) MUST NOT be promoted to `F_MEDIUM` (`<= 2^29`),
        //      so `bitcast(sqrt(clamp(rf, 0, 2^59))) > 0x4E10_0000` stays live;
        //      `sqrt(F_MEDIUM)` (`<= 2^14.5 <= 2^16`) DOES fold `> 0x4780_0000` to `false`.
        //    - `legacyF16ToF32(idx & 0x7FFF)` can be NaN (`0x7E00`), so `FAbs` MUST stay;
        //      `legacyF16ToF32(idx & 0x3FFF)` is guaranteed finite non-neg, so `FAbs` folds!
        //    - `dx.op.unaryBits.i32` opcode 31 (`Countbits`, `0..=32`) folds `& 0x3F` & `UMin(..., 999_999)`;
        //      `dx.op.unary.i32` opcode 30 (`Bfrev`) is full 32-bit and keeps `UMin(..., 999_999)`.
        let cl_lo = m.call(bb, bin_f, vec![op_fmax, rf, k_f1]);
        let cl_59 = m.call(bb, bin_f, vec![op_fmin, cl_lo, k_f_2p59]);
        let sq_59 = m.call(bb, unary_f, vec![op_sqrt, cl_59]);
        let sq_59_i = m.cast(bb, Cast::Bitcast, sq_59, i32_t);
        let cmp_sq_59 = m.cmp(bb, pred::IUGT, sq_59_i, k_i_4e10);
        let w_sq_59 = m.call(bb, wr_b, vec![cmp_sq_59]);
        let cmp_sq_59_hi = m.cmp(bb, pred::IUGT, sq_59_i, k_i_5d00_1);
        let w_sq_59_hi = m.call(bb, wr_b, vec![cmp_sq_59_hi]);

        let cl_29 = m.call(bb, bin_f, vec![op_fmin, cl_lo, k_f_2p29]);
        let sq_29 = m.call(bb, unary_f, vec![op_sqrt, cl_29]);
        let sq_29_i = m.cast(bb, Cast::Bitcast, sq_29, i32_t);
        let cmp_sq_29 = m.cmp(bb, pred::IUGT, sq_29_i, k_i_4780_1);
        let w_sq_29 = m.call(bb, wr_b, vec![cmp_sq_29]);

        let maybe_nan_h = m.bin(bb, Bin::And, idx, k_7fff);
        let hf_maybe_nan = m.call(bb, f16_to_f32, vec![op_f16_f32, maybe_nan_h]);
        let fabs_maybe_nan = m.call(bb, unary_f, vec![op_fabs, hf_maybe_nan]);
        let w_fabs_nan = m.call(bb, wr_f, vec![fabs_maybe_nan]);
        let fabs_fin_hf = m.call(bb, unary_f, vec![op_fabs, hf_fin]);
        let w_fabs_fin = m.call(bb, wr_f, vec![fabs_fin_hf]);

        let cnt = m.call(bb, unary_bits_i, vec![op_cntbits, idx]);
        let cnt_mask = m.bin(bb, Bin::And, cnt, k_3f);
        let cnt_clmp = m.call(bb, bin_i, vec![op_umin, cnt_mask, k_lim]);
        let w_cnt = m.call(bb, wr_i, vec![cnt_clmp]);

        let bfr = m.call(bb, unary_i, vec![op_bfrev, idx]);
        let bfr_clmp = m.call(bb, bin_i, vec![op_umin, bfr, k_lim]);
        let w_bfr = m.call(bb, wr_i, vec![bfr_clmp]);

        m.terminate(bb, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);

        let arg0 = |call_v: V| -> V {
            let V::Inst(id) = call_v else { unreachable!() };
            let Op::Call(_, args) = &m.insts[id as usize].op else { unreachable!() };
            args[0]
        };

        assert_eq!(m.int_k(arg0(w_aligned)), Some((32, 0)), "((idx<<4)>>2)&3 must fold to 0");
        assert_eq!(m.int_k(arg0(w_odd)), Some((1, 0)), "(((idx<<3)>>2)&3)==1 must fold to false");
        assert_eq!(arg0(w_h16), h16, "legacyF32ToF16(x) & 0xFFFF must drop redundant mask");
        assert_eq!(arg0(w_hi16), hi16, "(idx >> 16) & 0xFFFF must drop redundant mask");
        assert_eq!(m.int_k(arg0(w_zero_hi)), Some((32, 0)), "(idx & 0xFF) >> 8 must fold to 0");

        assert_eq!(arg0(w_clmp1), idx16, "UMin(idx & 0xFFFF, 999999) must fold away");
        assert_eq!(arg0(w_clmp2), lo8_plus, "UMin((idx & 0xFF) + 16, 999999) must fold away");
        assert_eq!(arg0(w_clmp_kept), clmp_kept, "unbounded UMin(idx, 999999) must stay");
        assert_eq!(arg0(w_umax), ge100, "UMax(idx | 100, 50) must fold away");
        assert_eq!(arg0(w_imin), idx, "IMin(idx, i32::MAX) must fold away");
        assert_eq!(arg0(w_imax), idx, "IMax(idx, i32::MIN) must fold away");

        assert_eq!(arg0(w_sel_c), cond, "Cmp(NE, select(c, 5, 9), 9) must fold to c");
        assert_eq!(m.int_k(arg0(w_sel_f)), Some((1, 0)), "Cmp(EQ, select(c, 5, 9), 7) must fold to false");
        assert_eq!(arg0(w_z_c), cond, "Cmp(NE, zext(c), 0) must fold to c");
        assert_eq!(m.int_k(arg0(w_z_f)), Some((1, 0)), "Cmp(EQ, zext(c), 2) must fold to false");

        assert_eq!(m.float_k(arg0(w_hf1)), Some(1.0f32.to_bits()), "f16 0x3C00 must fold to 1.0f32");
        assert_eq!(
            m.float_k(arg0(w_hfsub)),
            Some((2.0f32.powi(-24)).to_bits()),
            "f16 0x0001 subnormal must fold exactly to 2^-24"
        );
        assert_eq!(arg0(w_hfnan), hf_nan, "f16 0x7E00 NaN must NOT be constant-folded");

        assert_eq!(
            arg0(w_sq_59),
            cmp_sq_59,
            "sqrt(F_BOUNDED <= 2^59) can exceed 2^29 (0x4E10_0000); cmp must NOT fold"
        );
        assert_eq!(
            m.int_k(arg0(w_sq_59_hi)),
            Some((1, 0)),
            "sqrt(F_BOUNDED <= 2^59) is still <= 2^59 (0x5D00_0000); cmp > 0x5D00_0001 must fold to false"
        );
        assert_eq!(
            m.int_k(arg0(w_sq_29)),
            Some((1, 0)),
            "sqrt(F_MEDIUM <= 2^29) is <= 2^16 (0x4780_0000); cmp > 0x4780_0001 must fold to false"
        );
        assert_eq!(
            arg0(w_fabs_nan),
            fabs_maybe_nan,
            "FAbs on legacyF16ToF32(idx & 0x7FFF) must stay (NaN sign bit is not guaranteed 0)"
        );
        assert_eq!(
            arg0(w_fabs_fin),
            hf_fin,
            "FAbs on finite non-neg legacyF16ToF32(idx & 0x3FFF) must fold away"
        );
        assert_eq!(
            arg0(w_cnt),
            cnt,
            "dx.op.unaryBits.i32 Countbits(31) must drop & 0x3F and UMin(..., 999999)"
        );
        assert_eq!(
            arg0(w_bfr),
            bfr_clmp,
            "dx.op.unary.i32 Bfrev(30) is full 32-bit and must keep UMin(..., 999999)"
        );

        // Only the unbounded `lm_raw` keeps its `Select`; both `lm_sum4` and `lm_hf` collapse!
        let remaining_selects = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(remaining_selects, 1, "4-stage Saturate sum and non-NaN f16 legacy_mul must collapse");

        let V::Func(bin_i_id) = bin_i else { unreachable!() };
        let remaining_bin_i = m.blocks[bb]
            .body
            .iter()
            .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == bin_i_id))
            .count();
        assert_eq!(remaining_bin_i, 2, "only unbounded UMin(idx, 999999) and UMin(Bfrev, 999999) remain");
        let _ = m.write();
    }

    #[test]
    fn rebranch_guarded_clusters_skips_reads_sinks_and_respects_barriers() {
        let mut m = Module::default();
        let i32_t = m.int(32);
        let f32_t = m.float();
        let i1_t = m.int(1);
        let void = m.void();
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_rd_b = m.func_ty(i1_t, vec![]);
        let ty_samp = m.func_ty(i32_t, vec![i32_t, i32_t]);
        let ty_bar = m.func_ty(void, vec![i32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);
        let ty_wr_i = m.func_ty(void, vec![i32_t]);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let rd_b = m.function("rd_b", ty_rd_b, None, false);
        let sample_lvl = m.function("dx.op.sampleLevel.f32", ty_samp, Some(Attr::ReadOnly), false);
        let barrier = m.function("dx.op.barrier", ty_bar, Some(Attr::NoDuplicate), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);
        let wr_i = m.function("wr_i", ty_wr_i, None, false);

        // Block 0: guarded cluster with 4 `sampleLevel` reads + 8 guarded selects + an escaping
        // `bitcast(select(g, ..))` (must sink to `merge_b`!) + a second select whose `f` arm is
        // `bitcast(prev_sel)` (handled via zero-cost bitcast `false_pre`).
        let b0 = m.new_block();
        let b_bar = m.new_block();
        let b_alu = m.new_block();
        let g = m.call(b0, rd_b, vec![]);
        let old0 = m.call(b0, rd_i, vec![]);
        let old1 = m.call(b0, rd_i, vec![]);
        let (k1, k2, k3, k4) = (m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b0, sample_lvl, vec![k1, old0]);
        let r1 = m.call(b0, sample_lvl, vec![k2, old1]);
        let r2 = m.call(b0, sample_lvl, vec![k3, old0]);
        let r3 = m.call(b0, sample_lvl, vec![k4, old1]);
        let t0 = m.bin(b0, Bin::Add, r0, r2);
        let s0 = m.select(b0, g, t0, old0);
        let bc0 = m.cast(b0, Cast::Bitcast, s0, f32_t); // escapes & feeds `f` arm of `s1` AND `t` arm of `s_t`!
        let old_f = m.cast(b0, Cast::Bitcast, old1, f32_t);
        let t1_raw = m.bin(b0, Bin::Add, r1, r3);
        let t1 = m.cast(b0, Cast::Bitcast, t1_raw, f32_t);
        let s1 = m.select(b0, g, t1, bc0);
        // `bc0` is `sunk && also_then` (escapes past `end` AND feeds `s_t`'s `t` arm!):
        // `merge_b`'s phi for `s_t` must keep `(bc0, then_b)` from `then_b`, NEVER its `merge_b` clone!
        let s_t = m.select(b0, g, bc0, old_f);
        let t2 = m.bin(b0, Bin::Xor, r0, r1);
        let s2 = m.select(b0, g, t2, old1);
        let t3 = m.bin(b0, Bin::Add, s2, k3);
        let s3 = m.select(b0, g, t3, old1);
        let t4 = m.bin(b0, Bin::Add, s3, k1);
        let s4 = m.select(b0, g, t4, old1);
        let t5 = m.bin(b0, Bin::Add, s4, k2);
        let s5 = m.select(b0, g, t5, old1);
        let t6 = m.bin(b0, Bin::Add, s5, k3);
        let s6 = m.select(b0, g, t6, old1);
        let t7 = m.bin(b0, Bin::Add, s6, k4);
        let s7 = m.select(b0, g, t7, old1);
        m.call(b0, wr_f, vec![bc0]);
        m.call(b0, wr_f, vec![s1]);
        m.call(b0, wr_f, vec![s_t]);
        m.call(b0, wr_i, vec![s7]);
        m.terminate(b0, Term::Br(b_bar));

        // Block 1: barrier in the middle of guarded selects -> MUST NOT wrap the barrier!
        let g2 = m.call(b_bar, rd_b, vec![]);
        let x0 = m.call(b_bar, sample_lvl, vec![k1, old0]);
        let gs0 = m.select(b_bar, g2, x0, old0);
        m.call(b_bar, barrier, vec![k1]);
        let x1 = m.call(b_bar, sample_lvl, vec![k2, gs0]);
        let gs1 = m.select(b_bar, g2, x1, gs0);
        m.call(b_bar, wr_i, vec![gs1]);
        m.terminate(b_bar, Term::Br(b_alu));

        // Block 2: pure-ALU guarded cluster (20 selects, 0 memory reads) -> MUST NOT split!
        let g3 = m.call(b_alu, rd_b, vec![]);
        let mut acc = old0;
        for _ in 0..20 {
            let n1 = m.bin(b_alu, Bin::Add, acc, k1);
            let n2 = m.bin(b_alu, Bin::Xor, n1, k2);
            let n3 = m.bin(b_alu, Bin::Add, n2, k3);
            acc = m.select(b_alu, g3, n3, acc);
        }
        m.call(b_alu, wr_i, vec![acc]);
        m.terminate(b_alu, Term::Ret);

        let before_blocks = m.blocks.len();
        assert!(m.rebranch_guarded_clusters(), "sampleLevel guarded cluster must split");
        assert_eq!(m.blocks.len(), before_blocks + 2, "only b0 splits; b_bar with barrier stays intact");
        let Some(Term::CondBr(c, then_b, merge_b)) = m.blocks[b0].term else {
            panic!("b0 must branch on guard g");
        };
        assert_eq!(c, g, "b0 must branch on guard g");
        // Verify strict SSA dominance on every `merge_b` phi (including `s_t` whose `t` arm
        // was the `sunk && also_then` instruction `bc0`): every incoming `(V::Inst(u), pred)`
        // must be defined in a block dominating `pred` (never in `merge_b.body`!).
        let tree = m.dominator_tree();
        let mut def_blk = vec![usize::MAX; m.insts.len()];
        for (bi, blk) in m.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                def_blk[id as usize] = bi;
            }
        }
        assert!(!m.blocks[merge_b].phis.is_empty());
        for &p in &m.blocks[merge_b].phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else { unreachable!() };
            for &(val, pred) in inc {
                if let V::Inst(u) = val {
                    let db = def_blk[u as usize];
                    assert!(
                        db != usize::MAX && tree.dominates(db, pred),
                        "phi {p} incoming {u} (defined in block {db}) must dominate pred {pred} (then_b={then_b}, merge_b={merge_b})"
                    );
                }
            }
        }
        // Barrier must remain in `b_bar` (never moved inside a conditional `then_b`).
        let V::Func(bar_id) = barrier else { unreachable!() };
        assert!(
            m.blocks[b_bar]
                .body
                .iter()
                .any(|&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if *f == bar_id)),
            "barrier must stay in b_bar"
        );
        m.optimise(FOLD | REUSE | DEAD);
        let _ = m.write();
    }

    #[test]
    fn wave4_f32_min_pos_rsqrt_log_exp_sdiv_and_fmad_sq_props() {
        let mut m = Module::default();
        let f32_t = m.float();
        let i32_t = m.int(32);
        let void = m.void();
        let ty_rd_f = m.func_ty(f32_t, vec![]);
        let ty_rd_i = m.func_ty(i32_t, vec![]);
        let ty_un_f = m.func_ty(f32_t, vec![i32_t, f32_t]);
        let ty_bin_f = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t]);
        let ty_ter_f = m.func_ty(f32_t, vec![i32_t, f32_t, f32_t, f32_t]);
        let ty_wr_f = m.func_ty(void, vec![f32_t]);

        let rd_f = m.function("rd_f", ty_rd_f, None, false);
        let rd_i = m.function("rd_i", ty_rd_i, None, false);
        let un_f = m.function("dx.op.unary.f32", ty_un_f, Some(Attr::ReadNone), false);
        let bin_f = m.function("dx.op.binary.f32", ty_bin_f, Some(Attr::ReadNone), false);
        let ter_f = m.function("dx.op.tertiary.f32", ty_ter_f, Some(Attr::ReadNone), false);
        let wr_f = m.function("wr_f", ty_wr_f, None, false);

        let b0 = m.new_block();
        let x = m.call(b0, rd_f, vec![]);
        let y = m.call(b0, rd_f, vec![]);
        let raw_i = m.call(b0, rd_i, vec![]);

        let (op_sat, op_exp, op_log, op_rsqrt) = (m.i32(7), m.i32(21), m.i32(23), m.i32(25));
        let (op_fmax, op_fmad) = (m.i32(35), m.i32(46));
        let k_one = m.f32(1.0_f32.to_bits());
        let k_nzero = m.f32(0x8000_0000);
        let k_eps = m.f32(1e-6_f32.to_bits());
        let k_tiny = m.f32(1e-25_f32.to_bits());
        let k_100 = m.f32(100.0_f32.to_bits());
        let k_big = m.f32(1e15_f32.to_bits());

        // Signed bounded/small inputs via `sat(x) - sat(y)` (in `[-1, 1]`, `F_SMALL | F_MEDIUM | F_BOUNDED | F_FINITE`).
        let sx = m.call(b0, un_f, vec![op_sat, x]);
        let sy = m.call(b0, un_f, vec![op_sat, y]);
        let signed_small = m.bin(b0, Bin::Sub, sx, sy);

        // 1. `FMad(signed_small, signed_small, 1e-6)` -> `F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO` and `>= 1e-6`.
        let dot_eps = m.call(b0, ter_f, vec![op_fmad, signed_small, signed_small, k_eps]);
        let rsq_safe = m.call(b0, un_f, vec![op_rsqrt, dot_eps]);

        // 2. `log2(FMax(sat(x), 1e-6))` -> `F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL`.
        let clamped_pos = m.call(b0, bin_f, vec![op_fmax, sx, k_eps]);
        let log_safe = m.call(b0, un_f, vec![op_log, clamped_pos]);

        // 3. `exp2(-sat(x))` -> `F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_UNIT`.
        let neg_sx = m.bin(b0, Bin::Sub, k_nzero, sx);
        let exp_neg_safe = m.call(b0, un_f, vec![op_exp, neg_sx]);

        // 4. `1.0 / FMax(sat(x), 1e-6)` -> `F_FINITE | F_NONNEG | F_STRICT_NONNEG | F_NONZERO | F_MEDIUM`.
        let rcp_safe = m.bin(b0, Bin::SDiv, k_one, clamped_pos);

        // 5. NEGATIVE: `rsqrt(sat(x))` can divide by 0 (+Inf) -> must NOT be `F_FINITE`!
        let rsq_zero_unsafe = m.call(b0, un_f, vec![op_rsqrt, sx]);

        // 6. NEGATIVE: `rsqrt(bitcast(raw_i | 1))` has `F_NONZERO` via subnormal bit ->
        //    under GPU FTZ subnormal flushes to 0 -> must NOT be `F_FINITE`!
        let one_i = m.i32(1);
        let mask_fin = m.i32(0x3FFF_FFFF);
        let sub_i = m.bin(b0, Bin::And, raw_i, mask_fin);
        let sub_nz = m.bin(b0, Bin::Or, sub_i, one_i);
        let sub_f = m.cast(b0, Cast::Bitcast, sub_nz, f32_t);
        let rsq_subnormal_unsafe = m.call(b0, un_f, vec![op_rsqrt, sub_f]);

        // 7. NEGATIVE: `log2(sat(x))` can be `-Inf` -> must NOT be `F_FINITE`!
        let log_zero_unsafe = m.call(b0, un_f, vec![op_log, sx]);

        // 8. NEGATIVE: `exp2(-raw_f)` can be `+Inf` (for raw_f = -1000) -> must NOT be `F_FINITE`!
        let neg_raw = m.bin(b0, Bin::Sub, k_nzero, x);
        let exp_neg_unsafe = m.call(b0, un_f, vec![op_exp, neg_raw]);

        // 9. NEGATIVE: `F_BOUNDED / 1e-25` (`1e15 / 1e-25 = 1e40 = +Inf`!) -> must NOT be `F_FINITE`!
        let big_bounded = m.bin(b0, Bin::Mul, sx, k_big);
        let div_overflow_unsafe = m.bin(b0, Bin::SDiv, big_bounded, k_tiny);

        // 10. POSITIVE: `100.0 / (sat(x) + 1e-6)` (`F_SMALL / >=1e-6`) -> `F_FINITE | F_BOUNDED`!
        let add_eps = m.bin(b0, Bin::Add, sx, k_eps);
        let div_small_safe = m.bin(b0, Bin::SDiv, k_100, add_eps);

        for v in [
            dot_eps,
            rsq_safe,
            log_safe,
            exp_neg_safe,
            rcp_safe,
            rsq_zero_unsafe,
            rsq_subnormal_unsafe,
            log_zero_unsafe,
            exp_neg_unsafe,
            div_overflow_unsafe,
            div_small_safe,
        ] {
            m.call(b0, wr_f, vec![v]);
        }
        m.terminate(b0, Term::Ret);

        let tree = m.dominator_tree();
        let repl = vec![None; m.insts.len()];
        let fprops = m.compute_f32_props(&tree.order, &repl);
        let prop = |v: V| m.f32_prop(v, &fprops);

        assert_eq!(
            prop(dot_eps) & (F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO),
            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO,
            "FMad(x, x, 1e-6) must be strictly positive finite"
        );
        assert_eq!(
            prop(rsq_safe)
                & (F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM | F_SMALL),
            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM | F_SMALL,
            "rsqrt(FMad(x, x, 1e-6)) must be finite small positive"
        );
        assert_eq!(
            prop(log_safe) & (F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL),
            F_FINITE | F_BOUNDED | F_MEDIUM | F_SMALL,
            "log2(FMax(sat(x), 1e-6)) must be finite small"
        );
        assert_eq!(
            prop(exp_neg_safe) & (F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_UNIT),
            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_UNIT,
            "exp2(-sat(x)) must be in [0, 1] finite nonneg"
        );
        assert_eq!(
            prop(exp_neg_safe) & F_NONZERO,
            0,
            "exp2(-nonneg) can underflow to +0.0 for large x, must not claim F_NONZERO"
        );
        assert_eq!(
            prop(rcp_safe)
                & (F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM),
            F_NONNEG | F_STRICT_NONNEG | F_FINITE | F_NONZERO | F_BOUNDED | F_MEDIUM,
            "1.0 / FMax(sat(x), 1e-6) must be finite medium positive"
        );
        assert_eq!(
            prop(div_small_safe) & (F_FINITE | F_BOUNDED),
            F_FINITE | F_BOUNDED,
            "100.0 / (sat(x) + 1e-6) must be finite bounded"
        );

        // Negative soundness assertions:
        assert_eq!(prop(rsq_zero_unsafe) & F_FINITE, 0, "rsqrt(sat(x)) can be +Inf");
        assert_eq!(
            prop(rsq_subnormal_unsafe) & F_FINITE,
            0,
            "rsqrt(subnormal) can flush to +Inf under GPU FTZ"
        );
        assert_eq!(prop(log_zero_unsafe) & F_FINITE, 0, "log2(sat(x)) can be -Inf");
        assert_eq!(prop(exp_neg_unsafe) & F_FINITE, 0, "exp2(-raw_f) can be +Inf");
        assert_eq!(
            prop(div_overflow_unsafe) & F_FINITE,
            0,
            "F_BOUNDED / 1e-25 can overflow to +Inf"
        );
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }
}
