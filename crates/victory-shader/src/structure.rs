//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// Pixel shader entry EXEC: this lane is a covered (non-helper) pixel.
    Live,
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// this value is a dword of.
    Opaque(Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// Cached negation per node (`Bool(u32::MAX)` when not yet computed).
    neg: Vec<Bool>,
    unique: Map<(u32, Bool, Bool), Bool>,
    /// Bounded direct-mapped computed table for [`Self::ite`].
    /// Empty slots have `slot.0 == Bool::FALSE` (which `ite` handles before probing).
    memo: Vec<(Bool, Bool, Bool, Bool)>,
    memo_writes: usize,
    /// Bounded direct-mapped computed table for [`Self::implies`].
    /// `0` = empty, `1` = false, `2` = true.
    implies_cache: Vec<(Bool, Bool, u8)>,
    implies_writes: usize,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

#[inline]
fn hash_triple(f: Bool, g: Bool, h: Bool) -> usize {
    let mut x = u64::from(f.0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= u64::from(g.0).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= u64::from(h.0).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 32)) as usize
}

#[inline]
fn hash_pair(a: Bool, b: Bool) -> usize {
    let mut x = u64::from(a.0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= u64::from(b.0).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x ^ (x >> 32)) as usize
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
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

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Maximum entries in [`Bools::memo`] (65,536 * 16 B = 1 MiB, L2/L3-resident).
const MAX_MEMO: usize = 1 << 16;
/// Maximum entries in [`Bools::implies_cache`] (16,384 * 12 B = 192 KiB).
const MAX_IMPLIES_CACHE: usize = 1 << 14;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies, and the case splits it took to find
/// that out of each.
#[derive(Debug, Default)]
pub struct Meets {
    none: Map<Box<[u32]>, usize>,
}

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            neg: vec![Bool::TRUE, Bool::FALSE],
            unique: Map::default(),
            memo: Vec::new(),
            memo_writes: 0,
            implies_cache: Vec::new(),
            implies_writes: 0,
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push((TERMINAL, Bool::FALSE, Bool::FALSE));
        self.nodes.push((TERMINAL, Bool::TRUE, Bool::TRUE));
        self.neg.clear();
        self.neg.push(Bool::TRUE);
        self.neg.push(Bool::FALSE);
        self.unique.clear();
        self.memo
            .fill((Bool::FALSE, Bool::FALSE, Bool::FALSE, Bool::FALSE));
        self.memo_writes = 0;
        self.implies_cache.fill((Bool::FALSE, Bool::FALSE, 0));
        self.implies_writes = 0;
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        self.vars(b)
            .into_iter()
            .map(|v| self.atoms[v as usize])
            .collect()
    }

    fn vars(&self, b: Bool) -> Vec<u32> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return Vec::new();
        }
        if lo.0 <= Bool::TRUE.0 && hi.0 <= Bool::TRUE.0 {
            return vec![v];
        }
        let mut seen: Map<Bool, ()> = Map::default();
        let mut vars = Vec::new();
        let mut stack = vec![b];
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || seen.insert(b, ()).is_some() {
                continue;
            }
            vars.push(v);
            if lo.0 > Bool::TRUE.0 {
                stack.push(lo);
            }
            if hi.0 > Bool::TRUE.0 {
                stack.push(hi);
            }
        }
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        if let Some(&b) = self.unique.get(&(v, lo, hi)) {
            return b;
        }
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        self.neg.push(Bool(u32::MAX));
        self.unique.insert((v, lo, hi), b);
        b
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn memo_insert(&mut self, f: Bool, g: Bool, h: Bool, r: Bool) {
        if self.memo.is_empty() {
            self.memo
                .resize(256, (Bool::FALSE, Bool::FALSE, Bool::FALSE, Bool::FALSE));
        } else if self.memo_writes >= self.memo.len() && self.memo.len() < MAX_MEMO {
            let new_len = (self.memo.len() * 2).min(MAX_MEMO);
            let mut next = vec![(Bool::FALSE, Bool::FALSE, Bool::FALSE, Bool::FALSE); new_len];
            let mask = new_len - 1;
            for &(mf, mg, mh, mr) in &self.memo {
                if mf != Bool::FALSE {
                    next[hash_triple(mf, mg, mh) & mask] = (mf, mg, mh, mr);
                }
            }
            self.memo = next;
            self.memo_writes = 0;
        }
        let mask = self.memo.len() - 1;
        self.memo[hash_triple(f, g, h) & mask] = (f, g, h, r);
        self.memo_writes += 1;
    }

    fn implies_cache_insert(&mut self, a: Bool, b: Bool, r: bool) {
        if self.implies_cache.is_empty() {
            self.implies_cache.resize(128, (Bool::FALSE, Bool::FALSE, 0));
        } else if self.implies_writes >= self.implies_cache.len()
            && self.implies_cache.len() < MAX_IMPLIES_CACHE
        {
            let new_len = (self.implies_cache.len() * 2).min(MAX_IMPLIES_CACHE);
            let mut next = vec![(Bool::FALSE, Bool::FALSE, 0); new_len];
            let mask = new_len - 1;
            for &(ea, eb, er) in &self.implies_cache {
                if er != 0 {
                    next[hash_pair(ea, eb) & mask] = (ea, eb, er);
                }
            }
            self.implies_cache = next;
            self.implies_writes = 0;
        }
        let mask = self.implies_cache.len() - 1;
        self.implies_cache[hash_pair(a, b) & mask] = (a, b, if r { 2 } else { 1 });
        self.implies_writes += 1;
    }

    fn ite(&mut self, mut f: Bool, mut g: Bool, mut h: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if g == f {
            g = Bool::TRUE;
        }
        if h == f {
            h = Bool::FALSE;
        }
        if g == h {
            return g;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        if (g, h) == (Bool::FALSE, Bool::TRUE) {
            return self.not(f);
        }
        // Canonicalize commutative `and(f, g)` and `or(f, h)` so symmetric calls share slots.
        if h == Bool::FALSE && f.0 > g.0 {
            std::mem::swap(&mut f, &mut g);
        } else if g == Bool::TRUE && f.0 > h.0 {
            std::mem::swap(&mut f, &mut h);
        }
        if !self.memo.is_empty() {
            let idx = hash_triple(f, g, h) & (self.memo.len() - 1);
            let (mf, mg, mh, mr) = self.memo[idx];
            if mf == f && mg == g && mh == h {
                return mr;
            }
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        if self.overflow {
            return Bool::FALSE;
        }
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            self.memo_insert(f, g, h, r);
        }
        r
    }

    fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    fn not(&mut self, a: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let cached = self.neg[a.0 as usize];
        if cached.0 != u32::MAX {
            return cached;
        }
        let (v, lo, hi) = self.nodes[a.0 as usize];
        let nlo = self.not(lo);
        let nhi = self.not(hi);
        if self.overflow {
            return Bool::FALSE;
        }
        let r = self.mk(v, nlo, nhi);
        if !self.overflow {
            self.neg[a.0 as usize] = r;
            self.neg[r.0 as usize] = a;
        }
        r
    }

    fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. The answer is the one
    /// `meet` gives.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// Exact O(|BDD|) ROBDD satisfiability check: returns `true` iff
    /// `(root == want)` is satisfiable when every `(atom, val)` in `fixed` is
    /// held to `val`.
    ///
    /// Unlike [`Self::meet_seen`] (which emulates an un-memoized tree search
    /// and can exhaust `MAX_MEET` on deep BDDs with many upstream diamonds),
    /// memoizing per BDD node visits each node at most once.
    pub fn sat_under_atoms(
        &self,
        root: Bool,
        want: bool,
        fixed: &HashMap<Atom, bool>,
    ) -> bool {
        if root == Bool::FALSE {
            return !want;
        }
        if root == Bool::TRUE {
            return want;
        }
        let mut fixed_vars: Map<u32, bool> = Map::default();
        let mut max_v = 0u32;
        for (&atom, &val) in fixed {
            if let Some(&v) = self.ids.get(&atom) {
                fixed_vars.insert(v, val);
                max_v = max_v.max(v);
            }
        }
        if fixed_vars.is_empty() {
            // Canonical ROBDD: every non-terminal node is both satisfiable and falsifiable.
            return true;
        }
        fn go(
            bools: &Bools,
            b: Bool,
            want: bool,
            fixed_vars: &Map<u32, bool>,
            max_v: u32,
            memo: &mut Map<Bool, bool>,
        ) -> bool {
            if b == Bool::FALSE {
                return !want;
            }
            if b == Bool::TRUE {
                return want;
            }
            let (v, lo, hi) = bools.nodes[b.0 as usize];
            if v > max_v {
                // No remaining fixed variable appears below `b`; non-terminal ROBDD
                // nodes reach both `FALSE` and `TRUE`.
                return true;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let r = if let Some(&val) = fixed_vars.get(&v) {
                go(bools, if val { hi } else { lo }, want, fixed_vars, max_v, memo)
            } else {
                go(bools, lo, want, fixed_vars, max_v, memo)
                    || go(bools, hi, want, fixed_vars, max_v, memo)
            };
            memo.insert(b, r);
            r
        }
        let mut memo = Map::default();
        go(self, root, want, &fixed_vars, max_v, &mut memo)
    }

    /// Exact O(|BDD|) ROBDD check: returns `true` iff every lane satisfying `b`
    /// must also have `atom == expected` (vacuously `true` when `b == Bool::FALSE`).
    pub fn implies_atom(&self, b: Bool, atom: Atom, expected: bool) -> bool {
        if b == Bool::FALSE {
            return true;
        }
        if b == Bool::TRUE {
            return false;
        }
        let Some(&target_v) = self.ids.get(&atom) else {
            return false;
        };
        let mut memo = Map::default();
        self.implies_var(b, target_v, expected, &mut memo)
    }

    fn implies_var(
        &self,
        b: Bool,
        target_v: u32,
        expected: bool,
        memo: &mut Map<Bool, bool>,
    ) -> bool {
        if b == Bool::FALSE {
            return true;
        }
        if b == Bool::TRUE {
            return false;
        }
        fn sat_forbidden(
            bools: &Bools,
            b: Bool,
            target_v: u32,
            forbid_val: bool,
            memo: &mut Map<Bool, bool>,
        ) -> bool {
            if b == Bool::FALSE {
                return false;
            }
            if b == Bool::TRUE {
                return true;
            }
            let (v, lo, hi) = bools.nodes[b.0 as usize];
            if v > target_v {
                return true;
            }
            if v == target_v {
                return (if forbid_val { hi } else { lo }) != Bool::FALSE;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let r = sat_forbidden(bools, lo, target_v, forbid_val, memo)
                || sat_forbidden(bools, hi, target_v, forbid_val, memo);
            memo.insert(b, r);
            r
        }
        memo.clear();
        !sat_forbidden(self, b, target_v, !expected, memo)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    /// The search of [`Self::meet`] for the conditions `work[at..]` (a node
    /// doubled, plus one where it must hold), which it takes off `work`.
    ///
    /// The search is a case split on the top variable, and the cofactors of
    /// a few large functions come down to the same conditions over and over
    /// (a block's reach under a mask and under its negation share most of
    /// their nodes), so splitting each anew is exponential where the
    /// distinct conditions are few. `seen` keeps the conditions that no lane
    /// satisfies with the case splits it took to find that out: meeting
    /// them again takes those splits off the budget at once. A search
    /// therefore gives up exactly where one that split everything anew
    /// would (nothing below such conditions ends it early, so it either
    /// makes all those splits or runs out among them), and gives the same
    /// answer.
    fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        if let Some(&splits) = seen.none.get(&work[at..]) {
            let within = splits <= *budget;
            *budget = budget.saturating_sub(splits);
            work.truncate(at);
            return !within;
        }
        let before = *budget;
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.none.len() < MAX_MEETS {
            seen.none.insert(work[at..end].into(), before - *budget);
        }
        work.truncate(at);
        found
    }

    /// Read-only ROBDD implication check (`a => b`, i.e. `a & !b == FALSE`).
    /// Allocates zero BDD nodes and short-circuits on the first counterexample.
    fn implies(&mut self, a: Bool, b: Bool) -> bool {
        if a == Bool::FALSE || b == Bool::TRUE || a == b {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        if self.neg[a.0 as usize] == b {
            return false;
        }
        if !self.implies_cache.is_empty() {
            let idx = hash_pair(a, b) & (self.implies_cache.len() - 1);
            let (ea, eb, er) = self.implies_cache[idx];
            if er != 0 && ea == a && eb == b {
                return er == 2;
            }
        }
        let top = |x: Bool| self.nodes[x.0 as usize].0;
        let v = top(a).min(top(b));
        let ((a0, a1), (b0, b1)) = (self.split(a, v), self.split(b, v));
        let r = self.implies(a0, b0) && self.implies(a1, b1);
        self.implies_cache_insert(a, b, r);
        r
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        if self.overflow {
            return Bool::FALSE;
        }
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    fn restrict(&mut self, b: Bool, v: u32, value: bool, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let l = self.restrict(lo, v, value, memo);
        let h = self.restrict(hi, v, value, memo);
        let r = self.mk(bv, l, h);
        memo.insert(b, r);
        r
    }

    /// `b` with each atom that `known` decides replaced by its value.
    fn given(&mut self, mut b: Bool, known: Bool) -> Bool {
        if b == Bool::FALSE || b == Bool::TRUE || known == Bool::TRUE {
            return b;
        }
        let vars = self.vars(b);
        let mut imp_memo: Map<Bool, bool> = Map::default();
        let mut res_memo: Map<Bool, Bool> = Map::default();
        for v in vars {
            if self.implies_var(known, v, true, &mut imp_memo) {
                res_memo.clear();
                b = self.restrict(b, v, true, &mut res_memo);
            } else if self.implies_var(known, v, false, &mut imp_memo) {
                res_memo.clear();
                b = self.restrict(b, v, false, &mut res_memo);
            }
        }
        b
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Source lane boolean of each `s_wqm` that produced an [`Atom::Quad`].
    pub quad_src: HashMap<Value, Bool>,
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_for(program, false)
}

/// Builds the per-lane form of `program`. For pixel shaders (`pixel == true`)
/// that use `s_wqm`, entry `EXEC` is distinguished from whole-quad `EXEC` via
/// [`Atom::Live`] (`!isHelperLane()`).
pub fn structure_for(program: &Program, pixel: bool) -> Result<Structured, ShaderError> {
    structure_wide_for(program, &HashSet::new(), pixel)
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    structure_wide_for(program, wide, false)
}

fn structure_wide_for(
    program: &Program,
    wide: &HashSet<usize>,
    pixel: bool,
) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program, pixel)?;
    l.wide = wide.clone();
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let (wrong, new_derived) = l.check_joins(&cond);
        if l.b.overflow {
            return Err(TOO_LARGE);
        }
        if wrong.is_empty() && new_derived.is_empty() {
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.derived_phis.extend(new_derived);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// Pixel shader mode: when the program uses `s_wqm`, entry `EXEC` is
    /// [`Atom::Live`] (`!isHelperLane()`) rather than `Bool::TRUE`.
    pixel: bool,
    /// Entry `Atom::Live` boolean in the current pass, if enabled.
    live: Option<Bool>,
    /// Source lane boolean of each `s_wqm` that produced an [`Atom::Quad`].
    quad_src: HashMap<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask matched `value` on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: Bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program, pixel: bool) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            derived_phis: HashSet::new(),
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            seen: Vec::new(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            phi_joins: Vec::new(),
            phi_join_ids: HashSet::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: HashSet::new(),
            wide: HashSet::new(),
            scc_every: HashSet::new(),
            wave_any: vec![None; blocks.len()],
            pixel,
            live: None,
            quad_src: HashMap::new(),
        })
    }

    fn reset(&mut self) {
        self.b.clear();
        self.masks.clear();
        self.other.clear();
        self.seen.clear();
        self.scc_lane.clear();
        self.scc_every.clear();
        self.wave_any.fill(None);
        self.joins.clear();
        self.phi_joins.clear();
        self.phi_join_ids.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.active.clear();
        self.live = None;
        self.quad_src.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let has_wqm = self.pixel
            && p.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i.name(), "s_wqm_b32" | "s_wqm_b64"))
            });
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            let entry_exec = if has_wqm {
                let live = self.b.atom(Atom::Live, 0);
                self.live = Some(live);
                live
            } else {
                Bool::TRUE
            };
            self.masks.insert((lo, hi), entry_exec);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { .. } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                self.when[b] = Some(self.branch(last));
                self.wave_any[b] = self.wave_kind(last);
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        if self.wide.contains(&q) {
            // the wave's decision: it says nothing about this lane's own bit
            return c;
        }
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, and joins that need another
    /// pass because a later edge turned out to derive from EXEC or VALU.
    fn check_joins(&mut self, cond: &[Bool]) -> (Vec<Value>, Vec<Value>) {
        let mut wrong = Vec::new();
        let mut new_derived = Vec::new();
        let mut seen_derived = HashSet::new();
        let mut j = 0;
        let mut p = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() || p < self.phi_joins.len() {
            while j < self.joins.len() {
                let (block, id, value, was_derived) = (
                    self.joins[j].block,
                    self.joins[j].id,
                    self.joins[j].value,
                    self.joins[j].derived,
                );
                let mut failed = false;
                let arg_len = self.joins[j].args.len();
                for n in 0..arg_len {
                    let a = self.joins[j].args[n];
                    let (q, taken) = self.incoming[block][n];
                    let e = self.edge(cond[q], q, taken);
                    let (m, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                    let same = if value == Bool::TRUE {
                        m
                    } else if value == Bool::FALSE {
                        self.b.not(m)
                    } else {
                        let diff = self.b.xor(m, value);
                        self.b.not(diff)
                    };
                    if !failed && !self.b.implies(e, same) {
                        wrong.push(id);
                        failed = true;
                    }
                }
                j += 1;
            }
            while p < self.phi_joins.len() {
                let (id, was_derived) = (self.phi_joins[p].id, self.phi_joins[p].derived);
                let arg_len = self.phi_joins[p].args.len();
                for n in 0..arg_len {
                    let a = self.phi_joins[p].args[n];
                    let (_, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                }
                p += 1;
            }
        }
        (wrong, new_derived)
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity(phi_joins.len());
        for pj in phi_joins {
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    self.b.given(m, e)
                })
                .collect();
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let live = self.live;
        let guards: Vec<Vec<Option<Bool>>> = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                // Reachability is fixed within the block. Vector instructions
                // with the same EXEC therefore need the same guard.
                let mut last_guard = None;
                let live_cond = live.map(|l| b.and(cond[n], l));
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), Fields::Exp { .. }) if let Some(lc) = live_cond => {
                            // Pixel exports only write for live (non-helper) lanes;
                            // helper lanes are ignored by hardware regardless.
                            (!b.implies(lc, e)).then(|| b.given(e, lc))
                        }
                        (&Some(e), _) => {
                            if let Some((prev, guard)) = last_guard
                                && prev == e
                            {
                                return guard;
                            }
                            let guard = (!b.implies(cond[n], e)).then(|| b.given(e, cond[n]));
                            last_guard = Some((e, guard));
                            guard
                        }
                    })
                    .collect()
            })
            .collect();
        let exits: Vec<LaneExit> = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => LaneExit::Branch {
                    when: b.given(self.when[n].unwrap_or(Bool::FALSE), cond[n]),
                    taken,
                    not_taken,
                },
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), HashSet::new());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        self.prune_data_masks(&guards, &exits, cond, &mut phi_masks);
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 { self.masks } else { Map::default() },
            active: self.active,
            wide: self.wide,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            quad_src: self.quad_src,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    /// Drops entries from `self.masks` that are never consumed as lane masks
    /// and are tainted by ordinary runtime scalar data (e.g. a recycled SGPR
    /// phi joining a buffer load on one path with a dead lane mask on a skipped
    /// path, followed by scalar bitfield packing `s_and_b32` / `s_or_b32`).
    /// Leaving those in `self.masks` prevents lowering them as ordinary scalar
    /// arithmetic and would fail (or corrupt data) if read as integers.
    fn prune_data_masks(
        &mut self,
        guards: &[Vec<Option<Bool>>],
        exits: &[LaneExit],
        cond: &[Bool],
        phi_masks: &mut HashMap<Value, Vec<Bool>>,
    ) {
        let mask_by_lo: Map<Value, Key> = self.masks.keys().map(|&k| (k.0, k)).collect();
        if mask_by_lo.is_empty() {
            return;
        }
        // Values in `self.other` that are lane-mask constants (0, -1, or a literal
        // bitmask `Atom::Constant`): these are not treated as runtime scalar data.
        let mut const_other: HashSet<Value> = HashSet::new();
        for (&(lo, _), &m) in &self.other {
            let is_const = m == Bool::FALSE
                || m == Bool::TRUE
                || matches!(self.b.node(m), Some((Atom::Constant(_), _, _)));
            if is_const {
                const_other.insert(lo);
            }
        }
        let is_pure_data = |v: Value| !mask_by_lo.contains_key(&v) && !const_other.contains(&v);

        // Collect all SCC values that are actually read anywhere in the program.
        let mut read_sccs: HashSet<Value> = HashSet::new();
        for block in &self.p.blocks {
            for phi in &block.phis {
                if phi.reg == Reg::Scc {
                    read_sccs.extend(phi.args.iter().copied());
                }
            }
            for inst in &block.insts {
                if let Some(scc) = inst.read(Reg::Scc) {
                    read_sccs.insert(scc);
                }
            }
        }

        // Seed `mask_roots` with every mask value directly consumed as a lane mask
        // or referenced by any structured control-flow / guard / SCC BDD.
        let mut mask_roots: HashSet<Value> = HashSet::new();
        let mut seen_b: Map<Bool, ()> = Map::default();
        let mut q: Vec<Bool> = Vec::new();
        let mut seed_bdd = |b: Bool, roots: &mut HashSet<Value>| {
            q.clear();
            q.push(b);
            while let Some(cur) = q.pop() {
                if cur.0 <= Bool::TRUE.0 || seen_b.insert(cur, ()).is_some() {
                    continue;
                }
                let (v, lo, hi) = self.b.nodes[cur.0 as usize];
                if lo.0 > Bool::TRUE.0 {
                    q.push(lo);
                }
                if hi.0 > Bool::TRUE.0 {
                    q.push(hi);
                }
                let id = match self.b.atoms[v as usize] {
                    Atom::Phi(id) | Atom::Lane(id) | Atom::Opaque(id) => id,
                    Atom::Quad(id) => {
                        if let Some(&src) = self.quad_src.get(&id) {
                            q.push(src);
                        }
                        id
                    }
                    Atom::Uniform(_) | Atom::Constant(_) | Atom::Live => continue,
                };
                if mask_by_lo.contains_key(&id) {
                    roots.insert(id);
                }
            }
        };
        for g in guards.iter().flatten().flatten() {
            seed_bdd(*g, &mut mask_roots);
        }
        for ex in exits {
            if let LaneExit::Branch { when, .. } = *ex {
                seed_bdd(when, &mut mask_roots);
            }
        }
        for &c in cond {
            seed_bdd(c, &mut mask_roots);
        }
        for (&scc, &m) in &self.scc_lane {
            if read_sccs.contains(&scc) {
                seed_bdd(m, &mut mask_roots);
            }
        }
        for block in &self.p.blocks {
            for inst in &block.insts {
                let name = inst.name();
                match &inst.fields {
                    Fields::Sop { dst, src, .. } => {
                        let touches_exec = inst.write(Reg::S(EXEC)).is_some()
                            || inst.read(Reg::S(EXEC)).is_some();
                        if touches_exec {
                            for &(_, rv) in &inst.reads {
                                if mask_by_lo.contains_key(&rv) {
                                    mask_roots.insert(rv);
                                }
                            }
                        }
                        let scc_used = inst
                            .write(Reg::Scc)
                            .is_some_and(|s| self.scc_lane.contains_key(&s) && read_sccs.contains(&s));
                        if scc_used {
                            if let Some(Operand::Scalar { code, .. }) = dst
                                && let Some(v) = inst.write(Reg::S(*code))
                                && mask_by_lo.contains_key(&v)
                            {
                                mask_roots.insert(v);
                            }
                            for s in src {
                                if let Operand::Scalar { code, .. } = *s
                                    && code != NULL
                                    && let Some(rv) = inst.read(Reg::S(code))
                                    && mask_by_lo.contains_key(&rv)
                                {
                                    mask_roots.insert(rv);
                                }
                            }
                        }
                        if name.starts_with("s_bcnt1_i32_b")
                            || name.starts_with("s_ff1_i32_b")
                            || name.starts_with("s_flbit_i32_b")
                        {
                            for s in src {
                                if let Operand::Scalar { code, .. } = *s
                                    && code != NULL
                                    && let Some(rv) = inst.read(Reg::S(code))
                                    && mask_by_lo.contains_key(&rv)
                                {
                                    mask_roots.insert(rv);
                                }
                            }
                        }
                    }
                    Fields::Sopp { .. } => {
                        if matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz")
                            && let Some(rv) = inst.read(Reg::S(VCC))
                            && mask_by_lo.contains_key(&rv)
                        {
                            mask_roots.insert(rv);
                        }
                    }
                    Fields::Valu(v) => {
                        if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                            && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                            && code != NULL
                            && let Some(rv) = inst.read(Reg::S(code))
                            && mask_by_lo.contains_key(&rv)
                        {
                            mask_roots.insert(rv);
                        }
                        if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                            && let Some(rv) = inst.read(Reg::S(VCC))
                            && mask_by_lo.contains_key(&rv)
                        {
                            mask_roots.insert(rv);
                        }
                        if matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
                            && let Some(&Operand::Scalar { code, .. }) = v.src.first()
                            && code != NULL
                            && let Some(rv) = inst.read(Reg::S(code))
                            && mask_by_lo.contains_key(&rv)
                        {
                            mask_roots.insert(rv);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Backward-close `mask_roots` through `self.masks` producers.
        let mut work: Vec<Value> = mask_roots.iter().copied().collect();
        while let Some(v) = work.pop() {
            if let Some(&(b, i)) = self.phis.get(&v) {
                for &a in &self.p.blocks[b].phis[i].args {
                    if mask_by_lo.contains_key(&a) && mask_roots.insert(a) {
                        work.push(a);
                    }
                }
                if let Some(ms) = phi_masks.get(&v) {
                    for &m in ms {
                        for atom in self.b.support(m) {
                            let id = match atom {
                                Atom::Phi(id)
                                | Atom::Lane(id)
                                | Atom::Opaque(id)
                                | Atom::Quad(id) => id,
                                Atom::Uniform(_) | Atom::Constant(_) | Atom::Live => continue,
                            };
                            if mask_by_lo.contains_key(&id) && mask_roots.insert(id) {
                                work.push(id);
                            }
                        }
                    }
                }
            } else if let Some(&(b, i)) = self.defs.get(&v)
                && matches!(self.p.blocks[b].insts[i].fields, Fields::Sop { .. })
            {
                for &(_, rv) in &self.p.blocks[b].insts[i].reads {
                    if mask_by_lo.contains_key(&rv) && mask_roots.insert(rv) {
                        work.push(rv);
                    }
                }
            }
        }

        // Forward-propagate runtime scalar data taint through unused mask PHIs and
        // non-EXEC SOPs.
        let mut data_tainted: HashSet<Value> = HashSet::new();
        loop {
            let mut changed = false;
            for &lo in mask_by_lo.keys() {
                if mask_roots.contains(&lo) || data_tainted.contains(&lo) {
                    continue;
                }
                if let Some(&(b, i)) = self.phis.get(&lo) {
                    let phi = &self.p.blocks[b].phis[i];
                    if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                        continue;
                    }
                    if phi
                        .args
                        .iter()
                        .any(|&a| is_pure_data(a) || data_tainted.contains(&a))
                    {
                        data_tainted.insert(lo);
                        changed = true;
                    }
                } else if let Some(&(b, i)) = self.defs.get(&lo) {
                    let inst = &self.p.blocks[b].insts[i];
                    if inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some() {
                        continue;
                    }
                    let Fields::Sop { src, .. } = &inst.fields else {
                        continue;
                    };
                    let mut has_tainted = false;
                    let mut has_real_mask = false;
                    for s in src {
                        if let Operand::Scalar { code, .. } = *s
                            && code != NULL
                            && let Some(rv) = inst.read(Reg::S(code))
                        {
                            if data_tainted.contains(&rv) {
                                has_tainted = true;
                            } else if mask_by_lo.contains_key(&rv) {
                                has_real_mask = true;
                            }
                        }
                    }
                    if has_tainted && !has_real_mask {
                        data_tainted.insert(lo);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        if !data_tainted.is_empty() {
            self.masks.retain(|k, _| !data_tainted.contains(&k.0));
            self.active.retain(|lo| !data_tainted.contains(lo));
            phi_masks.retain(|id, _| !data_tainted.contains(id));
            for &lo in &data_tainted {
                if let Some(&(b, i)) = self.defs.get(&lo)
                    && let Some(scc) = self.p.blocks[b].insts[i].write(Reg::Scc)
                {
                    self.scc_lane.remove(&scc);
                }
            }
        }
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                // shortcut: the atom names the pair by its low dword, and
                // lowering takes the high dword written beside it. For halves
                // written apart (two `s_mov_b32`) lanes 32-63 are wrong unless
                // lowering has no value for the low dword (EXEC, compares)
                // and refuses. Give the atom both dwords when such code
                // turns up.
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0);
                    self.b.atom(Atom::Opaque(k.0), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            let mut candidates = [Bool::TRUE, Bool::FALSE, Bool::FALSE];
            let mut n_candidates = 2;
            if let Some(&(_, m)) = forward.iter().find(|&&(e, _)| e != Bool::FALSE)
                && m != Bool::TRUE
                && m != Bool::FALSE
                && self.b.vars(m).iter().all(|&v| self.b.born[v as usize] == 0)
            {
                candidates[2] = m;
                n_candidates = 3;
            }
            for &value in &candidates[..n_candidates] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    let same = if value == Bool::TRUE {
                        m
                    } else if value == Bool::FALSE {
                        b.not(m)
                    } else {
                        let diff = b.xor(m, value);
                        b.not(diff)
                    };
                    b.implies(e, same)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    return Some((value, derived));
                }
            }
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
            });
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        let wave64 = self.p.wave64;
        let constant = |b: &mut Bools, v: u64| {
            let v = if wave64 { v } else { v & 0xFFFF_FFFF };
            match v {
                0 => Bool::FALSE,
                _ if v == u64::MAX >> (32 * u8::from(!wave64)) => Bool::TRUE,
                _ => b.atom(Atom::Constant(v), 0),
            }
        };
        Some(match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (constant(&mut self.b, v as u64), false)
            }
            Operand::Literal(x) => (constant(&mut self.b, u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                if a == Bool::FALSE {
                    (Bool::FALSE, Some(Bool::FALSE))
                } else if a == Bool::TRUE || self.live.is_some_and(|l| a == l) {
                    // In a pixel shader, every rasterized 2x2 quad has at least
                    // one covered (live) lane, so WQM of entry EXEC is all lanes.
                    (Bool::TRUE, Some(Bool::TRUE))
                } else {
                    let lo = dst.or(exec_out)?.0;
                    let born = self.born(lo);
                    let q = self.b.atom(Atom::Quad(lo), born);
                    self.quad_src.insert(lo, a);
                    let r = self.b.or(a, q);
                    (r, Some(r))
                }
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                if self.clear_after_loop(scc) {
                    (c, None)
                } else {
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    (self.b.ite(u, a, c), None)
                }
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Whether SCC value `scc` is clear wherever it is read: the instruction before an
    /// `s_cbranch_execnz` that closes a loop wrote it as "the EXEC it leaves is not
    /// empty" (`s_andn2_wrexec`, say), and the wave leaves `do { .. } while (EXEC)`
    /// with EXEC empty. A read inside the loop or behind another way out of it sees a
    /// join of this value, not the value itself.
    fn clear_after_loop(&self, scc: Value) -> bool {
        let Some(&(b, i)) = self.defs.get(&scc) else {
            return false;
        };
        let block = &self.p.blocks[b];
        let (Some(writer), Some(last)) = (block.insts.get(i), block.insts.last()) else {
            return false;
        };
        let exec = writer.write(Reg::S(EXEC));
        let back = match block.exit {
            Exit::Branch { taken, .. } => self.index[taken] <= self.index[b],
            _ => false,
        };
        back && i + 2 == block.insts.len()
            && exec.is_some()
            && last.name() == "s_cbranch_execnz"
            && last.read(Reg::S(EXEC)) == exec
            && (!self.p.wave64 || last.read(Reg::S(EXEC + 1)) == writer.write(Reg::S(EXEC + 1)))
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1);
                        takes_mask |= self.masks.contains_key(&k) || phi && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest
                        .strip_suffix(width)
                        .is_some_and(|r| r == "eq_u" || r == "lg_u")
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                    if rest.starts_with("eq") {
                        self.scc_every.insert(scc);
                    }
                }
                // `s_bcnt1` of a mask every running lane sees alike (EXEC under a scalar
                // condition, or EXEC itself): its SCC, "some lane is set", is each lane's own
                // bit. A branch on it then reads no ballot.
                if takes_mask
                    && name.starts_with("s_bcnt1_i32_b")
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [a] = &src[..]
                    && let Some((m, true)) = self.operand(inst, a)
                {
                    let e = exec.unwrap_or(Bool::TRUE);
                    let own = self.b.given(m, e);
                    if self.b.implies(m, e)
                        && self.b.support(own).iter().all(|a| matches!(a, Atom::Uniform(_)))
                    {
                        self.scc_lane.insert(scc, own);
                    }
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC. A carry-in is only
                // recorded for `finish`: resolving its join would turn a
                // refusal into a per-lane phi, wrong after a divergent branch.
                if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    if name == "v_cndmask_b32" {
                        self.mask(k);
                    } else {
                        self.seen.push(k);
                    }
                }
                if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                    && let Some(k) = self.key(|r| inst.read(r), VCC)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The per-lane condition under which a block's closing branch is taken.
    /// How the console decides the branch `inst` on a lane mask, in terms of the lanes' own
    /// `when` ([`Self::branch`]): taken when some lane's holds (`true`) or when every lane's
    /// does (`false`). `execnz`/`vccnz` ask for some set bit, `execz`/`vccz` for none; SCC
    /// of a mask operation is "some lane's bit is set", SCC of `s_cmp_eq` of two masks is
    /// "every lane's is" ([`Self::scc_every`]), and `scc0` branches on the opposite. None
    /// for a branch on a scalar condition.
    fn wave_kind(&self, inst: &Inst) -> Option<bool> {
        match inst.name() {
            "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(true),
            "s_cbranch_execz" | "s_cbranch_vccz" => Some(false),
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                self.scc_lane.get(&scc)?;
                // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
                let every = self.scc_every.contains(&scc);
                Some((n == "s_cbranch_scc1") != every)
            }
            _ => None,
        }
    }

    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_lane.get(&scc) {
                    Some(&m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
        }
        let mut forget_memo = Map::default();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        forget_memo.clear();
                        e = self.b.forget(e, i, &mut forget_memo);
                    }
                    c = self.b.or(c, e);
                }
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, wave64, 256).unwrap()
    }

    fn guarded(s: &Structured) -> usize {
        s.guards.iter().flatten().filter(|g| g.is_some()).count()
    }

    /// The search of [`Bools::meet`] with every case split made anew, as it
    /// was before [`Meets`].
    fn meet_anew(b: &Bools, mut all: Vec<(Bool, bool)>, budget: &mut usize) -> bool {
        let fails = |&(b, holds): &(Bool, bool)| b == if holds { Bool::FALSE } else { Bool::TRUE };
        if all.iter().any(fails) {
            return false;
        }
        all.retain(|&(b, _)| b != Bool::FALSE && b != Bool::TRUE);
        if all.is_empty() || *budget == 0 {
            return true;
        }
        *budget -= 1;
        let top = |x: Bool| b.nodes[x.0 as usize].0;
        let v = all.iter().map(|&(x, _)| top(x)).min().expect("not empty");
        [false, true].into_iter().any(|value| {
            let next = all
                .iter()
                .map(|&(x, holds)| {
                    let (lo, hi) = b.split(x, v);
                    (if value { hi } else { lo }, holds)
                })
                .collect();
            meet_anew(b, next, budget)
        })
    }

    #[test]
    fn a_search_that_remembers_answers_as_one_made_anew() {
        // Functions of 12 variables put together at random, and conditions
        // of two to five of them (repeats and constants among them), under
        // budgets that run out early, late and never: the answer, and where
        // no lane is found the budget left, are those of the search that
        // remembers nothing; with what one `Meets` gathered over all of
        // them, and with an empty one.
        let mut b = Bools::new();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let mut f: Vec<Bool> = (0..12).map(|i| b.atom(Atom::Constant(i + 2), 0)).collect();
        f.extend([Bool::FALSE, Bool::TRUE]);
        for _ in 0..120 {
            let (x, y) = (f[random(f.len())], f[random(f.len())]);
            let made = match random(4) {
                0 => b.and(x, y),
                1 => b.or(x, y),
                2 => b.xor(x, y),
                _ => b.not(x),
            };
            f.push(made);
        }
        let mut seen = Meets::default();
        let (mut none, mut some, mut gave_up) = (0, 0, 0);
        for _ in 0..1500 {
            let all: Vec<(Bool, bool)> = (0..2 + random(4))
                .map(|_| (f[random(f.len())], random(2) == 0))
                .collect();
            for budget in [0, 1, 2, 3, 5, 9, 20, 60, 250, 1000, MAX_MEET] {
                let mut left = budget;
                let anew = meet_anew(&b, all.clone(), &mut left);
                for fresh in [false, true] {
                    let mut empty = Meets::default();
                    let seen = if fresh { &mut empty } else { &mut seen };
                    let mut work = all
                        .iter()
                        .map(|&(x, holds)| x.0 << 1 | u32::from(holds))
                        .collect();
                    let mut mine = budget;
                    let found = b.meet_in(0, &mut work, &mut mine, seen);
                    assert_eq!(found, anew, "{all:?} within {budget}");
                    assert!(work.is_empty());
                    if !found {
                        assert_eq!(mine, left, "{all:?} within {budget}");
                    }
                }
                assert_eq!(b.meet_within(&all, budget, &mut seen), anew);
                if !anew {
                    none += 1;
                } else if meet_anew(&b, all.clone(), &mut usize::MAX.clone()) {
                    some += 1;
                } else {
                    gave_up += 1;
                }
            }
        }
        // All three outcomes came up, and searches were remembered.
        assert!(
            none > 100 && some > 100 && gave_up > 100,
            "{none} {some} {gave_up}"
        );
        assert!(seen.none.len() > 100);
    }

    #[test]
    fn divergent_if_becomes_a_lane_branch() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
                0xBF88_0001, // s_cbranch_execz -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                0x887E_007E, // 16: s_or_b32 exec_lo, exec_lo, s0
                0x7E04_0280, // v_mov_b32 v2, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits)
        };
        // Skipped exactly where the compare fails.
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
    }

    #[test]
    fn exec_narrowed_without_a_branch_leaves_a_guard() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(s.guards[0][0], None, "the compare runs in every lane");
        let g = s.guards[0][1].expect("guard");
        assert!(matches!(s.bools.support(g)[..], [Atom::Lane(_)]));
    }

    #[test]
    fn guards_follow_exec_and_block_reachability() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF88_0005, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                0x7DA4_0880, // v_cmpx_eq_u32 exec, 0, v4
                0x7E06_0280, // v_mov_b32 v3, 0
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x7E0A_0280, // v_mov_b32 v5, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let lane = |block: usize, i: usize| {
            Atom::Lane(p.blocks[block].insts[i].write(Reg::S(EXEC)).unwrap())
        };
        let a = s.guards[0][1].unwrap();
        let b = s.guards[1][2].unwrap();
        assert_eq!(s.bools.node(a), Some((lane(0, 0), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[0], [None, Some(a), Some(a), None]);
        // The fallthrough already implies the first compare. Only the second
        // compare needs testing, and the scalar move never needs a guard.
        assert_eq!(s.bools.node(b), Some((lane(1, 1), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[1], [None, None, Some(b), None, Some(b)]);
    }

    #[test]
    fn divergent_loop_exits_per_lane() {
        let p = build(
            &[
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
                0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
                0xBF89_FFFB, // s_cbranch_execnz -> 4
                0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let LaneExit::Branch {
            when,
            taken: 1,
            not_taken: 2,
        } = s.exits[1]
        else {
            panic!("{:?}", s.exits)
        };
        // Back while the lane's compare fails.
        assert!(matches!(
            s.bools.node(when),
            Some((Atom::Lane(_), Bool::TRUE, Bool::FALSE))
        ));
    }

    /// `s_cselect` on the SCC a lane loop ended with (the blend-shape skinning
    /// programs): the loop is left when no lane remains, so the select takes
    /// its second operand; it was a uniform atom whose value no lane has.
    #[test]
    fn a_select_on_the_condition_a_lane_loop_ended_with_takes_its_second_operand() {
        let cnd = 256 | (256 << 9) | (3 << 18);
        let p = build(
            &[
                0xBE83_037E, // 0: s_mov_b32 s3, exec_lo
                0xBE9C_037E, // s_mov_b32 s28, exec_lo
                0x7E3A_0507, // 8: v_readfirstlane_b32 s29, v7
                0x7DA4_0E1D, // v_cmpx_eq_u32 exec_lo, s29, v7
                0xBE9C_471C, // s_andn2_wrexec_b32 s28, s28
                0xBF89_FFFC, // s_cbranch_execnz -> 8
                0xBEFE_0303, // s_mov_b32 exec_lo, s3
                0x8503_807E, // s_cselect_b32 s3, exec_lo, 0
                0xD501_0001,
                cnd, // v_cndmask_b32 v1, v0, v0, s3
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let select = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.name() == "s_cselect_b32")
            .expect("the select");
        let mask = select.write(Reg::S(3)).unwrap();
        assert_eq!(s.masks.get(&mask), Some(&Bool::FALSE));
    }

    #[test]
    fn scalar_branches_stay_uniform() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 12
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!()
        };
        assert!(matches!(s.bools.support(when)[..], [Atom::Uniform(_)]));
        assert_eq!(guarded(&s), 0);
    }

    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_not_the_compare() {
        for reader in [
            0x0202_0480, // v_cndmask_b32 v1, 0, v2, vcc
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ] {
            let p = build(
                &[
                    0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                    0xBEEB_0380, // s_mov_b32 vcc_hi, 0
                    reader,
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            let lo = p.blocks[0].insts[2].read(Reg::S(VCC)).unwrap();
            assert_eq!(p.blocks[0].insts[0].write(Reg::S(VCC)), Some(lo));
            // The reader sees (compare low dword, 0): lanes 32-63 are clear.
            // The mask exported for that low dword must not be the compare.
            assert_ne!(
                s.masks.get(&lo).and_then(|&m| s.bools.node(m)),
                Some((Atom::Lane(lo), Bool::FALSE, Bool::TRUE)),
                "{reader:#x}: vcc_hi was zeroed after the compare"
            );
        }
    }

    #[test]
    fn a_mask_joined_over_a_back_edge_with_a_rewritten_high_dword_is_not_the_compare() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0x0202_0480, // 4: v_cndmask_b32 v1, 0, v2, vcc
                0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
                0xBEEB_0380, // s_mov_b32 vcc_hi, 0
                0xBF85_FFFC, // s_cbranch_scc1 -> 4
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        // The select reads the loop header's join; over the back edge it
        // takes (compare low dword, 0), which only the join sees.
        let lo = p.blocks[1].insts[1].write(Reg::S(VCC)).unwrap();
        assert_ne!(
            s.masks.get(&lo).and_then(|&m| s.bools.node(m)),
            Some((Atom::Lane(lo), Bool::FALSE, Bool::TRUE))
        );
    }

    #[test]
    fn irreducible_loops_are_split() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12, into the loop's middle
                0x8002_8102, // 8: s_add_u32 s2, s2, 1
                0xBF84_FFFE, // 12: s_cbranch_scc0 -> 8
                S_ENDPGM,
            ],
            false,
        );
        // The loop keeps 12 as its header; the entry into 8 gets a copy of it.
        let copy = &p.blocks[4];
        assert_eq!((copy.offset, copy.exit), (8, ir::Exit::Jump(2)));
        assert_eq!(p.blocks[0].exit.successors(), [2, 4]);
        assert_eq!(p.blocks[1].preds, [2]);
        assert!(structure(&p).is_ok());
    }

    #[test]
    fn mask_phi_joining_constant_and_compare_records_edge_bools() {
        let cnd = 258 | (259 << 9) | (2 << 18);
        let p = build(
            &[
                0xBF06_8000, // 0: s_cmp_eq_u32 s0, 0
                0xBF85_0002, // 4: s_cbranch_scc1 -> 16
                0xBE82_0380, // 8: s_mov_b32 s2, 0
                0xBF82_0002, // 12: s_branch -> 24
                0xD4C2_0002,
                0x0002_0080, // 16: v_cmp_eq_u32 s2, 0, v0
                0xD501_0001,
                cnd, // 24: v_cndmask_b32 v1, v2, v3, s2
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let phi = p
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .find(|phi| phi.reg == Reg::S(2))
            .expect("mask phi for s2");
        assert_eq!(
            s.masks.get(&phi.value).and_then(|&m| s.bools.node(m)),
            Some((Atom::Phi(phi.value), Bool::FALSE, Bool::TRUE))
        );
        let edges = &s.phi_masks[&phi.value];
        assert_eq!(edges.len(), 2);
        assert!(edges.contains(&Bool::FALSE), "{edges:?}");
        assert!(
            edges
                .iter()
                .any(|&e| matches!(s.bools.support(e)[..], [Atom::Lane(_)])),
            "{edges:?}"
        );
    }

    #[test]
    fn loop_mask_accumulator_from_zero_tracks_phi_and_edges() {
        let cnd = 258 | (259 << 9) | (2 << 18);
        let p = build(
            &[
                0xBE82_0480, // 0: s_mov_b64 s[2:3], 0
                0xBE84_0380, // 4: s_mov_b32 s4, 0
                0xD501_0001,
                cnd,         // 8: v_cndmask_b32 v1, v2, v3, s[2:3]
                0x7D84_0080, // 16: v_cmp_eq_u32 vcc, 0, v0
                0x8882_026A, // 20: s_or_b64 s[2:3], vcc, s[2:3]
                0x8004_8104, // 24: s_add_u32 s4, s4, 1
                0xBF0A_8404, // 28: s_cmp_lt_u32 s4, 4
                0xBF85_FFF9, // 32: s_cbranch_scc1 -> 8
                0xD501_0004,
                cnd, // 36: v_cndmask_b32 v4, v2, v3, s[2:3]
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let phi = p
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .find(|phi| phi.reg == Reg::S(2))
            .expect("loop mask phi for s[2:3]");
        assert!(s.masks.contains_key(&phi.value));
        let edges = &s.phi_masks[&phi.value];
        assert_eq!(edges.len(), 2);
        assert!(edges.contains(&Bool::FALSE), "{edges:?}");
        assert!(edges.iter().any(|&e| {
            let sup = s.bools.support(e);
            sup.contains(&Atom::Phi(phi.value)) && sup.iter().any(|a| matches!(a, Atom::Lane(_)))
        }));
    }

    #[test]
    fn loop_mask_phi_reset_to_constant_on_back_edge() {
        let cnd = 258 | (259 << 9) | (2 << 18);
        let p = build(
            &[
                0xD4C2_0002,
                0x0002_0080, // 0: v_cmp_eq_u32 s2, 0, v0
                0xBE84_0380, // 8: s_mov_b32 s4, 0
                0xD501_0001,
                cnd,         // 12: v_cndmask_b32 v1, v2, v3, s2
                0xBE82_0380, // 20: s_mov_b32 s2, 0
                0x8004_8104, // 24: s_add_u32 s4, s4, 1
                0xBF0A_8404, // 28: s_cmp_lt_u32 s4, 4
                0xBF85_FFFA, // 32: s_cbranch_scc1 -> 12
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let phi = p
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .find(|phi| phi.reg == Reg::S(2))
            .expect("loop mask phi for s2");
        assert!(s.masks.contains_key(&phi.value));
        let edges = &s.phi_masks[&phi.value];
        assert_eq!(edges.len(), 2);
        assert!(edges.contains(&Bool::FALSE), "{edges:?}");
        assert!(
            edges
                .iter()
                .any(|&e| matches!(s.bools.support(e)[..], [Atom::Lane(_)])),
            "{edges:?}"
        );
    }

    #[test]
    fn data_tainted_unused_mask_phi_is_pruned() {
        // One arm writes a lane mask into s4 (`s_and_b32 s4, s2, exec_lo`), the
        // other arm loads/computes ordinary scalar integer data into s4 (`s_add_u32`).
        // After the join, s4 is only masked as a 21-bit integer bitfield and ORed with
        // ordinary data (`s_and_b32 s5, s4, 0x001fffff`; `s_or_b32 s6, s7, s5`) and
        // compared as data in `v_cmp_ne_u32` — never consumed as a lane mask.
        // `prune_data_masks` must drop s4_phi, s5, and s6 from `s.masks` while keeping
        // the genuine mask produced inside the arm and the `v_cmp_ne_u32` result.
        let p = build(
            &[
                0xBF06_8000, // 0:  s_cmp_eq_u32 s0, 0
                0xBF85_0002, // 4:  s_cbranch_scc1 -> 16
                0x8704_7E02, // 8:  s_and_b32 s4, s2, exec_lo   (mask arm)
                0xBF82_0001, // 12: s_branch -> 20
                0x8004_0301, // 16: s_add_u32 s4, s1, s3        (data arm)
                0x8705_FF04, // 20: s_and_b32 s5, s4, lit(0x001fffff)
                0x001F_FFFF,
                0x8806_0507, // 28: s_or_b32 s6, s7, s5
                0x7D8A_0006, // 32: v_cmp_ne_u32 vcc_lo, s6, v0
                0xBF87_0000, // 36: s_cbranch_vccnz -> 40
                S_ENDPGM,    // 40: s_endpgm
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let and_mask = p.blocks[1].insts[0].write(Reg::S(4)).unwrap();
        let join_phi = p.blocks[3]
            .phis
            .iter()
            .find(|phi| phi.reg == Reg::S(4))
            .expect("join phi for s4")
            .value;
        let bitfield_and = p.blocks[3].insts[0].write(Reg::S(5)).unwrap();
        let bitfield_or = p.blocks[3].insts[1].write(Reg::S(6)).unwrap();
        let cmp_vcc = p.blocks[3].insts[2].write(Reg::S(VCC)).unwrap();

        assert!(s.masks.contains_key(&and_mask), "genuine EXEC mask stays");
        assert!(s.masks.contains_key(&cmp_vcc), "genuine v_cmp mask stays");
        assert!(
            !s.masks.contains_key(&join_phi),
            "data-tainted unused phi must be pruned from masks"
        );
        assert!(
            !s.masks.contains_key(&bitfield_and),
            "bitfield s_and_b32 must be pruned from masks"
        );
        assert!(
            !s.masks.contains_key(&bitfield_or),
            "bitfield s_or_b32 must be pruned from masks"
        );
    }

    #[test]
    fn sat_under_atoms_and_implies_atom_handle_deep_diamonds() {
        // Build a 22-layer parity diamond BDD whose un-memoized tree has 2^22 > MAX_MEET
        // paths while its ROBDD DAG has ~60 nodes, conjoined with `!phi` at the bottom.
        let mut b = Bools::new();
        let mut parity = Bool::TRUE;
        for i in 0..22u32 {
            let x = b.atom(Atom::Lane(Value(i + 1)), i as usize);
            let y = b.atom(Atom::Lane(Value(i + 100)), i as usize);
            let eq = b.xor(x, y);
            parity = b.and(parity, eq);
        }
        let phi_atom = Atom::Phi(Value(999));
        let phi = b.atom(phi_atom, 50);
        let not_phi = b.not(phi);
        let deep = b.and(parity, not_phi);

        // `meet` exhausts `MAX_MEET` on the 2^22 tree paths and conservatively returns `true`,
        // while `sat_under_atoms` and `implies_atom` decide the ROBDD DAG exactly in O(|BDD|).
        assert!(b.meet(&[(deep, true), (phi, true)]));
        let fix_true = HashMap::from([(phi_atom, true)]);
        let fix_false = HashMap::from([(phi_atom, false)]);
        assert!(!b.sat_under_atoms(deep, true, &fix_true));
        assert!(b.sat_under_atoms(deep, true, &fix_false));
        assert!(b.implies_atom(deep, phi_atom, false));
        assert!(!b.implies_atom(deep, phi_atom, true));

        // Unrelated atoms and terminal constants.
        let other = Atom::Lane(Value(777));
        assert!(!b.implies_atom(deep, other, true));
        assert!(b.implies_atom(Bool::FALSE, phi_atom, true));
        assert!(!b.implies_atom(Bool::TRUE, phi_atom, true));
    }

    #[test]
    fn pixel_wqm_andn2_distinguishes_helper_lanes() {
        // Exact GTA 6 43e24028 pattern: save entry EXEC (live pixels), expand
        // to WQM, compute `exec & !saved` (helper lanes), restore Exact mode
        // before exporting.
        let cnd = 128 | (129 << 9);
        let p = build(
            &[
                0xBE86_047E, // 0:  s_mov_b64 s[6:7], exec
                0xBEFE_0A7E, // 4:  s_wqm_b64 exec, exec
                0x8A80_067E, // 8:  s_andn2_b64 s[0:1], exec, s[6:7]
                0xD501_0001,
                cnd,         // 12: v_cndmask_b32 v1, 0, 1, s[0:1]
                0x7D84_0080, // 20: v_cmp_eq_u32 vcc, 0, v0
                0xBE82_0A6A, // 24: s_wqm_b64 s[2:3], vcc
                0x87FE_067E, // 28: s_and_b64 exec, exec, s[6:7]
                0xF800_180F,
                0x0101_0101, // 32: exp mrt0 v1, v1, v1, v1 done vm
                S_ENDPGM,    // 40: s_endpgm
            ],
            true,
        );
        let s = structure_for(&p, true).unwrap();
        let saved = p.blocks[0].insts[0].write(Reg::S(6)).unwrap();
        let wqm_exec = p.blocks[0].insts[1].write(Reg::S(EXEC)).unwrap();
        let helper = p.blocks[0].insts[2].write(Reg::S(0)).unwrap();
        let dyn_wqm = p.blocks[0].insts[5].write(Reg::S(2)).unwrap();

        assert_eq!(
            s.masks.get(&saved).and_then(|&m| s.bools.node(m)),
            Some((Atom::Live, Bool::FALSE, Bool::TRUE)),
            "saved entry EXEC must be Atom::Live"
        );
        assert_eq!(
            s.masks.get(&wqm_exec),
            Some(&Bool::TRUE),
            "s_wqm of pixel entry EXEC covers all lanes in active quads"
        );
        assert_eq!(
            s.masks.get(&helper).and_then(|&m| s.bools.node(m)),
            Some((Atom::Live, Bool::TRUE, Bool::FALSE)),
            "s_andn2(wqm_exec, entry_exec) must be !Atom::Live (helper lane)"
        );
        assert!(
            s.quad_src.contains_key(&dyn_wqm),
            "dynamic s_wqm must record its source mask for quad-OR lowering"
        );
        assert_eq!(
            s.guards[0][7], None,
            "pixel export under Exact (Atom::Live) EXEC must remain unguarded"
        );
    }

    #[test]
    fn join_folds_live_mask_across_dead_edge() {
        // Pixel shader where a dead discard path (always-taken s_cbranch_scc0)
        // brings s[6:7] = 0 into a join whose live predecessor brings s[6:7] = Atom::Live.
        // The join must fold to Atom::Live so a subsequent `s_wqm_b64 exec, s[6:7]`
        // still simplifies to Bool::TRUE.
        let p = build(
            &[
                0xBE86_047E, // 0:  B0: s_mov_b64 s[6:7], exec
                0xBEFE_0A7E, // 4:      s_wqm_b64 exec, exec
                0x7D84_0080, // 8:      v_cmp_eq_u32 vcc, 0, v0
                0xBF86_0003, // 12:     s_cbranch_vccz -> 28 (B3)
                0x8A86_7E06, // 16: B1: s_andn2_b64 s[6:7], s[6:7], exec  (= 0, scc = 0)
                0xBF84_0004, // 20:     s_cbranch_scc0 -> 40 (B4, always taken!)
                0xBF82_0000, // 24: B2: s_branch -> 28 (dead edge into B3!)
                0xBEFE_0A06, // 28: B3: s_wqm_b64 exec, s[6:7]
                0xF800_180F,
                0x0000_0000, // 32:     exp mrt0 v0, v0, v0, v0 done vm (offset 32..40)
                S_ENDPGM,    // 40: B4: s_endpgm
            ],
            true,
        );
        let s = structure_for(&p, true).unwrap();
        let wqm_block = p
            .blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.machine.offset == 28))
            .expect("join block with s_wqm");
        let wqm_exec = p.blocks[wqm_block].insts[0].write(Reg::S(EXEC)).unwrap();
        assert_eq!(
            s.masks.get(&wqm_exec),
            Some(&Bool::TRUE),
            "phi joining Atom::Live with dead 0 edge must fold to Atom::Live so s_wqm folds to TRUE"
        );
    }

    #[test]
    fn bools_direct_mapped_memo_neg_implies_and_clear_match_canonical() {
        let mut b = Bools::new();
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..3 {
            if round > 0 {
                b.clear();
            }
            let atoms: Vec<Bool> = (0..8)
                .map(|i| b.atom(Atom::Constant(i + 2), i as usize))
                .collect();
            let mut exprs = vec![Bool::FALSE, Bool::TRUE];
            exprs.extend(&atoms);
            for _ in 0..80 {
                let x = exprs[(next() as usize) % exprs.len()];
                let y = exprs[(next() as usize) % exprs.len()];
                let z = exprs[(next() as usize) % exprs.len()];
                let r = match next() % 5 {
                    0 => b.and(x, y),
                    1 => b.or(x, y),
                    2 => b.xor(x, y),
                    3 => b.not(x),
                    _ => b.ite(x, y, z),
                };
                exprs.push(r);
            }
            // Verify involution, commutativity, and read-only `implies` == `(a & !b) == FALSE`.
            for &x in &exprs {
                let nx = b.not(x);
                assert_eq!(b.not(nx), x, "round {round}: not(not(x)) == x");
                assert_eq!(b.and(x, nx), Bool::FALSE);
                assert_eq!(b.or(x, nx), Bool::TRUE);
                assert!(b.implies(x, x));
            }
            for _ in 0..200 {
                let a = exprs[(next() as usize) % exprs.len()];
                let c = exprs[(next() as usize) % exprs.len()];
                assert_eq!(b.and(a, c), b.and(c, a), "round {round}: and commutes");
                assert_eq!(b.or(a, c), b.or(c, a), "round {round}: or commutes");
                let nc = b.not(c);
                let ref_imp = b.and(a, nc) == Bool::FALSE;
                assert_eq!(
                    b.implies(a, c),
                    ref_imp,
                    "round {round}: read-only implies matches a & !c == FALSE"
                );
                let g = b.given(a, c);
                // Under `c`, `a` and `given(a, c)` must be identical: `(c & a) == (c & g)`.
                assert_eq!(
                    b.and(c, a),
                    b.and(c, g),
                    "round {round}: given(a, c) equivalent under c"
                );
            }
        }
    }
}
