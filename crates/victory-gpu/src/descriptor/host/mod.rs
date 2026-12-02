//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

mod heap;
mod sync;
mod views;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
use self::heap::*;
#[allow(unused_imports)]
use self::views::*;

pub(crate) use self::heap::{
    DYNAMIC, OBJECT_TEXTURE_SLOTS, PLACED_TEXTURE_SLOTS, REFUSED_VIEWS, device_removed,
    fitted_count, is_texture_view, near_heaps, probe_view_limit,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::views::{buffer_range, pop_causes};
#[cfg(test)]
pub(crate) use self::views::move_raw;
pub(crate) use self::views::{
    Copied, KEPT_VIEWS, TWINS, buffer_copy, half_inexact, half_view, placed_texture, view_address,
};

/// Returns this thread's pre-allocated staging CPU descriptor handles `(primary, raw_twin)`
/// for non-sampler views so batch writers resolve thread-local staging once per chunk.
pub(crate) fn staged_view_slots() -> (Option<D3D12_CPU_DESCRIPTOR_HANDLE>, Option<D3D12_CPU_DESCRIPTOR_HANDLE>) {
    (views::staged(false, 0), views::staged(false, 1))
}

/// Returns this thread's 64-slot CPU-only CBV staging handle, descriptor stride,
/// and batch capacity for coalesced `CopyDescriptors` in `constant_slots`.
pub(crate) fn staged_cbv_batch() -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, usize)> {
    views::staged_cbv_batch()
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Like [`Slots::put`], for bitsets whose mutations on a given `slot` are
    /// serialized by an external lock (no concurrent `remove`/`take` on that bit):
    /// skips the atomic RMW when the bit is already set.
    fn put_locked(&self, slot: u32) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        if let Some(bits) = self.0.get(slot as usize / 64)
            && bits.load(Acquire) & bit == 0
        {
            bits.fetch_or(bit, AcqRel);
        }
    }

    /// Whether `slot` is currently set (lock-free read).
    fn contains(&self, slot: u32) -> bool {
        let bit = 1 << (slot % 64);
        self.0
            .get(slot as usize / 64)
            .is_some_and(|bits| bits.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    /// Calls `f` for every set bit in `range`, skipping empty 64-bit words in O(1).
    fn for_each_in(&self, range: std::ops::Range<u32>, mut f: impl FnMut(u32)) {
        if range.start >= range.end || self.0.is_empty() {
            return;
        }
        let first_word = (range.start as usize / 64).min(self.0.len());
        let last_word = ((range.end - 1) as usize / 64).min(self.0.len() - 1);
        for wi in first_word..=last_word {
            let mut bits = self.0[wi].load(std::sync::atomic::Ordering::Acquire);
            if bits == 0 {
                continue;
            }
            let base = wi as u32 * 64;
            if base < range.start {
                bits &= !((1u64 << (range.start - base)) - 1);
            }
            if base + 64 > range.end {
                let keep = range.end - base;
                bits &= (1u64 << keep) - 1;
            }
            while bits != 0 {
                let slot = base + bits.trailing_zeros();
                bits &= bits - 1;
                f(slot);
            }
        }
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// Set slots matching `slot % parts == part`, in order. Uses a single
    /// 64-bit stride mask per word when `parts` is a power of two `<= 64`.
    fn all_mod(&self, part: u32, parts: u32) -> Vec<u32> {
        if parts.is_power_of_two() && parts <= 64 && part < parts {
            let mut mask = 0u64;
            let mut b = part;
            while b < 64 {
                mask |= 1u64 << b;
                b += parts;
            }
            let mut out = Vec::new();
            for (n, bits) in self.0.iter().enumerate() {
                let mut m = bits.load(std::sync::atomic::Ordering::Acquire) & mask;
                let base = n as u32 * 64;
                while m != 0 {
                    out.push(base + m.trailing_zeros());
                    m &= m - 1;
                }
            }
            return out;
        }
        self.all(|slot| slot % parts == part)
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: [const { Mutex::new(()) }; Self::LOCKS] }
    }

    /// Stripe index (`0..LOCKS`) protecting slot `index`.
    #[inline]
    fn stripe(index: u32) -> usize {
        index as usize % Self::LOCKS
    }

    /// Acquires stripe `stripe` directly (callers holding multiple stripes must
    /// lock strictly ascending stripe indices to stay deadlock-free).
    #[inline]
    fn lock_stripe(&self, stripe: usize) -> std::sync::MutexGuard<'_, ()> {
        self.locks[stripe].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.lock_stripe(Self::stripe(index))
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Tracks dynamic-slot release epochs and short-circuits repeated
/// [`HostHeap::dynamic_or_wait`] timeouts during circular self-starvation (when
/// all dynamic slots are held by lists waiting on the currently-blocked list to
/// finish translating).
#[derive(Default)]
struct DynamicWaitGate {
    /// Incremented every time [`HostHeap::release`] returns slots.
    release_epoch: std::sync::atomic::AtomicU64,
    /// Set to `release_epoch.wrapping_add(1)` when a waiter times out while no
    /// GPU flights or submit-lane activity can free slots; `0` when clear.
    exhausted_epoch: std::sync::atomic::AtomicU64,
}

impl DynamicWaitGate {
    fn epoch(&self) -> u64 {
        self.release_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether another draw already proved this epoch is self-starved and no
    /// GPU work is flying to break it.
    fn should_fast_fail(&self, epoch: u64, flying: bool) -> bool {
        !flying && self.exhausted_epoch.load(std::sync::atomic::Ordering::Acquire) == epoch.wrapping_add(1)
    }

    /// Marks `epoch` as exhausted if no release has occurred since `epoch`.
    fn mark_exhausted(&self, epoch: u64) {
        if self.release_epoch.load(std::sync::atomic::Ordering::Acquire) == epoch {
            self.exhausted_epoch
                .store(epoch.wrapping_add(1), std::sync::atomic::Ordering::Release);
        }
    }

    /// Advances the release epoch and clears any exhausted fast-fail mark.
    fn note_released(&self) {
        self.release_epoch.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.exhausted_epoch.store(0, std::sync::atomic::Ordering::Release);
    }
}

/// Compact packed bitset of dynamic descriptor slot occupancy (1 bit per slot:
/// 48 KiB for 393,216 slots vs 384 KiB for `Vec<bool>`), scanning and clearing
/// 64 slots per machine word under `HostHeap::next`.
pub(super) struct DynamicBits {
    len: usize,
    words: Vec<u64>,
}

impl DynamicBits {
    #[inline]
    fn word_mask(lo: usize, hi: usize) -> u64 {
        let low = if lo == 0 { u64::MAX } else { !((1u64 << lo) - 1) };
        let high = if hi >= 64 { u64::MAX } else { (1u64 << hi) - 1 };
        low & high
    }

    pub(super) fn new(len: usize) -> Self {
        let mut words = vec![0u64; len.div_ceil(64)];
        let tail = len % 64;
        if tail != 0
            && let Some(last) = words.last_mut()
        {
            *last = !((1u64 << tail) - 1);
        }
        Self { len, words }
    }

    fn find_in_range(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        if n == 0 || end.saturating_sub(start) < n {
            return None;
        }
        let first_word = start / 64;
        let last_word = (end - 1) / 64;
        let mut run = 0usize;
        let mut run_start = start;
        for wi in first_word..=last_word {
            let base = wi * 64;
            let lo = if wi == first_word { start - base } else { 0 };
            let hi = if wi == last_word { end - base } else { 64 };
            let mut w = self.words[wi];
            if lo > 0 {
                w |= (1u64 << lo) - 1;
            }
            if hi < 64 {
                w |= !((1u64 << hi) - 1);
            }
            if w == u64::MAX {
                run = 0;
                continue;
            }
            if w == 0 {
                if run == 0 {
                    run_start = base;
                }
                run += 64;
                if run >= n {
                    return Some(run_start);
                }
                continue;
            }
            if run > 0 {
                let tz = w.trailing_zeros() as usize;
                if run + tz >= n {
                    return Some(run_start);
                }
                run = 0;
            }
            let mut bit = lo;
            while bit < hi {
                let shifted = w >> bit;
                if shifted == 0 {
                    run_start = base + bit;
                    run = 64 - bit;
                    if run >= n {
                        return Some(run_start);
                    }
                    break;
                }
                let ones = shifted.trailing_ones() as usize;
                bit += ones;
                if bit >= hi {
                    break;
                }
                let shifted0 = w >> bit;
                if shifted0 == 0 {
                    run_start = base + bit;
                    run = 64 - bit;
                    if run >= n {
                        return Some(run_start);
                    }
                    break;
                }
                let zeros = shifted0.trailing_zeros() as usize;
                if zeros >= n {
                    return Some(base + bit);
                }
                bit += zeros;
            }
        }
        None
    }

    /// Searches `[cursor, len)` then `[0, min(cursor + n - 1, len))` for `n`
    /// contiguous free slots (never wrapping across `len`).
    pub(super) fn find_run(&self, cursor: usize, n: usize) -> Option<usize> {
        if let Some(at) = self.find_in_range(cursor, self.len, n) {
            return Some(at);
        }
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(self.len);
        self.find_in_range(0, second_end, n)
    }

    pub(super) fn mark_range(&mut self, first: usize, n: usize) {
        let end = (first + n).min(self.len);
        if first >= end {
            return;
        }
        let first_word = first / 64;
        let last_word = (end - 1) / 64;
        for wi in first_word..=last_word {
            let base = wi * 64;
            let lo = if wi == first_word { first - base } else { 0 };
            let hi = if wi == last_word { end - base } else { 64 };
            self.words[wi] |= Self::word_mask(lo, hi);
        }
    }

    pub(super) fn clear_range(&mut self, first: usize, n: usize) -> u32 {
        let end = (first + n).min(self.len);
        if first >= end {
            return 0;
        }
        let first_word = first / 64;
        let last_word = (end - 1) / 64;
        let mut cleared = 0u32;
        for wi in first_word..=last_word {
            let base = wi * 64;
            let lo = if wi == first_word { first - base } else { 0 };
            let hi = if wi == last_word { end - base } else { 64 };
            let mask = Self::word_mask(lo, hi);
            cleared += (self.words[wi] & mask).count_ones();
            self.words[wi] &= !mask;
        }
        cleared
    }
}

/// Static bindless slots holding tabled placed-texture views skipped by `Spans`
/// so `detach_placed_texture` and `texture_views_remade` still find and release
/// unmapped or mip-grown `ID3D12Resource` handles pinned in `HostHeap::kept`.
#[derive(Default)]
pub(super) struct TabledPlaced {
    by_addr: std::collections::HashMap<u64, Vec<u32>, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    by_slot: std::collections::HashMap<u32, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl TabledPlaced {
    pub(super) fn note(&mut self, slot: u32, addr: u64) {
        if self.by_slot.get(&slot) == Some(&addr) {
            return;
        }
        self.forget(slot);
        self.by_slot.insert(slot, addr);
        self.by_addr.entry(addr).or_default().push(slot);
    }

    pub(super) fn forget(&mut self, slot: u32) {
        let Some(addr) = self.by_slot.remove(&slot) else {
            return;
        };
        if let Some(slots) = self.by_addr.get_mut(&addr) {
            if let Some(pos) = slots.iter().position(|&s| s == slot) {
                slots.swap_remove(pos);
            }
            if slots.is_empty() {
                self.by_addr.remove(&addr);
            }
        }
    }

    pub(super) fn slots_at(&self, addr: u64) -> Vec<u32> {
        self.by_addr.get(&addr).cloned().unwrap_or_default()
    }
}

pub(crate) struct HostHeap {
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The 12-byte `[tag, i, generation]` record headers of the title's heap as
    /// the pass over records copied in as bytes last saw them
    /// ([`Copied::changes_headers`]). Made on first use (12 B/slot instead of
    /// 32 B/slot: ~7.3 MiB vs ~19.4 MiB, L3-resident on Zen 5).
    copied: Mutex<Vec<[u32; 3]>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in (constant buffer views).
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// Newly copied `PLACED` descriptors waiting for a draw
    /// ([`HostHeap::copied_wait_placed`]), flushed immediately ahead of
    /// one-shot decoration/ped texture bakes ([`HostHeap::copied_before_bake`]).
    waiting_placed: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Exact bitset of slots whose `kept[index]` currently holds `Some(_)` so
    /// `release()` and `swap_kept(..., None)` skip empty slots 64 at a time
    /// without locking `kept`.
    kept_present: Slots,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, DynamicBits)>,
    /// Notified whenever [`HostHeap::release`] frees dynamic slots so recording
    /// threads can wait briefly instead of dropping draws when the pool is full.
    released: std::sync::Condvar,
    /// Number of threads currently sleeping on `released` (mutated under `next`).
    waiters: std::sync::atomic::AtomicU32,
    /// Release epoch and fast-fail state for [`HostHeap::dynamic_or_wait`].
    wait_gate: DynamicWaitGate,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Write-back cached CPU mirror of `strides[0..count + dynamic]` so
    /// `write_stride` skips redundant volatile stores to Write-Combined memory.
    stride_shadow: Box<[std::sync::atomic::AtomicU32]>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots currently tracked in `textures` (exact lock-free filter so
    /// non-queued slots skip `self.textures.lock()`).
    in_textures: Slots,
    /// Title slots currently tracked in `placed` (lock-free fast filter so
    /// non-placed slots skip `self.placed.lock()`).
    in_placed: Slots,
    /// Title slots currently tracked in `tabled_placed` (lock-free fast filter).
    in_tabled_placed: Slots,
    /// Title slots currently tracked in `tlas_slots` (lock-free fast filter so
    /// non-RTAS slots skip `self.tlas_slots.lock()` when `--hw-rt` is active).
    in_tlas: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// Placed texture static slots skipped by `placed` because they were tabled,
    /// still tracked by address for `detach_placed_texture` / `texture_views_remade`.
    tabled_placed: Mutex<TabledPlaced>,
    /// Hardware-RT (`VICTORY_HW_RT=1`): title slots holding an RTAS SRV, mapped
    /// to their console TLAS GPU VA so [`HostHeap::refresh_tlas`] updates them
    /// in place whenever a TLAS is first built or reallocated.
    has_tlas_slots: std::sync::atomic::AtomicBool,
    tlas_slots: Mutex<std::collections::HashMap<u32, u64>>,
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Where placed textures start whose first level with memory changed since a
/// texture pass last took them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Schedules the placed texture at `start` for view remaking once the
/// submissions begun so far (including the list whose step calls this) have
/// run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER`; on by
/// default, `0` to disable).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    crate::config::get().show_after
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Pre-created immutable CPU descriptors for `neutral()` (Texture2D and Texture2DArray)
/// so `neutral_for` copies a descriptor instead of calling `CreateShaderResourceView` each time.
struct NeutralViews {
    _heap: ID3D12DescriptorHeap,
    tex2d: usize,
    tex2d_array: usize,
    texture: ID3D12Resource,
}

// SAFETY: non-shader-visible CPU descriptor heap read immutably after init; COM resource is thread-safe.
unsafe impl Send for NeutralViews {}
// SAFETY: descriptors inside the CPU-only heap are never mutated after init.
unsafe impl Sync for NeutralViews {}

fn cached_neutral_views() -> Option<&'static NeutralViews> {
    static CACHED: std::sync::OnceLock<Option<NeutralViews>> = std::sync::OnceLock::new();
    CACHED
        .get_or_init(|| {
            let (texture, host) = (neutral()?, host()?);
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: plain CPU-only descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
            .ok()?;
            // SAFETY: live heap.
            let (base, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(kind) as usize,
                )
            };
            let tex2d = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base };
            let tex2d_array = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + step };
            let d2 = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            let d2a = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            };
            // SAFETY: slots in our CPU-only heap, live immutable texture.
            unsafe {
                host.device.CreateShaderResourceView(texture, Some(&d2), tex2d);
                host.device.CreateShaderResourceView(texture, Some(&d2a), tex2d_array);
            }
            Some(NeutralViews {
                _heap: heap,
                tex2d: tex2d.ptr,
                tex2d_array: tex2d_array.ptr,
                texture: texture.clone(),
            })
        })
        .as_ref()
}

/// Returns a pre-created immutable CPU descriptor for `neutral()` matching `view`,
/// plus the neutral texture resource to keep alive, if `view` is a 2D texture or array.
pub(super) fn cached_neutral_for(view: &View) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => return None,
    };
    let n = cached_neutral_views()?;
    let ptr = match dimension {
        TEXTURE2D => n.tex2d,
        TEXTURE2D_ARRAY => n.tex2d_array,
        _ => return None,
    };
    Some((D3D12_CPU_DESCRIPTOR_HANDLE { ptr }, n.texture.clone()))
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D texture's or an array's; else a null one of its kind.
#[cfg(test)]
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    if let (Some((src, tex)), Some(host)) = (cached_neutral_for(view), host()) {
        // SAFETY: `src` is a live immutable CPU descriptor; `at` is a valid view slot.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                at,
                src,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        return Some(tex);
    }
    null_for(view, at);
    None
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in (or promote in-place
/// re-uploads on another worker's unsubmitted list) before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    pub(crate) origin: (usize, u64),
    flip: Flip,
    /// Whether submitting `origin` still needs to push `flip` to `FLIPS`
    /// (`false` for in-place re-uploads on an already-published slot).
    needs_flip: bool,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Inserts `item` into `PENDING_LIST_FLIPS`, replacing any older entry for the
/// same `(heap, index)` so repeated re-uploads of the same slot on queued lists
/// never pile up duplicates for `flush_for_bake` to re-upload redundantly.
fn push_pending_list_flip(mut item: PendingListFlip) {
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = pending
        .iter()
        .position(|p| p.flip.heap == item.flip.heap && p.flip.index == item.flip.index)
    {
        let old = pending.swap_remove(pos);
        if old.flip.key == item.flip.key {
            item.flip.late = item.flip.late.or(old.flip.late);
            item.needs_flip |= old.needs_flip;
        }
    }
    pending.push(item);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
}

fn take_pending_list_flip(id: u64) -> Option<(Flip, bool)> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some((entry.flip, entry.needs_flip))
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => {
                // Only spans whose own head (`min(HEAD, len)`) actually overlaps
                // this span's head clash: small linear textures (e.g. 256-byte 1D
                // tint palettes) are packed 256 bytes apart with zero overlap.
                let head_end = end.min(start.saturating_add(HEAD));
                self.by_start
                    .range(start.saturating_sub(HEAD - 1)..head_end)
                    .filter(|&(&at, &(old_end, _))| old_end.min(at.saturating_add(HEAD)) > start)
                    .map(|(&at, _)| at)
                    .collect()
            }
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    self.first.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    remapped_all(&[(at, len)]);
}

/// Batched [`remapped`]: checks [`SPANNED`] once and acquires `REMAPPED` at most once
/// for all overlapping `(at, len)` spans in a landing job.
pub(crate) fn remapped_all(spans: &[(usize, usize)]) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    if spans.is_empty() {
        return;
    }
    let (sp0, sp1) = (SPANNED[0].load(Relaxed), SPANNED[1].load(Relaxed));
    let mut matching = spans.iter().filter_map(|&(at, len)| {
        let (start, end) = (at as u64, at.saturating_add(len) as u64);
        (start < end && end > sp0 && start < sp1).then_some((start, end))
    }).peekable();
    if matching.peek().is_none() {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = 0u64;
    for (start, end) in matching {
        added += 1;
        // Pages are mapped one after the other.
        if let Some(last) = ranges.last_mut()
            && last.1 == start
        {
            last.1 = end;
            continue;
        }
        if ranges.len() >= MOST {
            // No pass runs (no shader that picks textures by index is bound):
            // the slots there are looked at when they are due, as before.
            STALE[2].fetch_add(ranges.len() as u64, Relaxed);
            ranges.clear();
        }
        ranges.push((start, end));
    }
    STALE[1].fetch_add(added, Relaxed);
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    writes: u64,
    /// Latest upload frame recorded by [`TextureQueue::recheck`], for an O(1)
    /// fast path checking whether any recently uploaded texture needs a bake
    /// alias-write recheck.
    recent_recheck: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::HashMap<u32, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

/// Finalizes the due ordering outside `HostHeap::textures`'s mutex so
/// sorting thousands of queued texture slots never blocks worker threads.
pub(super) fn finish_due(
    mut again: Vec<(u32, u64)>,
    mut fresh: Vec<(u32, u64)>,
    max: usize,
) -> Vec<(u32, u64)> {
    let newest_first = |a: &(u32, u64), b: &(u32, u64)| b.1.cmp(&a.1);
    if max == 0 {
        return Vec::new();
    }
    if again.len() > max {
        again.select_nth_unstable_by(max, newest_first);
        again.truncate(max);
    }
    again.sort_unstable_by(newest_first);
    if again.len() == max || fresh.is_empty() {
        return again;
    }
    fresh.sort_unstable_by(newest_first);
    let mut order = again;
    order.reserve((max - order.len()).min(fresh.len()));
    let (mut new, mut old) = (0, fresh.len());
    while new < old && order.len() < max {
        order.push(fresh[new]);
        new += 1;
        if new < old && order.len() < max {
            old -= 1;
            order.push(fresh[old]);
        }
    }
    order
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Single-pass collection of due slots (split into `again` and `fresh`)
    /// plus `census`, so sorting can run after dropping `HostHeap::textures`.
    pub(super) fn due_parts_and_census(
        &self,
        frame: u64,
        collect: bool,
    ) -> (Vec<(u32, u64)>, Vec<(u32, u64)>, [u64; 5]) {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        let mut again: Vec<(u32, u64)> = Vec::new();
        let mut fresh: Vec<(u32, u64)> = Vec::new();
        for (&index, w) in &self.slots {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                if collect {
                    if w.looks > 0 || w.mapped > 0 {
                        again.push((index, w.write));
                    } else {
                        fresh.push((index, w.write));
                    }
                }
            }
        }
        (again, fresh, c)
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (again, fresh, _) = self.due_parts_and_census(frame, max > 0);
        finish_due(again, fresh, max)
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    /// Returns `true` if removed.
    fn done(&mut self, index: u32, write: u64) -> bool {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
            true
        } else {
            false
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
            self.recent_recheck = self.recent_recheck.max(uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// Whether slot `index` is currently scheduled as due on or before `frame`.
    fn is_due(&self, index: u32, frame: u64) -> bool {
        self.slots.get(&index).is_some_and(|w| w.due <= frame)
    }

    /// Recheck slots uploaded within `max_age` frames of `frame`, for a
    /// decoration/ped bake pass that must catch late alias writes before
    /// `RECHECK_FRAMES` expires.
    fn bake_rechecks(&self, frame: u64, max_age: u64) -> Vec<(u32, u64)> {
        if self.recent_recheck == 0 || frame.saturating_sub(self.recent_recheck) > max_age {
            return Vec::new();
        }
        let mut out: Vec<(u32, u64)> = self
            .slots
            .iter()
            .filter(|(_, w)| w.checked.2 != 0 && frame.saturating_sub(w.checked.4) <= max_age)
            .map(|(&index, w)| (index, w.write))
            .collect();
        out.sort_unstable_by_key(|&(index, _)| index);
        out
    }

    /// Whether any recheck slot was uploaded within `max_age` frames of `frame`.
    fn has_recent_rechecks(&self, frame: u64, max_age: u64) -> bool {
        self.recent_recheck > 0
            && frame.saturating_sub(self.recent_recheck) <= max_age
            && self
                .slots
                .values()
                .any(|w| w.checked.2 != 0 && frame.saturating_sub(w.checked.4) <= max_age)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        self.due_parts_and_census(frame, false).2
    }
}


/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    stride_word: u32,
    kept: Kept,
    listed: Listed,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
struct ListViews {
    recording: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    /// Next free descriptor slot inside `heap` (advances by `1` when no raw
    /// twin is needed, `2` when a buffer view has a raw twin).
    next: u32,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    const SLOTS: u32 = 16384;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews { recording: 0, heap, step, start, next: 0, made: Default::default() })
        }
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).map(|m| m.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

