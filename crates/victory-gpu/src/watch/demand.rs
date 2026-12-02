//! Stage C lazy demand-readback (`PAGE_NOACCESS`) guard infrastructure.
//!
//! Large GPU-written carded buffers (`>= 16 MiB`) whose bytes are rarely or
//! never read by the title CPU can arm dirty 64 KiB blocks as `PAGE_NOACCESS`
//! via [`arm_demand_blocks`] instead of eagerly DMA-fetching and CPU-merging
//! them on every flight. On the first CPU read, CPU write, `safecopy` read,
//! kernel write, or alias mapping touching an armed block, this module invokes
//! the registered pull handler to materialize the block's GPU bytes (writing
//! through [`crate::views::beside`] while the title VA remains `PAGE_NOACCESS`
//! for physical-page views so sibling threads never observe torn/stale bytes),
//! restores `PAGE_READWRITE`, and resumes execution transparently.
//!
//! # Lock Ordering
//! - Strict one-way hierarchy: `MAPPING.read` -> `DEMAND_LOCKS` ->
//!   (`HANDLER.read()` briefly to clone the `Arc`, dropped before calling
//!   `pull`) -> `pull` -> `GUARDS`.
//! - Unmap/free disarm ([`disarm_demand_range_on_unmap`]) is always invoked
//!   while the caller already holds `GuardSet::lock` covering the range (never
//!   acquiring `DEMAND_LOCKS`), strictly serializing with [`arm_demand_blocks`],
//!   [`disarm_demand_range`], and [`materialize_demand_block`]'s `VirtualProtect`
//!   while preventing any AB-BA deadlock with `MAPPING.write()`.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::*;

type DemandPullFn = dyn Fn(usize, bool, Option<usize>) -> bool + Send + Sync;

/// Lock-free bitmap of 64 KiB blocks currently armed `PAGE_NOACCESS` for lazy
/// GPU-to-CPU demand readback.
pub(super) static DEMAND: Bits = Bits::new();

/// Number of 64 KiB blocks currently armed in [`DEMAND`]. When `0` (default
/// when `VICTORY_LAZY_LAND` is off), all hot paths short-circuit on a single
/// atomic load.
static DEMAND_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Sticky flag set once the first Stage C `PAGE_NOACCESS` block is armed so
/// VEH READ-fault retries (`readable(at)`) stay zero-cost when Stage C is unused
/// yet still recover threads that trapped on `PAGE_NOACCESS` right before
/// another thread finished restoring `PAGE_READWRITE` and dropping `DEMAND_ACTIVE` to `0`.
static DEMAND_EVER_ARMED: AtomicBool = AtomicBool::new(false);

/// Cumulative demand counters: `[read_faults, write_faults, kernel_pulls, disarms]`.
static DEMAND_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Per-shard serialization locks for demand arm/materialize/disarm so two
/// threads faulting on the same 64 KiB block pull it from the GPU once.
static DEMAND_LOCKS: [Mutex<()>; GUARD_SHARDS] = [const { Mutex::new(()) }; GUARD_SHARDS];

/// Registered pull handler invoked as `pull(block, is_write, beside_addr)`.
static HANDLER: RwLock<Option<Arc<DemandPullFn>>> = RwLock::new(None);

thread_local! {
    /// Re-entrancy guard preventing a pull callback from deadlocking on itself
    /// if it ever faults on a `PAGE_NOACCESS` block in the same shard.
    static IN_DEMAND_PULL: Cell<bool> = const { Cell::new(false) };
}

struct PullGuard;

impl PullGuard {
    fn enter() -> Option<Self> {
        if IN_DEMAND_PULL.replace(true) {
            return None;
        }
        Some(PullGuard)
    }
}

impl Drop for PullGuard {
    fn drop(&mut self) {
        IN_DEMAND_PULL.set(false);
    }
}

#[inline]
fn demand_lock(block: usize) -> std::sync::MutexGuard<'static, ()> {
    DEMAND_LOCKS[guard_shard(block)].lock().unwrap_or_else(|e| e.into_inner())
}

/// Lock-free fast check whether any 64 KiB block is currently armed for
/// lazy demand readback.
#[inline]
pub(super) fn demand_active() -> bool {
    DEMAND_ACTIVE.load(Ordering::SeqCst) != 0
}

/// Public lock-free fast check for `victory-hle` (`xmem.rs`) whether any Stage C
/// `PAGE_NOACCESS` demand block is currently armed (`DEMAND_ACTIVE != 0`).
#[inline]
pub fn title_memory_demand_active() -> bool {
    demand_active()
}

/// Proactively materializes every Stage C `PAGE_NOACCESS` demand-guarded block
/// overlapping any `(at, len)` range in `ranges`. Call OUTSIDE `xmem::PHYSICAL`
/// and `title_memory_remapping()` (`MAPPING.write()`) to avoid AB-BA deadlocks.
pub fn title_memory_pull_demand_ranges(ranges: &[(usize, usize)]) {
    if !demand_active() {
        return;
    }
    for &(at, len) in ranges {
        materialize_demand_range(at, len, false, true);
    }
}

/// Lock-free check whether any `(at, len)` range in `ranges` overlaps an armed
/// Stage C `DEMAND` block. Safe to call while holding `MAPPING.write()` so
/// `xmem` can drop locks, pull, and retry if a block was armed concurrently.
pub fn title_memory_has_demand_ranges(ranges: &[(usize, usize)]) -> bool {
    if !demand_active() {
        return false;
    }
    ranges.iter().any(|&(at, len)| has_demand_in(at, len))
}

/// Proactively materializes every Stage C `PAGE_NOACCESS` demand-guarded block
/// currently showing any physical section range `(section, offset, len)` in
/// `sections`. Call OUTSIDE `xmem::PHYSICAL` and `title_memory_remapping()`.
pub fn title_memory_pull_demand_sections(sections: &[(usize, u64, usize)]) {
    if !demand_active() {
        return;
    }
    for &(section, offset, len) in sections {
        if len == 0 {
            continue;
        }
        for (at, n) in crate::views::views_of_section(section, offset, len) {
            materialize_demand_range(at, n, false, true);
        }
    }
}

/// Check whether any existing view of any `(section, offset, len)` in `sections`
/// currently overlaps an armed Stage C `DEMAND` block (never acquires
/// `DEMAND_LOCKS` or invokes `pull`; safe under `MAPPING.write()`).
pub fn title_memory_has_demand_sections(sections: &[(usize, u64, usize)]) -> bool {
    if !demand_active() {
        return false;
    }
    for &(section, offset, len) in sections {
        if len == 0 {
            continue;
        }
        for (at, n) in crate::views::views_of_section(section, offset, len) {
            if has_demand_in(at, n) {
                return true;
            }
        }
    }
    false
}

/// Sticky lock-free check whether any Stage C `PAGE_NOACCESS` block has ever
/// been armed in this process.
#[inline]
pub(super) fn demand_ever_armed() -> bool {
    DEMAND_EVER_ARMED.load(Ordering::Acquire)
}

/// Lock-free check whether any 64 KiB block overlapping `[at, at + len)` is
/// currently armed `PAGE_NOACCESS` for lazy demand readback. O(1) fast path
/// when `DEMAND_ACTIVE == 0`.
#[allow(dead_code)]
#[inline]
pub(crate) fn has_demand_in(at: usize, len: usize) -> bool {
    if !demand_active() || len == 0 {
        return false;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    first < last && DEMAND.any(first, last)
}

/// Proactively materializes every `PAGE_NOACCESS` demand-guarded block
/// overlapping `[at, at + len)` on the calling thread (for submit/relay paths
/// to pull GPU bytes ahead of acquiring `CARD_WORK`/`QUEUE_ORDER` locks so no
/// re-entrant VEH fault occurs under locks).
#[allow(dead_code)]
pub(crate) fn pull_demand_range(at: usize, len: usize) {
    materialize_demand_range(at, len, false, true);
}

/// Registers (or replaces) the GPU-to-CPU pull callback invoked when a
/// `PAGE_NOACCESS`-armed 64 KiB block is touched on the CPU.
///
/// Arguments passed to `pull(block, is_write, beside_addr)`:
/// - `block`: 64 KiB VA block number (`va / BLOCK`).
/// - `is_write`: `true` on CPU write fault or kernel write; `false` on CPU read.
/// - `beside_addr`: `Some(addr)` in our always-writable `WholeView` when the
///   block is a physical-page view (title VA remains `PAGE_NOACCESS` until
///   `pull` returns so sibling threads never observe torn/stale bytes); `None`
///   for non-view allocations (title VA is restored to `PAGE_READWRITE` before
///   calling `pull`).
#[allow(dead_code)]
pub(crate) fn register_demand_handler(
    pull: impl Fn(usize, bool, Option<usize>) -> bool + Send + Sync + 'static,
) {
    install();
    *HANDLER.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(pull));
}

#[cfg(test)]
pub(super) fn clear_demand_handler() {
    *HANDLER.write().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Returns `[armed_now, read_faults, write_faults, kernel_pulls, disarms]`.
#[allow(dead_code)]
pub(crate) fn demand_stats() -> [u64; 5] {
    [
        DEMAND_ACTIVE.load(Ordering::Relaxed) as u64,
        DEMAND_STATS[0].load(Ordering::Relaxed),
        DEMAND_STATS[1].load(Ordering::Relaxed),
        DEMAND_STATS[2].load(Ordering::Relaxed),
        DEMAND_STATS[3].load(Ordering::Relaxed),
    ]
}

/// Arms `blocks` (64 KiB block numbers) as `PAGE_NOACCESS` for lazy GPU-to-CPU
/// demand readback, skipping aliased views, uncommitted holes, foreign blocks,
/// and ranges undergoing kernel/mapping changes. Returns how many blocks were
/// newly armed.
#[allow(dead_code)]
pub(crate) fn arm_demand_blocks(blocks: &[usize]) -> usize {
    use windows_sys::Win32::System::Memory::{
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
    };
    if blocks.is_empty() {
        return 0;
    }
    install();
    let mut armed = 0usize;
    for &block in blocks {
        if block >= Bits::MAX_BLOCKS || DEMAND.any(block, block + 1) {
            continue;
        }
        let va = block * BLOCK;
        if crate::views::any_aliased_spans(&[(va, BLOCK)]) {
            continue;
        }
        // Non-blocking `MAPPING.try_read()` so arming never races an active
        // `MAPPING.write()` remap and never blocks a writer.
        let Some(_reading) = title_memory_reading_now() else {
            continue;
        };
        let _d = demand_lock(block);
        let s = guard_shard(block);
        let mut g = guard_lock(s);
        // Physical-page view blocks whose `g.clean` bit is clear may hold a
        // pending CPU write not yet scanned by `watch::writes()`; arming them
        // `PAGE_NOACCESS` would hide that write from `guard_with_publishable`.
        let is_view_block = VIEW_BLOCKS.any(block, block + 1)
            || crate::views::mapped_blocks_state(block, block + 1).0;
        if DEMAND.any(block, block + 1)
            || crate::views::any_aliased_spans(&[(va, BLOCK)])
            || g.absent.contains(block)
            || g.foreign.contains(&block)
            || g.left_alone(block)
            || g.aliased.contains(block)
            || (is_view_block && !g.clean.contains(block))
        {
            continue;
        }
        // Publish `DEMAND` ahead of `VirtualProtect(PAGE_NOACCESS)` so any
        // thread faulting immediately sees the bit set.
        DEMAND_EVER_ARMED.store(true, Ordering::Release);
        DEMAND.set(block);
        DEMAND_ACTIVE.fetch_add(1, Ordering::SeqCst);
        // Dekker re-check against a concurrent `views::title_memory_view` that
        // published `ALIASED_BLOCKS` + `PAGES_TWICE` before calling `views_mapped`.
        if crate::views::any_aliased_spans(&[(va, BLOCK)]) {
            if DEMAND.fetch_clear(block) {
                DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
            }
            continue;
        }
        let was_protected = g.protected.remove(block);
        let was_clean = g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);

        let mut old = 0u32;
        // SAFETY: committed title memory block; only changing protection to
        // `PAGE_NOACCESS` while holding `MAPPING.read`, `DEMAND_LOCKS`, and shard `GUARDS`.
        let ok = unsafe { VirtualProtect(va as *const _, BLOCK, PAGE_NOACCESS, &mut old) } != 0;
        if ok && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            armed += 1;
            continue;
        }
        // Roll back unexpected protection or failed `VirtualProtect`.
        if ok {
            // SAFETY: restoring the prior foreign protection returned by OS.
            unsafe { VirtualProtect(va as *const _, BLOCK, old, &mut old) };
        }
        if DEMAND.fetch_clear(block) {
            DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
        }
        if was_protected && old == PAGE_READONLY {
            PROTECTED.set(block);
            g.protected.insert(block);
            if was_clean {
                g.clean.insert(block);
            }
        }
    }
    armed
}

/// Restores `PAGE_READWRITE` and drops `DEMAND` tracking on all armed blocks in
/// `[at, at + len)` without invoking the pull callback (used when demoting a
/// hot buffer back to eager readback after its latest GPU bytes are landed).
#[allow(dead_code)]
pub(crate) fn disarm_demand_range(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect};
    if !demand_active() || len == 0 {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    if first >= last || !DEMAND.any(first, last) {
        return;
    }
    let mut block = first;
    while block < last {
        if !DEMAND.piece_present(block) {
            block = ((block / Bits::PIECE_BLOCKS) + 1)
                .saturating_mul(Bits::PIECE_BLOCKS)
                .min(last);
            continue;
        }
        let word = block / 64;
        let until = ((word + 1) * 64).min(last);
        let mask = in_word(word * 64, block, until);
        let bits = DEMAND.word_load(word) & mask;
        for bit in BitsOf(bits) {
            let b = word * 64 + bit;
            let _d = demand_lock(b);
            let _g = guard_lock(guard_shard(b));
            if !DEMAND.any(b, b + 1) {
                continue;
            }
            let mut old = 0u32;
            // SAFETY: disarming our own `PAGE_NOACCESS` guard before clearing
            // `DEMAND` so racing threads faulting on `PAGE_NOACCESS` never
            // observe `DEMAND == 0`.
            let ok = unsafe {
                VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old)
            } != 0;
            if ok && old != PAGE_NOACCESS && old != PAGE_READWRITE {
                // SAFETY: address had a foreign protection; restore it.
                unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, old, &mut old) };
            }
            if DEMAND.fetch_clear(b) {
                DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                DEMAND_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        block = until;
    }
}

/// Disarms armed demand blocks in `[first, last)` during unmapping/remapping/freeing.
///
/// Caller MUST hold `GuardSet::lock` covering `shards_in(first, last)`. Never
/// acquires `DEMAND_LOCKS` (preventing AB-BA deadlocks with `MAPPING.write()`),
/// while holding `GUARDS` strictly serializes with [`arm_demand_blocks`],
/// [`disarm_demand_range`], and [`materialize_demand_block`]'s `VirtualProtect`.
/// When `restore_rw` is true, restores `PAGE_READWRITE` BEFORE clearing `DEMAND`.
/// Returns how many blocks were disarmed.
pub(super) fn disarm_demand_range_on_unmap(first: usize, last: usize, restore_rw: bool) -> usize {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect};
    if !demand_active() {
        return 0;
    }
    let last = last.min(Bits::MAX_BLOCKS);
    if first >= last || !DEMAND.any(first, last) {
        return 0;
    }
    let mut total = 0usize;
    let mut block = first;
    while block < last {
        if !DEMAND.piece_present(block) {
            block = ((block / Bits::PIECE_BLOCKS) + 1)
                .saturating_mul(Bits::PIECE_BLOCKS)
                .min(last);
            continue;
        }
        let word = block / 64;
        let until = ((word + 1) * 64).min(last);
        let mask = in_word(word * 64, block, until);
        let bits = DEMAND.word_load(word) & mask;
        if bits != 0 {
            if restore_rw {
                for bit in BitsOf(bits) {
                    let b = word * 64 + bit;
                    let mut old = 0u32;
                    // SAFETY: caller holds `GuardSet::lock` covering `b`;
                    // restore `PAGE_READWRITE` BEFORE clearing `DEMAND` so
                    // racing threads never fault on `PAGE_NOACCESS` with `DEMAND == 0`.
                    let ok = unsafe {
                        VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old)
                    } != 0;
                    if ok && old != PAGE_NOACCESS && old != PAGE_READWRITE {
                        // SAFETY: restore unexpected foreign protection.
                        unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, old, &mut old) };
                    }
                }
            }
            let cleared = DEMAND.fetch_clear_word(word, bits);
            if cleared != 0 {
                let n = cleared.count_ones() as usize;
                DEMAND_ACTIVE.fetch_sub(n, Ordering::AcqRel);
                DEMAND_STATS[3].fetch_add(n as u64, Ordering::Relaxed);
                total += n;
            }
        }
        block = until;
    }
    total
}

/// Materializes a single `PAGE_NOACCESS` demand-guarded 64 KiB block on CPU
/// fault (`is_kernel == false`) or ahead of a kernel write / alias mapping
/// (`is_kernel == true`). Returns `true` if the block was demand-guarded and
/// is now accessible (`PAGE_READWRITE`), so a VEH fault can resume execution.
pub(super) fn materialize_demand_block(block: usize, is_write: bool, is_kernel: bool) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect};
    if block >= Bits::MAX_BLOCKS || !demand_active() || !DEMAND.any(block, block + 1) {
        return false;
    }
    let Some(_reentry) = PullGuard::enter() else {
        return false;
    };
    let _d = demand_lock(block);
    let va = block * BLOCK;
    if !DEMAND.any(block, block + 1) {
        // Another thread materialized, disarmed, or unmapped this block while
        // we waited. Only tell VEH to retry directly if the page is actually
        // accessible now; if it was unmapped or re-guarded RO for a write,
        // return `false` so `on_write` runs `open_fault_block` / `ours` / `came_back`.
        return !is_kernel && if is_write { writable(va) } else { readable(va) };
    }
    let handler = HANDLER.read().unwrap_or_else(|e| e.into_inner()).clone();
    let beside_view = crate::views::beside_raw(va, BLOCK);
    let beside_addr = beside_view.as_ref().map(|&(addr, _)| addr);

    let ok = if let Some(addr) = beside_addr {
        // Physical-page view: materialize through `WholeView` while title VA
        // stays `PAGE_NOACCESS` so sibling threads cannot observe partial bytes.
        let pulled = handler.as_ref().is_none_or(|f| f(block, is_write, Some(addr)));
        if pulled {
            // Serialize with `disarm_demand_range_on_unmap` under `GUARDS[s]`:
            // re-check `DEMAND`, restore `PAGE_READWRITE` BEFORE clearing
            // `DEMAND` so racing threads never fault with `DEMAND == 0`.
            let _g = guard_lock(guard_shard(block));
            if DEMAND.any(block, block + 1) {
                let mut old = 0u32;
                // SAFETY: restoring access to our own `PAGE_NOACCESS` block after
                // `WholeView` materialization completed.
                let vp = unsafe {
                    VirtualProtect(va as *const _, BLOCK, PAGE_READWRITE, &mut old)
                } != 0;
                let expected = vp && matches!(old, PAGE_NOACCESS | PAGE_READWRITE);
                if vp && !expected {
                    // SAFETY: restore unexpected foreign protection.
                    unsafe { VirtualProtect(va as *const _, BLOCK, old, &mut old) };
                }
                if DEMAND.fetch_clear(block) {
                    DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                }
                expected
            } else {
                // `disarm_demand_range_on_unmap` concurrently unmapped/disarmed it
                // while `pull` ran; do not touch its protection and let VEH check
                // `readable`/`writable`/`ours`/`came_back`.
                false
            }
        } else {
            false
        }
    } else {
        // Non-view (`MEM_WRITE_WATCH`) allocation: restore `PAGE_READWRITE`
        // before invoking `pull` so the callback can write directly to `va`.
        let vp_ok = {
            let _g = guard_lock(guard_shard(block));
            if !DEMAND.any(block, block + 1) {
                return false;
            }
            let mut old = 0u32;
            // SAFETY: restoring access to our own `PAGE_NOACCESS` block so `pull`
            // can write materialized GPU bytes into `va`.
            let vp = unsafe {
                VirtualProtect(va as *const _, BLOCK, PAGE_READWRITE, &mut old)
            } != 0;
            if !vp {
                if DEMAND.fetch_clear(block) {
                    DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                }
                false
            } else if old != PAGE_NOACCESS && old != PAGE_READWRITE {
                // SAFETY: unexpected foreign protection; restore it.
                unsafe { VirtualProtect(va as *const _, BLOCK, old, &mut old) };
                if DEMAND.fetch_clear(block) {
                    DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
                }
                false
            } else {
                true
            }
        };
        if !vp_ok {
            return false;
        }
        let pulled = handler.as_ref().is_none_or(|f| f(block, is_write, None));
        if DEMAND.fetch_clear(block) {
            DEMAND_ACTIVE.fetch_sub(1, Ordering::AcqRel);
        }
        pulled
    };

    drop(beside_view);
    if ok {
        let stat_idx = if is_kernel {
            2
        } else if is_write {
            1
        } else {
            0
        };
        DEMAND_STATS[stat_idx].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// Materializes every `PAGE_NOACCESS` demand-guarded block overlapping
/// `[at, at + len)` before a kernel write or alias view mapping.
pub(super) fn materialize_demand_range(at: usize, len: usize, is_write: bool, is_kernel: bool) {
    if !demand_active() || len == 0 {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    if first >= last || !DEMAND.any(first, last) {
        return;
    }
    let mut block = first;
    while block < last {
        if !DEMAND.piece_present(block) {
            block = ((block / Bits::PIECE_BLOCKS) + 1)
                .saturating_mul(Bits::PIECE_BLOCKS)
                .min(last);
            continue;
        }
        let word = block / 64;
        let until = ((word + 1) * 64).min(last);
        let mask = in_word(word * 64, block, until);
        let bits = DEMAND.word_load(word) & mask;
        for bit in BitsOf(bits) {
            let _ = materialize_demand_block(word * 64 + bit, is_write, is_kernel);
        }
        block = until;
    }
}
