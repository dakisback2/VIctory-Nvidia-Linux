//! Stage C lazy demand-readback (`VICTORY_LAZY_LAND=1`) state, on-demand
//! 64 KiB GPU-to-CPU pull handler, and per-block/per-shadow hot-fault demotion.
//!
//! Large carded title buffers (`>= 16 MiB`, non-window) often hold gigabytes of
//! GPU-only working sets (skinned vertices, meshlet culling outputs, indirect
//! draw args, RT scratch) mixed with a small set of CPU-read counter/query
//! blocks. Instead of eagerly DMA-fetching and CPU-merging every GPU-written
//! 64 KiB block on every relay landing, [`lazy_try_defer_piece`] arms cold
//! interior 64 KiB blocks as `PAGE_NOACCESS` via [`crate::watch::arm_demand_blocks`].
//!
//! On the first CPU read, CPU write, `safecopy` read, kernel write, or alias
//! mapping touching an armed block, [`pull_demand_block`] pulls that single
//! 64 KiB block from VRAM over [`crate::host::pull_card_slice`]'s dedicated
//! high-priority Copy queue, diff-merges GPU-modified bytes into title memory
//! (via `beside_addr` `WholeView` when available, or page-safe `safecopy::merge`)
//! and `shadow.data`, and tracks per-block fault counts:
//! - After [`HOT_BLOCK_FAULTS`] (`2`) faults on a specific 64 KiB block, that
//!   block auto-promotes permanently to batched eager `RelayFetch` (zero
//!   repeated VEH faults on hot CPU-read rings inside the 182 MiB GPU heap,
//!   while keeping its thousands of cold GPU-only blocks lazy).
//! - If at least [`SHADOW_HOT_MIN_TOUCHED`] (`32`) blocks of a shadow have been
//!   touched and `>= 50%` became hot, the entire shadow demotes to eager.
//!
//! # Lock Ordering
//! Strict one-way DAG (`ARM_SERIAL` < `shadow.arm_gate` < `DEMAND_LOCKS` <
//! `shadow.merging` < leaf locks; `pull_demand_block` NEVER acquires
//! `ARM_SERIAL`, `shadow.arm_gate`, `host.submitted`, `CARD_WORK`,
//! `QUEUE_ORDER`, `LINE`, or `shadow.copied`):
//! - Arming (`lazy_try_defer_piece`): `ARM_SERIAL` -> `shadow.arm_gate.try_read()`
//!   (non-blocking) -> (`LAZY_BLOCKS` -> `LazyCard::state`, dropped) ->
//!   `watch::arm_demand_blocks` (`MAPPING.read` -> `DEMAND_LOCKS[shard]` -> `GUARDS`).
//! - Demand pull (`pull_demand_block`): `MAPPING.read` -> `DEMAND_LOCKS[shard]`
//!   -> `LAZY_BLOCKS` (pop & drop) -> `LAZY_CARDS.read` / `LazyCard::state`
//!   (clone pinned `Arc<Shadow>` & drop) -> `DEMAND_PULLER` (dropped before merge)
//!   -> `shadow.merging.read()` -> `card.dirty` -> `card.sent` ->
//!   `shadow.landings` -> `card.touched` -> `LazyCard::state` (`record_fault` /
//!   `clear_armed`, returning any unpinned `Arc<Shadow>` dropped strictly outside
//!   `LAZY_CARDS` and `LazyCard::state`).
//! - Sweep (`lazy_sweep`): `ARM_SERIAL.try_lock()` -> stale cleanup + collect
//!   orphan (`Arc::strong_count == 1`) / pressured blocks -> drop ALL lazy locks
//!   & `ARM_SERIAL` -> `watch::pull_demand_range`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, RwLock};

use super::*;

/// Minimum carded non-window title buffer size eligible for Stage C lazy landing.
pub(super) const LAZY_MIN_BYTES: u64 = 16 << 20;

/// Faults on a single 64 KiB block before promoting that block permanently to
/// batched eager `RelayFetch` readback.
const HOT_BLOCK_FAULTS: u8 = 2;

/// Minimum distinct blocks touched in a shadow before evaluating whole-shadow
/// hot-fault demotion.
const SHADOW_HOT_MIN_TOUCHED: usize = 32;

/// Whole-shadow demotion threshold: demote when `hot_count * 100 >= touched_count * 50`.
const SHADOW_HOT_PERCENT: usize = 50;

/// Cumulative Stage C telemetry:
/// `[0: deferred_skips, 1: arm_syscalls, 2: pulls, 3: hot_blocks, 4: demoted_shadows]`.
static LAZY_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Current number of 64 KiB blocks registered in [`LAZY_BLOCKS`] (O(1) fast path
/// for [`lazy_sweep`] when Stage C is inactive).
static LAZY_BLOCKS_LEN: AtomicUsize = AtomicUsize::new(0);

struct LazyCardState {
    /// 1 bit per whole interior 64 KiB block (`1` = armed in `LAZY_BLOCKS`).
    armed: Vec<u64>,
    /// Exact number of set bits in `armed`.
    armed_count: usize,
    /// Single strong pin kept ONLY while `armed_count > 0` so `LAZY_BLOCKS`
    /// stores lightweight `(shadow_id, behind)` pairs and `lazy_sweep()` can
    /// detect destroyed sub-allocated buffers via `Arc::strong_count == 1`.
    /// Must always be taken and dropped strictly OUTSIDE `LazyCard::state` and
    /// `LAZY_CARDS` (`Shadow::drop` acquires `LAZY_CARDS.write()`).
    pinned: Option<Arc<Shadow>>,
    /// 1 bit per whole interior 64 KiB block (`1` = ever deferred).
    touched: Vec<u64>,
    /// Pull-fault count per interior 64 KiB block (`>= HOT_BLOCK_FAULTS` => hot/eager).
    faults: Vec<u8>,
    touched_count: usize,
    hot_count: usize,
}

impl LazyCardState {
    fn new(num_blocks: usize) -> Self {
        let words = num_blocks.div_ceil(64);
        Self {
            armed: vec![0; words],
            armed_count: 0,
            pinned: None,
            touched: vec![0; words],
            faults: vec![0; num_blocks],
            touched_count: 0,
            hot_count: 0,
        }
    }

    #[inline]
    fn is_hot(&self, idx: usize) -> bool {
        self.faults.get(idx).is_none_or(|&f| f >= HOT_BLOCK_FAULTS)
    }

    #[inline]
    fn set_armed(&mut self, idx: usize, shadow: &Arc<Shadow>) {
        if idx < self.faults.len() {
            let w = idx / 64;
            let bit = 1u64 << (idx % 64);
            if self.armed[w] & bit == 0 {
                self.armed[w] |= bit;
                self.armed_count += 1;
                if self.pinned.is_none() {
                    self.pinned = Some(Arc::clone(shadow));
                }
            }
            if self.touched[w] & bit == 0 {
                self.touched[w] |= bit;
                self.touched_count += 1;
            }
        }
    }

    /// Clears armed bit for interior block `idx`. When the last armed block
    /// clears (`armed_count: 1 -> 0`), returns the unpinned `Arc<Shadow>` so
    /// the caller drops it strictly outside `LazyCard::state` and `LAZY_CARDS`.
    #[inline]
    fn clear_armed(&mut self, idx: usize) -> Option<Arc<Shadow>> {
        if idx < self.faults.len() {
            let w = idx / 64;
            let bit = 1u64 << (idx % 64);
            if self.armed[w] & bit != 0 {
                self.armed[w] &= !bit;
                self.armed_count = self.armed_count.saturating_sub(1);
                if self.armed_count == 0 {
                    return self.pinned.take();
                }
            }
        }
        None
    }

    /// Appends every currently armed 64 KiB block number (`base_block + idx`).
    fn collect_armed_blocks(&self, base_block: usize, out: &mut Vec<usize>) {
        for (w_idx, &word) in self.armed.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                out.push(base_block + (w_idx << 6) + b);
            }
        }
    }

    /// Records a demand pull on interior block `idx`; returns
    /// `(became_hot, demote_shadow, unpinned_shadow)`.
    fn record_fault(&mut self, idx: usize) -> (bool, bool, Option<Arc<Shadow>>) {
        let unpinned = self.clear_armed(idx);
        let Some(slot) = self.faults.get_mut(idx) else {
            return (false, false, unpinned);
        };
        let prev = *slot;
        *slot = prev.saturating_add(1);
        let became_hot = prev < HOT_BLOCK_FAULTS && *slot >= HOT_BLOCK_FAULTS;
        if became_hot {
            self.hot_count += 1;
        }
        let demote = self.touched_count >= SHADOW_HOT_MIN_TOUCHED
            && self.hot_count.saturating_mul(100) >= self.touched_count.saturating_mul(SHADOW_HOT_PERCENT);
        (became_hot, demote, unpinned)
    }
}

struct LazyCard {
    demoted: AtomicBool,
    base_block: usize,
    num_blocks: usize,
    state: Mutex<LazyCardState>,
}

impl LazyCard {
    fn new(start: u64, len: u64) -> Option<Self> {
        let start = start as usize;
        let end = start.checked_add(len as usize)?;
        let base_block = start.div_ceil(PIECE);
        let end_block = end / PIECE;
        if end_block <= base_block {
            return None;
        }
        let num_blocks = end_block - base_block;
        Some(Self {
            demoted: AtomicBool::new(false),
            base_block,
            num_blocks,
            state: Mutex::new(LazyCardState::new(num_blocks)),
        })
    }

    #[inline]
    fn piece_index(&self, block: usize) -> Option<usize> {
        let idx = block.checked_sub(self.base_block)?;
        (idx < self.num_blocks).then_some(idx)
    }
}

#[derive(Clone, Copy)]
struct LazyEntry {
    shadow_id: u64,
    /// `sent_as` (`behind`) of the latest completed flight that deferred this block.
    behind: u64,
}

static LAZY_CARDS: OnceLock<RwLock<HashMap<u64, Arc<LazyCard>>>> = OnceLock::new();
static LAZY_BLOCKS: OnceLock<RwLock<HashMap<usize, Vec<LazyEntry>>>> = OnceLock::new();
/// Serializes `lazy_try_defer_piece` (`LAZY_BLOCKS.insert`, `arm_demand_blocks`,
/// and rollback) against `lazy_sweep` (`try_lock`) so a sweep never deletes a
/// freshly inserted entry before `arm_demand_blocks` sets `DEMAND`. Never
/// acquired by `pull_demand_block` or `on_shadow_drop`.
static ARM_SERIAL: Mutex<()> = Mutex::new(());

fn lazy_cards() -> &'static RwLock<HashMap<u64, Arc<LazyCard>>> {
    LAZY_CARDS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lazy_blocks() -> &'static RwLock<HashMap<usize, Vec<LazyEntry>>> {
    LAZY_BLOCKS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn ensure_registered() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        crate::watch::register_demand_handler(pull_demand_block);
    });
}

fn get_or_create_card(shadow: &Shadow) -> Option<Arc<LazyCard>> {
    if let Some(card) = lazy_cards().read().unwrap_or_else(|e| e.into_inner()).get(&shadow.id) {
        return Some(card.clone());
    }
    let made = Arc::new(LazyCard::new(shadow.start, shadow.len)?);
    let mut map = lazy_cards().write().unwrap_or_else(|e| e.into_inner());
    Some(map.entry(shadow.id).or_insert_with(|| made).clone())
}

/// Returns whether a shadow's CPU staging buffer has already copied the 64 KiB
/// page containing `va` at least once (`copied[page] != 0`).
fn shadow_page_copied(shadow: &Shadow, va: usize) -> bool {
    let base = shadow.start as usize / PAGE;
    let Some(idx) = (va / PAGE).checked_sub(base) else {
        return false;
    };
    let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner());
    copied.get(idx).is_some_and(|&at| at != 0)
}

/// Returns whether `card.dirty` or `card.sent (> after)` overlaps shadow-relative `[lo, hi)`.
fn has_dirty_or_sent_after(shadow: &Shadow, lo: usize, hi: usize, after: u64) -> bool {
    let Some(card) = &shadow.card else {
        return true;
    };
    let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
    if dirty.iter().any(|&(a, b)| a < hi && b > lo) {
        return true;
    }
    let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
    let mut overlap = Vec::new();
    sent.near(after, lo, hi, &mut overlap);
    !overlap.is_empty()
}

/// Clears the armed bit for `(shadow_id, block)` and drops any unpinned
/// `Arc<Shadow>` strictly outside `LAZY_CARDS` and `LazyCard::state`.
fn clear_armed_for_id(shadow_id: u64, block: usize) {
    let card = lazy_cards()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&shadow_id)
        .cloned();
    if let Some(card) = card
        && let Some(idx) = card.piece_index(block)
    {
        let unpinned = card
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear_armed(idx);
        drop(unpinned);
    }
}

/// Attempts to defer fetching and merging a GPU-modified 64 KiB piece
/// `(shadow, lo..hi)` during `relay_card_back` by arming its title VA block as
/// `PAGE_NOACCESS` (`VICTORY_LAZY_LAND=1`).
///
/// Returns `true` ONLY when the block is guaranteed armed in both `LAZY_BLOCKS`
/// and `watch::DEMAND` (so `relay_card_back` may safely skip DMA-fetching and
/// CPU-merging it). Returns `false` for ineligible shadows/blocks, VRAM
/// pressure, active `merge_under_writes`/`placed_copy` (`arm_gate.try_read`),
/// boundary partial blocks, hot blocks/shadows, pending CPU dirty/sent
/// overlaps, in-progress pulls, or blocks `watch::arm_demand_blocks` declines
/// to arm (e.g. dirty view blocks, aliased views, or active remaps), in which
/// case the caller falls back to batched eager `RelayFetch`.
pub(crate) fn lazy_try_defer_piece(shadow: &Arc<Shadow>, lo: usize, hi: usize, behind: u64) -> bool {
    // 1. Structural eligibility: carded, non-window, watched, >= 16 MiB, whole aligned 64 KiB interior block.
    if shadow.window
        || shadow.card.is_none()
        || shadow.len < LAZY_MIN_BYTES
        || shadow.watched.load(Ordering::Relaxed) == NOT_WATCHED
        || crate::residency::pressured()
    {
        return false;
    }
    if hi <= lo || hi - lo != PIECE || hi > shadow.len as usize {
        return false;
    }
    let va = shadow.start as usize + lo;
    if !va.is_multiple_of(PIECE) {
        return false;
    }
    let block = va / PIECE;

    // 2. Per-shadow & per-block hot-fault check.
    let Some(card) = get_or_create_card(shadow) else {
        return false;
    };
    if card.demoted.load(Ordering::Acquire) {
        return false;
    }
    let Some(piece_idx) = card.piece_index(block) else {
        return false;
    };
    {
        let st = card.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.is_hot(piece_idx) {
            return false;
        }
    }

    // 3. Initial-refresh safety guard (leaf `shadow.copied` lock, outside `ARM_SERIAL`).
    if !shadow_page_copied(shadow, va) {
        return false;
    }

    ensure_registered();

    // Serialize `LAZY_BLOCKS` insertion + `arm_demand_blocks` against `lazy_sweep`
    // (which uses `try_lock`) and any concurrent deferrers. Never held by `pull_demand_block`.
    let _arm_serial = ARM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // Non-blocking `arm_gate.try_read()` refuses to arm while `merge_under_writes`
    // or `placed_copy` holds `arm_gate.write()` -> `merging.write()`, preventing
    // same-thread VEH -> `merging.read()` deadlocks without ever creating a
    // `merging <-> DEMAND_LOCKS` cycle.
    let Ok(_arm_gate) = shadow.arm_gate.try_read() else {
        return false;
    };

    if has_dirty_or_sent_after(shadow, lo, hi, behind) {
        return false;
    }

    // 4. Linearized fast path & arm registration under `LAZY_BLOCKS`:
    //    - If `LAZY_BLOCKS` already holds `block` AND `DEMAND` is live, the block
    //      is actively armed (NOT mid-pull): update/append our entry with 0 syscalls!
    //    - If `LAZY_BLOCKS` does NOT hold `block` yet `DEMAND` is live, another
    //      thread already popped `block` and is mid-pull right now -> return `false`
    //      (eager fallback) so we never lose Flight N+1's GPU writes to a racing clear.
    //    - Otherwise insert `(block -> shadow_id)` BEFORE `arm_demand_blocks(&[block])`
    //      so any immediate post-protect fault always observes our entry.
    let mut stale_ids: Vec<u64> = Vec::new();
    let need_arm = {
        let mut blocks = lazy_blocks().write().unwrap_or_else(|e| e.into_inner());
        let demand_live = crate::watch::has_demand_in(va, PIECE);
        if let Some(entries) = blocks.get_mut(&block) {
            if demand_live {
                if let Some(existing) = entries.iter_mut().find(|e| e.shadow_id == shadow.id) {
                    existing.behind = existing.behind.max(behind);
                } else {
                    entries.push(LazyEntry {
                        shadow_id: shadow.id,
                        behind,
                    });
                    card.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_armed(piece_idx, shadow);
                }
                false
            } else {
                // Stale entries whose DEMAND bit was cleared by unmap/free; replace and re-arm.
                stale_ids.extend(entries.drain(..).map(|e| e.shadow_id));
                entries.push(LazyEntry {
                    shadow_id: shadow.id,
                    behind,
                });
                true
            }
        } else {
            if demand_live {
                // Mid-pull race: a faulting thread already popped `LAZY_BLOCKS[block]`
                // and is currently executing `pull_demand_block`. Fall back eagerly.
                return false;
            }
            blocks.insert(
                block,
                vec![LazyEntry {
                    shadow_id: shadow.id,
                    behind,
                }],
            );
            LAZY_BLOCKS_LEN.store(blocks.len(), Ordering::Relaxed);
            true
        }
    };
    for old_id in stale_ids {
        clear_armed_for_id(old_id, block);
    }

    if !need_arm {
        LAZY_STATS[0].fetch_add(1, Ordering::Relaxed);
        return true;
    }

    // Mark `armed` (and pin `Arc<Shadow>` on `0 -> 1`) ahead of `arm_demand_blocks`
    // so an immediate concurrent pull always finds `pinned` and clears it cleanly.
    card.state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_armed(piece_idx, shadow);

    if crate::watch::arm_demand_blocks(&[block]) == 1 {
        LAZY_STATS[0].fetch_add(1, Ordering::Relaxed);
        LAZY_STATS[1].fetch_add(1, Ordering::Relaxed);
        return true;
    }

    // Could not arm safely (`!g.clean`, aliased, absent, remapping, or race):
    // roll back our entry and fall back to batched eager `RelayFetch`.
    {
        let mut blocks = lazy_blocks().write().unwrap_or_else(|e| e.into_inner());
        if let Some(entries) = blocks.get_mut(&block) {
            entries.retain(|e| e.shadow_id != shadow.id);
            if entries.is_empty() {
                blocks.remove(&block);
            }
        }
        LAZY_BLOCKS_LEN.store(blocks.len(), Ordering::Relaxed);
    }
    let unpinned = card
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear_armed(piece_idx);
    drop(unpinned);
    false
}

/// Merges a freshly pulled 64 KiB `gpu` slice for `shadow` at offset `lo` into
/// `beside_addr` (`WholeView`) or title memory (`shadow.start + lo`), updating
/// `shadow.data` (`held`) while skipping any pending CPU `dirty` / `sent(> behind)`
/// ranges. Never acquires `shadow.copied`.
fn merge_pulled_block(
    shadow: &Shadow,
    lo: usize,
    gpu: &[u8],
    behind: u64,
    beside_addr: Option<usize>,
) -> u64 {
    let Some(card) = &shadow.card else {
        return 0;
    };
    let len = gpu.len();
    if len == 0 || lo + len > shadow.len as usize {
        return 0;
    }
    let _merging = shadow.merging.read().unwrap_or_else(|e| e.into_inner());
    let skip: Vec<(usize, usize)> = {
        let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
        let mut skip: Vec<(usize, usize)> = dirty
            .iter()
            .copied()
            .filter(|&(a, b)| a < lo + len && b > lo)
            .collect();
        sent.near(behind, lo, lo + len, &mut skip);
        skip
    };
    let target_base = beside_addr.unwrap_or(shadow.start as usize + lo);
    let mut put = 0u64;
    let use_safe = crate::safecopy::on();
    for (a, b) in outside(lo, lo + len, skip) {
        let mut off = a - lo;
        let end = b - lo;
        while off < end {
            // `safecopy::merge` requires each call to lie within one 4 KiB OS page.
            let dst_addr = target_base + off;
            let page_left = KERNEL_PAGE - (dst_addr % KERNEL_PAGE);
            let n = page_left.min(end - off);
            if use_safe {
                // SAFETY: `gpu[off..off+n]` and `shadow.data[lo+off..lo+off+n]` are
                // valid non-overlapping slices within `shadow.len` (guarded by
                // `shadow.merging.read()`), and `[dst_addr, dst_addr + n)` lies
                // within one 4 KiB page (`WholeView` or `PAGE_READWRITE` title memory).
                let m = unsafe {
                    crate::safecopy::merge(
                        dst_addr as *mut u8,
                        gpu.as_ptr().add(off),
                        shadow.data.add(lo + off),
                        n,
                        true,
                    )
                };
                put += m.dwords * 4;
            } else {
                // SAFETY: `lo + off + n <= shadow.len`, guarded by `shadow.merging.read()`.
                let held = unsafe { std::slice::from_raw_parts_mut(shadow.data.add(lo + off), n) };
                let now = &gpu[off..off + n];
                let mut title = vec![0u8; n];
                let ok = if beside_addr.is_some() {
                    // SAFETY: `beside_addr` is our writable `WholeView` mapping of the block.
                    unsafe { std::ptr::copy_nonoverlapping(dst_addr as *const u8, title.as_mut_ptr(), n) };
                    true
                } else {
                    crate::host::read_into(dst_addr as *const u8, &mut title)
                };
                if ok {
                    if merge_piece(now, held, &mut title) {
                        if beside_addr.is_some() {
                            // SAFETY: `beside_addr` is writable `WholeView` memory.
                            unsafe { std::ptr::copy_nonoverlapping(title.as_ptr(), dst_addr as *mut u8, n) };
                        } else {
                            crate::host::write_mapped(dst_addr as *mut u8, title.as_ptr(), n);
                        }
                        put += n as u64;
                    }
                } else {
                    held.copy_from_slice(now);
                }
            }
            off += n;
        }
    }
    // Always note landing so `Shadow::take_landed()` skips re-uploading unchanged
    // 4 KiB pages on the next `Shadow::update` refresh.
    shadow.note_landing(lo, lo + len);
    put
}

/// Demand pull callback registered with [`crate::watch::register_demand_handler`].
/// Invoked under `DEMAND_LOCKS[shard]` on the first CPU read, CPU write,
/// `safecopy`, kernel write, or alias mapping touching an armed 64 KiB block.
fn pull_demand_block(block: usize, _is_write: bool, beside_addr: Option<usize>) -> bool {
    let entries = {
        let mut blocks = lazy_blocks().write().unwrap_or_else(|e| e.into_inner());
        let popped = blocks.remove(&block);
        LAZY_BLOCKS_LEN.store(blocks.len(), Ordering::Relaxed);
        popped
    };
    let Some(entries) = entries else {
        return true;
    };
    if entries.is_empty() {
        return true;
    }

    // Use a TLS heap buffer instead of a 64 KiB stack array so Windows VEH
    // handlers with tight thread stacks never risk stack overflow.
    thread_local! {
        static PULL_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    let va = block * PIECE;
    let mut all_ok = true;
    PULL_BUF.with_borrow_mut(|gpu_buf| {
        if gpu_buf.len() < PIECE {
            gpu_buf.resize(PIECE, 0);
        }
        let slice = &mut gpu_buf[..PIECE];
        for entry in entries {
            let card = lazy_cards()
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&entry.shadow_id)
                .cloned();
            let Some(card) = card else {
                continue;
            };
            let shadow = card
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pinned
                .as_ref()
                .map(Arc::clone);
            let Some(shadow) = shadow else {
                continue;
            };
            if let Some(lo) = va.checked_sub(shadow.start as usize)
                && lo + PIECE <= shadow.len as usize
            {
                let pulled = crate::host::pull_card_slice(&shadow.buffer, lo as u64, slice);
                if pulled {
                    let _ = merge_pulled_block(&shadow, lo, slice, entry.behind, beside_addr);
                } else {
                    all_ok = false;
                }
            }
            let unpinned = if let Some(piece_idx) = card.piece_index(block) {
                let (became_hot, demote, unpinned) = card
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_fault(piece_idx);
                if became_hot {
                    LAZY_STATS[3].fetch_add(1, Ordering::Relaxed);
                }
                if demote && !card.demoted.swap(true, Ordering::AcqRel) {
                    LAZY_STATS[4].fetch_add(1, Ordering::Relaxed);
                    tracing::info!(
                        shadow_id = shadow.id,
                        start = format_args!("{:#x}", shadow.start),
                        mb = shadow.len >> 20,
                        "stage-c lazy land: demoted hot shadow back to eager readback"
                    );
                }
                unpinned
            } else {
                None
            };
            // Drop `unpinned` and `shadow` strictly outside `LAZY_CARDS` and
            // `card.state` (`Shadow::drop` takes `LAZY_CARDS.write()`).
            drop(unpinned);
            drop(shadow);
        }
    });
    LAZY_STATS[2].fetch_add(1, Ordering::Relaxed);
    all_ok
}

/// Cleans up per-shadow lazy tracking metadata when a `Shadow` drops.
pub(super) fn on_shadow_drop(id: u64) {
    if let Some(cards) = LAZY_CARDS.get() {
        cards.write().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
}

/// Periodic sweep (called from [`crate::shadow::let_go_idle`]) that:
/// 1. Prunes stale `LAZY_BLOCKS` entries whose title VA was unmapped/freed
///    (`!has_demand_in`) and releases their `LazyCardState::pinned` strong ref.
/// 2. Materializes & disarms armed blocks belonging to destroyed sub-allocated
///    buffers (`Arc::strong_count(pinned) == 1` — all external owners dropped)
///    or ALL armed blocks under `residency::pressured()`, ensuring Stage C
///    never pins VRAM past resource release or VRAM pressure with zero byte loss.
pub(crate) fn lazy_sweep() {
    if LAZY_BLOCKS_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    let pressured = crate::residency::pressured();
    let mut to_pull: Vec<usize> = Vec::new();
    {
        let Ok(_arm_serial) = ARM_SERIAL.try_lock() else {
            return;
        };
        // Phase 1: prune unmapped/disarmed blocks (`!has_demand_in`).
        let stale: Vec<usize> = {
            let blocks = lazy_blocks().read().unwrap_or_else(|e| e.into_inner());
            blocks
                .keys()
                .copied()
                .filter(|&block| !crate::watch::has_demand_in(block * PIECE, PIECE))
                .collect()
        };
        if !stale.is_empty() {
            let mut dropped_entries: Vec<(usize, Vec<LazyEntry>)> = Vec::with_capacity(stale.len());
            {
                let mut blocks = lazy_blocks().write().unwrap_or_else(|e| e.into_inner());
                for block in stale {
                    if !crate::watch::has_demand_in(block * PIECE, PIECE)
                        && let Some(entries) = blocks.remove(&block)
                    {
                        dropped_entries.push((block, entries));
                    }
                }
                LAZY_BLOCKS_LEN.store(blocks.len(), Ordering::Relaxed);
            }
            for (block, entries) in dropped_entries {
                for entry in entries {
                    clear_armed_for_id(entry.shadow_id, block);
                }
            }
        }

        // Phase 2: collect armed blocks of orphaned shadows (`strong_count == 1`,
        // e.g. destroyed sub-allocated pool buffers whose VA stayed mapped) or
        // all shadows under VRAM pressure, then drop all lazy locks & `ARM_SERIAL`
        // BEFORE calling `watch::pull_demand_range`.
        if let Some(cards_lock) = LAZY_CARDS.get() {
            let cards: Vec<Arc<LazyCard>> = cards_lock
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .cloned()
                .collect();
            for card in cards {
                let st = card.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.armed_count == 0 {
                    continue;
                }
                let orphan = st.pinned.as_ref().is_some_and(|s| Arc::strong_count(s) == 1);
                if orphan || pressured {
                    st.collect_armed_blocks(card.base_block, &mut to_pull);
                }
            }
        }
    }
    if !to_pull.is_empty() {
        to_pull.sort_unstable();
        to_pull.dedup();
        for block in to_pull {
            crate::watch::pull_demand_range(block * PIECE, PIECE);
        }
    }
}

/// Snapshot of Stage C lazy-land counters (resets delta counters):
/// `[armed_now, deferred_skips, arm_syscalls, pulls, hot_blocks, demoted_shadows]`.
pub(crate) fn lazy_stats() -> [u64; 6] {
    [
        LAZY_BLOCKS_LEN.load(Ordering::Relaxed) as u64,
        LAZY_STATS[0].swap(0, Ordering::Relaxed),
        LAZY_STATS[1].swap(0, Ordering::Relaxed),
        LAZY_STATS[2].swap(0, Ordering::Relaxed),
        LAZY_STATS[3].load(Ordering::Relaxed),
        LAZY_STATS[4].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_card_state_promotes_hot_blocks_and_demotes_hot_shadow() {
        let mut held = vec![0u8; PIECE];
        let shadow = Shadow::unbacked(0x1000_0000, held.as_mut_ptr(), 32 << 20, true);
        let base_refs = Arc::strong_count(&shadow);
        let card = LazyCard::new(0x1000_0000, 32 << 20).expect("32 MiB card");
        assert_eq!(card.base_block, 0x1000_0000 / PIECE);
        assert_eq!(card.num_blocks, (32 << 20) / PIECE);

        let mut st = card.state.lock().unwrap();
        // Arm 32 blocks: must pin `shadow` EXACTLY ONCE regardless of armed block count.
        for i in 0..32 {
            st.set_armed(i, &shadow);
            assert!(!st.is_hot(i));
        }
        assert_eq!(st.touched_count, 32);
        assert_eq!(st.armed_count, 32);
        assert_eq!(Arc::strong_count(&shadow), base_refs + 1);

        let mut armed = Vec::new();
        st.collect_armed_blocks(card.base_block, &mut armed);
        assert_eq!(armed.len(), 32);
        assert_eq!(armed[0], card.base_block);
        assert_eq!(armed[31], card.base_block + 31);

        // Single fault does NOT mark block hot (one-time init read stays lazy),
        // and does NOT unpin while other blocks remain armed.
        let (hot, demote, unpinned) = st.record_fault(0);
        assert!(!hot);
        assert!(!demote);
        assert!(unpinned.is_none());
        assert!(!st.is_hot(0));
        assert_eq!(st.armed_count, 31);

        // Second fault promotes block 0 permanently to hot/eager without demoting shadow.
        let (hot, demote, unpinned) = st.record_fault(0);
        assert!(hot);
        assert!(!demote);
        assert!(unpinned.is_none());
        assert!(st.is_hot(0));

        // Promoting 15 more blocks reaches 16/32 (50%) -> demotes entire shadow.
        for i in 1..16 {
            let (_, _, u1) = st.record_fault(i);
            let (h, d, u2) = st.record_fault(i);
            assert!(u1.is_none() && u2.is_none());
            assert!(h);
            assert_eq!(d, i == 15);
        }
        assert_eq!(st.armed_count, 16);

        // Clearing the remaining 16 blocks unpins `shadow` on the exact `1 -> 0` transition.
        let mut last_unpinned = None;
        for i in 16..32 {
            let u = st.clear_armed(i);
            if i < 31 {
                assert!(u.is_none());
            } else {
                last_unpinned = u;
            }
        }
        assert_eq!(st.armed_count, 0);
        assert!(last_unpinned.is_some());
        drop(st);
        drop(last_unpinned);
        assert_eq!(Arc::strong_count(&shadow), base_refs);
    }

    #[test]
    fn lazy_card_only_covers_whole_interior_64k_blocks() {
        // Start mid-block (+0x1000) and end mid-block (-0x1000) across 3 blocks -> 1 interior block.
        let start = 0x2000_1000u64;
        let len = (3 * PIECE - 0x2000) as u64;
        let card = LazyCard::new(start, len).expect("1 interior block");
        assert_eq!(card.base_block, 0x2001_0000 / PIECE);
        assert_eq!(card.num_blocks, 1);
        assert_eq!(card.piece_index(0x2000_0000 / PIECE), None);
        assert_eq!(card.piece_index(0x2001_0000 / PIECE), Some(0));
        assert_eq!(card.piece_index(0x2002_0000 / PIECE), None);
    }

    #[test]
    fn lazy_try_defer_piece_rejects_ineligible_shadows_and_ranges() {
        let mut held = vec![0u8; PIECE];
        let title = vec![0u8; PIECE];
        let small = Shadow::unbacked(title.as_ptr() as u64, held.as_mut_ptr(), PIECE as u64, true);
        assert!(
            !lazy_try_defer_piece(&small, 0, PIECE, 0),
            "shadows smaller than LAZY_MIN_BYTES (16 MiB) must stay eager"
        );
        assert!(
            !lazy_try_defer_piece(&small, 0, 4096, 0),
            "sub-block ranges must stay eager"
        );

        // Eligible >= 16 MiB shadow must bail without blocking when `arm_gate.write()`
        // is held (simulating `merge_under_writes` / `placed_copy`).
        let big = Shadow::unbacked(0x3000_0000, held.as_mut_ptr(), LAZY_MIN_BYTES, true);
        big.watched.store(GUARDED, Ordering::Relaxed);
        big.copied.lock().unwrap()[0] = 1;
        let _gate = big.arm_gate.write().unwrap();
        assert!(
            !lazy_try_defer_piece(&big, 0, PIECE, 0),
            "lazy_try_defer_piece must bail non-blockingly while arm_gate.write() is held"
        );
    }

    /// End-to-end RTX 5080 D3D12 HW test: verifies `host::pull_card_slice`
    /// pulls GPU-written VRAM bytes over the private `DemandPuller` Copy queue
    /// and `merge_pulled_block` preserves CPU-only bytes while merging GPU writes.
    #[test]
    fn demand_puller_reads_vram_and_merges_gpu_diff_on_hw() {
        let Some(host) = crate::host::host() else { return };
        // Allocate a 64 KiB DEFAULT VRAM buffer and upload a known GPU pattern via a temp list.
        let Some(vram) = host.default_buffer_local(PIECE as u64) else { return };
        let Some((upload, up_ptr)) = host.upload_buffer(PIECE as u64) else { return };
        let mut gpu_pattern = vec![0xAAu8; PIECE];
        gpu_pattern[0..16].copy_from_slice(&[0x11; 16]);
        gpu_pattern[4096..4112].copy_from_slice(&[0x55; 16]);
        // SAFETY: `up_ptr` is persistently mapped for `PIECE` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(gpu_pattern.as_ptr(), up_ptr, PIECE);
        }
        let Ok(list) = host.new_list() else { return };
        // SAFETY: live buffers in `COMMON` / `GENERIC_READ`.
        unsafe {
            list.list.CopyBufferRegion(&vram, 0, &upload, 0, PIECE as u64);
        }
        list.close();
        host.execute(&[&list]);

        // Pull back through `host::pull_card_slice` and verify bit-exact match.
        let mut pulled = vec![0u8; PIECE];
        assert!(crate::host::pull_card_slice(&vram, 0, &mut pulled));
        assert_eq!(pulled, gpu_pattern);

        // Verify `merge_pulled_block` merges only GPU-changed bytes while keeping
        // untouched CPU bytes (using an unbacked shadow with held = 0xAA).
        let mut held = vec![0xAAu8; PIECE];
        let mut title = vec![0xAAu8; PIECE];
        title[1024..1040].copy_from_slice(&[0xCC; 16]); // CPU-only write untouched by GPU
        let shadow = Shadow::unbacked(title.as_ptr() as u64, held.as_mut_ptr(), PIECE as u64, true);
        let merged_bytes = merge_pulled_block(&shadow, 0, &pulled, 0, Some(title.as_mut_ptr() as usize));
        assert!(merged_bytes > 0);
        assert_eq!(&title[0..16], &[0x11; 16]);
        assert_eq!(&title[4096..4112], &[0x55; 16]);
        assert_eq!(&title[1024..1040], &[0xCC; 16]); // preserved!
        assert_eq!(&held[0..16], &[0x11; 16]);
        assert_eq!(&held[4096..4112], &[0x55; 16]);
        // SAFETY: plain device-removed query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
