//! Multi-view tracker for the title's physical-page sections.
//!
//! Xbox titles map the same physical 64 KiB pages into multiple virtual views.
//! Tracking every active section and view lets `crate::watch` guard every alias
//! of a page, lets `crate::land` and `crate::watch` read/write through our own
//! unguarded whole-section view ([`beside`]), and lets `crate::texture` and
//! `crate::host` query committed view coverage without expensive `VirtualQuery`
//! walks.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

use windows_sys::Win32::System::Memory as mem;

use crate::watch::{Bits, PageHash};

/// The console's 64 KiB physical page unit.
const K64: usize = 64 << 10;

/// Addresses currently showing a given physical 64 KiB page `(section, offset)`.
/// Inline for the ~99% single-view case (zero heap allocation).
enum ShownAt {
    One(usize),
    Many(Vec<usize>),
}

impl ShownAt {
    #[inline]
    fn len(&self) -> usize {
        match self {
            ShownAt::One(_) => 1,
            ShownAt::Many(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            ShownAt::One(addr) => std::slice::from_ref(addr),
            ShownAt::Many(v) => v.as_slice(),
        }
    }

    fn push(&mut self, addr: usize) {
        match self {
            ShownAt::One(first) => {
                let prev = *first;
                *self = ShownAt::Many(vec![prev, addr]);
            }
            ShownAt::Many(v) => v.push(addr),
        }
    }

    /// Removes all occurrences of `addr`, returning `true` when empty.
    fn remove(&mut self, addr: usize) -> bool {
        match self {
            ShownAt::One(only) => *only == addr,
            ShownAt::Many(v) => {
                v.retain(|&shown| shown != addr);
                if v.is_empty() {
                    return true;
                }
                if v.len() == 1 {
                    let only = v[0];
                    *self = ShownAt::One(only);
                }
                false
            }
        }
    }
}

/// Owned whole-section mapping returned by [`beside`] behind an [`Arc`] guard
/// so concurrent writers (even with `VICTORY_LAND_ANYTIME=1` when `MAPPING` is
/// not held) keep the view mapped until their writes finish, preventing
/// use-after-unmap races with [`title_memory_section_gone`].
pub(crate) struct WholeView {
    base: usize,
}

/// Shared handle to a whole-section view mapped by [`title_memory_section_window`]
/// (reused by [`beside`] so HLE DirectStorage and GPU landings never map the
/// same multi-GiB section twice).
#[derive(Clone)]
pub struct SectionWindow(Arc<WholeView>);

impl SectionWindow {
    /// Base virtual address of the mapped whole-section view.
    pub fn base(&self) -> usize {
        self.0.base
    }
}

impl Drop for WholeView {
    fn drop(&mut self) {
        if self.base != 0 {
            // SAFETY: a view mapped by `beside` and owned by this `WholeView`;
            // no reader holds an `Arc<WholeView>` once `drop` runs.
            unsafe {
                mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.base as *mut c_void,
                });
            }
        }
    }
}

/// Lock-free 2-level sparse table mapping each 64 KiB VA block to
/// `((section_slot_1based as u64) << 40) | (section_offset / K64)` (`0` = unmapped
/// or unindexed). Lets [`beside`] resolve physical-page views in O(1) without
/// acquiring `VIEWS.read()` or walking `Views::views` while `xmem` maps/unmaps.
struct ViewTable([std::sync::atomic::AtomicPtr<ViewTablePiece>; Bits::PIECES]);

type ViewTablePiece = [std::sync::atomic::AtomicU64; Bits::PIECE_BLOCKS];

impl ViewTable {
    const OFFSET_BITS: u32 = 40;
    const OFFSET_MASK: u64 = (1u64 << Self::OFFSET_BITS) - 1;
    const MAX_SLOT_ID: u32 = (1u32 << (64 - Self::OFFSET_BITS)) - 1;

    const fn new() -> Self {
        ViewTable([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    #[inline]
    fn encode(slot_id: u32, offset_pages: u64) -> u64 {
        debug_assert!(slot_id != 0 && slot_id <= Self::MAX_SLOT_ID);
        debug_assert!(offset_pages <= Self::OFFSET_MASK);
        (u64::from(slot_id) << Self::OFFSET_BITS) | (offset_pages & Self::OFFSET_MASK)
    }

    #[inline]
    fn load(&self, block: usize) -> u64 {
        let piece_idx = block / Bits::PIECE_BLOCKS;
        let Some(place) = self.0.get(piece_idx) else {
            return 0;
        };
        let ptr = place.load(std::sync::atomic::Ordering::Acquire);
        if ptr.is_null() {
            return 0;
        }
        // SAFETY: non-null pieces are heap-allocated once and never freed.
        unsafe { (&*ptr)[block % Bits::PIECE_BLOCKS].load(std::sync::atomic::Ordering::Acquire) }
    }

    fn get_or_alloc_piece(&self, piece_idx: usize) -> Option<&ViewTablePiece> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let place = self.0.get(piece_idx)?;
        let ptr = place.load(Acquire);
        if !ptr.is_null() {
            // SAFETY: non-null pieces are heap-allocated once and never freed.
            return Some(unsafe { &*ptr });
        }
        // Allocate directly on the heap via `Vec` to avoid placing a 512 KiB
        // temporary array on the thread stack in debug builds.
        let mut vec = Vec::with_capacity(Bits::PIECE_BLOCKS);
        vec.resize_with(Bits::PIECE_BLOCKS, || std::sync::atomic::AtomicU64::new(0));
        let boxed: Box<ViewTablePiece> = vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("ViewTablePiece length matches Bits::PIECE_BLOCKS"));
        let raw = Box::into_raw(boxed);
        let chosen = match place.compare_exchange(std::ptr::null_mut(), raw, AcqRel, Acquire) {
            Ok(_) => raw,
            Err(existing) => {
                // SAFETY: `raw` was just allocated by us and never published.
                drop(unsafe { Box::from_raw(raw) });
                existing
            }
        };
        // SAFETY: non-null pieces are heap-allocated once and never freed.
        Some(unsafe { &*chosen })
    }

    fn store_run(&self, first_block: usize, count: usize, slot_id: u32, first_offset_pages: u64) {
        let last = first_block.saturating_add(count).min(Bits::MAX_BLOCKS);
        let mut block = first_block;
        while block < last {
            let piece_idx = block / Bits::PIECE_BLOCKS;
            let piece_end = ((piece_idx + 1) * Bits::PIECE_BLOCKS).min(last);
            let Some(piece) = self.get_or_alloc_piece(piece_idx) else {
                break;
            };
            while block < piece_end {
                let off = first_offset_pages + (block - first_block) as u64;
                let entry = if off <= Self::OFFSET_MASK {
                    Self::encode(slot_id, off)
                } else {
                    0
                };
                piece[block % Bits::PIECE_BLOCKS].store(entry, std::sync::atomic::Ordering::Release);
                block += 1;
            }
        }
    }

    fn clear_range(&self, first_block: usize, count: usize) {
        let last = first_block.saturating_add(count).min(Bits::MAX_BLOCKS);
        let mut block = first_block;
        while block < last {
            let piece_idx = block / Bits::PIECE_BLOCKS;
            let piece_end = ((piece_idx + 1) * Bits::PIECE_BLOCKS).min(last);
            let Some(place) = self.0.get(piece_idx) else {
                break;
            };
            let ptr = place.load(std::sync::atomic::Ordering::Acquire);
            if ptr.is_null() {
                block = piece_end;
                continue;
            }
            // SAFETY: non-null pieces are heap-allocated once and never freed.
            let piece = unsafe { &*ptr };
            while block < piece_end {
                piece[block % Bits::PIECE_BLOCKS].store(0, std::sync::atomic::Ordering::Release);
                block += 1;
            }
        }
    }
}

struct WholeEntry {
    section: usize,
    bytes: u64,
    /// `None`: not mapped yet; `Some(w)`: mapped (or `w.base == 0` if OS refused).
    whole: Option<Arc<WholeView>>,
    alive: bool,
}

/// Separate whole-section mapping registry indexed by monotonic 0-based slot
/// (`slot_id - 1`), written only when sections are created, lazily mapped once,
/// or destroyed — never contended by `xmem` view map/unmap (`VIEWS.write()`).
/// Lock order: `VIEWS` -> `WHOLE_VIEWS` (strictly one-way).
static WHOLE_VIEWS: std::sync::RwLock<Vec<WholeEntry>> = std::sync::RwLock::new(Vec::new());

static VIEW_TABLE: ViewTable = ViewTable::new();

/// Set if any registered view was not 64 KiB-aligned in address or length
/// (never occurs for Windows `MapViewOfFile3` views; falls back to `VIEWS.read()`).
static SUB_BLOCK_VIEWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: HashMap<(usize, u64), ShownAt, BuildHasherDefault<PageHash>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// Sections by handle: `(bytes, monotonic_slot_id)`.
    sections: Vec<(usize, u64, u32)>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: HashMap::with_hasher(BuildHasherDefault::new()),
    pages_twice: 0,
    sections: Vec::new(),
});

/// Lock-free per-64 KiB-block bitmap of VA blocks currently covered by any
/// physical-page view in `Views::views`. Lets `beside`, `shown_bytes`,
/// `shown_runs`, `pages_of`, and `watch::guards` reject non-view addresses
/// without acquiring `VIEWS.read()` or calling `VirtualQuery`.
static MAPPED_VIEWS: Bits = Bits::new();

/// Lock-free per-64 KiB-block bitmap of VA blocks whose underlying physical
/// page is currently mapped in `2..=MANY_VIEWS` views. Lets `shown_elsewhere`
/// and `shown_elsewhere_spans` skip `VIEWS.read()` on unaliased blocks even
/// when other physical pages elsewhere in the process are aliased.
static ALIASED_BLOCKS: Bits = Bits::new();

/// Lock-free mirror of `Views::pages_twice` so `shown_elsewhere` avoids taking
/// `VIEWS.read()` whenever no physical page is mapped in multiple views.
static PAGES_TWICE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Lock-free mirrors for the performance overlay: total physical section bytes
/// and active virtual views.
static SECTIONS_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEWS_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lock-free snapshot `(section_bytes, active_views, aliased_64k_pages)` for the
/// performance overlay.
pub(crate) fn overlay_stats() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        SECTIONS_BYTES.load(Relaxed),
        VIEWS_COUNT.load(Relaxed),
        PAGES_TWICE.load(Relaxed) as u64,
    )
}

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages.
pub fn title_memory_section(section: usize, bytes: u64) {
    let old_whole: Option<Arc<WholeView>> = {
        let mut v = views_mut();
        let mut wv = WHOLE_VIEWS.write().unwrap_or_else(|e| e.into_inner());
        let mut old = None;
        if let Some(pos) = v.sections.iter().position(|s| s.0 == section) {
            let prev_slot = v.sections.swap_remove(pos).2;
            if let Some(entry) = prev_slot.checked_sub(1).and_then(|i| wv.get_mut(i as usize)) {
                entry.alive = false;
                // If a closed handle value is reused by the OS, detach and drop
                // the old `Arc<WholeView>` outside locks so it unmaps cleanly
                // once any in-flight reader finishes.
                old = entry.whole.take();
            }
        }
        let slot_id = if wv.len() < ViewTable::MAX_SLOT_ID as usize {
            wv.push(WholeEntry {
                section,
                bytes,
                whole: None,
                alive: true,
            });
            wv.len() as u32
        } else {
            0
        };
        v.sections.push((section, bytes, slot_id));
        let total: u64 = v.sections.iter().map(|s| s.1).sum();
        SECTIONS_BYTES.store(total, std::sync::atomic::Ordering::Relaxed);
        old
    };
    drop(old_whole);
}

/// The runtime lets go of a section, and of its handle: no view the title
/// sees is of it any more, and [`beside`]'s view unmaps once any in-flight
/// reader releases its [`Arc<WholeView>`].
pub fn title_memory_section_gone(section: usize) {
    let whole: Option<Arc<WholeView>> = {
        let mut v = views_mut();
        let mut wv = WHOLE_VIEWS.write().unwrap_or_else(|e| e.into_inner());
        let mut removed = None;
        if let Some(pos) = v.sections.iter().position(|s| s.0 == section) {
            let slot_id = v.sections.swap_remove(pos).2;
            if let Some(entry) = slot_id.checked_sub(1).and_then(|i| wv.get_mut(i as usize)) {
                entry.alive = false;
                removed = entry.whole.take();
            }
        }
        let total: u64 = v.sections.iter().map(|s| s.1).sum();
        SECTIONS_BYTES.store(total, std::sync::atomic::Ordering::Relaxed);
        removed
    };
    drop(whole);
}

fn insert_view(v: &mut Views, at: usize, len: usize, section: usize, offset: u64) -> bool {
    if len == 0 {
        return false;
    }
    if !at.is_multiple_of(K64) || !len.is_multiple_of(K64) {
        SUB_BLOCK_VIEWS.store(true, std::sync::atomic::Ordering::Release);
    }
    v.views.insert(at, (len, section, offset));
    let mut aliased = false;
    let max_alias = crate::watch::MANY_VIEWS;
    let blocks = len.div_ceil(K64);
    for k in 0..blocks {
        let page_addr = at + k * K64;
        let key = (section, offset + (k * K64) as u64);
        match v.pages.get_mut(&key) {
            None => {
                v.pages.insert(key, ShownAt::One(page_addr));
            }
            Some(shown) => {
                let before = shown.len();
                shown.push(page_addr);
                let after = shown.len();
                aliased = true;
                if before == 1 && after == 2 {
                    v.pages_twice += 1;
                    for &addr in shown.as_slice() {
                        ALIASED_BLOCKS.set(addr / K64);
                    }
                } else if after <= max_alias {
                    ALIASED_BLOCKS.set(page_addr / K64);
                } else if before == max_alias && after == max_alias + 1 {
                    for &addr in shown.as_slice() {
                        ALIASED_BLOCKS.clear(addr / K64);
                    }
                }
            }
        }
    }
    let first_block = at / K64;
    let slot_id = v.sections.iter().find(|s| s.0 == section).map_or(0, |s| s.2);
    if slot_id != 0 && at.is_multiple_of(K64) && len.is_multiple_of(K64) && offset.is_multiple_of(K64 as u64) {
        VIEW_TABLE.store_run(first_block, blocks, slot_id, offset / K64 as u64);
    } else {
        VIEW_TABLE.clear_range(first_block, blocks);
    }
    MAPPED_VIEWS.set_range(first_block, at.saturating_add(len).div_ceil(K64));
    aliased
}

fn remove_views_in(v: &mut Views, at: usize, len: usize) {
    if len == 0 || v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, view)| *base + view.0 > at)
        .map(|(base, _)| *base);
    let tail_start = at.saturating_add(1);
    let mut gone: Vec<usize> = first.into_iter().collect();
    if tail_start < end {
        gone.extend(v.views.range(tail_start..end).map(|(base, _)| *base));
    }
    let max_alias = crate::watch::MANY_VIEWS;
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        let first_block = base / K64;
        let blocks = bytes.div_ceil(K64);
        MAPPED_VIEWS.clear_range(first_block, base.saturating_add(bytes).div_ceil(K64));
        VIEW_TABLE.clear_range(first_block, blocks);
        for k in 0..blocks {
            let key = (section, offset + (k * K64) as u64);
            let page = base + k * K64;
            ALIASED_BLOCKS.clear(page / K64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let before = pages.len();
                let empty = pages.remove(page);
                let after = if empty { 0 } else { pages.len() };
                if empty {
                    v.pages.remove(&key);
                } else if before >= 2 && after == 1 {
                    for &addr in pages.as_slice() {
                        ALIASED_BLOCKS.clear(addr / K64);
                    }
                } else if before > max_alias && (2..=max_alias).contains(&after) {
                    for &addr in pages.as_slice() {
                        ALIASED_BLOCKS.set(addr / K64);
                    }
                }
                v.pages_twice = v.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    let aliased = {
        let mut v = views_mut();
        let aliased = insert_view(&mut v, at, len, section, offset);
        PAGES_TWICE.store(v.pages_twice, std::sync::atomic::Ordering::Release);
        VIEWS_COUNT.store(v.views.len() as u64, std::sync::atomic::Ordering::Relaxed);
        aliased
    };
    // This view is writable from now on: if another view shows any of the same
    // physical bytes, guards over those other views must open and re-check.
    if aliased {
        crate::watch::views_mapped(section, offset, len);
    }
}

/// Replaces any views overlapping `entries` `(at, len, section, offset)` and
/// inserts all new entries under a single `VIEWS` write lock, returning only
/// those `(section, offset, len)` entries that share physical pages with
/// another view (`shown.len() >= 2`).
pub(crate) fn replace_views(entries: &[(usize, usize, usize, u64)]) -> Vec<(usize, u64, usize)> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut aliased = Vec::new();
    let mut v = views_mut();
    for &(at, len, section, offset) in entries {
        if len == 0 {
            continue;
        }
        remove_views_in(&mut v, at, len);
        if insert_view(&mut v, at, len, section, offset) {
            aliased.push((section, offset, len));
        }
    }
    PAGES_TWICE.store(v.pages_twice, std::sync::atomic::Ordering::Release);
    VIEWS_COUNT.store(v.views.len() as u64, std::sync::atomic::Ordering::Relaxed);
    aliased
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    remove_views_in(&mut v, at, len);
    PAGES_TWICE.store(v.pages_twice, std::sync::atomic::Ordering::Release);
    VIEWS_COUNT.store(v.views.len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Batched [`views_gone`] across multiple `(at, len)` ranges under one `VIEWS`
/// write lock.
pub(crate) fn views_gone_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    for &(at, len) in ranges {
        remove_views_in(&mut v, at, len);
    }
    PAGES_TWICE.store(v.pages_twice, std::sync::atomic::Ordering::Release);
    VIEWS_COUNT.store(v.views.len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Lock-free check whether any 64 KiB block overlapping `[at, at + len)` is
/// currently covered by a registered physical-page view.
#[inline]
pub(crate) fn is_mapped_view(at: usize, len: usize) -> bool {
    len > 0 && MAPPED_VIEWS.any(at / K64, at.saturating_add(len).div_ceil(K64))
}

/// Lock-free `(any_mapped, all_mapped)` summary for 64 KiB block range `[first, last)`.
#[inline]
pub(crate) fn mapped_blocks_state(first: usize, last: usize) -> (bool, bool) {
    if first >= last {
        return (false, false);
    }
    if MAPPED_VIEWS.all(first, last) {
        (true, true)
    } else {
        (MAPPED_VIEWS.any(first, last), false)
    }
}

/// Lock-free extraction of contiguous mapped 64 KiB block runs `[a, b)` inside
/// `[first, last)` from [`MAPPED_VIEWS`], skipping unallocated 4 GiB pieces in
/// O(1) and scanning 64 blocks per word.
pub(crate) fn mapped_runs_in_blocks(first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let last = last.min(Bits::MAX_BLOCKS);
    if first >= last {
        return runs;
    }
    let mut block = first;
    while block < last {
        if !MAPPED_VIEWS.piece_present(block) {
            block = ((block / Bits::PIECE_BLOCKS) + 1)
                .saturating_mul(Bits::PIECE_BLOCKS)
                .min(last);
            continue;
        }
        let word = block / 64;
        let until = ((word + 1) * 64).min(last);
        let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
        let mut bits = MAPPED_VIEWS.word_load(word) & mask;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let shifted = bits >> tz;
            let len = (!shifted).trailing_zeros() as usize;
            let run_start = word * 64 + tz;
            let run_end = run_start + len;
            if tz + len >= 64 {
                bits = 0;
            } else {
                bits &= u64::MAX << (tz + len);
            }
            match runs.last_mut() {
                Some((_, prev_end)) if *prev_end == run_start => *prev_end = run_end,
                _ => runs.push((run_start, run_end)),
            }
        }
        block = until;
    }
    runs
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    if start >= end
        || PAGES_TWICE.load(std::sync::atomic::Ordering::Acquire) == 0
        || !ALIASED_BLOCKS.any(start / K64, end.div_ceil(K64))
    {
        return Vec::new();
    }
    shown_elsewhere_spans(&[(start, end)])
}

/// Batched [`shown_elsewhere`]: acquires `VIEWS` once for all `(start, end)`
/// byte ranges, deduplicating repeated 64 KiB pages.
pub(crate) fn shown_elsewhere_spans(spans: &[(usize, usize)]) -> Vec<(usize, Vec<usize>)> {
    if spans.is_empty() || PAGES_TWICE.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    if !spans
        .iter()
        .any(|&(s, e)| s < e && ALIASED_BLOCKS.any(s / K64, e.div_ceil(K64)))
    {
        return Vec::new();
    }
    let v = views();
    let mut out = Vec::new();
    if v.pages_twice == 0 {
        return out;
    }
    let mut last_page = usize::MAX;
    for &(start, end) in spans {
        if start >= end || !ALIASED_BLOCKS.any(start / K64, end.div_ceil(K64)) {
            continue;
        }
        let first = v
            .views
            .range(..=start)
            .next_back()
            .filter(|(base, view)| *base + view.0 > start)
            .map(|(base, _)| *base);
        for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
            let from = start.max(base) & !(K64 - 1);
            let to = end.min(base + bytes);
            if !ALIASED_BLOCKS.any(from / K64, to.div_ceil(K64)) {
                continue;
            }
            for page in (from..to).step_by(K64) {
                if page == last_page {
                    continue;
                }
                let blk = page / K64;
                if !ALIASED_BLOCKS.any(blk, blk + 1) {
                    continue;
                }
                let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                    continue;
                };
                if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                    last_page = page;
                    out.push((
                        page,
                        shown.as_slice().iter().copied().filter(|&at| at != page).collect(),
                    ));
                }
            }
        }
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let blk = page / K64;
    if !MAPPED_VIEWS.any(blk, blk + 1) {
        return Vec::new();
    }
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages
        .get(&(section, offset + within as u64))
        .map_or_else(Vec::new, |s| s.as_slice().to_vec())
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend_from_slice(shown.as_slice());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// Lock-free check whether any `(at, len)` span overlaps an aliased 64 KiB
/// block (`2..=MANY_VIEWS`), allowing `watch::elsewhere_spans` to skip
/// allocating and sorting `aligned` on unaliased landing waves.
#[inline]
pub(crate) fn any_aliased_spans(spans: &[(usize, usize)]) -> bool {
    if spans.is_empty() || PAGES_TWICE.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    spans.iter().any(|&(at, len)| {
        len > 0 && ALIASED_BLOCKS.any(at / K64, at.saturating_add(len).div_ceil(K64))
    })
}

/// The bytes of `[at, at + len)` that views of physical pages show (`None`:
/// none, or memory of another kind). Lock-free via [`MAPPED_VIEWS`] for
/// standard 64 KiB-aligned views, falling back to `VIEWS.read()` otherwise.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    if len == 0 {
        return None;
    }
    let first = at / K64;
    if !SUB_BLOCK_VIEWS.load(std::sync::atomic::Ordering::Acquire)
        && let Some(end) = at.checked_add(len)
        && end <= Bits::MAX_BLOCKS.saturating_mul(K64)
    {
        let last = end.div_ceil(K64);
        if MAPPED_VIEWS.all(first, last) {
            return Some(len as u64);
        }
        if !MAPPED_VIEWS.any(first, last) {
            return None;
        }
        // `last - first >= 2` here (a single block would have matched `all` or `!any`).
        // Track `has_first` / `has_last` from the exact loaded words so concurrent
        // view mutations can never underflow head/tail byte subtraction.
        let mut blocks = 0u64;
        let mut has_first = false;
        let mut has_last = false;
        let last_block = last - 1;
        let mut block = first;
        while block < last {
            if !MAPPED_VIEWS.piece_present(block) {
                block = ((block / Bits::PIECE_BLOCKS) + 1)
                    .saturating_mul(Bits::PIECE_BLOCKS)
                    .min(last);
                continue;
            }
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let bits = MAPPED_VIEWS.word_load(word) & mask;
            if bits != 0 {
                blocks += u64::from(bits.count_ones());
                if block == first && (bits >> (first % 64)) & 1 != 0 {
                    has_first = true;
                }
                if until == last && (bits >> (last_block % 64)) & 1 != 0 {
                    has_last = true;
                }
            }
            block = until;
        }
        if blocks == 0 {
            return None;
        }
        let mut bytes = blocks * K64 as u64;
        if has_first {
            bytes -= (at - first * K64) as u64;
        }
        if has_last {
            bytes -= (last * K64 - end) as u64;
        }
        return (bytes > 0).then_some(bytes);
    }
    let end = at.saturating_add(len);
    if !MAPPED_VIEWS.any(first, end.div_ceil(K64)) {
        return None;
    }
    let v = views();
    let first_view = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first_view.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind. Lock-free via [`MAPPED_VIEWS`] for standard 64 KiB-aligned views.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let first = at / K64;
    if !SUB_BLOCK_VIEWS.load(std::sync::atomic::Ordering::Acquire)
        && let Some(end) = at.checked_add(len)
        && end <= Bits::MAX_BLOCKS.saturating_mul(K64)
    {
        let last = end.div_ceil(K64);
        if !MAPPED_VIEWS.any(first, last) {
            return Vec::new();
        }
        return mapped_runs_in_blocks(first, last)
            .into_iter()
            .filter_map(|(a, b)| {
                let from = (a * K64).max(at);
                let to = (b * K64).min(end);
                (from < to).then_some((from, to - from))
            })
            .collect();
    }
    let end = at.saturating_add(len);
    if !MAPPED_VIEWS.any(first, end.div_ceil(K64)) {
        return Vec::new();
    }
    let v = views();
    let first_view = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first_view.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at.saturating_add(len.max(1));
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

fn map_whole_entry(entry: &mut WholeEntry) -> Arc<WholeView> {
    if let Some(ref whole) = entry.whole {
        return whole.clone();
    }
    // SAFETY: the whole of a section the runtime made and still holds (`entry.alive`).
    let base = unsafe { mem::MapViewOfFile(entry.section as _, mem::FILE_MAP_WRITE, 0, 0, entry.bytes as usize) }.Value as usize;
    if base == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
    }
    let whole = Arc::new(WholeView { base });
    entry.whole = Some(whole.clone());
    whole
}

fn whole_for_slot(slot_idx: usize) -> Option<Arc<WholeView>> {
    {
        let wv = WHOLE_VIEWS.read().unwrap_or_else(|e| e.into_inner());
        let entry = wv.get(slot_idx)?;
        if !entry.alive {
            return None;
        }
        if let Some(ref whole) = entry.whole {
            return Some(whole.clone());
        }
    }
    let mut wv = WHOLE_VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let entry = wv.get_mut(slot_idx)?;
    if !entry.alive {
        return None;
    }
    Some(map_whole_entry(entry))
}

fn whole_for_section(section: usize) -> Option<Arc<WholeView>> {
    {
        let wv = WHOLE_VIEWS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = wv.iter().rev().find(|e| e.alive && e.section == section)
            && let Some(ref whole) = entry.whole
        {
            return Some(whole.clone());
        }
    }
    let mut wv = WHOLE_VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let entry = wv.iter_mut().rev().find(|e| e.alive && e.section == section)?;
    Some(map_whole_entry(entry))
}

/// Returns (mapping lazily on first use) a refcounted whole-section view of
/// `section`, shared with [`beside`] so HLE DirectStorage and GPU landings
/// reuse a single VA mapping per physical-page section.
pub fn title_memory_section_window(section: usize) -> Option<SectionWindow> {
    let whole = whole_for_section(section)?;
    (whole.base != 0).then_some(SectionWindow(whole))
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<(usize, Arc<WholeView>)> {
    // Defense-in-depth for Stage C (`VICTORY_LAZY_LAND=1`): never hand out an
    // unguarded `WholeView` alias over an armed `PAGE_NOACCESS` demand block so
    // no reader/writer can silently observe stale pre-GPU bytes. Single atomic
    // load fast-skip when Stage C is inactive.
    if crate::watch::has_demand_in(at, len.max(1)) {
        return None;
    }
    beside_raw(at, len)
}

/// Internal variant of [`beside`] used ONLY by `watch::demand::materialize_demand_block`
/// to land GPU bytes into the section's `WholeView` while the title VA remains
/// `PAGE_NOACCESS` (preventing sibling threads from seeing partial bytes).
pub(crate) fn beside_raw(at: usize, len: usize) -> Option<(usize, Arc<WholeView>)> {
    let first = at / K64;
    let end = at.saturating_add(len.max(1));
    let last = end.div_ceil(K64);
    if !MAPPED_VIEWS.all(first, last) {
        return None;
    }
    // Fast path: lock-free `VIEW_TABLE` + `WHOLE_VIEWS.read()`, bypassing
    // `VIEWS.read()` and `BTreeMap` traversal completely so `xmem` view
    // mapping/unmapping never stalls concurrent `victory-land` workers.
    if !SUB_BLOCK_VIEWS.load(std::sync::atomic::Ordering::Acquire) && last <= Bits::MAX_BLOCKS {
        let slot0 = VIEW_TABLE.load(first);
        if slot0 != 0 {
            let slot_bits = slot0 & !ViewTable::OFFSET_MASK;
            let off_pages = slot0 & ViewTable::OFFSET_MASK;
            let mut contiguous = off_pages
                .checked_add((last - first - 1) as u64)
                .is_some_and(|max_off| max_off <= ViewTable::OFFSET_MASK);
            if contiguous {
                for k in 1..(last - first) {
                    if VIEW_TABLE.load(first + k) != (slot_bits | (off_pages + k as u64)) {
                        contiguous = false;
                        break;
                    }
                }
            }
            if !contiguous {
                return None;
            }
            let slot_idx = ((slot0 >> ViewTable::OFFSET_BITS) as usize).checked_sub(1)?;
            let whole = whole_for_slot(slot_idx)?;
            let offset = (off_pages as usize).checked_mul(K64)?.checked_add(at % K64)?;
            return (whole.base != 0).then(|| (whole.base + offset, whole));
        }
    }
    let (section, offset) = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        (section, offset)
    };
    let whole = whole_for_section(section)?;
    (whole.base != 0).then(|| (whole.base + offset as usize, whole))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cover(at: usize, len: usize) -> Cover {
        cover_in(&views().views, at, len)
    }

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
        // Zero-length `views_gone` must be a safe no-op (never panic in BTreeMap::range).
        views_gone(at, 0);
        views_gone(usize::MAX, 0);
    }

    #[test]
    fn lock_free_mapped_and_aliased_bitmaps_stay_exact() {
        let base = 0x7_8000_0000usize;
        let first_blk = base / K64;
        assert!(!is_mapped_view(base, 8 * K64));
        assert_eq!(mapped_blocks_state(first_blk, first_blk + 8), (false, false));
        assert!(mapped_runs_in_blocks(first_blk, first_blk + 8).is_empty());

        // Single view: mapped, not aliased.
        title_memory_view(base, 2 * K64, 91, 0);
        title_memory_view(base + 4 * K64, 2 * K64, 91, 2 * K64 as u64);
        assert!(is_mapped_view(base, 8 * K64));
        assert_eq!(mapped_blocks_state(first_blk, first_blk + 2), (true, true));
        assert_eq!(mapped_blocks_state(first_blk, first_blk + 6), (true, false));
        assert_eq!(
            mapped_runs_in_blocks(first_blk, first_blk + 8),
            vec![(first_blk, first_blk + 2), (first_blk + 4, first_blk + 6)]
        );
        assert!(shown_elsewhere(base, base + 6 * K64).is_empty());
        assert!(!ALIASED_BLOCKS.any(first_blk, first_blk + 6));

        // Alias page 0 at `base + 7 * K64`: both blocks become aliased.
        title_memory_view(base + 7 * K64, K64, 91, 0);
        assert!(ALIASED_BLOCKS.any(first_blk, first_blk + 1));
        assert!(!ALIASED_BLOCKS.any(first_blk + 1, first_blk + 2));
        assert!(ALIASED_BLOCKS.any(first_blk + 7, first_blk + 8));
        assert_eq!(
            shown_elsewhere(base, base + 2 * K64),
            vec![(base, vec![base + 7 * K64])]
        );

        // Removing the alias clears `ALIASED_BLOCKS` on both views.
        views_gone(base + 7 * K64, K64);
        assert!(!ALIASED_BLOCKS.any(first_blk, first_blk + 8));
        assert!(shown_elsewhere(base, base + 8 * K64).is_empty());

        // Clean up remaining views.
        views_gone(base, 8 * K64);
        assert!(!is_mapped_view(base, 8 * K64));
        assert!(mapped_runs_in_blocks(first_blk, first_blk + 8).is_empty());
        // Saturated / unclamped ranges must clamp cleanly without hanging or overflowing.
        assert!(mapped_runs_in_blocks(Bits::MAX_BLOCKS, usize::MAX).is_empty());
        let all = mapped_runs_in_blocks(0, usize::MAX);
        assert!(all.iter().all(|&(a, b)| a < b && b <= Bits::MAX_BLOCKS));
    }

    #[test]
    fn lock_free_view_table_resolves_beside_and_rejects_scattered_or_gone_sections() {
        use windows_sys::Win32::Foundation::CloseHandle;
        const SIZE: usize = 3 * K64;
        // SAFETY: creating a temporary anonymous pagefile-backed section for testing.
        let handle = unsafe {
            mem::CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                mem::PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null());
        let section = handle as usize;
        let base = 0x7_9000_0000usize;
        title_memory_section(section, SIZE as u64);
        // Contiguous run across two adjacent views: offset 0..K64 then K64..2*K64.
        title_memory_view(base, K64, section, 0);
        title_memory_view(base + K64, K64, section, K64 as u64);
        // Non-contiguous third view pointing back to offset 0.
        title_memory_view(base + 2 * K64, K64, section, 0);

        let (addr0, hold0) = beside(base + 128, 64).expect("single-block view resolves via VIEW_TABLE");
        let (addr_span, hold_span) = beside(base + K64 - 32, 64).expect("contiguous two-view run resolves");
        assert_eq!(addr_span, addr0 - 128 + K64 - 32);
        // Scattered run across non-contiguous offsets must return None.
        assert!(beside(base + K64, 2 * K64).is_none());

        // Writing through `beside` must be visible via the shared section window.
        let win = title_memory_section_window(section).expect("shared section window");
        assert_eq!(win.base() + 128, addr0);
        // SAFETY: `addr0` lies inside our mapped section pinned by `hold0`.
        unsafe { (addr0 as *mut u8).write(0x5a) };
        // SAFETY: `win.base() + 128` aliases the exact same byte.
        assert_eq!(unsafe { ((win.base() + 128) as *const u8).read() }, 0x5a);

        // Detaching the section invalidates future `beside` lookups while
        // existing `hold0`/`hold_span`/`win` keep their mapping valid until drop.
        title_memory_section_gone(section);
        assert!(beside(base + 128, 64).is_none());
        drop(hold0);
        drop(hold_span);
        drop(win);
        views_gone(base, SIZE);
        // SAFETY: closing our temporary test section handle.
        unsafe { CloseHandle(handle) };
    }
}
