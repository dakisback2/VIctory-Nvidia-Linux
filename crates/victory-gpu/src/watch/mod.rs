//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

mod bits;
mod demand;
mod fault;
mod guards;
#[cfg(test)]
mod tests;

pub use bits::{title_memory_allocated, title_memory_placeholder};
#[cfg(feature = "diagnostics")]
pub(crate) use bits::asks;
pub(crate) use bits::{Bits, PageHash, light, look_at_holes};
use bits::*;
#[allow(unused_imports)]
pub(crate) use demand::{
    arm_demand_blocks, demand_stats, disarm_demand_range, has_demand_in, pull_demand_range,
    register_demand_handler,
};
pub use demand::{
    title_memory_demand_active, title_memory_has_demand_ranges, title_memory_has_demand_sections,
    title_memory_pull_demand_ranges, title_memory_pull_demand_sections,
};
use demand::{
    DEMAND, demand_active, demand_ever_armed, disarm_demand_range_on_unmap,
    materialize_demand_block, materialize_demand_range,
};
pub use fault::{
    kernel_writing, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapped_views, title_memory_remapping, title_memory_splitting,
    title_memory_unmapping, title_memory_unmapping_batch, title_memory_written, writing,
};
pub(crate) use fault::{
    WRITTEN, again_after_change, change_over, changes, install, lost, page_writes,
    title_memory_reading_now, views_mapped,
};
use fault::{readable, writable};
pub(crate) use guards::{
    MANY_VIEWS, block_published, landed_beside, landed_lately, landing, written_since_taken,
};
use guards::*;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// 64 pages (4 MiB) of write timestamps, matching `GUARD_SHARDS` stripes.
/// Keeps `Journal::written` ~64× smaller than per-page `BTreeMap` entries and
/// lets `nothing_new`, `collect_range`, and `Tracked::take_with_kind` skip
/// clean or empty 4 MiB stripes without pointer chasing.
struct WrittenStripe {
    stamps: [u64; 64],
    mask: u64,
    max: u64,
}

impl WrittenStripe {
    const fn new() -> Self {
        WrittenStripe {
            stamps: [0; 64],
            mask: 0,
            max: 0,
        }
    }
}

struct WrittenPages(BTreeMap<usize, WrittenStripe>);

impl WrittenPages {
    const fn new() -> Self {
        WrittenPages(BTreeMap::new())
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn insert(&mut self, page: usize, now: u64) -> u64 {
        let stripe = self.0.entry(page >> 6).or_insert_with(WrittenStripe::new);
        let idx = page & 63;
        let before = stripe.stamps[idx];
        stripe.stamps[idx] = now;
        stripe.mask |= 1u64 << idx;
        if now > stripe.max {
            stripe.max = now;
        }
        before
    }

    fn remove_range(&mut self, first: usize, last: usize) {
        if first >= last || self.0.is_empty() {
            return;
        }
        let first_stripe = first >> 6;
        let last_stripe = (last - 1) >> 6;
        let mut empty: Vec<usize> = Vec::new();
        for (&stripe_idx, stripe) in self.0.range_mut(first_stripe..=last_stripe) {
            let base = stripe_idx << 6;
            let mask = in_word(base, first, last);
            let cleared = stripe.mask & mask;
            if cleared == 0 {
                continue;
            }
            stripe.mask &= !mask;
            if stripe.mask == 0 {
                empty.push(stripe_idx);
                continue;
            }
            for bit in BitsOf(cleared) {
                stripe.stamps[bit] = 0;
            }
            let mut max = 0u64;
            for bit in BitsOf(stripe.mask) {
                max = max.max(stripe.stamps[bit]);
            }
            stripe.max = max;
        }
        for idx in empty {
            self.0.remove(&idx);
        }
    }

    fn collect_range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        if first >= last || self.0.is_empty() {
            return Vec::new();
        }
        let first_stripe = first >> 6;
        let last_stripe = (last - 1) >> 6;
        let mut out = Vec::new();
        for (&stripe_idx, stripe) in self.0.range(first_stripe..=last_stripe) {
            let base = stripe_idx << 6;
            let bits = stripe.mask & in_word(base, first, last);
            for bit in BitsOf(bits) {
                out.push((base + bit, stripe.stamps[bit]));
            }
        }
        out
    }

    /// Zero-allocation check whether any page in `[first, last)` has a write
    /// stamp strictly greater than `since` (early-exits on the first match and
    /// skips entire 64-page stripes whose `max <= since`).
    fn any_gt(&self, first: usize, last: usize, since: u64) -> bool {
        if first >= last || self.0.is_empty() {
            return false;
        }
        let first_stripe = first >> 6;
        let last_stripe = (last - 1) >> 6;
        for (&stripe_idx, stripe) in self.0.range(first_stripe..=last_stripe) {
            if stripe.max <= since {
                continue;
            }
            let base = stripe_idx << 6;
            let bits = stripe.mask & in_word(base, first, last);
            for bit in BitsOf(bits) {
                if stripe.stamps[bit] > since {
                    return true;
                }
            }
        }
        false
    }

    fn all_le(&self, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        if first >= last || self.0.is_empty() {
            return true;
        }
        let first_stripe = first >> 6;
        let last_stripe = (last - 1) >> 6;
        for (&stripe_idx, stripe) in self.0.range(first_stripe..=last_stripe) {
            if ranged != 0 && stripe.max <= ranged {
                continue;
            }
            let base = stripe_idx << 6;
            let bits = stripe.mask & in_word(base, first, last);
            for bit in BitsOf(bits) {
                let page = base + bit;
                if stripe.stamps[bit] > taken[page - first].max(ranged) {
                    return false;
                }
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_into_seen(
        &self,
        first: usize,
        last: usize,
        base_page: usize,
        from: usize,
        to: usize,
        track_start: usize,
        track_end: usize,
        seen: &mut [u64],
        out: &mut Vec<(usize, u64)>,
    ) {
        if first >= last || self.0.is_empty() {
            return;
        }
        let first_stripe = first >> 6;
        let last_stripe = (last - 1) >> 6;
        for (&stripe_idx, stripe) in self.0.range(first_stripe..=last_stripe) {
            let base = stripe_idx << 6;
            let bits = stripe.mask & in_word(base, first, last);
            for bit in BitsOf(bits) {
                let page = base + bit;
                let write = stripe.stamps[bit];
                let slot = &mut seen[page - base_page];
                let prev = *slot;
                if prev >= write || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                    continue;
                }
                // Keep partial pages dirty: the caller has not taken the rest.
                if (page * PAGE).max(track_start) >= from && ((page + 1) * PAGE).min(track_end) <= to {
                    *slot = write;
                }
                out.push((page, prev));
            }
        }
    }

    #[cfg(test)]
    fn get(&self, page: &usize) -> Option<&u64> {
        let stripe = self.0.get(&(*page >> 6))?;
        let idx = *page & 63;
        ((stripe.mask >> idx) & 1 != 0).then_some(&stripe.stamps[idx])
    }

    #[cfg(test)]
    fn contains_key(&self, page: &usize) -> bool {
        self.get(page).is_some()
    }
}

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.insert(page, now);
        if parts == WHOLE || !parts_on() {
            if !self.parts.is_empty() && self.parts.remove(&page).is_some() && self.parts.is_empty() {
                HAS_PARTS.store(false, std::sync::atomic::Ordering::Release);
            }
            return before;
        }
        let was_empty = self.parts.is_empty();
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        if was_empty {
            HAS_PARTS.store(true, std::sync::atomic::Ordering::Release);
        }
        let mut m = parts;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            all[k] = now;
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    if pages.is_empty() {
        return Vec::new();
    }
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    base_page: usize,
    seen: Mutex<Vec<u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 {
        return None;
    }
    // Heal stale `NON_WATCHED` hints if a previously non-watched VA was freed
    // and reused as `MEM_WRITE_WATCH` without calling `title_memory_freed`.
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if NON_WATCHED.any(first, last) {
        NON_WATCHED.clear_range(first, last);
    }
    writes(start, end, views)?;
    Some(Tracked {
        start,
        end,
        base_page: first,
        seen: Mutex::new(vec![0; last - first]),
    })
}

/// Drops stale `JOURNAL` entries for pages in `[first, last)` (in `PAGE`
/// units). Always clears `parts` (safe fallback: `parts_since` returns
/// `WHOLE`); also drops `written` when `drop_written` is true (on
/// `title_memory_freed`). Must be called outside `GUARDS` locks.
pub(super) fn forget_journal(first: usize, last: usize, drop_written: bool) {
    if first >= last || (!drop_written && !HAS_PARTS.load(std::sync::atomic::Ordering::Acquire)) {
        return;
    }
    let mut j = journal_mut();
    if j.written.is_empty() && j.parts.is_empty() {
        return;
    }
    if drop_written {
        j.written.remove_range(first, last);
    }
    if !j.parts.is_empty() {
        if last - first <= j.parts.len() {
            for p in first..last {
                j.parts.remove(&p);
            }
        } else {
            j.parts.retain(|&p, _| !(first..last).contains(&p));
        }
        if j.parts.is_empty() {
            HAS_PARTS.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Batched [`forget_journal`] over byte `(at, len)` ranges, acquiring `JOURNAL`
/// at most once across an entire unmapping wave.
pub(super) fn forget_journal_batch(ranges: &[(usize, usize)], drop_written: bool) {
    if ranges.is_empty() || (!drop_written && !HAS_PARTS.load(std::sync::atomic::Ordering::Acquire)) {
        return;
    }
    let mut j = journal_mut();
    if j.written.is_empty() && j.parts.is_empty() {
        return;
    }
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        let first = at / PAGE;
        let last = at.saturating_add(len).div_ceil(PAGE).min(Bits::MAX_BLOCKS);
        if first >= last {
            continue;
        }
        if drop_written {
            j.written.remove_range(first, last);
        }
        if !j.parts.is_empty() {
            if last - first <= j.parts.len() {
                for p in first..last {
                    j.parts.remove(&p);
                }
            } else {
                j.parts.retain(|&p, _| !(first..last).contains(&p));
            }
        }
    }
    if j.parts.is_empty() {
        HAS_PARTS.store(false, std::sync::atomic::Ordering::Release);
    }
}

struct Journal {
    /// Page number → the asking that last found it written, grouped in 4 MiB stripes.
    written: WrittenPages,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Lock-free mirror of `!JOURNAL.ahead.is_empty()` so callers skip taking
/// `JOURNAL.read()` to check `ahead` when no batch asking is active.
static HAS_AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lock-free mirror of `!JOURNAL.parts.is_empty()` so `forget_journal` /
/// `forget_journal_batch` skip `JOURNAL.write()` when no partial-page entries exist.
static HAS_PARTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: WrittenPages::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    JOURNAL.read().unwrap_or_else(|e| e.into_inner())
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    JOURNAL.write().unwrap_or_else(|e| e.into_inner())
}

struct AskingState {
    held: Vec<(usize, usize)>,
    waiters: usize,
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<AskingState>, Condvar) = (
    Mutex::new(AskingState {
        held: Vec::new(),
        waiters: 0,
    }),
    Condvar::new(),
);

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut st = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        while st.held.iter().any(|&(a, b)| a < last && first < b) {
            st.waiters += 1;
            st = ASKING.1.wait(st).unwrap_or_else(|e| e.into_inner());
            st.waiters -= 1;
        }
        st.held.push((first, last));
        Asking(first, last)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut st = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = st.held.iter().position(|&r| r == (self.0, self.1)) {
            st.held.swap_remove(i);
        }
        let wake = st.waiters > 0;
        drop(st);
        if wake {
            ASKING.1.notify_all();
        }
    }
}

/// Multiple disjoint page ranges held in [`ASKING`] until dropped, so a
/// submission's batch asking never blocks non-overlapping ranges (such as
/// descriptor heaps in `victory-heap-sync` or texture refreshes).
struct AskingMany(Vec<(usize, usize)>);

impl AskingMany {
    fn hold(ranges: Vec<(usize, usize)>) -> AskingMany {
        if ranges.is_empty() {
            return AskingMany(ranges);
        }
        let mut st = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        while st
            .held
            .iter()
            .any(|&(a, b)| ranges.iter().any(|&(first, last)| a < last && first < b))
        {
            st.waiters += 1;
            st = ASKING.1.wait(st).unwrap_or_else(|e| e.into_inner());
            st.waiters -= 1;
        }
        st.held.extend_from_slice(&ranges);
        AskingMany(ranges)
    }
}

impl Drop for AskingMany {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let mut st = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        for &range in &self.0 {
            if let Some(i) = st.held.iter().position(|&r| r == range) {
                st.held.swap_remove(i);
            }
        }
        let wake = st.waiters > 0;
        drop(st);
        if wake {
            ASKING.1.notify_all();
        }
    }
}

/// Inspects a range `[first, last)` (in `PAGE` units) where `GetWriteWatch`
/// failed, recording reservation boundaries (`RES_BOUNDS`), mapped view blocks
/// (`VIEW_BLOCKS`), or ordinary non-write-watched committed blocks
/// (`NON_WATCHED`) so subsequent submissions skip failing kernel calls.
fn classify_failed_watch(first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    if first >= last {
        return;
    }
    let mapped_runs = crate::views::mapped_runs_in_blocks(first, last);
    if !mapped_runs.is_empty() {
        for (a, b) in mapped_runs {
            VIEW_BLOCKS.set_range(a, b);
        }
        return;
    }
    // SAFETY: plain out struct filled by the OS.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid pointer and size.
    let n = unsafe { VirtualQuery((first * PAGE) as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        return;
    }
    let reg_base = info.BaseAddress as usize;
    let reg_end = reg_base.saturating_add(info.RegionSize);
    if info.Type == MEM_MAPPED {
        let view_last = last.min(reg_end.div_ceil(PAGE)).max(first + 1);
        VIEW_BLOCKS.set_range(first, view_last);
        return;
    }
    if info.State == MEM_COMMIT {
        let alloc_base = info.AllocationBase as usize;
        let alloc_end = fault::allocation_end(alloc_base, first * PAGE);
        if alloc_base <= first * PAGE && reg_end >= last * PAGE && alloc_end >= last * PAGE {
            NON_WATCHED.set_range(first, last);
        } else if alloc_end > alloc_base {
            note_reservation(alloc_base / PAGE, alloc_end.div_ceil(PAGE));
        }
    } else if matches!(info.State, MEM_RESERVE | MEM_FREE) && reg_end > reg_base {
        note_reservation(reg_base / PAGE, reg_end.div_ceil(PAGE));
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Whether the submission's one asking (`ask_once`) currently stands.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `ask_once` currently holds the submission's asking (lock-free fast path
/// so callers skip gathering ranges for `ask_ahead`).
pub(crate) fn is_kept() -> bool {
    KEPT.load(std::sync::atomic::Ordering::Acquire)
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // The submission's one asking stands ([`ask_once`]): skip scanning and
    // sorting `ranges` only to discard them below.
    if KEPT.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let light = light();
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits, guarded/view blocks, non-watched
        // memory, or xmem placeholders: the kernel would refuse the asking
        // (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| {
            !(light
                && (PROTECTED.any(first, last)
                    || PLACEHOLDERS.any(first, last)
                    || VIEW_BLOCKS.any(first, last)
                    || NON_WATCHED.any(first, last)))
        })
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // Double-check under the journal lock after building pieces.
    if journal().kept {
        return;
    }
    let groups = group_pieces(&pieces, light, false);
    if groups.is_empty() {
        return;
    }
    let spans: Vec<(usize, usize)> = groups.iter().map(|g| (g.0, g.1)).collect();
    let _held = AskingMany::hold(spans);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(_, _, i, k) in &groups {
        ask_run(&pieces[i..k], &mut asked, &mut written, false);
    }
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    HAS_AHEAD.store(!j.ahead.is_empty(), std::sync::atomic::Ordering::Release);
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Groups sorted `pieces` into `(first, last, start_idx, end_idx)` runs within
/// `AHEAD_GAP` and `AHEAD_MAX`, splitting at guarded/view/non-watched gaps and
/// cached reservation boundaries. When `include_singles` is false (`ask_ahead`),
/// single-piece groups are omitted.
fn group_pieces(pieces: &[(usize, usize)], light: bool, include_singles: bool) -> Vec<(usize, usize, usize, usize)> {
    let bounds = RES_BOUNDS.read().unwrap_or_else(|e| e.into_inner());
    let mut groups = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
            && !crosses_reservation(&bounds, first, last.max(pieces[k].1))
            && !(light
                && pieces[k].0 > last
                && (PROTECTED.any(last, pieces[k].0)
                    || PLACEHOLDERS.any(last, pieces[k].0)
                    || VIEW_BLOCKS.any(last, pieces[k].0)
                    || NON_WATCHED.any(last, pieces[k].0)))
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        if include_singles || k - i >= 2 {
            groups.push((first, last, i, k));
        }
        i = k;
    }
    groups
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if !HAS_AHEAD.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
        HAS_AHEAD.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE`; on by default,
/// `0` to disable).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// Persistent background worker state for [`begin_ask_once`]: overlaps a
/// submission's write-watch kernel askings with `card_steps` preparation.
struct AskOnceState {
    asked: u64,
    done: u64,
    ranges: Option<std::sync::Arc<Vec<(usize, usize)>>>,
}

static ASK_ONCE_WORK: (Mutex<AskOnceState>, Condvar) = (
    Mutex::new(AskOnceState {
        asked: 0,
        done: 0,
        ranges: None,
    }),
    Condvar::new(),
);

/// In-flight [`ask_once`] running on `victory-ask`, waited for on [`Self::finish`] or drop.
pub(crate) struct AskedOnce(Option<u64>);

impl AskedOnce {
    pub(crate) fn finish(mut self) {
        self.wait();
    }

    fn wait(&mut self) {
        let Some(mine) = self.0.take() else {
            return;
        };
        let mut st = ASK_ONCE_WORK.0.lock().unwrap_or_else(|e| e.into_inner());
        while st.done < mine {
            st = ASK_ONCE_WORK.1.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for AskedOnce {
    fn drop(&mut self) {
        self.wait();
    }
}

/// Starts [`ask_once`] on a dedicated worker thread (`victory-ask`) so kernel
/// `GetWriteWatch` askings run concurrently with `card_steps` planning on the
/// submitting thread. Wait via [`AskedOnce::finish`] before reading the journal
/// or settling flights.
pub(crate) fn begin_ask_once(ranges: std::sync::Arc<Vec<(usize, usize)>>) -> AskedOnce {
    if !once() || ranges.is_empty() {
        return AskedOnce(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-ask".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-ask");
            struct Done;
            impl Drop for Done {
                fn drop(&mut self) {
                    let mut st = ASK_ONCE_WORK.0.lock().unwrap_or_else(|e| e.into_inner());
                    st.done += 1;
                    ASK_ONCE_WORK.1.notify_all();
                }
            }
            loop {
                let ranges = {
                    let mut st = ASK_ONCE_WORK.0.lock().unwrap_or_else(|e| e.into_inner());
                    while st.asked == st.done {
                        st = ASK_ONCE_WORK.1.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.ranges.take()
                };
                let _done = Done;
                if let Some(ranges) = ranges {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ask_once(&ranges)));
                }
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        ask_once(&ranges);
        return AskedOnce(None);
    }
    let mut st = ASK_ONCE_WORK.0.lock().unwrap_or_else(|e| e.into_inner());
    while st.done < st.asked {
        st = ASK_ONCE_WORK.1.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.asked += 1;
    let mine = st.asked;
    st.ranges = Some(ranges);
    drop(st);
    ASK_ONCE_WORK.1.notify_all();
    AskedOnce(Some(mine))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) in one fused pass holding only the exact ranges being asked (never
/// blocking non-overlapping heaps/textures), and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ask_once_end();
    let light = light();
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| {
            !(light
                && (PROTECTED.any(first, last)
                    || PLACEHOLDERS.any(first, last)
                    || VIEW_BLOCKS.any(first, last)
                    || NON_WATCHED.any(first, last)))
        })
        .collect();
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    let groups = group_pieces(&pieces, light, true);
    let spans: Vec<(usize, usize)> = groups.iter().map(|g| (g.0, g.1)).collect();
    let _held = AskingMany::hold(spans);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(_, _, i, k) in &groups {
        ask_run(&pieces[i..k], &mut asked, &mut written, true);
    }
    note_hot(&written);
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    j.kept = !asked.is_empty();
    j.ahead = asked;
    KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    HAS_AHEAD.store(j.kept, std::sync::atomic::Ordering::Release);
}

#[cfg(test)]
fn ask_rest(ranges: &[(usize, usize)]) {
    ask_once(ranges);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !KEPT.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        KEPT.store(false, std::sync::atomic::Ordering::Release);
        j.ahead.clear();
        HAS_AHEAD.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !KEPT.load(std::sync::atomic::Ordering::Acquire) || len == 0 {
        return;
    }
    let first = at / PAGE;
    let last = at.saturating_add(len).div_ceil(PAGE).min(Bits::MAX_BLOCKS);
    if first >= last {
        return;
    }
    let end = last.saturating_mul(PAGE);
    let aliases = elsewhere(at, end.saturating_sub(at));
    let mut j = journal_mut();
    if !j.kept {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in first..last {
        j.note(page, WHOLE, now);
    }
    for (_, others) in aliases {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// Notes that `[at, at + len)` (and any aliased views of its physical pages)
/// was written beside the guards (e.g. DirectStorage via a separate section
/// window). Records exact 4 KiB sub-page masks in `JOURNAL` without opening
/// `PAGE_READONLY` guards or acquiring `GUARDS` locks, and returns any aliased
/// views found so callers can notify placed textures without a second lookup.
pub(super) fn journal_note_beside(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if len == 0 {
        return Vec::new();
    }
    let end = at.saturating_add(len);
    let first_block = at / PAGE;
    let last_block = end.div_ceil(PAGE).min(Bits::MAX_BLOCKS);
    if first_block >= last_block {
        return Vec::new();
    }
    let clamped_end = end.min(last_block.saturating_mul(PAGE));
    let first_kp = at / KERNEL_PAGE;
    let last_kp = clamped_end.div_ceil(KERNEL_PAGE).min(last_block * PARTS);
    let aliases = elsewhere(at, clamped_end.saturating_sub(at));
    let mut j = journal_mut();
    let now = next_asking();
    if !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    for block in first_block..last_block {
        let block_kp = block * PARTS;
        let lo = first_kp.max(block_kp) - block_kp;
        let hi = last_kp.min(block_kp + PARTS) - block_kp;
        let parts = if lo == 0 && hi == PARTS {
            WHOLE
        } else {
            (((1u32 << (hi - lo)) - 1) << lo) as u16
        };
        j.note(block, parts, now);
    }
    for (block_addr, others) in &aliases {
        let block = block_addr / PAGE;
        let block_kp = block * PARTS;
        let lo = first_kp.max(block_kp).saturating_sub(block_kp).min(PARTS);
        let hi = last_kp.min(block_kp + PARTS).saturating_sub(block_kp).min(PARTS);
        if lo >= hi {
            continue;
        }
        let parts = if lo == 0 && hi == PARTS {
            WHOLE
        } else {
            (((1u32 << (hi - lo)) - 1) << lo) as u16
        };
        for &other in others {
            j.note(other / PAGE, parts, now);
        }
    }
    aliases
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::views::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// Batched [`elsewhere`] over `(at, len)` spans, acquiring `VIEWS` at most once.
fn elsewhere_spans(spans: &[(usize, usize)]) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || !crate::views::any_aliased_spans(spans) {
        return Vec::new();
    }
    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(at, len) in spans {
        if len == 0 {
            continue;
        }
        aligned.push((at / BLOCK * BLOCK, at.saturating_add(len)));
    }
    if aligned.is_empty() {
        return Vec::new();
    }
    aligned.sort_unstable();
    let mut write = 0usize;
    for read in 0..aligned.len() {
        let (from, to) = aligned[read];
        if write > 0 && from <= aligned[write - 1].1 {
            aligned[write - 1].1 = aligned[write - 1].1.max(to);
        } else {
            aligned[write] = (from, to);
            write += 1;
        }
    }
    aligned.truncate(write);
    crate::views::shown_elsewhere_spans(&aligned)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. When `ask_singles` is false (`ask_ahead`), a single
/// piece is left to [`writes`]. Adds what was asked to `asked` and the pages
/// found written to `written`.
fn ask_run(
    pieces: &[(usize, usize)],
    asked: &mut Vec<(usize, usize)>,
    written: &mut Vec<(usize, u16)>,
    ask_singles: bool,
) {
    if pieces.is_empty() || (!ask_singles && pieces.len() < 2) {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if asked.iter().any(|&(a, b)| a <= first && last <= b) {
        return;
    }
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    classify_failed_watch(first, last);
    if pieces.len() < 2 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written, ask_singles);
    ask_run(b, asked, written, ask_singles);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    if !HAS_AHEAD.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    j.ahead
        .iter()
        .any(|&(a, b)| a <= first && last <= b)
        .then(|| (j.ahead_asked, j.written.collect_range(first, last)))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with_kind(start, end, guarded).map(|(now, pages, _)| (now, pages))
}

/// Ensures `[start, end)` has been asked (from published bits, an active
/// ahead asking, kernel write-watch, or view guards) and invokes `read` while
/// holding `JOURNAL` so callers can inspect `j.written` / `j.parts` directly
/// without intermediate per-page vector allocations.
fn writes_and<R>(
    start: usize,
    end: usize,
    guarded: bool,
    read: impl FnOnce(&Journal, u64, bool) -> R,
) -> Option<R> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Read-only since an asking noted it: lock-free bits first, then journal.
    // (`ask_ahead`/`ask_once` skip published ranges, so published never overlaps `j.ahead`.)
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        tally(2, 1);
        let j = journal();
        return Some(read(&j, next_asking(), true));
    }
    // Asked ahead with the submission's other ranges: the journal has it
    // (always write-watched, since `ask_ahead`/`ask_once` skip view memory).
    if HAS_AHEAD.load(std::sync::atomic::Ordering::Acquire) {
        let j = journal();
        if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            return Some(read(&j, j.ahead_asked, false));
        }
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if HAS_AHEAD.load(std::sync::atomic::Ordering::Acquire) {
        let j = journal();
        if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            return Some(read(&j, j.ahead_asked, false));
        }
    }
    let mut guards_asked = false;
    let mut publishable: Vec<usize> = Vec::new();
    // (View memory read-only by our hand, previously guarded view blocks,
    // ordinary non-watched memory, or xmem placeholders: the kernel would
    // refuse `GetWriteWatch`.)
    let is_light = light();
    let non_watched_hint = guarded && is_light && NON_WATCHED.any(first, last);
    let view_hint = guarded && is_light && VIEW_BLOCKS.any(first, last);
    let protected_or_placeholder =
        guarded && is_light && (PROTECTED.any(first, last) || PLACEHOLDERS.any(first, last));
    // Periodic self-healing probe when only `non_watched_hint` is set: skips
    // both `GetWriteWatch` and `guard()` on 255/256 hits while preventing
    // permanent poisoning if an address is reused as `MEM_WRITE_WATCH` without
    // `title_memory_freed`.
    static NON_WATCHED_PROBES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let probe_non_watched = non_watched_hint
        && !view_hint
        && !protected_or_placeholder
        && NON_WATCHED_PROBES
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(256);
    if non_watched_hint && !view_hint && !protected_or_placeholder && !probe_non_watched {
        return None;
    }
    let refused = !probe_non_watched && (non_watched_hint || view_hint || protected_or_placeholder);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => {
            if VIEW_BLOCKS.any(first, last) {
                VIEW_BLOCKS.clear_range(first, last);
            }
            if NON_WATCHED.any(first, last) {
                NON_WATCHED.clear_range(first, last);
            }
            pages
        }
        None => {
            if !refused {
                classify_failed_watch(first, last);
            }
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let guarded_result = guard_with_publishable(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            if guarded_result.is_some() {
                slow(guarding.elapsed().as_micros() as u64);
            }
            match guarded_result {
                Some((written_blocks, pub_blocks)) => {
                    if non_watched_hint {
                        NON_WATCHED.clear_range(first, last);
                    }
                    publishable = pub_blocks;
                    written_blocks.into_iter().map(|p| (p, WHOLE)).collect()
                }
                None if view_hint => {
                    // Address was reused as ordinary write-watched memory without `title_memory_freed`.
                    VIEW_BLOCKS.clear_range(first, last);
                    NON_WATCHED.clear_range(first, last);
                    guards_asked = false;
                    kernel_written(first, last)?
                }
                None => return None,
            }
        }
    };
    if pages.is_empty() {
        if guards_asked && is_light && !publishable.is_empty() {
            publish(&publishable);
        }
        // Nothing to note: the others may go on reading.
        let j = journal();
        return Some(read(&j, next_asking(), guards_asked));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        read(&j, now, guards_asked)
    };
    // Noted: what the guards made clean or held of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && is_light && !publishable.is_empty() {
        publish(&publishable);
    }
    Some(answer)
}

/// Like [`writes`], additionally reporting whether the range was answered by
/// view-memory guards (`true`) rather than kernel write-watch (`false`).
/// Callers that treat write-watched and guarded view memory differently (such
/// as texture refresh) can query once instead of issuing a failing
/// `writes(..., false)` before falling back to `writes(..., true)`.
/// Zero-allocation equivalent of [`writes_with_kind`] for callers that only
/// test whether any page in `[start, end)` was written after `since`. Returns
/// `(now, any_written_after_since, via_guard)` (treating `since == 0` as
/// `any_written = true` to match `last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked)`).
#[allow(dead_code)]
pub(crate) fn any_written_since(
    start: usize,
    end: usize,
    since: u64,
    guarded: bool,
) -> Option<(u64, bool, bool)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    writes_and(start, end, guarded, |j, now, is_guarded| {
        (now, since == 0 || j.written.any_gt(first, last, since), is_guarded)
    })
}

pub(crate) fn writes_with_kind(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>, bool)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    writes_and(start, end, guarded, |j, now, is_guarded| {
        (now, j.written.collect_range(first, last), is_guarded)
    })
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: impl FnOnce() -> u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end);
    if !known && !HAS_AHEAD.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    let j = journal();
    if !known && !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return false;
    }
    if taken.iter().all(|&at| at != 0) && j.written.all_le(first, last, taken, 0) {
        return true;
    }
    let ranged = ranged();
    ranged != 0 && j.written.all_le(first, last, taken, ranged)
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    #[cfg(test)]
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.take_with_kind(from, to).0
    }

    /// Like [`Tracked::take`], additionally returning whether the range is
    /// view-memory guarded (`true`) so callers avoid per-page `guarded()` scans.
    pub(crate) fn take_with_kind(&self, from: usize, to: usize) -> (Vec<(usize, usize)>, bool) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), false);
        }
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let take_parts = crate::toggled!("VICTORY_TAKE_PARTS");
        let Some((ranges, is_guarded)) = writes_and(from, to, true, |j, _now, is_guarded| {
            if j.written.is_empty() {
                return (Vec::new(), is_guarded);
            }
            let mut new: Vec<(usize, u64)> = Vec::new();
            {
                let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
                j.written.diff_into_seen(
                    first,
                    last,
                    self.base_page,
                    from,
                    to,
                    self.start,
                    self.end,
                    &mut seen,
                    &mut new,
                );
            }
            if new.is_empty() {
                return (Vec::new(), is_guarded);
            }
            // Of a page taken before, the parts written since, where they are
            // known (`VICTORY_TAKE_PARTS=0`: the page).
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for &(page, last_seen) in &new {
                let mut parts = if last_seen == 0 || !take_parts {
                    WHOLE
                } else {
                    j.parts_since(page, last_seen)
                };
                while parts != 0 {
                    let first_part = parts.trailing_zeros() as usize;
                    let past = first_part + (!(parts >> first_part)).trailing_zeros() as usize;
                    parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                    let (start, end) = (
                        (page * PAGE + first_part * KERNEL_PAGE).max(from),
                        (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to),
                    );
                    if start >= end {
                        continue;
                    }
                    match ranges.last_mut() {
                        Some((_, prev_end)) if *prev_end == start => *prev_end = end,
                        _ => ranges.push((start, end)),
                    }
                }
            }
            (ranges, is_guarded)
        }) else {
            return (Vec::new(), false);
        };
        (ranges, is_guarded)
    }
}

