//! Multi-view tracker for the title's physical-page sections.
//!
//! Xbox titles map the same physical 64 KiB pages into multiple virtual views.
//! Tracking every active section and view lets `crate::watch` guard every alias
//! of a page, lets `crate::land` and `crate::watch` read/write through our own
//! unguarded whole-section view ([`beside`]), and lets `crate::texture` and
//! `crate::host` query committed view coverage without expensive `VirtualQuery`
//! walks.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use windows_sys::Win32::System::Memory as mem;

/// The console's 64 KiB physical page unit.
const K64: usize = 64 << 10;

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

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// Sections by handle: bytes.
    sections: Vec<(usize, u64)>,
    /// Our own view of a whole section, by its handle (`base == 0` if the host
    /// refused to map it), kept behind an `Arc` so active writers pin it alive.
    whole: Vec<(usize, Arc<WholeView>)>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: Vec::new(),
    whole: Vec::new(),
});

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
        v.sections.retain(|s| s.0 != section);
        // If a closed handle value is reused by the OS, detach and drop the
        // old `Arc<WholeView>` outside the lock so it unmaps cleanly once any
        // in-flight reader finishes instead of leaking the VA range forever.
        let old = v
            .whole
            .iter()
            .position(|w| w.0 == section)
            .map(|i| v.whole.swap_remove(i).1);
        v.sections.push((section, bytes));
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
        v.sections.retain(|s| s.0 != section);
        let total: u64 = v.sections.iter().map(|s| s.1).sum();
        SECTIONS_BYTES.store(total, std::sync::atomic::Ordering::Relaxed);
        let at = v.whole.iter().position(|w| w.0 == section);
        at.map(|i| v.whole.swap_remove(i).1)
    };
    drop(whole);
}

fn insert_view(v: &mut Views, at: usize, len: usize, section: usize, offset: u64) -> bool {
    v.views.insert(at, (len, section, offset));
    let mut aliased = false;
    for k in 0..len.div_ceil(K64) {
        let shown = v.pages.entry((section, offset + (k * K64) as u64)).or_default();
        shown.push(at + k * K64);
        if shown.len() >= 2 {
            aliased = true;
            if shown.len() == 2 {
                v.pages_twice += 1;
            }
        }
    }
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
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    v.pages.remove(&key);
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

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    if start >= end || PAGES_TWICE.load(std::sync::atomic::Ordering::Acquire) == 0 {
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
    let v = views();
    let mut out = Vec::new();
    if v.pages_twice == 0 {
        return out;
    }
    let mut last_page = usize::MAX;
    for &(start, end) in spans {
        if start >= end {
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
            for page in (from..end.min(base + bytes)).step_by(K64) {
                if page == last_page {
                    continue;
                }
                let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                    continue;
                };
                if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                    last_page = page;
                    out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
                }
            }
        }
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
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
            pages.extend(shown.iter().copied());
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

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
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
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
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
    let end = at + len.max(1);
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

fn ensure_whole_view(v: &mut Views, section: usize) -> Option<Arc<WholeView>> {
    if let Some(w) = v.whole.iter().find(|w| w.0 == section) {
        return Some(w.1.clone());
    }
    let &(_, bytes) = v.sections.iter().find(|s| s.0 == section)?;
    // SAFETY: the whole of a section the runtime made and still holds.
    let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
    if base == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
    }
    let whole = Arc::new(WholeView { base });
    v.whole.push((section, whole.clone()));
    Some(whole)
}

/// Returns (mapping lazily on first use) a refcounted whole-section view of
/// `section`, shared with [`beside`] so HLE DirectStorage and GPU landings
/// reuse a single VA mapping per physical-page section.
pub fn title_memory_section_window(section: usize) -> Option<SectionWindow> {
    {
        let v = views();
        if let Some(w) = v.whole.iter().find(|w| w.0 == section) {
            return (w.1.base != 0).then(|| SectionWindow(w.1.clone()));
        }
    }
    let mut v = views_mut();
    let whole = ensure_whole_view(&mut v, section)?;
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
    let known = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        v.whole.iter().find(|w| w.0 == section).map(|w| (w.1.clone(), offset))
    };
    if let Some((whole, offset)) = known {
        return (whole.base != 0).then(|| (whole.base + offset as usize, whole));
    }
    let mut v = views_mut();
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let whole = ensure_whole_view(&mut v, section)?;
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
}
