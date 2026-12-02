//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Bounding `[min_start, max_end)` address range of all live `SHADER_HEAPS`,
/// updated under `SHADER_HEAPS.write()`. Lets CPU-only staging descriptor
/// writes and copies bypass `SHADER_HEAPS.read()` completely.
#[cfg(windows)]
static SHADER_HEAP_RANGE: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(windows)]
fn update_shader_heap_range(heaps: &[(u64, u64, usize)]) {
    let (mut min_start, mut max_end) = (u64::MAX, 0u64);
    for &(start, end, _) in heaps {
        min_start = min_start.min(start);
        max_end = max_end.max(end);
    }
    SHADER_HEAP_RANGE[0].store(min_start, std::sync::atomic::Ordering::Release);
    SHADER_HEAP_RANGE[1].store(max_end, std::sync::atomic::Ordering::Release);
}

#[cfg(windows)]
#[inline]
fn in_shader_heap_range(start: u64, end: u64) -> bool {
    let min_start = SHADER_HEAP_RANGE[0].load(std::sync::atomic::Ordering::Acquire);
    let max_end = SHADER_HEAP_RANGE[1].load(std::sync::atomic::Ordering::Acquire);
    start < max_end && end > min_start
}

/// Makes the host descriptor for what the title just wrote at `handle` (whose
/// `[tag, i, generation]` record and [`View`] are already in hand), if `handle`
/// lies in a shader-visible heap. Skips `heap.pending` once `heap.host` is live.
#[cfg(windows)]
fn mirror_written(handle: u64, record: [u32; 3], view: &View) {
    if !in_shader_heap_range(handle, handle.saturating_add(1)) {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    if let Some(host) = heap.host.get() {
        if let Some(host) = host
            && index < host.count()
        {
            host.mirror_known(index, handle, record, view);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host
                && index < host.count()
            {
                host.mirror_known(index, handle, record, view);
            }
        }
    }
}

/// Mirrors `count` consecutive descriptors copied into `dst` (stride `step`)
/// under a single `SHADER_HEAPS` read lock and a single batched retirement.
#[cfg(windows)]
fn mirror_copied_range(dst: u64, count: u32, step: u64) {
    let dst_end = dst.saturating_add(u64::from(count) * step);
    if !in_shader_heap_range(dst, dst_end) {
        return;
    }
    let mut retired = Vec::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let Some(&(_, end, at)) = heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&dst))
        else {
            return;
        };
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the `SHADER_HEAPS` lock we hold here.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(first) = heap.index(dst) else {
            return;
        };
        let max_n = ((end - dst) / step).min(u64::from(count)) as u32;
        let mirror_span = |host: &host::HostHeap, first: u32, last: u32, retired: &mut Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource>| {
            let len = last.saturating_sub(first);
            if len == 0 {
                return;
            }
            if len == 1 {
                host.mirror_discard(first, dst, retired);
                return;
            }
            let frame = crate::frame::current();
            let mut batch = [(0u32, 0u64, [0u32; 3]); 32];
            let mut n = 0usize;
            for index in first..last {
                let handle = dst + u64::from(index - first) * step;
                // SAFETY: `handle` lies inside the registered live descriptor heap range `[dst, end)`.
                let rec = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                batch[n] = (index, handle, rec);
                n += 1;
                if n == batch.len() {
                    host.mirror_records_batch(&batch[..n], frame, retired);
                    n = 0;
                }
            }
            if n > 0 {
                host.mirror_records_batch(&batch[..n], frame, retired);
            }
        };
        if let Some(host) = heap.host.get() {
            if let Some(host) = host {
                let last = first.saturating_add(max_n).min(host.count());
                mirror_span(host, first, last, &mut retired);
            }
        } else {
            let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
            match heap.host.get() {
                None => pending.extend(first..first.saturating_add(max_n)),
                Some(host) => {
                    drop(pending);
                    if let Some(host) = host {
                        let last = first.saturating_add(max_n).min(host.count());
                        mirror_span(host, first, last, &mut retired);
                    }
                }
            }
        }
    }
    if !retired.is_empty() {
        crate::host::retire_resources(retired);
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Reusable scratch buffers held inside [`SYNC_LOCK`] across `sync_heaps`
/// calls (~38/frame) to eliminate per-submission heap allocations.
#[cfg(windows)]
struct SyncScratch {
    parts: Vec<(usize, usize)>,
    before_items: Vec<(u32, u64, [u32; 3])>,
    make: Vec<(u32, u64, [u32; 3])>,
}

#[cfg(windows)]
impl SyncScratch {
    const fn new() -> Self {
        Self {
            parts: Vec::new(),
            before_items: Vec::new(),
            make: Vec::new(),
        }
    }

    fn trim_large(&mut self) {
        const CAP: usize = 65_536;
        if self.parts.capacity() > CAP {
            self.parts.shrink_to(1024);
        }
        if self.before_items.capacity() > CAP {
            self.before_items.shrink_to(1024);
        }
        if self.make.capacity() > CAP {
            self.make.shrink_to(4096);
        }
    }
}

/// Serializes [`sync_heaps`] and [`sync_heaps_for_bake`] so a bake sync never
/// misses dirty write-watch pages already taken by an in-flight background
/// `victory-heap-sync` round before it finishes mirroring them.
#[cfg(windows)]
static SYNC_LOCK: std::sync::Mutex<SyncScratch> = std::sync::Mutex::new(SyncScratch::new());

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    let _ = sync_heaps_inner(false);
}

/// Synchronously mirrors dirty placed-heap pages AND immediately flushes all
/// pending `PLACED` records held in `copied_wait` (`COPIED_GRACE = 4` frames)
/// before a one-shot decoration/ped bake draw. Without this, bindless texture
/// slots `memcpy`'d within the last 4 frames still point to whatever previous
/// texture occupied those slots (e.g. normal or mask maps) when the bake runs.
/// Returns the number of `PLACED` slots flushed or mirrored directly for bake.
#[cfg(windows)]
pub(crate) fn sync_heaps_for_bake() -> u64 {
    sync_heaps_inner(true)
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn scan_sync_chunk(
    chunk: &[(usize, usize)],
    start: u64,
    step: u64,
    mirrored_count: u32,
    heap_guarded: bool,
    direct_step_ok: bool,
    samplers: bool,
    quick_on: bool,
    waits: bool,
    flush_placed: bool,
    frame: u64,
    host: &host::HostHeap,
    copied: &host::Copied<'_>,
    out: &mut SyncPart,
) {
    thread_local! {
        static SYNC_PAGE_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static SYNC_CHANGED_BUF: std::cell::RefCell<Vec<(u32, [u32; 3])>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    // Pre-pull any armed Stage C demand blocks strictly outside `MAPPING.read()`
    // so live title-memory reads never trigger VEH re-entry under the read lock.
    if heap_guarded && direct_step_ok {
        let min_from = chunk.first().map_or(0, |&(f, _)| f);
        let max_to = chunk.last().map_or(0, |&(_, t)| t);
        if max_to > min_from && crate::watch::has_demand_in(min_from, max_to - min_from) {
            crate::watch::pull_demand_range(min_from, max_to - min_from);
        }
    }
    // Pin title mappings ONCE per chunk (up to `SYNC_PAGES` pages) instead of
    // hammering `MAPPING`'s global RwLock once per 64 KiB page across CCDs.
    let mapped = (heap_guarded && direct_step_ok)
        .then(crate::watch::title_memory_reading_now)
        .flatten();
    SYNC_PAGE_BUF.with(|buf| {
        SYNC_CHANGED_BUF.with(|changed_buf| {
            let mut page_bytes = buf.borrow_mut();
            let mut changed = changed_buf.borrow_mut();
            let mut idx = 0usize;
            while idx < chunk.len() {
                // Coalesce contiguous dirty pages into one `views::shown_bytes` check.
                let run_start = chunk[idx].0;
                let mut run_end = chunk[idx].1;
                let mut end_idx = idx + 1;
                while end_idx < chunk.len() && chunk[end_idx].0 == run_end {
                    run_end = chunk[end_idx].1;
                    end_idx += 1;
                }
                let run_len = run_end - run_start;
                let run_shown = mapped.is_some()
                    && !crate::watch::has_demand_in(run_start, run_len)
                    && crate::views::shown_bytes(run_start, run_len) == Some(run_len as u64);

                for &(from, to) in &chunk[idx..end_idx] {
                    let len = to - from;
                    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                    // A record that straddles the range's ends is left
                    // to the range that holds its first byte.
                    let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                    let first_addr = (start + first * step) as usize;
                    let Some(rel) = first_addr.checked_sub(from).filter(|&r| r <= len) else {
                        continue;
                    };
                    let count = ((len - rel) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    let direct = if mapped.is_some()
                        && first_addr.is_multiple_of(4)
                        && (run_shown
                            || (!crate::watch::has_demand_in(from, len)
                                && crate::views::shown_bytes(from, len) == Some(len as u64)))
                    {
                        if count > 0 {
                            // SAFETY: `[from, from + len)` is an active physical-page
                            // view pinned while `mapped` is held, `first_addr` is
                            // 4-byte aligned, `count * step <= len - rel`, and parts
                            // cover disjoint slot ranges of `copied`.
                            unsafe {
                                copied.changes_headers_live(
                                    first as u32,
                                    first_addr as *const u8,
                                    count as usize,
                                    &mut changed,
                                );
                            }
                        }
                        true
                    } else {
                        false
                    };
                    if !direct {
                        if page_bytes.len() < len {
                            page_bytes.resize(len, 0);
                        }
                        // Fallback: read the page's records through the kernel into a
                        // copy so an unmapped page fails cleanly instead of faulting.
                        let slice = &mut page_bytes[..len];
                        if !crate::host::read_into(from as *const u8, slice) {
                            continue;
                        }
                        if count > 0
                            && let Some(records) = slice.get(rel..rel + (count * step) as usize)
                        {
                            // SAFETY: the parts are ranges of the heap apart from one
                            // another, and only records that lie whole in one are its.
                            unsafe { copied.changes_headers(first as u32, records, &mut changed) };
                        }
                    }
                    out.pages += 1;
                    out.views += u64::from(heap_guarded);
                    out.bytes += len as u64;
                    out.looked += count;
                    for &(index, rec) in changed.iter() {
                        if rec[0] != VIEW_TAG {
                            // No view, in a slot that shows none: nothing to make or
                            // unmake (32,000 of 41,000 a frame on the water, run
                            // b2-water).
                            if host.shows_none(index) {
                                out.nothing += 1;
                                continue;
                            }
                            out.make.push((index, start + u64::from(index) * step, rec));
                            out.kinds[if samplers { 3 } else { 0 }] += 1;
                            continue;
                        }
                        // Check per-draw tabled slots BEFORE probing `self.quick` (4.8 MB)
                        // and `view_alive` (~25k tabled slots/frame skip both).
                        if !samplers && host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Skip slots already mirrored in place (e.g. by `Create*View`
                        // or `CopyDescriptorsSimple` on the same dirty page).
                        let key = u64::from(rec[2]) << 32 | u64::from(rec[1]);
                        if quick_on && host.quick_key_raw(index) == key && view_alive(rec[1], rec[2]) {
                            continue;
                        }
                        if !samplers && waits {
                            // Buffer views and placed textures get no host
                            // slot from this anyway, they wait for a draw
                            // or a pass: noted some frames on, unless a
                            // draw's table turns out to hold them.
                            // During a bake sync, mirror `PLACED` immediately
                            // so newly copied bindless texture views enter the
                            // texture queue right away.
                            match rec[2] >> KIND_SHIFT {
                                CONSTANT => {
                                    out.wait.push(index);
                                    continue;
                                }
                                PLACED if !flush_placed => {
                                    out.wait_placed.push(index);
                                    continue;
                                }
                                PLACED => {
                                    out.flushed_placed += 1;
                                }
                                _ => {}
                            }
                        }
                        out.make.push((index, start + u64::from(index) * step, rec));
                        out.kinds[if samplers {
                            3
                        } else if rec[2] >> KIND_SHIFT == 0 {
                            1
                        } else {
                            2
                        }] += 1;
                    }
                }
                idx = end_idx;
            }
            if changed.capacity() > 16_384 {
                changed.shrink_to(2048);
            }
        });
    });
}

#[cfg(windows)]
fn sync_heaps_inner(flush_placed: bool) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return 0;
    }
    let mut scratch = SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut flushed_placed = 0u64;
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut wait: Vec<u32> = Vec::new();
    let mut wait_placed: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        let mirrored_end = (start + u64::from(mirrored_count) * step).min(end);
        let quick_on = host.quick_enabled();
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index. For a decoration bake,
        // flush all pending `PLACED` records immediately so bindless texture
        // slots never stay stale behind `COPIED_GRACE`.
        let before = if flush_placed {
            host.copied_before_bake(frame)
        } else {
            host.copied_before(frame)
        };
        if !before.is_empty() {
            scratch.before_items.clear();
            let mut of_tables = 0u64;
            for &index in &before {
                if host.copied_tabled(index, frame) {
                    of_tables += 1;
                } else if index < mirrored_count {
                    let handle = start + u64::from(index) * step;
                    // SAFETY: `index < mirrored_count`, so `handle` lies inside the live heap.
                    let rec = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    if rec[0] != VIEW_TAG {
                        if host.shows_none(index) {
                            continue;
                        }
                    } else if quick_on
                        && host.quick_key_raw(index) == (u64::from(rec[2]) << 32 | u64::from(rec[1]))
                        && view_alive(rec[1], rec[2])
                    {
                        continue;
                    }
                    scratch.before_items.push((index, handle, rec));
                }
            }
            let before_items = &scratch.before_items;
            if !before_items.is_empty() {
                if before_items.len() <= SYNC_AT_A_TIME {
                    let mut retired = Vec::new();
                    host.mirror_records_batch(before_items, frame, &mut retired);
                    if !retired.is_empty() {
                        crate::host::retire_resources(retired);
                    }
                } else {
                    crate::land::each_view(true, before_items.len().div_ceil(SYNC_AT_A_TIME), &|n| {
                        let mut retired = Vec::new();
                        let chunk = before_items.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default();
                        host.mirror_records_batch(chunk, frame, &mut retired);
                        if !retired.is_empty() {
                            crate::host::retire_resources(retired);
                        }
                    });
                }
            }
            let before_mirrored = before_items.len() as u64;
            tabled += of_tables;
            mirrored += before_mirrored;
            kinds[4] += before_mirrored;
            if flush_placed {
                flushed_placed += before_mirrored;
            }
        }
        // Only ask for dirty pages covering slots that have host counterparts.
        // Rounding `take_end` up to a `watch::PAGE` boundary ensures a trailing
        // partial page is marked seen and rearmed cleanly in `watch::Tracked`.
        let take_end = mirrored_end.next_multiple_of(crate::watch::PAGE as u64).min(end);
        let began = std::time::Instant::now();
        let (taken, heap_guarded) = written.take_with_kind(start as usize, take_end as usize);
        spent[0] += since(began);
        scratch.parts.clear();
        for (range_from, range_end) in taken {
            let clamped_end = range_end.min(mirrored_end as usize);
            if range_from >= clamped_end {
                continue;
            }
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < clamped_end {
                scratch.parts.push((page.max(range_from), (page + crate::watch::PAGE).min(clamped_end)));
                page += crate::watch::PAGE;
            }
        }
        if scratch.parts.is_empty() {
            continue;
        }
        // Those of the changed pages, made together at the end (with their
        // already-read `[tag, i, generation]` record headers).
        scratch.make.clear();
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let waits = host.copied_waits();
        let direct_step_ok = (step as usize) >= 12 && (step as usize).is_multiple_of(4);
        if scratch.parts.len() <= SYNC_PAGES {
            let mut part = SyncPart {
                make: std::mem::take(&mut scratch.make),
                wait: std::mem::take(&mut wait),
                wait_placed: std::mem::take(&mut wait_placed),
                ..Default::default()
            };
            scan_sync_chunk(
                &scratch.parts,
                start,
                step,
                mirrored_count,
                heap_guarded,
                direct_step_ok,
                samplers,
                quick_on,
                waits,
                flush_placed,
                frame,
                host,
                &copied,
                &mut part,
            );
            drop(copied);
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += (part.wait.len() + part.wait_placed.len()) as u64;
            mirrored += part.make.len() as u64;
            flushed_placed += part.flushed_placed;
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            scratch.make = part.make;
            wait = part.wait;
            wait_placed = part.wait_placed;
        } else {
            let parts = &scratch.parts;
            let found: Vec<std::sync::Mutex<SyncPart>> =
                parts.chunks(SYNC_PAGES).map(|_| Default::default()).collect();
            crate::land::each_view(true, found.len(), &|n| {
                let mut out = SyncPart::default();
                let chunk = parts.chunks(SYNC_PAGES).nth(n).unwrap_or_default();
                scan_sync_chunk(
                    chunk,
                    start,
                    step,
                    mirrored_count,
                    heap_guarded,
                    direct_step_ok,
                    samplers,
                    quick_on,
                    waits,
                    flush_placed,
                    frame,
                    host,
                    &copied,
                    &mut out,
                );
                *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
            });
            drop(copied);
            for part in found {
                let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
                pages += part.pages;
                views += part.views;
                bytes += part.bytes;
                looked += part.looked;
                tabled += part.tabled;
                kinds[0] += part.nothing;
                later += (part.wait.len() + part.wait_placed.len()) as u64;
                mirrored += part.make.len() as u64;
                flushed_placed += part.flushed_placed;
                wait.append(&mut part.wait);
                wait_placed.append(&mut part.wait_placed);
                scratch.make.append(&mut part.make);
                for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                    *kind += n;
                }
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        let make = &scratch.make;
        if !make.is_empty() {
            if make.len() <= SYNC_AT_A_TIME {
                let mut retired = Vec::new();
                host.mirror_records_batch(make, frame, &mut retired);
                if !retired.is_empty() {
                    crate::host::retire_resources(retired);
                }
            } else {
                crate::land::each_view(true, make.len().div_ceil(SYNC_AT_A_TIME), &|n| {
                    let mut retired = Vec::new();
                    let chunk = make.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default();
                    host.mirror_records_batch(chunk, frame, &mut retired);
                    if !retired.is_empty() {
                        crate::host::retire_resources(retired);
                    }
                });
            }
        }
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
        if !wait_placed.is_empty() {
            host.copied_wait_placed(frame, std::mem::take(&mut wait_placed));
        }
    }
    drop(heaps);
    scratch.trim_large();
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    flushed_placed
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    flushed_placed: u64,
    make: Vec<(u32, u64, [u32; 3])>,
    wait: Vec<u32>,
    wait_placed: Vec<u32>,
    kinds: [u64; 5],
}

/// Pages [`sync_heaps`] gives a thread at a time (up to 4 pages run inline in
/// <14 us with zero `Pool::each` wakeups; larger bursts fan out across idle
/// `victory-records` workers with one chunk-wide `MAPPING` read lock).
#[cfg(windows)]
const SYNC_PAGES: usize = 4;

/// Records [`sync_heaps`] gives a thread at a time (fans out typical ~90-slot
/// submissions and large frame-start bursts across `victory-records` workers
/// with single-stripe `Made` locking and the 16-shard shared `SharedSrvCache`).
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 32;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Detaches any static bindless descriptor slots across all shader-visible view
/// heaps that currently pin `target_raw` for an unmapped placed texture at
/// `addr`, returning the detached host resources for safe retirement.
#[cfg(windows)]
pub(crate) fn detach_placed_texture(
    addr: u64,
    target_raw: *mut std::ffi::c_void,
) -> Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let Ok(heaps) = SHADER_HEAPS.try_read() else {
        return Vec::new();
    };
    let mut detached = Vec::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live while `SHADER_HEAPS` read lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            detached.extend(host.detach_placed_texture(addr, target_raw));
        }
    }
    detached
}

/// Whether the primary view heap's dynamic descriptor pool is tight enough to
/// pause speculative translation of unsubmitted `VICTORY_THIN=1` lists.
#[cfg(windows)]
pub(crate) fn dynamic_tight() -> bool {
    with_view_heap(host::HostHeap::dynamic_tight).unwrap_or(false)
}

/// Whether the primary view heap's dynamic descriptor pool is low enough to
/// pace new title submissions until earlier flights release slots.
#[cfg(windows)]
pub(crate) fn dynamic_low() -> bool {
    with_view_heap(host::HostHeap::dynamic_low).unwrap_or(false)
}

/// Non-blocking `(used, total)` dynamic descriptor slots in the primary view heap.
#[cfg(windows)]
pub(crate) fn dynamic_usage() -> Option<(u32, u32)> {
    with_view_heap(host::HostHeap::dynamic_usage)
}

/// Waits up to `timeout` for the primary view heap to release dynamic slots.
/// Returns `true` if slots were released or headroom recovered.
#[cfg(windows)]
pub(crate) fn wait_dynamic_release(timeout: std::time::Duration) -> bool {
    with_view_heap(|h| h.wait_dynamic_release(timeout)).unwrap_or(false)
}

/// Makes dynamic slots `(heap, index)` constant buffer views of `size` bytes of
/// `buffer` (base VA `buffer_gpu`) at `gpu`, acquiring `SHADER_HEAPS` once for
/// the batch, caching the resolved host heap across consecutive entries, and
/// retiring replaced resources under a single lock.
#[cfg(windows)]
pub(crate) fn constant_slots(
    slots: &[(usize, u32, u64, u32)],
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    buffer_gpu: u64,
) {
    if slots.is_empty() {
        return;
    }
    let Some(host_dev) = crate::host::host() else {
        return;
    };
    let stage_batch = host::staged_cbv_batch();
    let (stage0, stage1) = if stage_batch.is_some() { (None, None) } else { host::staged_view_slots() };
    let mut retired = Vec::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < slots.len() {
            let heap = slots[i].0;
            let mut j = i + 1;
            while j < slots.len() && slots[j].0 == heap {
                j += 1;
            }
            if heaps.iter().any(|&(_, _, h)| h == heap)
                // SAFETY: registered heaps are live while `SHADER_HEAPS` is read-locked.
                && let Some(Some(host)) = (unsafe { &*(heap as *const Heap) }).host.get()
            {
                let (s0, s1) = if !host.has_raw_twins() && stage_batch.is_some() {
                    (stage0, stage1)
                } else {
                    host::staged_view_slots()
                };
                host.constant_slots_batch(
                    host_dev,
                    stage_batch,
                    s0,
                    s1,
                    &slots[i..j],
                    buffer,
                    buffer_gpu,
                    &mut retired,
                );
            }
            i = j;
        }
    }
    if !retired.is_empty() {
        crate::host::retire_resources(retired);
    }
}

/// Refreshes any live shader-visible descriptor heap slots viewing the console
/// TLAS at `console_va` so bindless `ResourceDescriptorHeap` lookups immediately
/// point to the newly built or resized host DXR TLAS at `host_va`.
#[cfg(windows)]
pub(crate) fn refresh_tlas_views(
    console_va: u64,
    host_va: u64,
    kept: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the write lock on `SHADER_HEAPS`.
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            host.refresh_tlas(console_va, host_va, kept);
        }
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        update_shader_heap_range(&heaps);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Fast non-cryptographic hasher for internal view/shape lookup tables.
#[derive(Default)]
struct FastHash(u64);

impl std::hash::Hasher for FastHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastHash>>;

/// Every distinct table-backed view in use, partitioned into 32 independent
/// shards (`VIEW_SHARDS`) so concurrent recording, sync, and resource-release
/// threads avoid contending on a single global `RwLock`.
///
/// Constant buffer views and placed views are named whole in their 62-bit
/// records ([`constant_words`], [`placed_words`]); placed shapes live in a
/// lock-free append-only table (`SHAPE_PAGES`) so `placed_of()` and
/// `view_alive()` take zero locks on the hot path.
/// `VICTORY_VIEW_INLINE=0`: every view is a table entry, as before.
#[derive(Default)]
struct ViewShard {
    /// Each entry's view and generation (indexed by local index).
    list: Vec<(View, u32)>,
    index: FastMap<View, u32>,
    /// Local entries naming each resource.
    by_resource: FastMap<usize, Vec<u32>>,
    free: Vec<u32>,
}

const VIEW_SHARD_BITS: u32 = 5;
const VIEW_SHARDS_COUNT: usize = 1 << VIEW_SHARD_BITS;
const VIEW_SHARD_SHIFT: u32 = 32 - VIEW_SHARD_BITS;
const VIEW_LOCAL_MASK: u32 = (1 << VIEW_SHARD_SHIFT) - 1;

static VIEW_SHARDS: std::sync::OnceLock<[std::sync::RwLock<ViewShard>; VIEW_SHARDS_COUNT]> =
    std::sync::OnceLock::new();

/// Bitmask of shards that have ever stored an `Unordered` view with a distinct
/// non-null counter resource (`counter != 0 && counter != r`), so `forget(res)`
/// locks only the primary shard in the 99.9% non-counter case.
static COUNTER_SHARD_MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

const SHAPE_CHUNK: usize = 1024;
const SHAPE_CHUNKS: usize = SHAPES / SHAPE_CHUNK;
type ShapeCell = std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>;

/// Lock-free append-only storage of placed-view shapes, allocated in
/// `SHAPE_CHUNK`-slot chunks on demand. Writers serialize through
/// `SHAPE_INDEX.write()` and publish each new slot before storing `SHAPES_LEN`
/// with `Release`; readers load `SHAPES_LEN` with `Acquire` and read directly.
static SHAPE_PAGES: [std::sync::atomic::AtomicPtr<ShapeCell>; SHAPE_CHUNKS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPE_CHUNKS];
static SHAPES_LEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SHAPE_INDEX: std::sync::OnceLock<std::sync::RwLock<FastMap<Shape, u32>>> =
    std::sync::OnceLock::new();

fn shape_index() -> &'static std::sync::RwLock<FastMap<Shape, u32>> {
    SHAPE_INDEX.get_or_init(|| std::sync::RwLock::new(FastMap::default()))
}

#[inline]
fn shape_get(idx: usize) -> Option<Shape> {
    let len = SHAPES_LEN.load(std::sync::atomic::Ordering::Acquire) as usize;
    if idx >= len {
        return None;
    }
    let chunk = SHAPE_PAGES[idx / SHAPE_CHUNK].load(std::sync::atomic::Ordering::Acquire);
    if chunk.is_null() {
        return None;
    }
    // SAFETY: `idx < len` observed with `Acquire` synchronizes with the writer's
    // `Release` store to `SHAPES_LEN` after initializing slot `idx % SHAPE_CHUNK`.
    // Chunks are leaked for `'static` and published slots are immutable.
    Some(unsafe { (*(*chunk.add(idx % SHAPE_CHUNK)).get()).assume_init() })
}

fn shape_intern(shape: Shape) -> Option<u32> {
    if let Some(&at) = shape_index().read().unwrap_or_else(|e| e.into_inner()).get(&shape) {
        return Some(at);
    }
    let mut map = shape_index().write().unwrap_or_else(|e| e.into_inner());
    if let Some(&at) = map.get(&shape) {
        return Some(at);
    }
    let len = SHAPES_LEN.load(std::sync::atomic::Ordering::Relaxed) as usize;
    if len >= SHAPES {
        return None;
    }
    let page = len / SHAPE_CHUNK;
    let slot = len % SHAPE_CHUNK;
    let mut ptr = SHAPE_PAGES[page].load(std::sync::atomic::Ordering::Relaxed);
    if ptr.is_null() {
        let mut chunk = Vec::with_capacity(SHAPE_CHUNK);
        chunk.resize_with(SHAPE_CHUNK, || {
            std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit())
        });
        let boxed: Box<[ShapeCell]> = chunk.into_boxed_slice();
        ptr = Box::into_raw(boxed).cast::<ShapeCell>();
        SHAPE_PAGES[page].store(ptr, std::sync::atomic::Ordering::Release);
    }
    // SAFETY: writers are serialized by `SHAPE_INDEX.write()`; `slot` is not
    // yet visible to readers until `SHAPES_LEN` is stored with `Release`.
    unsafe {
        (*(*ptr.add(slot)).get()).write(shape);
    }
    let at = len as u32;
    SHAPES_LEN.store(at + 1, std::sync::atomic::Ordering::Release);
    map.insert(shape, at);
    Some(at)
}

/// Whether constant buffer views and views of placed memory are named whole
/// in their records. On by default; `VICTORY_VIEW_INLINE=0` makes every view a
/// table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

/// The view of placed memory [`placed_words`] named (lock-free).
fn placed_of(i: u32, generation: u32) -> Option<View> {
    let payload = payload(i, generation);
    let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    let (unordered, resource, rest) = shape_get((payload >> PLACED_ADDRESS_BITS) as usize)?;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    Some(View::Placed(unordered, resource, desc))
}

#[inline]
fn resource_shard(resource: usize) -> usize {
    let mixed = (resource as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> (64 - VIEW_SHARD_BITS)) as usize
}

#[inline]
fn view_shard_for(view: &View) -> usize {
    match *view {
        View::Shader(r, _) | View::Unordered(r, _, _) => resource_shard(r),
        _ => {
            use std::hash::{Hash, Hasher};
            let mut h = FastHash::default();
            view.hash(&mut h);
            (h.finish() as usize) & (VIEW_SHARDS_COUNT - 1)
        }
    }
}

fn view_shards() -> &'static [std::sync::RwLock<ViewShard>; VIEW_SHARDS_COUNT] {
    VIEW_SHARDS.get_or_init(|| std::array::from_fn(|_| std::sync::RwLock::new(ViewShard::default())))
}

#[inline]
fn view_shard_read(shard: usize) -> std::sync::RwLockReadGuard<'static, ViewShard> {
    view_shards()[shard].read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn view_shard_write(shard: usize) -> std::sync::RwLockWriteGuard<'static, ViewShard> {
    view_shards()[shard].write().unwrap_or_else(|e| e.into_inner())
}

impl ViewShard {
    /// The record words of `view` as a table entry in `shard`, if present.
    fn entry_of(&self, shard: usize, view: &View) -> Option<[u32; 2]> {
        let &local = self.index.get(view)?;
        Some([((shard as u32) << VIEW_SHARD_SHIFT) | local, self.list[local as usize].1])
    }

    /// The record words of `view` as a table entry in `shard`, allocating or
    /// reusing a freed local entry if not yet present.
    fn entry(&mut self, shard: usize, view: View) -> [u32; 2] {
        let local = match self.index.get(&view) {
            Some(&local) => local,
            None => {
                let local = match self.free.pop() {
                    Some(local) => {
                        self.list[local as usize].0 = view.clone();
                        local
                    }
                    None => {
                        let local = self.list.len() as u32;
                        assert!(local <= VIEW_LOCAL_MASK, "view table shard overflow");
                        self.list.push((view.clone(), 1));
                        local
                    }
                };
                let [r, counter] = view.resources();
                if r != 0 {
                    self.by_resource.entry(r).or_default().push(local);
                }
                if counter != 0 && counter != r {
                    self.by_resource.entry(counter).or_default().push(local);
                    COUNTER_SHARD_MASK.fetch_or(1u32 << shard, std::sync::atomic::Ordering::Release);
                }
                self.index.insert(view, local);
                local
            }
        };
        [((shard as u32) << VIEW_SHARD_SHIFT) | local, self.list[local as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows, else its table entry.
fn words_for(view: &View) -> [u32; 2] {
    if inline() {
        match view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0
                    && let Some(shape) = shape_intern(shape)
                {
                    return placed_words(shape, address);
                }
            }
            _ => {}
        }
    }
    let shard = view_shard_for(view);
    // A view written before keeps its entry and generation.
    if let Some(words) = view_shard_read(shard).entry_of(shard, view) {
        return words;
    }
    view_shard_write(shard).entry(shard, view.clone())
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::OnceLock<std::sync::Mutex<FastMap<usize, Vec<u64>>>> =
    std::sync::OnceLock::new();
#[cfg(windows)]
static WAITING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
fn waiting_map() -> &'static std::sync::Mutex<FastMap<usize, Vec<u64>>> {
    WAITING.get_or_init(|| std::sync::Mutex::new(FastMap::default()))
}

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    let mut late = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
    late.push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = waiting_map().lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        let len = slots.len();
        WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
        len > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let made = {
        let mut late = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *late)
    };
    if made.is_empty() || WAITING_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    for resource in made {
        let handles = {
            let mut waiting = waiting_map().lock().unwrap_or_else(|e| e.into_inner());
            let removed = waiting.remove(&resource);
            WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
            removed
        };
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror_written`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(&view);
    let rec = [VIEW_TAG, i, generation];
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned(rec) };
    #[cfg(windows)]
    mirror_written(handle, rec, &view);
}

fn forget_in_shard(shard: usize, resource: usize) {
    let mut views = view_shard_write(shard);
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for local in entries {
        let (view, generation) = views.list[local as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&local) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[local as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(local);
    }
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    if WAITING_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
        let mut waiting = waiting_map().lock().unwrap_or_else(|e| e.into_inner());
        if waiting.remove(&resource).is_some() {
            WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
        }
    }
    let primary = resource_shard(resource);
    let mut mask =
        COUNTER_SHARD_MASK.load(std::sync::atomic::Ordering::Acquire) | (1u32 << primary);
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        forget_in_shard(s, resource);
    }
}

/// Whether record words `(i, generation)` still name a live view, without
/// cloning the [`View`].
#[cfg(any(windows, test))]
pub(crate) fn view_alive(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => {
            let shard = (i >> VIEW_SHARD_SHIFT) as usize;
            let local = (i & VIEW_LOCAL_MASK) as usize;
            let views = view_shard_read(shard);
            views.list.get(local).is_some_and(|(_, current)| *current == generation)
        }
        CONSTANT => true,
        PLACED => {
            let idx = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            idx < SHAPES_LEN.load(std::sync::atomic::Ordering::Acquire) as usize
        }
        _ => false,
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let shard = (i >> VIEW_SHARD_SHIFT) as usize;
            let local = (i & VIEW_LOCAL_MASK) as usize;
            let views = view_shard_read(shard);
            let (view, current) = views.list.get(local)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => placed_of(i, generation),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 && count > 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        mirror_copied_range(dst, count, step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    let range_at = |starts: *const u64, sizes: *const u32, i: u32| -> (u64, u32) {
        // SAFETY: caller passes `i < ranges` within the title's start/size arrays.
        unsafe {
            (
                *starts.add(i as usize),
                if sizes.is_null() { 1 } else { *sizes.add(i as usize) },
            )
        }
    };
    let mut dst_i = 0u32;
    let (mut to, mut room) = range_at(dst_starts, dst_sizes, 0);
    for src_i in 0..src_ranges {
        let (mut from, mut left) = range_at(src_starts, src_sizes, src_i);
        while left > 0 {
            while room == 0 {
                dst_i += 1;
                if dst_i >= dst_ranges {
                    return;
                }
                (to, room) = range_at(dst_starts, dst_sizes, dst_i);
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| {
                let step = u64::from(increment(desc.kind)?);
                let tracked_count = host::fitted_count(desc.kind == SAMPLERS, desc.count);
                let tracked_size = (u64::from(tracked_count) * step).min(size);
                (tracked_size > 0)
                    .then(|| crate::watch::track(start as usize, tracked_size as usize, true))
                    .flatten()
            })
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
        update_shader_heap_range(&heaps);
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
#[allow(clippy::undocumented_unsafe_blocks)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's. (The case avt0m4t48 found in review on #927.)
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let plan = crate::draw::TablePlan::new(&[range], &[]);
        let made = state.tables(&list, &plan, &[(1, 8)], true);
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {:?}", &made[..]);
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = host_heap.dynamic(1).expect("a dynamic slot");
        host_heap.release(next, 1);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    /// Per-list dynamic descriptor slabs keep the first allocation exact,
    /// bump-allocate subsequent tables from a 256-slot slab, and return unused
    /// tail slots on `trim_dynamic_slab` so concurrent workers do not fragment
    /// the dynamic descriptor pool.
    #[cfg(windows)]
    #[test]
    fn per_list_dynamic_slab_coalesces_and_returns_tail() {
        let Some(_) = crate::host::host() else {
            return;
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 8,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let heap_key = std::ptr::from_ref(title) as usize;
        let mut state = crate::draw::State::default();
        // First allocation is exact (no slab pre-allocated yet).
        let a = state.alloc_dynamic(heap_key, host_heap, 4).expect("first alloc");
        // Second allocation opens a 256-slot slab; third bumps contiguously.
        let b = state.alloc_dynamic(heap_key, host_heap, 8).expect("second alloc");
        assert_eq!(b, a + 4);
        let c = state.alloc_dynamic(heap_key, host_heap, 12).expect("third alloc");
        assert_eq!(c, b + 8);
        // Before trimming, the next external allocation starts past the 256-slot slab.
        let outside = host_heap.dynamic(1).expect("outside slab");
        assert_eq!(outside, b + 256);
        host_heap.release(outside, 1);
        // Trimming returns the unused tail (256 - 20 = 236 slots) immediately,
        // leaving `total - 24` contiguous free slots past `c + 12`.
        let total = host_heap.dynamic_usage().1;
        state.trim_dynamic_slab();
        let all_rest = host_heap.dynamic(total - 24).expect("reclaimed slab tail");
        assert_eq!(all_rest, c + 12);
        host_heap.release(all_rest, total - 24);
        // Final release frees the remaining 24 used slots cleanly.
        state.tables_done();
        let whole = host_heap.dynamic(total).expect("all dynamic slots reclaimed");
        host_heap.release(whole, total);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || -> usize {
            view_shards()
                .iter()
                .map(|s| s.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count())
                .sum()
        };
        let shapes = || -> usize {
            let len = SHAPES_LEN.load(std::sync::atomic::Ordering::Acquire) as usize;
            (0..len)
                .filter_map(shape_get)
                .filter(|s| s.1 == resource)
                .count()
        };
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[test]
    fn sharded_views_counter_forget_and_view_alive() {
        let null = std::ptr::null();
        let slots = [0u64; 16];
        let at = |k: usize| slots.as_ptr() as u64 + 32 * k as u64;
        // Pick two distinct resource addresses that hash to different shards.
        let main_res = 0x8811_0040usize;
        let mut counter_res = 0x9922_0080usize;
        while resource_shard(counter_res) == resource_shard(main_res) {
            counter_res += 0x100;
        }
        create_uav(null, main_res as This, counter_res as This, std::ptr::null(), at(0));
        let [tag, i, generation] = unsafe { *(at(0) as *const [u32; 3]) };
        assert_eq!(tag, VIEW_TAG);
        assert!(view_alive(i, generation));
        assert_eq!(view(at(0)), Some(View::Unordered(main_res, counter_res, None)));

        // Releasing the counter resource must invalidate the UAV living in `main_res`'s shard.
        forget(counter_res);
        assert!(!view_alive(i, generation));
        assert_eq!(view(at(0)), None);

        // Inline CBV and placed shapes across the `SHAPE_CHUNK` boundary stay lock-free and live.
        create_cbv(null, &[0x2000, 1, 512, 0], at(1));
        let [_, ci, cgen] = unsafe { *(at(1) as *const [u32; 3]) };
        assert!(view_alive(ci, cgen));

        if inline() {
            let mut resource: [u32; 14] = std::array::from_fn(|k| 0x4c40_0000 + k as u32);
            let mut desc: [u32; 16] = std::array::from_fn(|k| 0x6b60_0000 + k as u32);
            let addr = 0x1_2345_0000u64;
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            // Insert > SHAPE_CHUNK (1024) distinct shapes to exercise multi-chunk allocation.
            for k in 0..1040u32 {
                resource[13] = 0x9000_0000 + k;
                create_placed_srv(null, &resource, &desc, at(2));
                let [_, pi, pgen] = unsafe { *(at(2) as *const [u32; 3]) };
                assert!(view_alive(pi, pgen));
                assert_eq!(view(at(2)), Some(View::Placed(false, resource, desc)));
            }
        }
    }

    #[test]
    fn copy_multi_range_zero_alloc_handles_null_sizes_and_splits() {
        let null = std::ptr::null();
        let heap = vec![0u64; 8 * 4]; // 8 x 32-byte slots
        let at = |k: usize| heap.as_ptr() as u64 + 32 * k as u64;
        for k in 0..4u64 {
            let addr = 0x2_0000_0000 + k * 0x100;
            create_cbv(null, &[addr as u32, (addr >> 32) as u32, 256, 0], at(k as usize));
        }
        // Scatter 3 slots (with a zero-length dst range in between) using null src_sizes (1 each).
        let src_starts = [at(0), at(2), at(3)];
        let dst_starts = [at(4), at(7), at(5)];
        let dst_sizes = [1u32, 0, 2];
        copy(
            null,
            3,
            dst_starts.as_ptr(),
            dst_sizes.as_ptr(),
            3,
            src_starts.as_ptr(),
            std::ptr::null(),
            0,
        );
        assert_eq!(view(at(4)), view(at(0)));
        assert_eq!(view(at(5)), view(at(2)));
        assert_eq!(view(at(6)), view(at(3)));
        assert_eq!(view(at(7)), None);
    }
}
