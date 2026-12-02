//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 192 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 128);

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; default on in non-test).
pub(crate) fn on() -> bool {
    crate::config::get().upload_ahead
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// What to do when it has run; `None`: it has.
    then: Mutex<Option<Vec<Box<dyn FnOnce() + Send>>>>,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f();
            }
        }
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

/// Jobs awaiting CPU read/hash/detile by the parallel detile workers.
static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Jobs already detiled into their staging buffers, awaiting coalesced GPU
/// submission on the single dedicated COPY-queue submitter.
static READY: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Option<HashMap<u64, Arc<Job>>>> = Mutex::new(None);
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Relaxed) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way
            .as_ref()
            .and_then(|m| m.get(&copy.serial))
            .cloned()
            .map(Taken::Known);
    }
    let most = if crate::residency::limited_host_ram() { 32 << 20 } else { MOST };
    // Mip-grown host copies (`copy.grown`) are freshly allocated in `COMMON`
    // state with no prior list references, so offloading them here avoids
    // stalling `victory-thin` workers; `finish()` triggers `levels_changed_after`
    // once the GPU copy has completed.
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !crate::pool::fresh(&copy.texture)
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return turned_down();
    }
    if copy.ahead.compare_exchange(NONE, PENDING, Relaxed, Relaxed).is_err() {
        return turned_down();
    }
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|s| {
        s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(LISTED, Relaxed);
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let job = Arc::new(Job { staging, copy, asked: std::time::Instant::now(), then: Mutex::new(Some(Vec::new())) });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        let map = way.get_or_insert_with(HashMap::new);
        map.insert(job.copy.serial, job.clone());
        IN_FLIGHT.store(map.len(), std::sync::atomic::Ordering::Release);
    }
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into `FLIPS`).
/// Returns how many jobs were waited for.
pub(crate) fn drain() -> usize {
    if IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return 0;
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.as_ref().map_or(0, HashMap::len);
    let started = std::time::Instant::now();
    while way.as_ref().is_some_and(|m| !m.is_empty()) && started.elapsed().as_millis() < 2000 {
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    waiting
}

fn take_matching<T>(deque: &mut VecDeque<T>, pred: impl Fn(&T) -> bool) -> Option<T> {
    let pos = deque.iter().position(pred)?;
    deque.remove(pos)
}

fn promote_matching<T>(deque: &mut VecDeque<T>, pred: impl Fn(&T) -> bool) -> bool {
    let Some(pos) = deque.iter().position(pred) else {
        return false;
    };
    if pos > 0
        && let Some(item) = deque.remove(pos)
    {
        deque.push_front(item);
    }
    true
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, std::sync::atomic::Ordering::Acquire) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let serial = copy.serial;
    // Rescue `copy` ahead of speculative bindless textures instead of blocking
    // this recording worker behind a deep queue: if still queued for detiling,
    // detile it inline and push to the front of `READY`; otherwise if already
    // detiled in `READY`, promote it to the front for the next copy batch.
    let queued_job = {
        let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        take_matching(&mut queue, |j| j.copy.serial == serial)
    };
    if let Some(job) = queued_job {
        job.staging.refresh();
        let mut ready = READY.0.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = ready.is_empty();
        ready.push_front(job);
        if was_empty {
            READY.1.notify_one();
        }
    } else {
        let mut ready = READY.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = promote_matching(&mut ready, |j| j.copy.serial == serial);
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.as_ref().is_some_and(|m| m.contains_key(&serial)) && started.elapsed().as_millis() < 1000 {
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

fn detile_worker_count() -> usize {
    if crate::residency::limited_host_ram() {
        return 2;
    }
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    if cores >= 24 {
        8
    } else if cores >= 8 {
        4
    } else {
        2
    }
}

/// The copy queue, its single coalescing submitter, and parallel CPU detile
/// workers, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            // Keep strictly one GPU copy-queue flight at a time so `ahead`
            // coalesces bursts into larger batches and never floods the DMA
            // engine behind `relay`'s readback fetches, while parallel CPU
            // workers overlap reading/hashing/detiling with the in-flight copy.
            let submitter = Submitter::new(&host.device, queue.clone()).ok()?;
            std::thread::Builder::new()
                .name("uploads ahead submit".into())
                .spawn(move || submitter.work())
                .ok()?;
            for n in 0..detile_worker_count() {
                std::thread::Builder::new()
                    .name(format!("uploads ahead detile {n}"))
                    .spawn(detile_work)
                    .ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

fn parse_title_ccd_mask(raw: Option<&str>) -> Option<usize> {
    let raw = raw?.trim();
    let hex = if raw.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("mask:")) {
        let rest = &raw[5..];
        rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).unwrap_or(rest)
    } else {
        raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))?
    };
    usize::from_str_radix(hex, 16).ok().filter(|&m| m != 0)
}

#[inline]
fn background_ccd_mask(process_mask: usize, guest_mask: Option<usize>) -> Option<usize> {
    let bg = process_mask & !guest_mask?;
    (bg != 0).then_some(bg)
}

/// Pins the calling background worker thread off the title's guest CCD mask
/// when `VICTORY_TITLE_AFFINITY=mask:<hex>` is active (e.g. default `1ccd` on
/// multi-CCD CPUs), keeping heavy texture detile/VAES and PSO compile streams
/// off CCD0's L3 cache and SMT cores. Safe no-op when unmasked or if no host
/// CPU lies outside the guest mask.
pub(crate) fn pin_off_title_ccd() {
    static BG_MASK: OnceLock<Option<usize>> = OnceLock::new();
    let Some(mask) = *BG_MASK.get_or_init(|| {
        let guest = parse_title_ccd_mask(std::env::var("VICTORY_TITLE_AFFINITY").ok().as_deref())?;
        let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
        // SAFETY: plain Win32 query on our own process handle.
        let ok = unsafe {
            windows_sys::Win32::System::Threading::GetProcessAffinityMask(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                &mut proc_mask,
                &mut sys_mask,
            )
        };
        if ok != 0 { background_ccd_mask(proc_mask, Some(guest)) } else { None }
    }) else {
        return;
    };
    // SAFETY: `mask` is a non-zero subset of our current process affinity mask.
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadAffinityMask(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            mask,
        );
    }
}

fn detile_work() {
    pin_off_title_ccd();
    loop {
        let job = {
            let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = queue.pop_front() {
                    break job;
                }
                queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        job.staging.refresh();
        let mut ready = READY.0.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = ready.is_empty();
        ready.push_back(job);
        if was_empty {
            READY.1.notify_one();
        }
    }
}

struct CopySlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    cmd: ID3D12CommandList,
}

struct Submitter {
    queue: ID3D12CommandQueue,
    slots: [CopySlot; 2],
    fence: ID3D12Fence,
    event: HANDLE,
}

// SAFETY: a submitter's allocators, lists, fence and event are its thread's own;
// the command queue is free-threaded.
unsafe impl Send for Submitter {}

impl Drop for Submitter {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: event handle owned exclusively by this `Submitter`.
            let _ = unsafe { CloseHandle(self.event) };
        }
    }
}

impl Submitter {
    fn new_slot(device: &ID3D12Device) -> windows::core::Result<CopySlot> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let cmd: ID3D12CommandList = list.cast()?;
            Ok(CopySlot { allocator, list, cmd })
        }
    }

    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Submitter> {
        let slots = [Self::new_slot(device)?, Self::new_slot(device)?];
        // SAFETY: plain object creation.
        unsafe {
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Submitter { queue, slots, fence, event })
        }
    }

    fn work(self) {
        pin_off_title_ccd();
        let mut value = 0u64;
        let mut in_flight: Option<(u64, usize, Vec<Arc<Job>>)> = None;
        let mut spare_jobs = Vec::with_capacity(BATCH.1);
        let pop_batch = |ready: &mut VecDeque<Arc<Job>>, out: &mut Vec<Arc<Job>>| {
            out.clear();
            let mut bytes = 0u64;
            while (out.is_empty() || (bytes < BATCH.0 && out.len() < BATCH.1))
                && let Some(job) = ready.pop_front()
            {
                bytes += job.staging.read as u64;
                out.push(job);
            }
        };
        loop {
            if let Some((prev_val, prev_slot, mut prev_jobs)) = in_flight.take() {
                // Opportunistically record the next batch into the idle slot
                // while `prev_slot` executes on the GPU copy queue, keeping
                // strictly at most 1 GPU copy submission in flight while
                // overlapping both recording and `finish()` with DMA.
                {
                    let mut ready = READY.0.lock().unwrap_or_else(|e| e.into_inner());
                    if !ready.is_empty() {
                        pop_batch(&mut ready, &mut spare_jobs);
                    }
                }
                if !spare_jobs.is_empty() {
                    let next_slot = 1 - prev_slot;
                    let recorded = self.record_slot(next_slot, &spare_jobs);
                    if let Err(e) = self.wait_fence(prev_val) {
                        tracing::warn!(error = %e, "uploads ahead fence wait failed");
                    }
                    match recorded.and_then(|()| {
                        value += 1;
                        self.submit_slot(next_slot, value)
                    }) {
                        Ok(()) => {
                            let next_jobs = std::mem::take(&mut spare_jobs);
                            in_flight = Some((value, next_slot, next_jobs));
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "uploads ahead did not run");
                            finish(&mut spare_jobs);
                        }
                    }
                    finish(&mut prev_jobs);
                    if spare_jobs.capacity() == 0 {
                        spare_jobs = prev_jobs;
                    }
                } else {
                    if let Err(e) = self.wait_fence(prev_val) {
                        tracing::warn!(error = %e, "uploads ahead fence wait failed");
                    }
                    finish(&mut prev_jobs);
                    spare_jobs = prev_jobs;
                }
                continue;
            }
            {
                let mut ready = READY.0.lock().unwrap_or_else(|e| e.into_inner());
                while ready.is_empty() {
                    ready = READY.1.wait(ready).unwrap_or_else(|e| e.into_inner());
                }
                pop_batch(&mut ready, &mut spare_jobs);
            }
            let slot = 0;
            value += 1;
            match self.record_slot(slot, &spare_jobs).and_then(|()| self.submit_slot(slot, value)) {
                Ok(()) => {
                    let jobs = std::mem::take(&mut spare_jobs);
                    in_flight = Some((value, slot, jobs));
                }
                Err(e) => {
                    tracing::warn!(error = %e, "uploads ahead did not run");
                    finish(&mut spare_jobs);
                }
            }
        }
    }

    fn record_slot(&self, slot: usize, jobs: &[Arc<Job>]) -> windows::core::Result<()> {
        let s = &self.slots[slot];
        // SAFETY: `slot` is guaranteed idle (its prior fence has already completed);
        // `jobs` keep every staging buffer and host texture alive until after `wait_fence`.
        unsafe {
            s.allocator.Reset()?;
            s.list.Reset(&s.allocator, None)?;
            for job in jobs {
                job.record(&s.list);
            }
            s.list.Close()?;
        }
        Ok(())
    }

    fn submit_slot(&self, slot: usize, value: u64) -> windows::core::Result<()> {
        let s = &self.slots[slot];
        // SAFETY: `s.cmd` is closed and valid until `self.fence` reaches `value`.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(s.cmd.clone())]);
            self.queue.Signal(&self.fence, value)?;
        }
        Ok(())
    }

    fn wait_fence(&self, value: u64) -> windows::core::Result<()> {
        // SAFETY: `self.fence` and `self.event` are owned by this `Submitter`.
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.fp.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies have run.
fn finish(jobs: &mut Vec<Arc<Job>>) {
    let mut batch_bytes = 0u64;
    let mut batch_us = 0u64;
    let mut batch_max_us = 0u64;
    for job in jobs.iter() {
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        job.staging.note_held();
        job.copy.ahead.store(DONE, std::sync::atomic::Ordering::Release);
        if job.staging.first == job.staging.level0 && job.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(job.staging.memory as u64);
        }
        batch_bytes += job.staging.read as u64;
        let us = job.asked.elapsed().as_micros() as u64;
        batch_us += us;
        batch_max_us = batch_max_us.max(us);
    }
    BYTES.fetch_sub(batch_bytes, Relaxed);
    let count = jobs.len() as u64;
    let prev = STATS[0].fetch_add(count, Relaxed);
    let n = prev + count;
    let bytes = STATS[1].fetch_add(batch_bytes, Relaxed) + batch_bytes;
    let all = STATS[2].fetch_add(batch_us, Relaxed) + batch_us;
    let most = STATS[3].fetch_max(batch_max_us, Relaxed).max(batch_max_us);
    if prev == 0 || prev / 5000 < n / 5000 {
        tracing::info!(
            "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
            bytes >> 20,
            all as f64 / n as f64 / 1e3,
            most as f64 / 1e3,
            STATS[4].load(Relaxed),
            STATS[5].load(Relaxed)
        );
    }
    for job in jobs.iter() {
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f();
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their `FLIPS` entries so `drain()` observes every flip ready to apply.
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = way.as_mut() {
            for job in jobs.iter() {
                map.remove(&job.copy.serial);
            }
            IN_FLIGHT.store(map.len(), std::sync::atomic::Ordering::Release);
        } else {
            IN_FLIGHT.store(0, std::sync::atomic::Ordering::Release);
        }
        LANDED.notify_all();
    }
    // Drop `Arc<Job>` (and its staging buffer) outside all locks before flipping.
    jobs.clear();
    crate::descriptor::host::flip_now();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource)
        .is_some_and(|copy| copy.ahead.load(std::sync::atomic::Ordering::Acquire) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn drain_waits_until_then_callbacks_have_run() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        send(&job);
        assert!(drain() >= 1);
        assert!(ran.load(std::sync::atomic::Ordering::Acquire), "job.then callback must run before drain() returns");
        assert_eq!(drain(), 0);
    }

    #[test]
    fn title_ccd_mask_parsing_and_complement_match_affinity_modes() {
        assert_eq!(parse_title_ccd_mask(Some("mask:0x3f00003f")), Some(0x3f00_003f));
        assert_eq!(parse_title_ccd_mask(Some("MASK:3f00003f")), Some(0x3f00_003f));
        assert_eq!(parse_title_ccd_mask(Some(" 0xfff000fff ")), Some(0xfff0_00fff));
        assert_eq!(parse_title_ccd_mask(Some("soft")), None);
        assert_eq!(parse_title_ccd_mask(Some("host")), None);
        assert_eq!(parse_title_ccd_mask(Some("mask:0")), None);
        assert_eq!(parse_title_ccd_mask(None), None);
        let all_48t: usize = (1usize << 48) - 1;
        assert_eq!(
            background_ccd_mask(all_48t, Some(0x3f00_003f)),
            Some(all_48t & !0x3f00_003f)
        );
        assert_eq!(background_ccd_mask(0x3f00_003f, Some(0x3f00_003f)), None);
        assert_eq!(background_ccd_mask(all_48t, None), None);
    }

    #[test]
    fn listed_priority_rescue_and_front_promotion_preserve_order() {
        let mut q: VecDeque<u64> = VecDeque::from([10, 20, 30, 40]);
        assert_eq!(take_matching(&mut q, |&x| x == 30), Some(30));
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![10, 20, 40]);
        assert_eq!(take_matching(&mut q, |&x| x == 99), None);
        assert!(promote_matching(&mut q, |&x| x == 40));
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![40, 10, 20]);
        assert!(promote_matching(&mut q, |&x| x == 40));
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![40, 10, 20]);
        assert!(!promote_matching(&mut q, |&x| x == 99));
    }
}
