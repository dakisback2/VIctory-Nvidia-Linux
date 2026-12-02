//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        LIVE_TICKETS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Inline metadata stored beside each `Weak<Ticket>` so read-only scans skip
/// `Weak::upgrade()` atomic traffic and avoid taking `TICKETS.write()` when no
/// live ticket matches a remap or resource release.
struct TicketEntry {
    owner: usize,
    at: usize,
    end: usize,
    weak: Weak<Ticket>,
}

static TICKETS: RwLock<Vec<TicketEntry>> = RwLock::new(Vec::new());
static LIVE_TICKETS: AtomicUsize = AtomicUsize::new(0);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    // Increment before locking `TICKETS` so concurrent `invalidate()` calls
    // never observe `0` across the `0 -> 1` transition once `ticket` is queued.
    LIVE_TICKETS.fetch_add(1, Ordering::AcqRel);
    let mut tickets = TICKETS.write().unwrap_or_else(|e| e.into_inner());
    if tickets.len() >= 64 {
        tickets.retain(|entry| entry.weak.strong_count() != 0);
    }
    tickets.push(TicketEntry {
        owner,
        at,
        end,
        weak: Arc::downgrade(&ticket),
    });
    ticket
}

fn invalidate(matches: impl Fn(usize, usize, usize) -> bool) {
    if LIVE_TICKETS.load(Ordering::Acquire) == 0 {
        return;
    }
    let any_match = {
        let tickets = TICKETS.read().unwrap_or_else(|e| e.into_inner());
        tickets
            .iter()
            .any(|e| matches(e.owner, e.at, e.end) && e.weak.strong_count() > 0)
    };
    if !any_match {
        return;
    }
    TICKETS.write().unwrap_or_else(|e| e.into_inner()).retain(|entry| {
        let Some(ticket) = entry.weak.upgrade() else { return false };
        if matches(entry.owner, entry.at, entry.end) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|o, _, _| o == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|_, a, _| a == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|_, a, e| at < e && a < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: Arc<victory_formats::texture::Layout>,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (at_ptr, desc) = crate::resource::texture_memory(resource)?;
        let (layout, size) = match crate::texture::cached_single_plane_layout(&desc) {
            Some((layout, size)) => (layout, size as usize),
            None => {
                let (layout, _, size) = crate::resource::title_texture(resource)?;
                let layout = crate::texture::remember_single_plane_layout(&desc, layout, size as u64);
                (layout, size)
            }
        };
        // Reject unaddressable/XOR-mode layouts before recording a GPU copy
        // and allocating a readback buffer that `land()` could never tile.
        if !layout.addressable() {
            return None;
        }
        let at = at_ptr as usize;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// Pooled persistently-mapped D3D12 readback buffer, returned to `SPARE` when
/// [`Back`] drops (after the command list that recorded the copy has finished
/// and reset).
struct Readback {
    buffer: ID3D12Resource,
    data: *mut u8,
    size: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded, `Readback` has a single owner, and
// `data` is a persistent readback mapping valid for `buffer`'s lifetime and only
// read (never mutated through `&Back`) after GPU completion.
unsafe impl Send for Readback {}
// SAFETY: as above; `land` only reads through `data` after the GPU copy completes.
unsafe impl Sync for Readback {}

static SPARE: Mutex<Vec<Readback>> = Mutex::new(Vec::new());
const SPARE_MAX_BYTES: u64 = 32 << 20;

fn take_readback(host: &crate::host::Host, needed: u64) -> Option<Readback> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, r)| r.size >= needed)
            .min_by_key(|(_, r)| r.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    let size = needed.max(64 << 10).next_power_of_two();
    let buffer = host.read_back_buffer(size)?;
    let mut data = std::ptr::null_mut();
    // SAFETY: newly created D3D12 READBACK buffer of `size` bytes; persistently
    // mapped for CPU reads after GPU fence completion.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return None;
        }
    }
    Some(Readback { buffer, data: data.cast::<u8>(), size })
}

fn give_readback(rb: Readback) {
    let mut evicted = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(rb);
        let mut total: u64 = spare.iter().map(|r| r.size).sum();
        if total > SPARE_MAX_BYTES {
            // Keep larger reusable buffers hot; evict smallest first and drop
            // outside the `SPARE` lock.
            spare.sort_by_key(|r| std::cmp::Reverse(r.size));
            while total > SPARE_MAX_BYTES {
                let Some(gone) = spare.pop() else { break };
                total -= gone.size;
                evicted.push(gone);
            }
        }
    }
    drop(evicted);
}

type FootprintKey = (i32, u64, u32, u16, u16, i32);

struct CachedFootprints {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    total: u64,
}

static FOOTPRINTS: RwLock<Option<HashMap<FootprintKey, Arc<CachedFootprints>>>> = RwLock::new(None);

fn cached_footprints(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<Arc<CachedFootprints>> {
    let key: FootprintKey = (
        desc.Dimension.0,
        desc.Width,
        desc.Height,
        desc.DepthOrArraySize,
        desc.MipLevels,
        desc.Format.0,
    );
    {
        let map = FOOTPRINTS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(fp) = map.as_ref().and_then(|m| m.get(&key)) {
            return Some(fp.clone());
        }
    }
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let entry = Arc::new(CachedFootprints { footprints, rows, mips, total });
    let mut map = FOOTPRINTS.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    Some(map.entry(key).or_insert(entry).clone())
}

/// Whether `fp` tiles every single byte of `[0, size)` in `layout` with zero
/// uncovered subresources, mip-tail gaps, or alignment padding slack.
fn fully_covered(layout: &victory_formats::texture::Layout, mips: u32, subresources: usize, size: usize) -> bool {
    let d = &layout.desc;
    if d.dimension == victory_formats::texture::Dimension::Tex3d
        || !layout.addressable()
        || size == 0
        || layout.size != size as u64
        || mips != layout.mips.len() as u32
        || subresources != layout.mips.len().saturating_mul(layout.slices as usize)
    {
        return false;
    }
    let elem = u64::from(d.element_bytes);
    let mut covered = 0u64;
    for m in &layout.mips {
        if m.pitch != m.width || m.rows != m.height || m.tail.is_some() {
            return false;
        }
        let Some(sub) = u64::from(m.width)
            .checked_mul(u64::from(m.height))
            .and_then(|v| v.checked_mul(u64::from(m.depth)))
            .and_then(|v| v.checked_mul(elem))
        else {
            return false;
        };
        covered = covered.saturating_add(sub);
    }
    covered.checked_mul(u64::from(layout.slices)) == Some(size as u64)
}

/// Worker cap for parallel macro-tile tiling of large (>= 12 MiB) 2D
/// readbacks; smaller textures always run inline inside `victory-formats`.
fn tile_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if crate::residency::limited_host_ram() {
            return 1;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        if cores >= 16 {
            4
        } else if cores >= 8 {
            2
        } else {
            1
        }
    })
}

fn with_tiled<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    const KEEP_MAX: usize = 16 << 20;
    const SHRINK_TO: usize = 4 << 20;
    thread_local! {
        static TILED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    TILED.with_borrow_mut(|tiled| {
        if tiled.len() < size {
            tiled.resize(size, 0);
        }
        let out = f(&mut tiled[..size]);
        if tiled.capacity() > KEEP_MAX {
            *tiled = Vec::with_capacity(SHRINK_TO);
        }
        out
    })
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    readback: Option<Readback>,
    fp: Arc<CachedFootprints>,
    layout: Arc<victory_formats::texture::Layout>,
    ticket: Arc<Ticket>,
    fully_covered: bool,
}

impl Drop for Back {
    fn drop(&mut self) {
        if let Some(rb) = self.readback.take() {
            give_readback(rb);
        }
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let fp = cached_footprints(host, &desc)?;
    let readback = take_readback(host, fp.total)?;
    for (i, footprint) in fp.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&readback.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    let size = target.ticket.end - target.ticket.at;
    let covered = fully_covered(&target.layout, fp.mips, fp.footprints.len(), size);
    Some(Back {
        readback: Some(readback),
        fp,
        layout: target.layout,
        ticket: target.ticket,
        fully_covered: covered,
    })
}

/// Returns the inclusive 4 KiB page range `[first, last)` covering `[at, at + size)`.
#[inline]
fn page_range(at: usize, size: usize) -> (usize, usize) {
    const PAGE: usize = 4096;
    if size == 0 {
        return (0, 0);
    }
    let first = at / PAGE;
    let last = at.saturating_add(size).div_ceil(PAGE);
    (first, last)
}

/// Notifies `watch::landed_beside` of a direct `views::beside` write covering
/// `[at, at + size)`, using a stack buffer for textures up to 512 KiB (all
/// default GTA 6 ocean readbacks).
fn notify_landed_beside(at: usize, size: usize) {
    let (first, last) = page_range(at, size);
    let count = last.saturating_sub(first);
    if count == 0 {
        return;
    }
    let spans = [(at, size)];
    if count <= 128 {
        let mut stack = [0usize; 128];
        for (i, slot) in stack[..count].iter_mut().enumerate() {
            *slot = first + i;
        }
        let _ = crate::watch::landed_beside(&stack[..count], &spans);
    } else {
        let pages: Vec<usize> = (first..last).collect();
        let _ = crate::watch::landed_beside(&pages, &spans);
    }
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    let Some(readback) = back.readback.as_ref() else {
        return;
    };
    let note_stale = || {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
    };
    if !back.ticket.valid.load(Ordering::Acquire) {
        note_stale();
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let max_threads = tile_threads();
    let wrote_beside = with_tiled(size, |tiled| -> Option<bool> {
        // Phase 1: snapshot uncovered title bytes only when the tiled
        // subresources do not bijectively overwrite all `size` bytes. Full-
        // coverage textures (100% of GTA 6's ocean readbacks) skip this lock
        // acquisition and title-RAM read entirely.
        if !back.fully_covered {
            if size > 0 && crate::watch::has_demand_in(at, size) {
                crate::watch::pull_demand_range(at, size);
            }
            let _mapping = crate::watch::title_memory_reading();
            let _ticket_guard = TICKETS.read().unwrap_or_else(|e| e.into_inner());
            if !back.ticket.valid.load(Ordering::Acquire) {
                note_stale();
                return None;
            }
            if !crate::host::read_into(at as *const u8, tiled) {
                return None;
            }
        }
        // Phase 2: tile from the persistently-mapped readback buffer outside all locks.
        for (i, (footprint, &rows)) in back.fp.footprints.iter().zip(&back.fp.rows).enumerate() {
            let (mip, slice) = (i as u32 % back.fp.mips, i as u32 / back.fp.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: persistently mapped readback buffer written by the completed list.
            let linear = unsafe { std::slice::from_raw_parts(readback.data.add(footprint.Offset as usize), len) };
            if let Err(e) = back.layout.tile_parallel(
                tiled,
                mip,
                slice,
                linear,
                pitch,
                pitch * rows as usize,
                max_threads,
            ) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
                return None;
            }
        }
        // Phase 3: re-verify ticket validity under both locks before writing back.
        // Materialize any Stage C demand blocks outside `MAPPING.read()`, then
        // prefer direct `views::beside` copy for physical-page views (zero
        // `VirtualProtect`, zero `ReadProcessMemory`, zero `GUARDS` lock).
        if size > 0 && crate::watch::has_demand_in(at, size) {
            crate::watch::pull_demand_range(at, size);
        }
        let mut beside = false;
        {
            let _mapping = crate::watch::title_memory_reading();
            let _ticket_guard = TICKETS.read().unwrap_or_else(|e| e.into_inner());
            if !back.ticket.valid.load(Ordering::Acquire) {
                note_stale();
                return None;
            }
            if size > 0
                && !crate::watch::has_demand_in(at, size)
                && let Some((beside_addr, _whole)) = crate::views::beside(at, size)
            {
                // SAFETY: `[beside_addr, beside_addr + size)` is a committed
                // writable whole-section view kept mapped by `_whole`; `tiled`
                // is a thread-local buffer of `size` readable bytes disjoint
                // from the physical-page section view.
                unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), beside_addr as *mut u8, size) };
                beside = true;
            } else {
                crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
            }
        }
        Some(beside)
    });
    let Some(wrote_beside) = wrote_beside else {
        return;
    };
    if wrote_beside {
        notify_landed_beside(at, size);
    }
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
}

/// Lands a batch of texture readbacks in chronological order before the title
/// is told of their completion: non-overlapping targets run in parallel on the
/// landing pool, and earlier full-texture readbacks superseded by a later valid
/// readback of the exact same texture allocation are skipped.
pub(crate) fn land_batch(backs: &[&Back]) {
    if backs.is_empty() {
        return;
    }
    if backs.len() == 1 {
        land(backs[0]);
        return;
    }
    // Group overlapping title ranges together so same-region writes stay in
    // chronological order while disjoint textures tile in parallel.
    let mut groups: Vec<(usize, usize, Vec<&Back>)> = Vec::with_capacity(backs.len());
    for &back in backs {
        let (at, end) = back.range();
        let mut target: Option<usize> = None;
        let mut i = 0;
        while i < groups.len() {
            if groups[i].0 < end && at < groups[i].1 {
                if let Some(first) = target {
                    let (ga, ge, mut items) = groups.remove(i);
                    groups[first].0 = groups[first].0.min(ga);
                    groups[first].1 = groups[first].1.max(ge);
                    groups[first].2.append(&mut items);
                    continue;
                } else {
                    groups[i].0 = groups[i].0.min(at);
                    groups[i].1 = groups[i].1.max(end);
                    target = Some(i);
                }
            }
            i += 1;
        }
        match target {
            Some(idx) => groups[idx].2.push(back),
            None => groups.push((at, end, vec![back])),
        }
    }
    // Within each group, drop earlier readbacks completely overwritten by a
    // later still-valid readback of the exact same texture and byte range.
    let work: Vec<Vec<&Back>> = groups
        .into_iter()
        .map(|(_, _, mut items)| {
            if items.len() > 1 {
                let mut seen: Vec<(usize, usize, usize)> = Vec::new();
                let mut keep = vec![true; items.len()];
                for (i, back) in items.iter().enumerate().rev() {
                    let key = (back.ticket.owner, back.ticket.at, back.ticket.end);
                    if seen.contains(&key) {
                        keep[i] = false;
                    } else if back.readback.is_some() && back.ticket.valid.load(Ordering::Acquire) {
                        seen.push(key);
                    }
                }
                let mut idx = 0;
                items.retain(|_| {
                    let k = keep[idx];
                    idx += 1;
                    k
                });
            }
            items
        })
        .filter(|items| !items.is_empty())
        .collect();
    if work.len() <= 1 || !crate::land::on() {
        for group in &work {
            for &back in group {
                land(back);
            }
        }
        return;
    }
    crate::land::each(work.len(), &|g| {
        for &back in &work[g] {
            land(back);
        }
    });
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        let fresh = track(94, 0x2000, 0x3000);
        assert!(fresh.valid.load(Ordering::Acquire));
        // Non-matching invalidations take the read-only fast path without
        // disturbing live tickets.
        released(999);
        replaced(0x9000);
        remapped(0x5000, 0x1000);
        assert!(fresh.valid.load(Ordering::Acquire));
    }

    #[test]
    fn fully_covered_bijectively_overwrites_every_ocean_readback_byte() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        // All 4 default GTA 6 water readback shapes (256x256 R32F, 256x256 R32G32F,
        // 64x64 R16G16B16A16F, 128x128 R16G16F) with 64KB Thin D swizzle.
        for (w, h, elem, swizzle) in [
            (256, 256, 4, Swizzle::SW_64KB_D),
            (256, 256, 8, Swizzle::SW_64KB_D),
            (64, 64, 8, Swizzle::SW_4KB_D),
            (128, 128, 4, Swizzle::SW_64KB_D),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips: 1,
                element_bytes: elem,
                block: 1,
                samples: 1,
                swizzle,
            })
            .expect("valid water layout");
            let size = layout.size as usize;
            assert!(
                fully_covered(&layout, 1, 1, size),
                "expected full coverage for {w}x{h} elem={elem} swizzle={swizzle:?}"
            );
            // Extra alignment slack or missing subresources must disable the shortcut.
            assert!(!fully_covered(&layout, 1, 1, size + 4096));
            assert!(!fully_covered(&layout, 1, 0, size));
            // Prove every single byte of `tiled` is overwritten regardless of initial fill.
            let pitch = (w * elem) as usize;
            let linear: Vec<u8> = (0..pitch * h as usize).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let mut from_aa = vec![0xAAu8; size];
            let mut from_55 = vec![0x55u8; size];
            layout.tile_parallel(&mut from_aa, 0, 0, &linear, pitch, linear.len(), 4).unwrap();
            layout.tile_parallel(&mut from_55, 0, 0, &linear, pitch, linear.len(), 4).unwrap();
            assert_eq!(from_aa, from_55, "untouched byte leaked for {w}x{h} elem={elem}");
        }
    }

    #[test]
    fn page_range_covers_aligned_and_unaligned_readback_spans() {
        assert_eq!(page_range(0x10000, 0), (0, 0));
        assert_eq!(page_range(0x10000, 1), (0x10, 0x11));
        assert_eq!(page_range(0x10000, 4096), (0x10, 0x11));
        assert_eq!(page_range(0x10000, 4097), (0x10, 0x12));
        assert_eq!(page_range(0x10fff, 2), (0x10, 0x12));
        // 512 KiB ocean texture = 128 pages (fits stack path cleanly).
        assert_eq!(page_range(0x1_0000_0000, 512 << 10), (0x10_0000, 0x10_0080));
        // 1 MiB texture = 256 pages (heap fallback).
        assert_eq!(page_range(0x1_0000_0000, 1 << 20), (0x10_0000, 0x10_0100));
    }
}
