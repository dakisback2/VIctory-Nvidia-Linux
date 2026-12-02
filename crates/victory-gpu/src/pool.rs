//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a small-texture pool block (`<= TEX_SMALL_MAX`).
/// 4 MiB keeps small permanent UI/material/LUT textures packed densely while
/// isolating them from streaming world textures.
const TEX_BLOCK: u64 = 4 << 20;
/// Largest texture placed in the 4 MiB small-texture pool; larger textures up
/// to [`TEX_LARGE_BLOCK`] use the 16 MiB large-texture pool so permanent small
/// textures never pin draining multi-megabyte streaming blocks.
const TEX_SMALL_MAX: u64 = 256 << 10;
/// Bytes of a large-texture pool block (`TEX_SMALL_MAX < size <= TEX_LARGE_BLOCK`).
const TEX_LARGE_BLOCK: u64 = 16 << 20;
/// Bytes of a staging upload pool block (host RAM).
const STAGING_BLOCK: u64 = 16 << 20;
/// Bytes of a device-local buffer pool block for non-bindless `uav_buffer_local`
/// scratch allocations (`<= BUF_MAX_ITEM`), preventing thousands of 32–64 KiB
/// committed `DEFAULT` allocations from fragmenting/leaking vkd3d-proton slabs.
const BUF_BLOCK: u64 = 16 << 20;
/// Largest single `uav_buffer_local` allocation placed in [`BUFFERS`].
const BUF_MAX_ITEM: u64 = 2 << 20;
/// D3D12 placement alignment for buffers (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const BUF_ALIGN: u64 = 64 << 10;
/// Blocks with nothing in them that are kept under moderate pressure (small pool).
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 64 MiB of small blocks.
const SPARE_KEPT: usize = 16;
/// Empty large (16 MiB) blocks kept under moderate pressure / plenty of room (64 MiB).
const SPARE_LARGE: usize = 1;
const SPARE_LARGE_KEPT: usize = 4;
/// Empty 16 MiB local-buffer blocks kept under moderate pressure / plenty of room.
const BUF_SPARE: usize = 0;
const BUF_SPARE_KEPT: usize = 1;
/// The same of blocks of staging buffers, which are the PC's memory (64 MiB).
const STAGING_KEPT: usize = 4;
/// How many empty small / large texture and local-buffer blocks are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
static SPARES_LARGE: AtomicUsize = AtomicUsize::new(SPARE_LARGE);
static SPARES_BUF: AtomicUsize = AtomicUsize::new(BUF_SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 74 % ([`crate::host::keep_freed`]), [`SPARE`] below
/// 82 %, and 0 at or above 82 %. Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    let large_limit = if limit == 0 {
        0
    } else if limit >= SPARE_KEPT {
        SPARE_LARGE_KEPT
    } else {
        SPARE_LARGE
    };
    let buf_limit = if limit == 0 {
        0
    } else if limit >= SPARE_KEPT {
        BUF_SPARE_KEPT
    } else {
        BUF_SPARE
    };
    SPARES.store(limit, Ordering::Relaxed);
    SPARES_LARGE.store(large_limit, Ordering::Relaxed);
    SPARES_BUF.store(buf_limit, Ordering::Relaxed);
    // Trim host-side cached local UAV, send VRAM-stage, and send BAR pools
    // outside any pool mutex BEFORE reclaiming `BUFFERS`, so excess buffers
    // return to `BUFFERS` and empty 16 MiB heaps release cleanly under VRAM pressure.
    let (local_uav_cap, send_stage_cap, send_bar_cap) = if limit == 0 {
        (0u64, 0u64, 0u64)
    } else if limit >= SPARE_KEPT {
        (128 << 20, 256 << 20, 384 << 20)
    } else {
        (32 << 20, 192 << 20, 192 << 20)
    };
    crate::host::trim_spare_local_uavs_to(local_uav_cap);
    crate::host::trim_vram_stages_to(send_stage_cap);
    crate::host::trim_bar_spare_to(send_bar_cap);
    let tick = now();
    // Collect freed heaps/buffers under the pool lock and retire/drop them
    // outside the lock so reclamation never stalls concurrent allocations or
    // destroys an `ID3D12Heap` while submissions are still in flight.
    let freed_small = TEXTURES
        .try_lock()
        .map_or_else(|_| Vec::new(), |mut pool| pool.reclaim(tick, limit, true));
    let freed_large = TEXTURES_LARGE
        .try_lock()
        .map_or_else(|_| Vec::new(), |mut pool| pool.reclaim(tick, large_limit, true));
    let freed_buf = BUFFERS
        .try_lock()
        .map_or_else(|_| Vec::new(), |mut pool| pool.reclaim(tick, buf_limit, true));
    let freed_staging = STAGING.try_lock().map_or_else(
        |_| Vec::new(),
        |mut pool| {
            let staging_limit = if crate::residency::critical_commit() {
                0
            } else if pressure {
                1
            } else {
                limit
            };
            pool.reclaim(tick, staging_limit, true)
        },
    );
    if !freed_small.is_empty() {
        crate::host::retire(freed_small);
    }
    if !freed_large.is_empty() {
        crate::host::retire(freed_large);
    }
    if !freed_buf.is_empty() {
        crate::host::retire(freed_buf);
    }
    drop(freed_staging);
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if budget > 0 && u128::from(used) * 100 >= u128::from(budget) * 82 => 0,
        Some([budget, used, ..]) if keep && budget > 0 && u128::from(used) * 100 < u128::from(budget) * 74 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. Every retired texture
/// already waits for GPU completion + `landed_lag` + `bury_lag` before its
/// `Reclaim::release` drops the piece, so 500 ms provides an ample safety
/// margin without delaying 16 MiB heap reclamation across multi-second sweeps.
const REST: u64 = 500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch, plus
/// the total free bytes for fullest-block-first packing.
struct Ranges {
    ranges: BTreeMap<u64, u64>,
    bytes: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges { ranges: BTreeMap::from([(0, size)]), bytes: size }
    }

    fn fits(&self, len: u64, align: u64) -> bool {
        self.bytes >= len
            && self.ranges.iter().any(|(&start, &size)| {
                let at = start.next_multiple_of(align);
                at + len <= start + size
            })
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.ranges.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.ranges.remove(&start);
        if at > start {
            self.ranges.insert(start, at - start);
        }
        if at + len < start + size {
            self.ranges.insert(at + len, start + size - at - len);
        }
        self.bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        let added = len;
        if let Some((&before, &size)) = self.ranges.range(..start).next_back()
            && before + size == start
        {
            self.ranges.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.ranges.remove(&(start + len)) {
            len += size;
        }
        self.ranges.insert(start, len);
        self.bytes += added;
    }

    fn whole(&self, size: u64) -> bool {
        self.bytes == size && self.ranges.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// Size in bytes of each block in this pool.
    block_size: u64,
    retry_growth_at: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize, block_size: u64) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, block_size, retry_growth_at: 0 }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    /// Returns retired empty blocks separately so callers drop them outside
    /// the pool mutex.
    fn take_with_retired(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        make: impl FnMut() -> Option<B>,
    ) -> (Option<(Piece, B, bool)>, Vec<B>) {
        self.take_ripe_with_retired(len, align, now, Ripe::ALL, make)
    }

    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_with_retired(len, align, now, make).0
    }

    /// Attempts to satisfy `(len, align)` from existing blocks (without calling
    /// `make`). Returns `(taken, need_ahead, retired)` so callers can run
    /// expensive heap creation / `MakeResident` / `mapped()` and heap retirement
    /// completely outside the pool mutex.
    ///
    /// Unlike `take_ripe`, this allows any `len <= self.block_size` even when
    /// `ripe.ahead == 0` (at >= 82% VRAM), preventing 2-16 MiB textures from
    /// bypassing the pool into unpooled `CreateCommittedResource(DEFAULT)` +
    /// synchronous Copy-queue `mapped()` stalls.
    fn take_ripe_existing(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        spare_limit: usize,
    ) -> (Option<(Piece, B, bool)>, bool, Vec<B>) {
        let bs = self.block_size;
        if len == 0 || len > bs {
            return (None, false, Vec::new());
        }
        let any = self.wake_rested(now);
        let mut best: Option<(bool, u64, usize)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
            {
                let key = (block.free.whole(bs), block.free.bytes, i);
                if best.is_none_or(|b| key < b) && block.free.fits(len, align) {
                    best = Some(key);
                }
            }
        }
        let mut found = best.and_then(|(_, _, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        if found.is_none() && ripe.ahead > 0 {
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        let Some((i, start)) = found else {
            let retired = self.trim_empty(spare_limit, any);
            return (None, false, retired);
        };
        let (memory, again, was_unripe) = {
            let Some(block) = self.blocks[i].as_mut() else {
                let retired = self.trim_empty(spare_limit, any);
                return (None, false, retired);
            };
            let again = start < block.used_to;
            block.used_to = block.used_to.max(start + len);
            (block.memory.clone(), again, !ripe.is(block))
        };
        // Trim excess empty blocks AFTER reusing any existing whole block for
        // this allocation, so `spare_limit == 0` (>= 82% VRAM) doesn't evict an
        // empty block only to immediately grow a brand-new D3D12 heap.
        let retired = self.trim_empty(spare_limit, any);
        let need_ahead = if ripe.ahead > 0 {
            if was_unripe {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(bs)).count();
            empty < ripe.ahead && now >= self.retry_growth_at
        } else {
            false
        };
        (Some((Piece { block: i, start, len }, memory, again)), need_ahead, retired)
    }

    fn can_grow(&self, now: u64) -> bool {
        now >= self.retry_growth_at
    }

    fn note_growth_failed(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(500);
    }

    fn needs_ahead(&self, now: u64, ripe: Ripe) -> bool {
        if ripe.ahead == 0 || now < self.retry_growth_at {
            return false;
        }
        let bs = self.block_size;
        let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(bs)).count();
        empty < ripe.ahead
    }

    /// Inserts a newly allocated block and immediately carves `(len, align)`
    /// out of it.
    fn add_and_take(&mut self, memory: B, len: u64, align: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        let i = self.add(memory, ripe.started);
        let start = self.blocks[i].as_mut()?.free.take(len, align)?;
        if ripe.ahead > 0 && self.blocks[i].as_ref().is_some_and(|b| !ripe.is(b)) {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty. Returns any retired empty blocks so the
    /// caller drops them outside the pool mutex.
    fn take_ripe_with_retired(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> (Option<(Piece, B, bool)>, Vec<B>) {
        let bs = self.block_size;
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { bs } else { bs / 2 } {
            return (None, Vec::new());
        }
        let retired = self.rested(now);
        // Fullest-ripe-block-first packing: prefer partially-filled blocks with
        // the least free space so sparser draining blocks empty out cleanly and
        // return whole heaps to D3D12/Vulkan instead of staying fragmented.
        let mut best: Option<(bool, u64, usize)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
            {
                let key = (block.free.whole(bs), block.free.bytes, i);
                if best.is_none_or(|b| key < b) && block.free.fits(len, align) {
                    best = Some(key);
                }
            }
        }
        let mut found = best.and_then(|(_, _, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let Some(memory) = self.grow(now, &mut make) else {
                    return (None, retired);
                };
                let i = self.add(memory, ripe.started);
                let Some(start) = self.blocks[i].as_mut().and_then(|b| b.free.take(len, align)) else {
                    return (None, retired);
                };
                (i, start)
            }
        };
        if ripe.ahead > 0 {
            if self.blocks[i].as_ref().is_some_and(|b| !ripe.is(b)) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(bs)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let Some(block) = self.blocks[i].as_mut() else {
            return (None, retired);
        };
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        (Some((Piece { block: i, start, len }, block.memory.clone(), again)), retired)
    }

    #[cfg(test)]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_ripe_with_retired(len, align, now, ripe, make).0
    }

    /// A piece of `len` bytes from an existing, partially-filled ripe block
    /// without growing new blocks or touching empty blocks that may be
    /// reclaimed back to the OS. Returns retired empty blocks for out-of-lock
    /// retirement.
    fn take_existing_with(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        spare_limit: usize,
    ) -> (Option<(Piece, B, bool)>, Vec<B>) {
        let bs = self.block_size;
        if len == 0 || len >= bs {
            return (None, Vec::new());
        }
        let retired = self.rested_with(now, spare_limit);
        let mut best: Option<(u64, usize)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && !block.free.whole(bs)
            {
                let key = (block.free.bytes, i);
                if best.is_none_or(|b| key < b) && block.free.fits(len, align) {
                    best = Some(key);
                }
            }
        }
        let Some((i, start)) = best.and_then(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?))) else {
            return (None, retired);
        };
        let Some(block) = self.blocks[i].as_mut() else {
            return (None, retired);
        };
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        (Some((Piece { block: i, start, len }, block.memory.clone(), again)), retired)
    }

    #[cfg(test)]
    fn take_existing(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        self.take_existing_with(len, align, now, ripe, SPARES.load(Ordering::Relaxed)).0
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(self.block_size), used_to: 0, made });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and returns empty blocks
    /// past `limit` so callers can retire/drop them outside the pool lock.
    #[must_use]
    fn rested_with(&mut self, now: u64, limit: usize) -> Vec<B> {
        self.reclaim(now, limit, false)
    }

    /// [`Self::rested_with`] using the default [`SPARES`] limit.
    #[must_use]
    fn rested(&mut self, now: u64) -> Vec<B> {
        self.rested_with(now, SPARES.load(Ordering::Relaxed))
    }

    fn wake_rested(&mut self, now: u64) -> bool {
        let bs = self.block_size;
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(bs);
            }
        }
        any
    }

    #[must_use]
    fn trim_empty(&mut self, limit: usize, force: bool) -> Vec<B> {
        let bs = self.block_size;
        let mut retired = Vec::new();
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if force || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(bs)) {
                    spare += 1;
                    if spare > most
                        && let Some(old) = block.take()
                    {
                        retired.push(old.memory);
                    }
                }
            }
        }
        retired
    }

    #[must_use]
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) -> Vec<B> {
        let any = self.wake_rested(now);
        self.trim_empty(limit, sweep || any)
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    fn empty_blocks(&self) -> usize {
        let bs = self.block_size;
        self.blocks.iter().flatten().filter(|b| b.free.whole(bs)).count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT, TEX_BLOCK));
static TEXTURES_LARGE: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_LARGE_KEPT, TEX_LARGE_BLOCK));
static BUFFERS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(BUF_SPARE_KEPT, BUF_BLOCK));
/// Serializes slow `CreateHeap` (+ `MakeResident + mapped()` for bindless
/// texture pools) growth outside each pool mutex so `Reclaim::release()` and
/// pool-hit allocations never stall behind heap creation.
/// Lock order: ALWAYS `GROWING*` -> corresponding pool mutex.
static GROWING: Mutex<()> = Mutex::new(());
static GROWING_LARGE: Mutex<()> = Mutex::new(());
static GROWING_BUF: Mutex<()> = Mutex::new(());
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT, STAGING_BLOCK));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now (across both small and large pools).
static HELD: AtomicU64 = AtomicU64::new(0);
/// Bytes and cumulative alloc/return counts of pieces placed in [`BUFFERS`].
static BUF_HELD: AtomicU64 = AtomicU64::new(0);
static BUF_HITS: AtomicU64 = AtomicU64::new(0);
static BUF_RETURNS: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    let small = lock(&TEXTURES).blocks() as u64 * TEX_BLOCK;
    let large = lock(&TEXTURES_LARGE).blocks() as u64 * TEX_LARGE_BLOCK;
    (small + large).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// Non-blocking `(held_bytes, free_bytes)` snapshot of the texture pool for the
/// performance overlay (`None` if either pool lock is currently contended).
pub(crate) fn texture_pool_stats() -> Option<(u64, u64)> {
    let small = TEXTURES.try_lock().ok()?;
    let large = TEXTURES_LARGE.try_lock().ok()?;
    let total = small.blocks() as u64 * TEX_BLOCK + large.blocks() as u64 * TEX_LARGE_BLOCK;
    let held = HELD.load(Ordering::Relaxed);
    Some((held, total.saturating_sub(held)))
}

/// Non-blocking `(held_bytes, free_bytes, total_blocks, empty_blocks, resting_pieces)`
/// snapshot across both small (4 MiB) and large (16 MiB) texture pools for periodic
/// VRAM breakdown logs.
pub(crate) fn texture_pool_detail() -> Option<(u64, u64, usize, usize, usize)> {
    let small = TEXTURES.try_lock().ok()?;
    let large = TEXTURES_LARGE.try_lock().ok()?;
    let total_blocks = small.blocks() + large.blocks();
    let empty_blocks = small.empty_blocks() + large.empty_blocks();
    let resting = small.resting.len() + large.resting.len();
    let total = small.blocks() as u64 * TEX_BLOCK + large.blocks() as u64 * TEX_LARGE_BLOCK;
    let held = HELD.load(Ordering::Relaxed);
    Some((held, total.saturating_sub(held), total_blocks, empty_blocks, resting))
}

/// Non-blocking `(small_empty, small_total, large_empty, large_total)` block counts
/// for per-class fragmentation telemetry.
pub(crate) fn texture_pool_classes() -> Option<(usize, usize, usize, usize)> {
    let small = TEXTURES.try_lock().ok()?;
    let large = TEXTURES_LARGE.try_lock().ok()?;
    Some((small.empty_blocks(), small.blocks(), large.empty_blocks(), large.blocks()))
}

/// Non-blocking `(held_bytes, total_bytes, empty_blocks, total_blocks, alloc_hits)`
/// snapshot of the device-local buffer pool ([`BUFFERS`]) for VRAM breakdown logs.
pub(crate) fn buffer_pool_detail() -> Option<(u64, u64, usize, usize, u64)> {
    let pool = BUFFERS.try_lock().ok()?;
    let blocks = pool.blocks();
    let total = blocks as u64 * BUF_BLOCK;
    let held = BUF_HELD.load(Ordering::Relaxed);
    Some((held, total, pool.empty_blocks(), blocks, BUF_HITS.load(Ordering::Relaxed)))
}

/// Free bytes ready for immediate placement inside existing, partially-filled
/// texture blocks: reusing these commits zero new VRAM and never re-occupies
/// completely empty blocks that [`reclaim`] can return to D3D12/Vulkan.
pub(crate) fn texture_reusable_bytes() -> u64 {
    if !on() {
        return 0;
    }
    let ripe = Ripe::now();
    let tick = now();
    let small_limit = SPARES.load(Ordering::Relaxed);
    let large_limit = SPARES_LARGE.load(Ordering::Relaxed);
    let (small_bytes, small_retired) = {
        let mut pool = lock(&TEXTURES);
        let retired = pool.rested_with(tick, small_limit);
        let bytes: u64 = pool
            .blocks
            .iter()
            .flatten()
            .filter(|b| ripe.is(b) && !b.free.whole(TEX_BLOCK))
            .map(|b| b.free.bytes)
            .sum();
        (bytes, retired)
    };
    let (large_bytes, large_retired) = {
        let mut pool = lock(&TEXTURES_LARGE);
        let retired = pool.rested_with(tick, large_limit);
        let bytes: u64 = pool
            .blocks
            .iter()
            .flatten()
            .filter(|b| ripe.is(b) && !b.free.whole(TEX_LARGE_BLOCK))
            .map(|b| b.free.bytes)
            .sum();
        (bytes, retired)
    };
    if !small_retired.is_empty() {
        crate::host::retire(small_retired);
    }
    if !large_retired.is_empty() {
        crate::host::retire(large_retired);
    }
    small_bytes + large_bytes
}

/// Largest single texture allocation that [`take_existing`] can place into an
/// already-committed pool block without growing VRAM.
pub(crate) const fn max_reuse_bytes() -> u64 {
    TEX_LARGE_BLOCK - (64 << 10)
}

thread_local! {
    static REUSE_ONLY: Cell<bool> = const { Cell::new(false) };
    static REUSE_DEFERRED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with texture allocations restricted to existing partially-filled
/// pool blocks (no new `ID3D12Heap`, committed, or reserved VRAM allocations)
/// when `reuse_only` is true.
pub(crate) fn with_reuse_only<R>(reuse_only: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            REUSE_ONLY.set(self.0);
        }
    }
    let prev = REUSE_ONLY.replace(reuse_only);
    let _reset = Reset(prev);
    f()
}

pub(crate) fn reuse_only() -> bool {
    REUSE_ONLY.get()
}

pub(crate) fn note_reuse_deferred() {
    REUSE_DEFERRED.set(true);
}

pub(crate) fn is_reuse_deferred() -> bool {
    REUSE_DEFERRED.get()
}

pub(crate) fn take_reuse_deferred() -> bool {
    REUSE_DEFERRED.replace(false)
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (taken, retired) = lock(&STAGING).take_with_retired(bytes, 512, now(), || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(STAGING_BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    });
    // Drop retired staging upload buffers outside the `STAGING` mutex.
    drop(retired);
    let (piece, memory, again) = taken?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

#[derive(Clone, Copy)]
enum ReclaimKind {
    TexSmall,
    TexLarge,
    BufLocal,
}

/// An object a pooled host resource holds and releases when it goes: its piece
/// is returned to its owning pool then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    kind: ReclaimKind,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            match gone.kind {
                ReclaimKind::TexSmall => {
                    HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                    lock(&TEXTURES).give(gone.piece, now());
                }
                ReclaimKind::TexLarge => {
                    HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                    lock(&TEXTURES_LARGE).give(gone.piece, now());
                }
                ReclaimKind::BufLocal => {
                    BUF_HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                    BUF_RETURNS.fetch_add(1, Ordering::Relaxed);
                    lock(&BUFFERS).give(gone.piece, now());
                }
            }
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    while recent.front().is_some_and(|r| r.1 + 1000 < now) {
        recent.pop_front();
    }
    recent.push_back((texture.as_raw() as usize, now));
}

/// Makes `resource` give `piece` back when the last reference to it goes.
fn give_back_with(resource: &ID3D12Resource, piece: Piece, kind: ReclaimKind) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, kind }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the resource takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a resource that may be alive.
            std::mem::forget(object);
        }
    }
}

/// Places a non-bindless device-local UAV buffer (`<= BUF_MAX_ITEM`) inside a
/// pooled 16 MiB `D3D12_HEAP_TYPE_DEFAULT` (`ALLOW_ONLY_BUFFERS`) heap,
/// avoiding tens of thousands of small committed `DEFAULT` allocations from
/// fragmenting or leaking vkd3d-proton allocator slabs.
pub(crate) fn local_uav_buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    if !on() || size == 0 || size > BUF_MAX_ITEM {
        return None;
    }
    let alloc = size.next_multiple_of(BUF_ALIGN);
    let tick = now();
    let spare_limit = SPARES_BUF.load(Ordering::Relaxed);
    let make_heap = || -> Option<ID3D12Heap> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BUF_BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation of a non-bindless device-local buffer heap.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, bytes = BUF_BLOCK, "no block of local buffer memory");
        }
        heap
    };
    let (mut taken, _, retired) =
        lock(&BUFFERS).take_ripe_existing(alloc, BUF_ALIGN, tick, Ripe::ALL, spare_limit);
    if !retired.is_empty() {
        crate::host::retire(retired);
    }
    if taken.is_none() {
        let _grow = lock(&GROWING_BUF);
        let (retry_taken, _, retry_retired) =
            lock(&BUFFERS).take_ripe_existing(alloc, BUF_ALIGN, tick, Ripe::ALL, spare_limit);
        if !retry_retired.is_empty() {
            crate::host::retire(retry_retired);
        }
        if retry_taken.is_some() {
            taken = retry_taken;
        } else if lock(&BUFFERS).can_grow(tick) {
            match make_heap() {
                Some(new_heap) => {
                    taken = lock(&BUFFERS).add_and_take(new_heap, alloc, BUF_ALIGN, Ripe::ALL);
                }
                None => {
                    lock(&BUFFERS).note_growth_failed(tick);
                    return None;
                }
            }
        }
    }
    let (piece, heap, _) = taken?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: `piece` is exclusively owned, 64 KiB aligned inside `heap`, and
    // `heap` stays alive while any placed resource exists on it.
    let result = unsafe {
        device.CreatePlacedResource(&heap, piece.start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
    };
    match (result, made) {
        (Ok(()), Some(made)) => {
            BUF_HELD.fetch_add(piece.len, Ordering::Relaxed);
            BUF_HITS.fetch_add(1, Ordering::Relaxed);
            give_back_with(&made, piece, ReclaimKind::BufLocal);
            Some(made)
        }
        _ => {
            lock(&BUFFERS).give(piece, now());
            None
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most): 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        // SAFETY: plain query.
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let align = info.Alignment.max(1);
    let size = info.SizeInBytes;
    if size == 0 || size > TEX_LARGE_BLOCK {
        return None;
    }
    // Route small textures (<= 256 KiB) to 4 MiB blocks and larger streaming
    // textures (256 KiB..=16 MiB) to 16 MiB blocks so tiny permanent textures
    // never prevent multi-megabyte streaming blocks from emptying and reclaiming.
    let large = size > TEX_SMALL_MAX;
    let (pool_mutex, grow_mutex, block_bytes, spare_limit) = if large {
        (&TEXTURES_LARGE, &GROWING_LARGE, TEX_LARGE_BLOCK, SPARES_LARGE.load(Ordering::Relaxed))
    } else {
        (&TEXTURES, &GROWING, TEX_BLOCK, SPARES.load(Ordering::Relaxed))
    };
    let tick = now();
    let mut ripe = Ripe::now();
    if large {
        ripe.ahead = ripe.ahead.min(SPARE_LARGE_KEPT);
    }
    let make_heap = || -> Option<ID3D12Heap> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: block_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, block_bytes, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, block_bytes, "a block of texture memory is not resident");
            return None;
        }
        heap
    };
    let (piece, heap, _) = if reuse_only() {
        let (taken, retired) = lock(pool_mutex).take_existing_with(size, align, tick, ripe, spare_limit);
        if !retired.is_empty() {
            crate::host::retire(retired);
        }
        taken?
    } else {
        let (mut taken, need_ahead, retired) =
            lock(pool_mutex).take_ripe_existing(size, align, tick, ripe, spare_limit);
        if !retired.is_empty() {
            crate::host::retire(retired);
        }
        if taken.is_none() {
            let _grow = lock(grow_mutex);
            let (retry_taken, _, retry_retired) =
                lock(pool_mutex).take_ripe_existing(size, align, tick, ripe, spare_limit);
            if !retry_retired.is_empty() {
                crate::host::retire(retry_retired);
            }
            if retry_taken.is_some() {
                taken = retry_taken;
            } else if lock(pool_mutex).can_grow(tick) {
                // Allocate and wait for GPU VA mapping OUTSIDE pool lock.
                match make_heap() {
                    Some(new_heap) => {
                        taken = lock(pool_mutex).add_and_take(new_heap, size, align, ripe);
                    }
                    None => {
                        lock(pool_mutex).note_growth_failed(tick);
                        return None;
                    }
                }
            }
        }
        if taken.is_some()
            && (need_ahead || (ripe.ahead > 0 && lock(pool_mutex).needs_ahead(tick, ripe)))
            && let Ok(_grow) = grow_mutex.try_lock()
            && lock(pool_mutex).needs_ahead(tick, ripe)
        {
            match make_heap() {
                Some(new_heap) => {
                    lock(pool_mutex).add(new_heap, ripe.started);
                }
                None => {
                    lock(pool_mutex).note_growth_failed(tick);
                }
            }
        }
        taken?
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(
                &made,
                piece,
                if large { ReclaimKind::TexLarge } else { ReclaimKind::TexSmall },
            );
            made_now(&made);
            Some(made)
        }
        _ => {
            lock(pool_mutex).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 73, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 74, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 81, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 82, 0, 0]), true), 0);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn fullest_block_packing_lets_draining_blocks_reclaim() {
        let mut pool: Pool<u32> = Pool::new(0, TEX_BLOCK);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let q = TEX_BLOCK / 4;
        // Fill block 0 (4 quarters) and block 1 (3 quarters).
        let mut b0 = Vec::new();
        for _ in 0..4 {
            b0.push(pool.take(q, 1, 0, make).unwrap().0);
        }
        let mut b1 = Vec::new();
        for _ in 0..3 {
            b1.push(pool.take(q, 1, 0, make).unwrap().0);
        }
        assert_eq!(pool.blocks(), 2);
        // Drain 3 of 4 pieces from block 0 so block 0 is sparse (3*q free)
        // while block 1 is nearly full (1*q free).
        for p in b0.drain(..3) {
            pool.give(p, 0);
        }
        // A new allocation at t=REST must pack into block 1 (fuller), NOT
        // re-contaminate sparse block 0.
        let (packed, _, _) = pool.take(q, 1, REST, make).unwrap();
        assert_eq!(packed.block, b1[0].block);
        // Giving back block 0's last piece lets block 0 empty out and reclaim.
        pool.give(b0.pop().unwrap(), REST);
        let _ = pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 1);
    }

    #[test]
    fn take_existing_reuses_partially_filled_blocks_without_growing_or_touching_whole_blocks() {
        let mut pool: Pool<u32> = Pool::new(SPARE, TEX_BLOCK);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let q = TEX_BLOCK / 4;
        // Block 0: 4/4 full, then drain 1 quarter so it has 1*q free (partial).
        let mut b0 = Vec::new();
        for _ in 0..4 {
            b0.push(pool.take(q, 1, 0, make).unwrap().0);
        }
        // Block 1: 1 quarter, then drain it completely so block 1 is whole/empty.
        let p1 = pool.take(q, 1, 0, make).unwrap().0;
        pool.give(b0.pop().unwrap(), 0);
        pool.give(p1, 0);
        assert_eq!(pool.blocks(), 2);
        // Reuse-only places into partially-filled block 0 without growing.
        let (reused, _, again) = pool.take_existing(q, 1, REST, Ripe::ALL).unwrap();
        assert_eq!(reused.block, b0[0].block);
        assert!(again);
        // Block 0 is now full again; block 1 is empty (whole), so take_existing
        // must refuse instead of re-occupying an empty reclaimable block or growing.
        assert!(pool.take_existing(q, 1, REST, Ripe::ALL).is_none());
        // Full-block or oversized (>= block_size) is also refused without growing.
        assert!(pool.take_existing(TEX_BLOCK, 1, REST, Ripe::ALL).is_none());
        assert_eq!(pool.blocks(), 2);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2, STAGING_BLOCK);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT, STAGING_BLOCK);
        let (held, _, _) = pool.take(STAGING_BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(STAGING_BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        let _ = pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        let _ = pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        let _ = pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        let _ = pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE, TEX_BLOCK);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        let _ = pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(TEX_BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE, TEX_BLOCK);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT, TEX_BLOCK);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(TEX_BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(TEX_BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(TEX_BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(TEX_BLOCK, 65536, 0, make).is_none());
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len() + lock(&TEXTURES_LARGE).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            let _ = lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn decoupled_pool_growth_preserves_backoff_and_ahead_refill() {
        let mut pool: Pool<u32> = Pool::new(4, TEX_BLOCK);
        let ripe = Ripe { started: 10, finished: 10, ahead: 1 };
        let (taken, need_ahead, _) = pool.take_ripe_existing(TEX_BLOCK / 4, 65536, 100, ripe, SPARE);
        assert!(taken.is_none());
        assert!(!need_ahead);
        assert!(pool.can_grow(100));

        // Simulated allocation failure sets a 500 ms retry backoff.
        pool.note_growth_failed(100);
        assert!(!pool.can_grow(100));
        assert!(!pool.can_grow(599));
        assert!(pool.can_grow(600));

        // Adding a block outside the pool lock satisfies the allocation and
        // signals that 1 ahead empty block is still wanted.
        let (piece, id, again) = pool.add_and_take(7, TEX_BLOCK / 4, 65536, ripe).unwrap();
        assert_eq!((id, again, piece.len), (7, false, TEX_BLOCK / 4));
        assert!(pool.needs_ahead(600, ripe));

        // Adding the ahead empty block clears `needs_ahead`.
        pool.add(8, ripe.started);
        assert!(!pool.needs_ahead(600, ripe));
        let (taken2, need_ahead2, _) = pool.take_ripe_existing(TEX_BLOCK / 4, 65536, 600, ripe, SPARE);
        assert_eq!(taken2.unwrap().1, 7);
        assert!(!need_ahead2);

        // Even when `ahead == 0` / `spare_limit == 0` (VRAM >= 82%), full-block-sized
        // textures must still reuse an existing empty block instead of evicting it
        // first and bypassing/growing a new heap, while still retiring any OTHER
        // excess empty blocks.
        pool.add(9, ripe.started);
        let (full, _, retired) = pool.take_ripe_existing(TEX_BLOCK, 65536, 600, Ripe::ALL, 0);
        assert_eq!(full.unwrap().1, 8);
        assert_eq!(retired, vec![9]);
    }

    /// A pooled local UAV buffer (`Host::uav_buffer_local`) returns its 64 KiB
    /// aligned heap slice to [`BUFFERS`] when its last reference drops.
    #[test]
    fn a_local_uav_buffer_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        assert!(local_uav_buffer(&host.device, 0).is_none());
        assert!(local_uav_buffer(&host.device, BUF_MAX_ITEM + 1).is_none());
        let Some(buf) = local_uav_buffer(&host.device, 32 << 10) else { return };
        assert_eq!(crate::host::references(&buf), 1);
        assert!(BUF_HELD.load(Ordering::Relaxed) >= BUF_ALIGN);
        // SAFETY: live D3D12 buffer with valid GPU VA.
        assert!(unsafe { buf.GetGPUVirtualAddress() }.is_multiple_of(BUF_ALIGN));
        let other = buf.clone();
        drop(buf);
        assert_eq!(crate::host::references(&other), 1);
        let returns_before = BUF_RETURNS.load(Ordering::Relaxed);
        drop(other);
        assert!(BUF_RETURNS.load(Ordering::Relaxed) > returns_before);
        // SAFETY: plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
