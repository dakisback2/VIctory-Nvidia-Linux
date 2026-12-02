//! Lock-free page/block bitmaps, placeholder tracking, and `Guards` state.

use super::*;

/// Guarded blocks of view memory.
pub(super) const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
pub(crate) struct Bits(pub(super) [std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
pub(super) type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    pub(super) const WORDS: usize = 1 << 10;
    /// 64 KiB blocks covered by a single allocated piece (4 GiB).
    pub(crate) const PIECE_BLOCKS: usize = Self::WORDS * 64;
    /// 128 TiB, what a process has.
    pub(crate) const PIECES: usize = 1 << 15;
    /// Total 64 KiB blocks addressable in a 128 TiB user space (`2^31`).
    pub(crate) const MAX_BLOCKS: usize = Self::PIECES * Self::PIECE_BLOCKS;

    pub(crate) const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    pub(super) fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    /// Whether the 4 GiB piece holding `block` has been allocated (O(1) skip for empty pieces).
    #[inline]
    pub(crate) fn piece_present(&self, block: usize) -> bool {
        self.piece(block / 64).is_some()
    }

    pub(crate) fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst);
        }
    }

    pub(crate) fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    pub(crate) fn set_range(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let last = last.min(Self::MAX_BLOCKS);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(place) = self.0.get(word / Bits::WORDS) else {
                break;
            };
            if place.load(Acquire).is_null() {
                let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
                let piece = Box::into_raw(piece);
                if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(piece) });
                }
            }
            if let Some(piece) = self.piece(word) {
                piece[word % Bits::WORDS].fetch_or(mask, SeqCst);
            }
            block = until;
        }
    }

    pub(crate) fn clear_range(&self, first: usize, last: usize) {
        let last = last.min(Self::MAX_BLOCKS);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
                    block = until;
                }
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Sets every bit in `mask` of 64-block `word` with a single `SeqCst` RMW.
    pub(super) fn or_word(&self, word: usize, mask: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        if mask == 0 {
            return;
        }
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(mask, SeqCst);
        }
    }

    /// Clears every bit in `mask` of 64-block `word` with a single `SeqCst` RMW.
    pub(super) fn clear_word(&self, word: usize, mask: u64) {
        if mask == 0 {
            return;
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Clears `block` atomically (`SeqCst`), returning `true` iff this call
    /// transitioned the bit from `1` to `0`.
    pub(super) fn fetch_clear(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1u64 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }

    /// Clears every bit in `mask` of 64-block `word` (`SeqCst`), returning the
    /// mask of bits that transitioned from `1` to `0`.
    pub(super) fn fetch_clear_word(&self, word: usize, mask: u64) -> u64 {
        if mask == 0 {
            return 0;
        }
        self.piece(word).map_or(0, |piece| {
            piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst) & mask
        })
    }

    /// Loads the 64-block word at `word` (`Acquire`), returning 0 if unallocated.
    #[inline]
    pub(crate) fn word_load(&self, word: usize) -> u64 {
        self.piece(word)
            .map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire))
    }

    /// Whether a bit of `[first, last)` is set.
    pub(crate) fn any(&self, first: usize, last: usize) -> bool {
        let last = last.min(Self::MAX_BLOCKS);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    pub(crate) fn all(&self, first: usize, last: usize) -> bool {
        let last = last.min(Self::MAX_BLOCKS);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
pub(super) static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
pub(super) static PROTECTED: Bits = Bits::new();

/// The blocks reserved as placeholders by the runtime (`title_memory_placeholder`),
/// cleared when ordinary memory is allocated over them or the reservation is freed.
/// Wine/Proton does not implement `NtQueryVirtualMemory(MemoryRegionInformationEx = 7)`,
/// so checking this lock-free bitmap first keeps `VICTORY_KNOWN_HOLES` active on Linux
/// without kernel queries while falling back to the NT query on Windows.
pub(super) static PLACEHOLDERS: Bits = Bits::new();

/// Blocks known to belong to mapped view memory (not `MEM_WRITE_WATCH`): set
/// when guarded, cleared on `title_memory_allocated` / `title_memory_freed`.
/// Avoids calling `GetWriteWatch` on recently-faulted view blocks whose
/// `PROTECTED` bit was temporarily cleared by the VEH write handler.
pub(super) static VIEW_BLOCKS: Bits = Bits::new();

/// Blocks known to belong to ordinary committed non-`MEM_WRITE_WATCH` memory
/// (neither write-watched nor mapped view memory): cleared on
/// `title_memory_allocated` / `title_memory_freed` / `title_memory_changed`.
/// Avoids repeated refused `GetWriteWatch` syscalls per submission.
pub(super) static NON_WATCHED: Bits = Bits::new();

/// Sorted, disjoint `[first_page, last_page)` extents of discovered
/// `VirtualAlloc` reservations (in `PAGE` units) so `ask_ahead` / `ask_once`
/// never merges two ranges across a reservation boundary into a failing
/// `GetWriteWatch` call.
pub(super) static RES_BOUNDS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Records a discovered reservation extent `[first, last)` (in `PAGE` units).
pub(super) fn note_reservation(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut bounds = RES_BOUNDS.write().unwrap_or_else(|e| e.into_inner());
    bounds.retain(|&(a, b)| b <= first || a >= last);
    let pos = bounds.partition_point(|&(a, _)| a < first);
    bounds.insert(pos, (first, last));
}

/// Drops cached reservation boundaries overlapping `[first, last)` (in `PAGE` units).
pub(super) fn clear_reservations(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut bounds = RES_BOUNDS.write().unwrap_or_else(|e| e.into_inner());
    if !bounds.is_empty() {
        bounds.retain(|&(a, b)| b <= first || a >= last);
    }
}

/// Whether `[a_first, b_last)` crosses a cached reservation boundary (including
/// an interior reservation or gap wholly inside `[a_first, b_last)`).
pub(super) fn crosses_reservation(bounds: &[(usize, usize)], a_first: usize, b_last: usize) -> bool {
    if bounds.is_empty() || a_first >= b_last {
        return false;
    }
    // `bounds` is sorted and disjoint `(lo, hi)` with `lo < hi`.
    // Find the first interval with `hi > a_first`.
    let idx = bounds.partition_point(|&(_, hi)| hi <= a_first);
    let Some(&(lo, hi)) = bounds.get(idx) else {
        return false;
    };
    // No interval overlaps `[a_first, b_last)`.
    if lo >= b_last {
        return false;
    }
    // Overlaps `[a_first, b_last)`: crosses a boundary unless it wholly contains it.
    lo > a_first || hi < b_last
}

/// An asking made blocks of `pages` clean and noted them in the journal.
/// Batches updates per 64-block stripe word to cut `PUBLISHED` `SeqCst` RMWs
/// and `BTreeMap` lookups up to 64×.
pub(super) fn publish(pages: &[usize]) {
    let mut i = 0;
    while i < pages.len() {
        let s = guard_shard(pages[i]);
        let g = guard_lock(s);
        while i < pages.len() && guard_shard(pages[i]) == s {
            let w = pages[i] >> STRIPE_SHIFT;
            let mut want = 0u64;
            while i < pages.len() && (pages[i] >> STRIPE_SHIFT) == w {
                want |= 1u64 << (pages[i] & 63);
                i += 1;
            }
            let ok = (g.clean.word(w) | g.held.word(w)) & want;
            if ok != 0 {
                PUBLISHED.or_word(w, ok);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
pub(super) fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` (already known to be uncommitted when `known_uncommitted` is true)
/// lies in a placeholder: a reservation in which pages come to be only by mapping
/// a view (or an allocation) in its place, which an ordinary commit cannot do.
pub(super) fn placeholder_checked(block: usize, known_uncommitted: bool) -> bool {
    if PLACEHOLDERS.any(block, block + 1) && (known_uncommitted || uncommitted_end(block) > block) {
        return true;
    }
    // Wine/Proton returns STATUS_INVALID_INFO_CLASS / STATUS_NOT_IMPLEMENTED for
    // `MemoryRegionInformationEx`; cache that once to avoid repeated failing syscalls.
    static NT_REGION_EX_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    if NT_REGION_EX_STATE.load(std::sync::atomic::Ordering::Relaxed) == 2 {
        return false;
    }
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    const STATUS_NOT_IMPLEMENTED: i32 = 0xC000_0002_u32 as i32;
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    if status >= 0 {
        NT_REGION_EX_STATE.store(1, std::sync::atomic::Ordering::Relaxed);
        region.region_type & PLACEHOLDER_RESERVATION != 0
    } else {
        if matches!(status, STATUS_NOT_IMPLEMENTED | STATUS_INVALID_INFO_CLASS) {
            NT_REGION_EX_STATE.store(2, std::sync::atomic::Ordering::Relaxed);
        }
        false
    }
}

#[cfg(test)]
pub(super) fn placeholder(block: usize) -> bool {
    placeholder_checked(block, false)
}

/// The runtime reserved a placeholder range `[at, at + len)` (`MEM_RESERVE_PLACEHOLDER`):
/// uncommitted blocks inside it are known placeholder holes even when the host OS/Wine
/// does not support `NtQueryVirtualMemory(MemoryRegionInformationEx)`.
pub fn title_memory_placeholder(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut set = GuardSet::lock(shards_in(first, last));
    set.for_stripes_mut(first, last, |a, b, g| {
        g.placeholders.insert_all(a..b);
    });
    PLACEHOLDERS.set_range(first, last);
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut set = GuardSet::lock(shards_in(first, last));
    let _ = disarm_demand_range_on_unmap(first, last, false);
    set.for_stripes_mut(first, last, |a, b, g| {
        let w = a >> STRIPE_SHIFT;
        let m = in_word(w << STRIPE_SHIFT, a, b);
        let _ = g.placeholders.clear_word_mask(w, m);
        let had_held = g.held.clear_word_mask(w, m);
        if had_held != 0 {
            PUBLISHED.clear_word(w, had_held);
        }
    });
    PLACEHOLDERS.clear_range(first, last);
    VIEW_BLOCKS.clear_range(first, last);
    NON_WATCHED.clear_range(first, last);
    clear_reservations(first, last);
}

/// Once a frame: a fraction of the known holes are looked at (one guard shard
/// at a time), in case one was filled with nobody telling
/// ([`title_memory_allocated`], [`title_memory_remapped`]), which no title we
/// know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 4;
    if !known_holes() {
        return;
    }
    static SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static FROM: [std::sync::atomic::AtomicUsize; GUARD_SHARDS] =
        [const { std::sync::atomic::AtomicUsize::new(0) }; GUARD_SHARDS];
    let s = SHARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % GUARD_SHARDS;
    let blocks: Vec<usize> = {
        let g = guard_lock(s);
        let from = FROM[s].load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM[s].store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = guard_lock(s);
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
pub(super) fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    light() && PUBLISHED.all(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
pub(super) static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
pub(super) fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Number of striped guard shards covering the address space.
pub(super) const GUARD_SHARDS: usize = 64;
/// 64 blocks × 64 KiB = 4 MiB per contiguous stripe (one bitmap word per stripe).
pub(super) const STRIPE_SHIFT: usize = 6;

/// Which guard shard owns `block`.
#[inline]
pub(super) const fn guard_shard(block: usize) -> usize {
    (block >> STRIPE_SHIFT) & (GUARD_SHARDS - 1)
}

/// 64-bit bitmask of guard shards intersecting `[first, last)`.
#[inline]
pub(super) fn shards_in(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let first_stripe = first >> STRIPE_SHIFT;
    let last_stripe = (last - 1) >> STRIPE_SHIFT;
    let count = last_stripe - first_stripe + 1;
    if count >= GUARD_SHARDS {
        return u64::MAX;
    }
    let start_bit = (first_stripe & (GUARD_SHARDS - 1)) as u32;
    let bits = (1u64 << count) - 1;
    bits.rotate_left(start_bit)
}

/// Locks guard shard `shard`, counting the wait when diagnostics are enabled.
pub(super) fn guard_lock_timed(shard: usize) -> std::sync::MutexGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guard_lock(shard);
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A shard-compact set of blocks, one bit per 64 KiB block belonging to
/// `self.shard`: because each 64-block stripe (`STRIPE_SHIFT = 6`) is owned by
/// a single guard shard (`GUARD_SHARDS = 64`), only 16 of the 1,024 words in
/// each 4 GiB piece belong to a given shard (128 B inline vs 8 KiB boxed =
/// 64× memory reduction, with empty pieces reclaimed automatically).
pub(super) struct Blocks {
    shard: usize,
    pieces: BTreeMap<usize, [u64; Blocks::SHARD_WORDS]>,
}

const _: () = assert!(
    (1 << STRIPE_SHIFT) == 64
        && GUARD_SHARDS == 64
        && Blocks::WORDS == GUARD_SHARDS * Blocks::SHARD_WORDS
);

impl Blocks {
    /// Total 64-block words across all shards in 4 GiB.
    pub(super) const WORDS: usize = 1 << 10;
    #[cfg(test)]
    pub(super) const IN_PIECE: usize = Blocks::WORDS * 64;
    /// Words owned by a single shard in each 4 GiB piece (`1024 / 64 = 16`).
    const SHARD_WORDS: usize = Blocks::WORDS / GUARD_SHARDS;

    pub(super) const fn new_for_shard(shard: usize) -> Blocks {
        Blocks {
            shard,
            pieces: BTreeMap::new(),
        }
    }

    pub(super) fn word(&self, word: usize) -> u64 {
        if (word & (GUARD_SHARDS - 1)) != self.shard {
            return 0;
        }
        self.pieces
            .get(&(word >> 10))
            .map_or(0, |piece| piece[(word >> 6) & 15])
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        (self.word(block >> 6) >> (block & 63)) & 1 != 0
    }

    /// Word-at-a-time check that every block in `[first, last)` is present.
    pub(super) fn all(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        for word in first / 64..last.div_ceil(64) {
            let mask = in_word(word * 64, first, last);
            if self.word(word) & mask != mask {
                return false;
            }
        }
        true
    }

    /// Whether it was not there.
    pub(super) fn insert(&mut self, block: usize) -> bool {
        debug_assert_eq!(guard_shard(block), self.shard);
        let piece = self
            .pieces
            .entry(block >> 16)
            .or_insert([0; Blocks::SHARD_WORDS]);
        let word = &mut piece[(block >> 12) & 15];
        let was = *word;
        *word |= 1u64 << (block & 63);
        was != *word
    }

    /// Whether it was there.
    pub(super) fn remove(&mut self, block: usize) -> bool {
        if guard_shard(block) != self.shard {
            return false;
        }
        let piece_idx = block >> 16;
        let Some(piece) = self.pieces.get_mut(&piece_idx) else {
            return false;
        };
        let word = &mut piece[(block >> 12) & 15];
        let was = *word;
        *word &= !(1u64 << (block & 63));
        if was == *word {
            return false;
        }
        if *piece == [0; Blocks::SHARD_WORDS] {
            self.pieces.remove(&piece_idx);
        }
        true
    }

    /// Clears all bits matching `mask` in 64-block stripe `word`, reclaiming
    /// the 4 GiB piece if empty, and returns the previously set bits (`was & mask`).
    pub(super) fn clear_word_mask(&mut self, word: usize, mask: u64) -> u64 {
        if mask == 0 || (word & (GUARD_SHARDS - 1)) != self.shard {
            return 0;
        }
        let piece_idx = word >> 10;
        let Some(piece) = self.pieces.get_mut(&piece_idx) else {
            return 0;
        };
        let slot = &mut piece[(word >> 6) & 15];
        let had = *slot & mask;
        if had == 0 {
            return 0;
        }
        *slot &= !mask;
        if *piece == [0; Blocks::SHARD_WORDS] {
            self.pieces.remove(&piece_idx);
        }
        had
    }

    pub(super) fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        let (first, last) = (blocks.start, blocks.end);
        if first >= last {
            return;
        }
        let first_word = first >> 6;
        let last_word = last.div_ceil(64);
        let base = first_word & !(GUARD_SHARDS - 1);
        let mut word = if (first_word & (GUARD_SHARDS - 1)) <= self.shard {
            base + self.shard
        } else {
            match base.checked_add(GUARD_SHARDS + self.shard) {
                Some(w) => w,
                None => return,
            }
        };
        while word < last_word {
            let stripe_base = word << 6;
            let mask = in_word(stripe_base, first, last);
            if mask != 0 {
                let piece = self
                    .pieces
                    .entry(word >> 10)
                    .or_insert([0; Blocks::SHARD_WORDS]);
                piece[(word >> 6) & 15] |= mask;
            }
            match word.checked_add(GUARD_SHARDS) {
                Some(next) => word = next,
                None => break,
            }
        }
    }

    #[cfg(test)]
    pub(super) fn remove_all(&mut self, blocks: std::ops::Range<usize>) {
        let (first, last) = (blocks.start, blocks.end);
        if first >= last || self.pieces.is_empty() {
            return;
        }
        let first_piece = first >> 16;
        let last_piece = (last - 1) >> 16;
        let mut empty: Vec<usize> = Vec::new();
        for (&piece_idx, words) in self.pieces.range_mut(first_piece..=last_piece) {
            let mut non_zero = false;
            for (slot, word) in words.iter_mut().enumerate() {
                if *word != 0 {
                    let stripe_base = (piece_idx << 16) | (slot << 12) | (self.shard << 6);
                    let mask = in_word(stripe_base, first, last);
                    if mask != 0 {
                        *word &= !mask;
                    }
                    if *word != 0 {
                        non_zero = true;
                    }
                }
            }
            if !non_zero {
                empty.push(piece_idx);
            }
        }
        for piece_idx in empty {
            self.pieces.remove(&piece_idx);
        }
    }

    /// Those of `range`, in ascending block order.
    pub(super) fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        let shard = self.shard;
        let first_piece = first >> 16;
        let last_piece = last.saturating_sub(1) >> 16;
        let iter = if first < last {
            Some(self.pieces.range(first_piece..=last_piece))
        } else {
            None
        };
        iter.into_iter().flatten().flat_map(move |(&piece_idx, words)| {
            words.iter().enumerate().flat_map(move |(slot, &bits)| {
                let stripe_base = (piece_idx << 16) | (slot << 12) | (shard << 6);
                let masked = if bits == 0 {
                    0
                } else {
                    bits & in_word(stripe_base, first, last)
                };
                BitsOf(masked).map(move |bit| stripe_base + bit)
            })
        })
    }

    pub(super) fn len(&self) -> usize {
        self.pieces
            .values()
            .flat_map(|piece| piece.iter())
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    #[cfg(test)]
    pub(super) fn piece_count(&self) -> usize {
        self.pieces.len()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
pub(super) fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
pub(super) struct BitsOf(pub(super) u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
pub(super) fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
pub(super) fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    pub(super) static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

pub(super) struct Guards {
    /// Blocks we made read-only.
    pub(super) protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    pub(super) clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    pub(super) absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    pub(super) held: Blocks,
    /// Blocks reserved as placeholders by the runtime (`title_memory_placeholder`).
    pub(super) placeholders: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    pub(super) foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    pub(super) kernel: Vec<(usize, usize)>,
    pub(super) changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    pub(super) aliased: Blocks,
    /// Blocks opened by a write fault, when, and consecutive rapid re-fault streak ([`rest`]).
    pub(super) opened: std::collections::HashMap<usize, (std::time::Instant, u8), std::hash::BuildHasherDefault<PageHash>>,
}

impl Guards {
    pub(super) const fn new(shard: usize) -> Guards {
        Guards {
            protected: Blocks::new_for_shard(shard),
            clean: Blocks::new_for_shard(shard),
            absent: Blocks::new_for_shard(shard),
            held: Blocks::new_for_shard(shard),
            placeholders: Blocks::new_for_shard(shard),
            foreign: BTreeSet::new(),
            kernel: Vec::new(),
            changing: Vec::new(),
            aliased: Blocks::new_for_shard(shard),
            opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }

    pub(super) fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    /// Blocks that re-fault within a single intra-frame burst (< 8 ms since
    /// previous open) back off to `2 * rest` (6 ms at the default 3 ms) to
    /// avoid thrashing `VirtualProtect` and VEH faults without trapping
    /// once-per-frame blocks open across 60–240 FPS frames (which amplified
    /// descriptor scans and PCIe uploads).
    pub(super) fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        if rest.is_zero() {
            return false;
        }
        let Some(&(at, streak)) = self.opened.get(&block) else {
            return false;
        };
        let window = match streak {
            0 => rest,
            _ => rest.saturating_mul(2),
        };
        at.elapsed() < window
    }

    /// A write fault opened `block`.
    pub(super) fn opened(&mut self, block: usize) {
        const MANY: usize = 1 << 13;
        let now = std::time::Instant::now();
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, _)| now.saturating_duration_since(*at).as_millis() < 30);
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        let streak = self
            .opened
            .get(&block)
            .filter(|(prev, _)| now.saturating_duration_since(*prev).as_millis() < 8)
            .map_or(0, |&(_, s)| s.saturating_add(1).min(1));
        self.opened.insert(block, (now, streak));
    }
}

macro_rules! guard_shards {
    ($($i:literal),* $(,)?) => {
        [$(Mutex::new(Guards::new($i))),*]
    };
}

pub(super) static GUARDS: [Mutex<Guards>; GUARD_SHARDS] = guard_shards!(
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
);

#[inline]
pub(super) fn guard_lock(shard: usize) -> std::sync::MutexGuard<'static, Guards> {
    GUARDS[shard].lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
#[inline]
pub(super) fn guards_for(block: usize) -> std::sync::MutexGuard<'static, Guards> {
    guard_lock(guard_shard(block))
}

/// A set of guard shards locked strictly in ascending shard-index order
/// (`0..GUARD_SHARDS`) so cross-shard operations are deadlock-free.
pub(super) struct GuardSet {
    mask: u64,
    guards: [Option<std::sync::MutexGuard<'static, Guards>>; GUARD_SHARDS],
}

impl GuardSet {
    pub(super) fn lock(mask: u64) -> Self {
        let mut guards = [const { None }; GUARD_SHARDS];
        let mut m = mask;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            guards[s] = Some(guard_lock(s));
        }
        GuardSet { mask, guards }
    }

    pub(super) fn lock_timed(mask: u64) -> Self {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let set = Self::lock(mask);
        #[cfg(feature = "diagnostics")]
        tally(7, started.elapsed().as_nanos() as u64);
        set
    }

    #[inline]
    pub(super) fn mask(&self) -> u64 {
        self.mask
    }

    #[inline]
    pub(super) fn shard(&self, s: usize) -> &Guards {
        self.guards[s].as_ref().expect("shard locked in GuardSet")
    }

    #[inline]
    pub(super) fn shard_mut(&mut self, s: usize) -> &mut Guards {
        self.guards[s].as_mut().expect("shard locked in GuardSet")
    }

    #[inline]
    pub(super) fn for_block_mut(&mut self, block: usize) -> &mut Guards {
        self.shard_mut(guard_shard(block))
    }

    pub(super) fn for_each_mut(&mut self, mut f: impl FnMut(usize, &mut Guards)) {
        let mut m = self.mask;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            f(s, self.guards[s].as_mut().expect("shard locked"));
        }
    }

    pub(super) fn for_stripes_mut(&mut self, first: usize, last: usize, mut f: impl FnMut(usize, usize, &mut Guards)) {
        let last = last.min(Bits::MAX_BLOCKS);
        let mut cur = first;
        while cur < last {
            let stripe_end = ((cur >> STRIPE_SHIFT) + 1) << STRIPE_SHIFT;
            let to = stripe_end.min(last);
            let s = guard_shard(cur);
            f(cur, to, self.shard_mut(s));
            cur = to;
        }
    }
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
pub(super) struct Landed(pub(super) [std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
pub(super) type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    pub(super) const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    pub(super) const PIECES: usize = 1 << 19;

    pub(super) fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    pub(super) fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    pub(super) fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

pub(super) static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
pub(crate) struct PageHash(pub(super) u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

