//! Vectored exception handler (VEH) for guarded pages and runtime memory-event hooks.

use super::*;

/// Invalidates guarded aliases of physical pages written through another VA
/// (and marks placed textures at those alias VAs due). Under `open_one_view()`
/// (default), clears `clean` + `PUBLISHED` without `VirtualProtect`.
fn invalidate_aliases(aliases: &[(usize, Vec<usize>)]) {
    if aliases.is_empty() {
        return;
    }
    let mut other_blocks: Vec<usize> = Vec::new();
    let mut other_spans: Vec<(usize, usize)> = Vec::new();
    let mut mask = 0u64;
    for (_, others) in aliases {
        for &other in others {
            let ob = other / BLOCK;
            other_spans.push((other, BLOCK));
            if PROTECTED.any(ob, ob + 1) {
                other_blocks.push(ob);
                mask |= 1u64 << guard_shard(ob);
            }
        }
    }
    if mask != 0 {
        other_blocks.sort_unstable();
        other_blocks.dedup();
        let one = open_one_view();
        let mut set = GuardSet::lock_timed(mask);
        let mut to_unguard = Vec::new();
        for ob in other_blocks {
            let g = set.for_block_mut(ob);
            if !g.protected.contains(ob) {
                continue;
            }
            if one {
                g.clean.remove(ob);
                g.aliased.insert(ob);
                PUBLISHED.clear(ob);
            } else {
                g.aliased.remove(ob);
                to_unguard.push(ob);
            }
        }
        if !to_unguard.is_empty() {
            unguard_set(&mut set, &mut to_unguard);
        }
    }
    crate::descriptor::host::remapped_all(&other_spans);
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    materialize_demand_range(at, len, true, true);
    // The length is the title's (`fread`'s size times count, saturated);
    // clamp block range to 128 TiB user space so huge lengths never hang.
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    if first < last {
        let end = last.saturating_mul(BLOCK);
        if !light() || PROTECTED.any(first, last) {
            let opened = open_range(at, end, true);
            #[cfg(feature = "diagnostics")]
            tally(6, opened as u64);
            let _ = opened;
        }
        // Even if `[at, end)` itself is unguarded, writing its physical pages
        // changes any guarded aliases (and placed textures mapped there).
        let aliases = elsewhere(at, end.saturating_sub(at));
        if !aliases.is_empty() {
            invalidate_aliases(&aliases);
        }
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize, u64);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    materialize_demand_range(at, len, true, true);
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    let range_mask = if len == 0 || first >= last { 0 } else { shards_in(first, last) };
    if range_mask != 0 {
        let open_end = last.saturating_mul(BLOCK);
        let mut mask = range_mask;
        loop {
            let mut set = GuardSet::lock_timed(mask);
            if let Err(extra) = try_open_in_set(&mut set, at, open_end) {
                mask |= extra;
                continue;
            }
            // Nothing known of them stands while they are left alone.
            // Push exactly once per shard in `range_mask` (matching `Drop`,
            // without dedup) so concurrent readers targeting the same 64 KiB
            // block stay protected until the LAST reader drops, and huge
            // saturated lengths (`usize::MAX`) stay O(64 shards).
            set.for_each_mut(|s, g| {
                if (range_mask & (1u64 << s)) == 0 {
                    return;
                }
                let absent: Vec<usize> = g.absent.range(first..last).collect();
                for block in absent {
                    g.absent.remove(block);
                    if g.held.remove(block) {
                        PUBLISHED.clear(block);
                    }
                }
                g.kernel.push((first, last));
            });
            break;
        }
        // Invalidate guarded aliases after `g.kernel` is installed so concurrent
        // refreshes cannot mark those aliases clean again until Drop.
        let aliases = elsewhere(at, open_end.saturating_sub(at));
        if !aliases.is_empty() {
            invalidate_aliases(&aliases);
        }
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if range_mask == 0 { first } else { last }, range_mask)
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 || self.2 == 0 {
            return;
        }
        let mut set = GuardSet::lock(self.2);
        set.for_each_mut(|_, g| {
            if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
                g.kernel.swap_remove(i);
            }
        });
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether DirectStorage / streaming completions immediately notify placed
/// texture slots (`VICTORY_STREAM_NOTICE`, on by default; `0` defers to
/// `VICTORY_PAGE_WRITES`).
fn stream_notice() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"))
}

/// Lock-free count of `PROTECTED` 64 KiB blocks in `[first, last)`.
fn protected_count(first: usize, last: usize) -> u64 {
    let last = last.min(Bits::MAX_BLOCKS);
    if first >= last || !PROTECTED.any(first, last) {
        return 0;
    }
    let mut total = 0u64;
    let mut block = first;
    while block < last {
        if !PROTECTED.piece_present(block) {
            block = ((block / Bits::PIECE_BLOCKS) + 1)
                .saturating_mul(Bits::PIECE_BLOCKS)
                .min(last);
            continue;
        }
        let word = block / 64;
        let until = ((word + 1) * 64).min(last);
        let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
        total += u64::from((PROTECTED.word_load(word) & mask).count_ones());
        block = until;
    }
    total
}

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Notes exact 4 KiB written parts in `JOURNAL` without opening `PAGE_READONLY`
/// guards or acquiring `GUARDS` locks, eliminating `VirtualProtect` churn
/// during DirectStorage streaming while preserving full discrete-GPU coherence.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    if has_demand_in(at, len) {
        // Post-write notification on an armed demand range: only disarm
        // wholly-overwritten 64 KiB blocks (preventing a later pull from
        // clobbering freshly written bytes); materialize partial leading /
        // trailing edge blocks via `materialize_demand_block` so GPU writes in
        // the untouched part of a shared 64 KiB page are preserved while
        // `safecopy::merge` leaves newly written bytes intact on non-GPU dwords.
        let end = at.saturating_add(len);
        let first_block = at / BLOCK;
        let last_block = end.div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        let full_first = at.div_ceil(BLOCK).min(last_block);
        let full_last = (end / BLOCK).min(last_block);
        let lead_partial = first_block < full_first;
        if lead_partial && DEMAND.any(first_block, first_block + 1) {
            let _ = materialize_demand_block(first_block, true, true);
        }
        if full_first < full_last {
            disarm_demand_range(full_first * BLOCK, (full_last - full_first) * BLOCK);
        }
        if full_last < last_block {
            let trail = last_block - 1;
            if !(lead_partial && trail == first_block) && DEMAND.any(trail, trail + 1) {
                let _ = materialize_demand_block(trail, true, true);
            }
        }
    }
    let mode = page_writes();
    let notice = stream_notice();
    let end = at.saturating_add(len);
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK).min(Bits::MAX_BLOCKS));
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
        let guarded = protected_count(first, last);
        if guarded != 0 {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if notice {
            let aliases = journal_note_beside(at, len);
            if aliases.is_empty() {
                crate::descriptor::host::remapped(at, len);
            } else {
                let mut spans: Vec<(usize, usize)> = Vec::with_capacity(1 + aliases.len());
                spans.push((at, len));
                spans.extend(aliases.into_iter().flat_map(|(_, others)| others).map(|o| (o, BLOCK)));
                crate::descriptor::host::remapped_all(&spans);
            }
        } else {
            if mode & 1 != 0 {
                let _ = journal_note_beside(at, len);
            }
            crate::descriptor::host::page_written(at, len);
        }
        return;
    }
    WRITTEN[3].fetch_add(1, Relaxed);
    if notice {
        let aliases = journal_note_beside(at, len);
        if aliases.is_empty() {
            crate::descriptor::host::remapped(at, len);
        } else {
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(1 + aliases.len());
            spans.push((at, len));
            spans.extend(aliases.into_iter().flat_map(|(_, others)| others).map(|o| (o, BLOCK)));
            crate::descriptor::host::remapped_all(&spans);
        }
        return;
    }
    if mode & 4 == 0 {
        return;
    }
    if mode & 1 != 0 {
        let _ = journal_note_beside(at, len);
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::views::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    let vg = view_guard();
    let demand = demand_active();
    if !vg && !demand {
        return;
    }
    let ranges = crate::views::views_of_section(section, offset, len);
    let mut need_demand_disarm = false;
    if demand {
        if !CHANGING.get().0 {
            // Direct alias mapping outside `title_memory_remapping()`: pull
            // GPU-authoritative bytes into physical storage before the new
            // alias view can read or write them.
            for &(at, n) in &ranges {
                materialize_demand_range(at, n, false, true);
            }
        } else {
            need_demand_disarm = ranges.iter().any(|&(at, n)| {
                DEMAND.any(at / BLOCK, at.saturating_add(n).div_ceil(BLOCK))
            });
        }
    }
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    let has_protected = vg
        && ranges
            .iter()
            .any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK)));
    if !has_protected && !need_demand_disarm {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut mask = 0u64;
    for &(at, n) in &ranges {
        mask |= shards_in(at / BLOCK, (at + n).div_ceil(BLOCK));
    }
    let mut set = GuardSet::lock(mask);
    if need_demand_disarm {
        let mut forced = 0usize;
        for &(at, n) in &ranges {
            forced += disarm_demand_range_on_unmap(
                at / BLOCK,
                at.saturating_add(n).div_ceil(BLOCK),
                true,
            );
        }
        if forced > 0 {
            tracing::warn!(
                section,
                offset,
                len,
                forced,
                "alias view mapped under title_memory_remapping onto armed demand blocks; force-disarmed without pre-pull"
            );
        }
    }
    if !vg || !has_protected {
        return;
    }
    let one = open_one_view();
    let mut blocks: Vec<usize> = Vec::new();
    let mut noted = 0u64;
    for &(at, n) in &ranges {
        let (first, last) = (at / BLOCK, (at + n).div_ceil(BLOCK));
        set.for_stripes_mut(first, last, |a, b, g| {
            let protected: Vec<usize> = g.protected.range(a..b).collect();
            for block in protected {
                noted += 1;
                if one {
                    // Keep existing view read-only (zero VirtualProtect); mark
                    // non-clean + aliased so the next check re-syncs and guards
                    // the newly mapped alias view too.
                    g.clean.remove(block);
                    g.aliased.insert(block);
                    PUBLISHED.clear(block);
                } else {
                    g.aliased.remove(block);
                    blocks.push(block);
                }
            }
        });
    }
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(noted, std::sync::atomic::Ordering::Relaxed);
    let _ = noted;
    if !blocks.is_empty() {
        unguard_set(&mut set, &mut blocks);
    }
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut mask = shards_in(first, last);
    for &other in &others {
        mask |= 1u64 << guard_shard(other / BLOCK);
    }
    loop {
        let mut set = GuardSet::lock(mask);
        // Pre-verify all alias shards of `[first, last)` and `others` are locked
        // before clearing `clean` or making anything writable.
        let mut extra = 0u64;
        set.for_stripes_mut(first, last, |a, b, g| {
            for block in g.aliased.range(a..b) {
                for alias in crate::views::pages_of(block * BLOCK) {
                    let bit = 1u64 << guard_shard(alias / BLOCK);
                    if mask & bit == 0 {
                        extra |= bit;
                    }
                }
            }
        });
        for &other in &others {
            let ob = other / BLOCK;
            if set.shard(guard_shard(ob)).aliased.contains(ob) {
                for alias in crate::views::pages_of(ob * BLOCK) {
                    let bit = 1u64 << guard_shard(alias / BLOCK);
                    if mask & bit == 0 {
                        extra |= bit;
                    }
                }
            }
        }
        if extra != 0 {
            mask |= extra;
            continue;
        }
        // (The view itself too: the part that stays is read-only until then. And
        // all of them told as written before the first is writable.)
        for &other in &others {
            let ob = other / BLOCK;
            set.for_block_mut(ob).clean.remove(ob);
            PUBLISHED.clear(ob);
        }
        let _ = try_open_in_set(&mut set, at, at.saturating_add(len));
        let (in_changing, mut touched_mask) = CHANGING.get();
        for other in others {
            let _ = try_open_in_set(&mut set, other, other + BLOCK);
            if in_changing {
                let ob = other / BLOCK;
                let s = guard_shard(ob);
                touched_mask |= 1u64 << s;
                set.shard_mut(s).changing.push((ob, ob + 1));
            }
        }
        if in_changing {
            CHANGING.set((true, touched_mask));
        }
        break;
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
pub(super) static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        let touched = CHANGING.replace((false, 0)).1;
        if touched != 0 {
            let mut set = GuardSet::lock(touched);
            set.for_each_mut(|_, g| g.changing.clear());
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
pub(super) static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and bitmask of shards where it put
    /// blocks in [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, u64)> = const { std::cell::Cell::new((false, 0)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
pub(super) fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
pub(super) static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
pub(super) fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open_range(at, at + 1, false) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
pub(super) fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, 0));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::hwrt::title_memory_freed(at, len);
    crate::texback::remapped(at, len);
    let mut set = title_memory_changed(at, len, true);
    // `title_memory_changed` cleared `aliased` across `[at, at + len)`, so all
    // required shards are already locked in `set`.
    let _ = try_open_in_set(&mut set, at, at.saturating_add(len));
}

/// Word-level zero-allocation clearing of per-stripe `absent`, `held`, `foreign`,
/// and (optionally) `aliased` bits for `[a, b)` inside one 64-block stripe.
#[inline]
fn clear_stripe_tracking(g: &mut Guards, a: usize, b: usize, clear_aliased: bool) {
    let w = a >> STRIPE_SHIFT;
    let m = in_word(w << STRIPE_SHIFT, a, b);
    let had_absent = g.absent.clear_word_mask(w, m);
    if had_absent != 0 {
        let had_held = g.held.clear_word_mask(w, had_absent);
        if had_held != 0 {
            PUBLISHED.clear_word(w, had_held);
        }
    }
    if !g.foreign.is_empty() {
        let foreign: Vec<usize> = g.foreign.range(a..b).copied().collect();
        for block in foreign {
            g.foreign.remove(&block);
        }
    }
    if clear_aliased {
        let _ = g.aliased.clear_word_mask(w, m);
    }
}

/// Batched [`title_memory_remapped`] + [`crate::views::title_memory_view`] for
/// multiple newly-mapped physical-page views `(at, len, section, offset)`.
/// Acquires `GUARDS` once and `VIEWS` write lock once across the whole batch
/// instead of per page, and only scans aliased views when at least one page
/// actually exists in multiple views.
pub fn title_memory_remapped_views(entries: &[(usize, usize, usize, u64)]) {
    if entries.is_empty() {
        return;
    }
    let mut remapped_spans: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
    let mut mask = 0u64;
    for &(at, len, _, _) in entries {
        if len == 0 {
            continue;
        }
        crate::hwrt::title_memory_freed(at, len);
        crate::texback::remapped(at, len);
        remapped_spans.push((at, len));
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        mask |= shards_in(first, last);
    }
    crate::descriptor::host::remapped_all(&remapped_spans);
    if mask != 0 {
        let mut set = GuardSet::lock(mask);
        for &(at, len, _, _) in entries {
            if len == 0 {
                continue;
            }
            let first = at / BLOCK;
            let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
            let _ = disarm_demand_range_on_unmap(first, last, true);
            NON_WATCHED.clear_range(first, last);
            VIEW_BLOCKS.set_range(first, last);
            clear_reservations(first, last);
            set.for_stripes_mut(first, last, |a, b, g| {
                clear_stripe_tracking(g, a, b, true);
            });
            if PROTECTED.any(first, last) {
                let _ = try_open_in_set(&mut set, at, at.saturating_add(len));
            }
        }
    }
    let aliased = crate::views::replace_views(entries);
    for (section, offset, len) in aliased {
        views_mapped(section, offset, len);
    }
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    let (first, last) = (
        at / BLOCK,
        at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS),
    );
    if len != 0 {
        forget_journal(first, last, false);
    }
    crate::hwrt::title_memory_freed(at, len);
    crate::texback::remapped(at, len);
    let mut set = title_memory_changed(at, len, false);
    if len != 0 {
        VIEW_BLOCKS.clear_range(first, last);
    }
    let (in_changing, mut touched_mask) = CHANGING.get();
    set.for_stripes_mut(first, last, |a, b, g| {
        if in_changing && len != 0 {
            touched_mask |= 1u64 << guard_shard(a);
            match g.changing.last_mut() {
                Some(before) if before.1 == a => before.1 = b,
                _ => g.changing.push((a, b)),
            }
        }
        let w = a >> STRIPE_SHIFT;
        let m = in_word(w << STRIPE_SHIFT, a, b);
        let had_prot = g.protected.clear_word_mask(w, m);
        if had_prot != 0 {
            let _ = g.clean.clear_word_mask(w, had_prot);
            PUBLISHED.clear_word(w, had_prot);
            PROTECTED.clear_word(w, had_prot);
        }
    });
    if in_changing && len != 0 {
        CHANGING.set((true, touched_mask));
    }
}

/// Batched [`title_memory_unmapping`] for multiple `(at, len)` ranges: acquires
/// `JOURNAL`, `REMAPPED`, `VIEWS`, and `GUARDS` at most once across the batch.
pub fn title_memory_unmapping_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    forget_journal_batch(ranges, false);
    let mut mask = 0u64;
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        crate::hwrt::title_memory_freed(at, len);
        crate::texback::remapped(at, len);
        mask |= shards_in(first, last);
    }
    crate::descriptor::host::remapped_all(ranges);
    crate::views::views_gone_batch(ranges);
    if mask == 0 {
        return;
    }
    let mut set = GuardSet::lock(mask);
    let (in_changing, mut touched_mask) = CHANGING.get();
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        let _ = disarm_demand_range_on_unmap(first, last, false);
        NON_WATCHED.clear_range(first, last);
        VIEW_BLOCKS.clear_range(first, last);
        clear_reservations(first, last);
        set.for_stripes_mut(first, last, |a, b, g| {
            clear_stripe_tracking(g, a, b, true);
            if in_changing {
                touched_mask |= 1u64 << guard_shard(a);
                match g.changing.last_mut() {
                    Some(before) if before.1 == a => before.1 = b,
                    _ => g.changing.push((a, b)),
                }
            }
            let w = a >> STRIPE_SHIFT;
            let m = in_word(w << STRIPE_SHIFT, a, b);
            let had_prot = g.protected.clear_word_mask(w, m);
            if had_prot != 0 {
                let _ = g.clean.clear_word_mask(w, had_prot);
                PUBLISHED.clear_word(w, had_prot);
                PROTECTED.clear_word(w, had_prot);
            }
        });
    }
    if in_changing {
        CHANGING.set((true, touched_mask));
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    let first = at / BLOCK;
    if len != 0 {
        let end = at.saturating_add(len).div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        forget_journal(first, end, true);
        crate::hwrt::title_memory_freed(at, len);
        crate::texback::remapped(at, len);
        crate::descriptor::host::remapped(at, len);
        crate::views::views_gone(at, len);
        VIEW_BLOCKS.clear_range(first, end);
        NON_WATCHED.clear_range(first, end);
        clear_reservations(first, end);
        let mut mask = shards_in(first, end);
        loop {
            let mut set = GuardSet::lock(mask);
            let _ = disarm_demand_range_on_unmap(first, end, true);
            let mut any_noted = false;
            set.for_each_mut(|_, g| {
                if !any_noted
                    && (g.protected.range(first..end).next().is_some()
                        || g.absent.range(first..end).next().is_some()
                        || g.placeholders.range(first..end).next().is_some()
                        || g.foreign.range(first..end).next().is_some())
                {
                    any_noted = true;
                }
            });
            if !any_noted {
                return;
            }
            // Open guarded blocks first (retry with union mask if cross-shard aliases exist).
            if let Err(extra) = try_open_in_set(&mut set, at, end.saturating_mul(BLOCK)) {
                mask |= extra;
                continue;
            }
            set.for_stripes_mut(first, end, |a, b, g| {
                let w = a >> STRIPE_SHIFT;
                let m = in_word(w << STRIPE_SHIFT, a, b);
                let _ = g.placeholders.clear_word_mask(w, m);
                clear_stripe_tracking(g, a, b, false);
            });
            PLACEHOLDERS.clear_range(first, end);
            return;
        }
    }
    // Resolve the full Win32 allocation extent BEFORE taking all 64 guard shard
    // locks so `VirtualFree(addr, 0, MEM_RELEASE)` evicts DXR BLAS/IBs,
    // texback readbacks, descriptor texture slots, and views covering the
    // entire freed allocation instead of bailing on `len == 0`.
    let alloc_end = allocation_end(at, at);
    if alloc_end > at {
        let actual_len = alloc_end - at;
        let end = alloc_end.div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        forget_journal(first, end, true);
        crate::hwrt::title_memory_freed(at, actual_len);
        crate::texback::remapped(at, actual_len);
        crate::descriptor::host::remapped(at, actual_len);
        crate::views::views_gone(at, actual_len);
    }
    let mut set = GuardSet::lock(u64::MAX);
    if alloc_end > at {
        let end = alloc_end.div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
        let _ = disarm_demand_range_on_unmap(first, end, true);
    }
    if VIEW_BLOCKS.any(first, first + 1) || NON_WATCHED.any(first, first + 1) {
        let end = alloc_end.div_ceil(BLOCK).max(first + 1);
        VIEW_BLOCKS.clear_range(first, end);
        NON_WATCHED.clear_range(first, end);
        clear_reservations(first, end);
    }
    let mut noted: Option<usize> = None;
    set.for_each_mut(|_, g| {
        let cand = [
            g.protected.range(first..).next(),
            g.absent.range(first..).next(),
            g.placeholders.range(first..).next(),
            g.foreign.range(first..).next().copied(),
        ]
        .into_iter()
        .flatten()
        .min();
        if let Some(c) = cand {
            noted = Some(noted.map_or(c, |n| n.min(c)));
        }
    });
    let Some(noted) = noted else {
        return;
    };
    let end = allocation_end(at, noted * BLOCK).div_ceil(BLOCK);
    if noted >= end {
        return;
    }
    let _ = disarm_demand_range_on_unmap(first, end, true);
    PLACEHOLDERS.clear_range(first, end);
    VIEW_BLOCKS.clear_range(first, end);
    NON_WATCHED.clear_range(first, end);
    clear_reservations(first, end);
    set.for_stripes_mut(first, end, |a, b, g| {
        let w = a >> STRIPE_SHIFT;
        let m = in_word(w << STRIPE_SHIFT, a, b);
        let _ = g.placeholders.clear_word_mask(w, m);
        clear_stripe_tracking(g, a, b, false);
    });
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only. All 64 shards are locked.)
    let _ = try_open_in_set(&mut set, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
pub(super) fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
pub(super) fn title_memory_changed(at: usize, len: usize, restore_demand_rw: bool) -> GuardSet {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::views::views_gone(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut set = GuardSet::lock(shards_in(first, last));
    if len != 0 {
        let _ = disarm_demand_range_on_unmap(first, last, restore_demand_rw);
    }
    NON_WATCHED.clear_range(first, last);
    clear_reservations(first, last);
    set.for_stripes_mut(first, last, |a, b, g| {
        clear_stripe_tracking(g, a, b, true);
    });
    set
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // Stage C lazy demand-readback (`PAGE_NOACCESS`): intercept READ/WRITE
        // faults (including `safecopy` reads) ahead of `safecopy`'s failing exit
        // so GPU-authoritative blocks materialize transparently before any
        // reader observes zeros. Single atomic load fast-skip when inactive.
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && matches!(r.ExceptionInformation[0], READ | WRITE)
            && demand_active()
        {
            let at = r.ExceptionInformation[1];
            let block = at / BLOCK;
            if DEMAND.any(block, block + 1)
                && materialize_demand_block(block, r.ExceptionInformation[0] == WRITE, false)
            {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            // A thread that trapped on a hardware READ of a `PAGE_NOACCESS`
            // demand block right before another thread restored `PAGE_READWRITE`
            // and dropped `DEMAND_ACTIVE` to `0` (or re-armed `block` between
            // the top-level `demand_active()` check and `readable(at)`) must
            // materialize or resume cleanly ahead of `safecopy`'s failing exit
            // or `EXCEPTION_CONTINUE_SEARCH`.
            if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                && r.NumberParameters >= 2
                && r.ExceptionInformation[0] == READ
                && demand_ever_armed()
            {
                let at = r.ExceptionInformation[1];
                let block = at / BLOCK;
                for _ in 0..8 {
                    if DEMAND.any(block, block + 1)
                        && materialize_demand_block(block, false, false)
                    {
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                    if readable(at) {
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                    if !DEMAND.any(block, block + 1) {
                        // A concurrent disarm restores `PAGE_READWRITE` before
                        // clearing `DEMAND`; re-check `readable` once before
                        // breaking so an unmapped address pays no extra retries.
                        if readable(at) {
                            return EXCEPTION_CONTINUE_EXECUTION;
                        }
                        if !DEMAND.any(block, block + 1) {
                            break;
                        }
                    }
                }
                if readable(at) {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason) — or re-armed it `PAGE_NOACCESS` for Stage C demand.
        for _ in 0..8 {
            if demand_ever_armed()
                && DEMAND.any(block, block + 1)
                && materialize_demand_block(block, true, false)
            {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if !PROTECTED.any(block, block + 1) && writable(at) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            if open_fault_block(at) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if !PROTECTED.any(block, block + 1)
                && !(demand_ever_armed() && DEMAND.any(block, block + 1))
            {
                if writable(at) {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                if !PROTECTED.any(block, block + 1)
                    && !(demand_ever_armed() && DEMAND.any(block, block + 1))
                {
                    break;
                }
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
pub(super) fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Whether `at` is committed readable memory now (`PAGE_READWRITE`,
/// `PAGE_READONLY`, or their execute equivalents — excluding `PAGE_GUARD`).
pub(super) fn readable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && matches!(
            info.Protect,
            PAGE_READWRITE | PAGE_READONLY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE
        )
}

