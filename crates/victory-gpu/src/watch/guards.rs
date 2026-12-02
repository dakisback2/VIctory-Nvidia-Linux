//! Read-only page guard installation, alias protection, and landing tracking.

use super::*;

/// Whether per-4 KiB `LANDED` frame stamps need to be recorded. Only read by
/// `landed_lately` under opt-in `VICTORY_FILL_TITLE=1` (and unit tests);
/// skipping it in default runs avoids ~25,000 atomic touches/frame across 16
/// landing threads and multi-MiB `LandedPiece` allocations.
#[inline]
fn track_landed() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"))
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    if track_landed() {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::views::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    debug_assert!(pages.windows(2).all(|w| w[0] <= w[1]), "landed_beside requires sorted pages");
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either. Lock-free fast-reject when unaliased; otherwise
    // query all spans under a single `VIEWS` lock.
    let elsewhere: Vec<(usize, Vec<usize>)> = elsewhere_spans(spans);
    if track_landed() {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            let end = first + BLOCK / KERNEL_PAGE;
            let start_idx = pages.partition_point(|&p| p < first);
            for &page in &pages[start_idx..] {
                if page >= end {
                    break;
                }
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    // Fold sorted 4 KiB pages into `(64 KiB block, 16-bit part mask)` outside
    // the global `JOURNAL` write lock to minimize hold time.
    let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
    for &page in pages {
        let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
        match blocks.last_mut() {
            Some((last, parts)) if *last == block => *parts |= part,
            _ => blocks.push((block, part)),
        }
    }
    let mut before = Vec::with_capacity(blocks.len());
    let noted = {
        let mut j = journal_mut();
        let now = next_asking();
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (_, others) in &elsewhere {
            for &other in others {
                j.note(other / PAGE, WHOLE, now);
            }
        }
        now
    };
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped_all(spans);
    if !elsewhere.is_empty() {
        let other_spans: Vec<(usize, usize)> = elsewhere.into_iter().flat_map(|(_, others)| others).map(|o| (o, BLOCK)).collect();
        crate::descriptor::host::remapped_all(&other_spans);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (mut cur, last) = (at / BLOCK, (at + len - 1) / BLOCK + 1);
    while cur < last {
        let to = (((cur >> STRIPE_SHIFT) + 1) << STRIPE_SHIFT).min(last);
        let g = guard_lock(guard_shard(cur));
        if !(cur..to).all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b)) {
            return false;
        }
        cur = to;
    }
    true
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
#[cfg(test)]
pub(super) fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    guard_with_publishable(start, end).map(|(written, _)| written)
}

/// Like [`guard`], additionally returning the subset of blocks in `[start, end)`
/// that became `clean` or `held` during this call and can be published into
/// [`PUBLISHED`] once the journal notes `written` (skipping resting, foreign,
/// and `left_alone` blocks so callers do not re-lock `GUARDS` needlessly).
pub(super) fn guard_with_publishable(start: usize, end: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let light_on = light();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1)
            || PLACEHOLDERS.any(first, first + 1)
            || VIEW_BLOCKS.any(first, first + 1)
            || (demand_active() && DEMAND.any(first, first + 1))
            || crate::views::is_mapped_view(start, end.saturating_sub(start))
            || {
                let g = guard_lock_timed(guard_shard(first));
                g.protected.contains(first) || g.absent.contains(first)
            });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let rest = rest();
    let mut all_written = Vec::new();
    let mut all_publishable = Vec::new();
    let mut all_clean = true;
    // Process `[first, last)` one 4 MiB shard stripe (one 64-block word) at a
    // time so concurrent refresh, landing, heap-sync, and VEH threads run
    // `VirtualProtect` in parallel across independent shards.
    let mut cur = first;
    let mut need: Vec<usize> = Vec::new();
    let mut deferred_aliases: Vec<(usize, Vec<usize>)> = Vec::new();
    while cur < last {
        let w = cur >> STRIPE_SHIFT;
        let word_base = w << STRIPE_SHIFT;
        let to = (word_base + 64).min(last);
        let stripe_mask = in_word(word_base, cur, to);
        // Lock-free skip for clean/held stripes: every block with its bit in
        // `PUBLISHED` is guaranteed clean or a known placeholder hole (`held`),
        // so `guard()` has no work to do on `[cur, to)`.
        if light_on && (PUBLISHED.word_load(w) & stripe_mask) == stripe_mask {
            cur = to;
            continue;
        }
        let s = guard_shard(cur);
        let mut g = guard_lock_timed(s);
        let mut clean_w = g.clean.word(w) & stripe_mask;
        if clean_w == stripe_mask {
            if light_on {
                let missing = clean_w & !PUBLISHED.word_load(w);
                if missing != 0 {
                    all_publishable.extend(BitsOf(missing).map(|bit| word_base + bit));
                }
            }
            cur = to;
            continue;
        }
        all_clean = false;
        let mut absent_w = g.absent.word(w) & stripe_mask;
        let unsure_w = if absent_w != 0 {
            absent_w & !g.held.word(w)
        } else {
            0
        };
        if unsure_w != 0 {
            drop(g);
            let mut came: Vec<(usize, bool)> = Vec::new();
            let mut hold: Vec<usize> = Vec::new();
            let mut uncommitted_until = cur;
            let hold_holes = known_holes();
            for bit in BitsOf(unsure_w) {
                let block = word_base + bit;
                // One question for the blocks of a region.
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                    #[cfg(feature = "diagnostics")]
                    tally(9, 1);
                }
                if block >= uncommitted_until {
                    // The hole may have been given up, and its address be the
                    // title's heap's, or code's, now: not ours to guard.
                    came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
                } else if hold_holes && placeholder_checked(block, true) {
                    hold.push(block);
                }
            }
            g = guard_lock_timed(s);
            for block in hold {
                if g.absent.contains(block) && !g.held.contains(block) {
                    g.held.insert(block);
                }
            }
            for &(block, view) in &came {
                if g.absent.remove(block) && !view {
                    g.foreign.insert(block);
                    VIEW_BLOCKS.clear(block);
                }
            }
            clean_w = g.clean.word(w) & stripe_mask;
            absent_w = g.absent.word(w) & stripe_mask;
        }
        // The stripe's blocks that are neither clean, known holes, nor armed
        // `PAGE_NOACCESS` for lazy GPU demand readback (`DEMAND`).
        let demand_w = if demand_active() {
            DEMAND.word_load(w) & stripe_mask
        } else {
            0
        };
        let written_w = stripe_mask & !(clean_w | absent_w | demand_w);
        let mut pub_w = if light_on {
            (clean_w | (absent_w & g.held.word(w))) & !PUBLISHED.word_load(w)
        } else {
            0
        };
        if written_w == 0 {
            if pub_w != 0 {
                all_publishable.extend(BitsOf(pub_w).map(|bit| word_base + bit));
            }
            cur = to;
            continue;
        }
        let prot_w = g.protected.word(w);
        need.clear();
        deferred_aliases.clear();
        let mut need_mask = 0u64;
        for bit in BitsOf(written_w) {
            let block = word_base + bit;
            if (prot_w >> bit) & 1 != 0 {
                // Read-only by way of another view of its page, or not clean
                // because one could not be made so.
                if cover_in_shard(&mut g, s, block, block + 1, &mut deferred_aliases) {
                    g.clean.insert(block);
                    if light_on {
                        pub_w |= 1u64 << bit;
                    }
                }
            } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
                need.push(block);
                need_mask |= 1u64 << bit;
            }
        }
        if !need.is_empty() {
            protect_needed_in_shard(&mut g, s, &need, &mut deferred_aliases);
            if light_on {
                pub_w |= (g.clean.word(w) | g.held.word(w)) & need_mask;
            }
        }
        if pub_w != 0 {
            all_publishable.extend(BitsOf(pub_w).map(|bit| word_base + bit));
        }
        drop(g);
        if !deferred_aliases.is_empty() {
            let mut mask = 1u64 << s;
            for (_, others) in &deferred_aliases {
                for &other in others {
                    mask |= 1u64 << guard_shard(other / BLOCK);
                }
            }
            let mut set = GuardSet::lock_timed(mask);
            for (block, others) in deferred_aliases.drain(..) {
                if !set.shard(s).protected.contains(block) {
                    continue;
                }
                let mut covered = true;
                for other in others {
                    let ob = other / BLOCK;
                    covered &= protect_alias(set.for_block_mut(ob), ob);
                }
                if covered {
                    set.shard_mut(s).clean.insert(block);
                    if light_on {
                        all_publishable.push(block);
                    }
                }
            }
        }
        all_written.extend(BitsOf(written_w).map(|bit| word_base + bit));
        cur = to;
    }
    #[cfg(feature = "diagnostics")]
    tally(if all_clean { 3 } else { 4 }, 1);
    let _ = all_clean;
    Some((all_written, all_publishable))
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
pub(super) fn is_view(start: usize, end: usize) -> bool {
    if start < end && crate::views::is_mapped_view(start, end - start) {
        return true;
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Protects sorted `need` blocks (all within `shard` and none currently in
/// `g.protected`, `g.foreign`, `g.left_alone`, or `g.rests`), coalescing
/// multiple runs across intervening already-`g.protected` (`PAGE_READONLY`)
/// blocks into a single `VirtualProtect` call to avoid repeated Wine
/// `virtual_mutex` / kernel `mmap_lock` + TLB shootdowns.
pub(super) fn protect_needed_in_shard(
    g: &mut Guards,
    shard: usize,
    need: &[usize],
    deferred_aliases: &mut Vec<(usize, Vec<usize>)>,
) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    // Build maximal contiguous runs from sorted `need` (all blocks lie inside a
    // single 64-block stripe, so at most 32 disjoint runs can exist).
    let mut runs_buf = [(0usize, 0usize); 32];
    let mut run_count = 0usize;
    for &b in need {
        if run_count > 0 && runs_buf[run_count - 1].1 == b {
            runs_buf[run_count - 1].1 = b + 1;
        } else {
            debug_assert!(run_count < runs_buf.len());
            runs_buf[run_count] = (b, b + 1);
            run_count += 1;
        }
    }
    let runs = &runs_buf[..run_count];
    let mut i = 0;
    while i < runs.len() {
        // Only bridge runs whose blocks are already known view memory and whose
        // intervening gap blocks are all currently `g.protected` (guaranteed
        // committed `PAGE_READONLY` while we hold this shard lock).
        let mut j = i + 1;
        if VIEW_BLOCKS.all(runs[i].0, runs[i].1) {
            while j < runs.len()
                && VIEW_BLOCKS.all(runs[j].0, runs[j].1)
                && g.protected.all(runs[j - 1].1, runs[j].0)
            {
                j += 1;
            }
        }
        let group = &runs[i..j];
        i = j;
        if group.len() == 1 {
            let (from, to) = group[0];
            protect_in_shard(g, shard, from, to, deferred_aliases);
            continue;
        }
        let span_from = group[0].0;
        let span_to = group[group.len() - 1].1;
        for &(r_from, r_to) in group {
            for block in r_from..r_to {
                PROTECTED.set(block);
            }
        }
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; bridge blocks are already `PAGE_READONLY`
        // under this shard lock and `need` blocks are writable view memory.
        let done = unsafe {
            VirtualProtect(
                (span_from * BLOCK) as *const _,
                (span_to - span_from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        #[cfg(feature = "diagnostics")]
        {
            let blocks: usize = group.iter().map(|&(a, b)| b - a).sum();
            tally(5, blocks as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            for &(r_from, r_to) in group {
                g.protected.insert_all(r_from..r_to);
                g.clean.insert_all(r_from..r_to);
                VIEW_BLOCKS.set_range(r_from, r_to);
                cover_in_shard(g, shard, r_from, r_to, deferred_aliases);
            }
            continue;
        }
        if done {
            // Unexpected non-RW/RO protection on the first block: restore it
            // and fall back per contiguous run so bridge blocks stay RO.
            // SAFETY: restoring the protection just returned for `span_from`.
            unsafe {
                VirtualProtect((span_from * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        // Clear `PROTECTED` only for the unguarded `need` runs (leaving bridge
        // blocks untouched) and fall back to protecting each contiguous run.
        for &(r_from, r_to) in group {
            PROTECTED.clear_range(r_from, r_to);
        }
        for &(r_from, r_to) in group {
            protect_in_shard(g, shard, r_from, r_to, deferred_aliases);
        }
    }
}

/// Makes blocks `[from, to)` (all within shard `shard`) read-only and covers
/// their aliases; any block with an alias in a different shard is deferred into
/// `deferred_aliases` (kept non-clean until all shards are locked in ascending
/// order).
pub(super) fn protect_in_shard(
    g: &mut Guards,
    shard: usize,
    from: usize,
    to: usize,
    deferred_aliases: &mut Vec<(usize, Vec<usize>)>,
) {
    protect_here(g, from, to);
    cover_in_shard(g, shard, from, to, deferred_aliases);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
pub(super) fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)` (all in shard `shard`), covers other views in
/// the same shard immediately and defers cross-shard aliases into
/// `deferred_aliases` (clearing `clean` until the cross-shard pass finishes).
pub(super) fn cover_in_shard(
    g: &mut Guards,
    shard: usize,
    from: usize,
    to: usize,
    deferred_aliases: &mut Vec<(usize, Vec<usize>)>,
) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        if others.iter().all(|&other| guard_shard(other / BLOCK) == shard) {
            let mut covered = true;
            for other in others {
                covered &= protect_alias(g, other / BLOCK);
            }
            if !covered {
                all = false;
                g.clean.remove(block);
            }
        } else {
            all = false;
            g.clean.remove(block);
            deferred_aliases.push((block, others));
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
pub(super) fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    g.aliased.insert(block);
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) || g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        VIEW_BLOCKS.set(block);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
pub(super) fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
        VirtualProtect, VirtualQuery,
    };
    if from >= to {
        return;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SetProtect {
        Protected,
        Foreign,
        Uncommitted,
    }
    let set = |from: usize, to: usize| -> SetProtect {
        // Ahead of the protection (`PROTECTED`).
        PROTECTED.set_range(from, to);
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let ok = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        let res = if !ok {
            SetProtect::Uncommitted
        } else if !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            SetProtect::Foreign
        } else {
            SetProtect::Protected
        };
        if res != SetProtect::Protected {
            PROTECTED.clear_range(from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        res
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
        VIEW_BLOCKS.set_range(from, to);
    };
    let mark_absent = |g: &mut Guards, from: usize, to: usize| {
        g.absent.insert_all(from..to);
        VIEW_BLOCKS.set_range(from, to);
        if known_holes() {
            if PLACEHOLDERS.all(from, to) {
                g.held.insert_all(from..to);
            } else {
                for block in from..to {
                    if placeholder_checked(block, true) {
                        g.held.insert(block);
                    }
                }
            }
        }
    };
    let protect_fallback = |g: &mut Guards, from: usize, to: usize| {
        let mut block = from;
        while block < to {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
            if n == 0 {
                block += 1;
                continue;
            }
            let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK;
            if matches!(info.State, MEM_RESERVE | MEM_FREE) {
                if region_end > block {
                    let run_end = region_end.min(to);
                    mark_absent(g, block, run_end);
                    block = run_end;
                } else {
                    // Partly uncommitted 64 KiB block: leave unguarded and not absent.
                    block += 1;
                }
                continue;
            }
            if info.State == MEM_COMMIT {
                if matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY) {
                    if region_end > block {
                        let run_end = region_end.min(to);
                        if set(block, run_end) == SetProtect::Protected {
                            note(g, block, run_end);
                        } else {
                            for b in block..run_end {
                                if set(b, b + 1) == SetProtect::Protected {
                                    note(g, b, b + 1);
                                }
                            }
                        }
                        block = run_end;
                    } else {
                        // First sub-page committed, rest of 64 KiB block differs: probe single block.
                        if set(block, block + 1) == SetProtect::Protected {
                            note(g, block, block + 1);
                        }
                        block += 1;
                    }
                } else {
                    // Foreign protection (code / guard / NOACCESS): skip without altering it.
                    block = region_end.max(block + 1).min(to);
                }
                continue;
            }
            block += 1;
        }
    };
    // Partly-mapped placeholder stripes: split lock-free by `views::MAPPED_VIEWS`
    // so mapped runs take 1 `VirtualProtect` each and known `PLACEHOLDERS` gaps
    // are marked absent+held without `VirtualQuery` syscalls.
    if to - from > 1 {
        let (any_mapped, all_mapped) = crate::views::mapped_blocks_state(from, to);
        if any_mapped && !all_mapped {
            let hold_holes = known_holes();
            let mut cur = from;
            for (r_from, r_to) in crate::views::mapped_runs_in_blocks(from, to) {
                if cur < r_from {
                    if hold_holes && PLACEHOLDERS.all(cur, r_from) {
                        mark_absent(g, cur, r_from);
                    } else {
                        protect_fallback(g, cur, r_from);
                    }
                }
                if set(r_from, r_to) == SetProtect::Protected {
                    note(g, r_from, r_to);
                } else {
                    protect_fallback(g, r_from, r_to);
                }
                cur = r_to;
            }
            if cur < to {
                if hold_holes && PLACEHOLDERS.all(cur, to) {
                    mark_absent(g, cur, to);
                } else {
                    protect_fallback(g, cur, to);
                }
            }
            return;
        }
    }
    match set(from, to) {
        SetProtect::Protected => {
            note(g, from, to);
            return;
        }
        SetProtect::Foreign if to - from == 1 => return,
        SetProtect::Uncommitted if to - from == 1 => {
            // A 64 KiB `MEM_RESERVE_PLACEHOLDER` block is whole-block granular;
            // failed `VirtualProtect` already proves it is uncommitted.
            if PLACEHOLDERS.any(from, from + 1) {
                mark_absent(g, from, from + 1);
                return;
            }
            let u = uncommitted_end(from);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
            if from < u {
                mark_absent(g, from, from + 1);
            }
            return;
        }
        SetProtect::Foreign | SetProtect::Uncommitted => {}
    }
    protect_fallback(g, from, to);
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
pub(super) fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Attempts to open guarded blocks of `[start, end)` inside `set`. If an
/// aliased view lies in a shard not locked in `set`, returns `Err(extra_mask)`
/// without mutating anything so the caller can re-lock the union in ascending
/// shard order.
pub(super) fn try_open_in_set(set: &mut GuardSet, start: usize, end: usize) -> Result<usize, u64> {
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK).min(Bits::MAX_BLOCKS);
    if first >= last {
        return Ok(0);
    }
    let need = shards_in(first, last);
    if need & !set.mask() != 0 {
        return Err(need);
    }
    let mut aliased = Vec::new();
    set.for_each_mut(|_, g| {
        aliased.extend(g.aliased.range(first..last));
    });
    let mut alias_targets: Vec<(usize, Vec<usize>)> = Vec::new();
    if !aliased.is_empty() {
        let mut extra = 0u64;
        for block in aliased {
            let others: Vec<usize> = crate::views::pages_of(block * BLOCK).into_iter().map(|o| o / BLOCK).collect();
            for &other in &others {
                let bit = 1u64 << guard_shard(other);
                if set.mask() & bit == 0 {
                    extra |= bit;
                }
            }
            alias_targets.push((block, others));
        }
        if extra != 0 {
            return Err(extra);
        }
    }
    let mut blocks: Vec<usize> = Vec::new();
    set.for_each_mut(|_, g| {
        blocks.extend(g.protected.range(first..last));
    });
    let here = blocks.len();
    if !alias_targets.is_empty() {
        let one = open_one_view();
        for (block, others) in alias_targets {
            set.for_block_mut(block).aliased.remove(block);
            for other in others {
                if one {
                    // Before the first can be written.
                    set.for_block_mut(other).clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                let og = set.for_block_mut(other);
                og.aliased.remove(other);
                if !(first..last).contains(&other) && og.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard_set(set, &mut blocks);
    Ok(here)
}

/// Gives write access back to the guarded blocks of `[start, end)` and notes
/// them written, locking only the shards touched (plus any cross-shard aliases,
/// strictly in ascending shard order).
pub(super) fn open_range(start: usize, end: usize, timed: bool) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut mask = shards_in(first, last);
    loop {
        let mut set = if timed {
            GuardSet::lock_timed(mask)
        } else {
            GuardSet::lock(mask)
        };
        match try_open_in_set(&mut set, start, end) {
            Ok(here) => return here,
            Err(extra) => mask |= extra,
        }
    }
}

/// VEH fast path: opens the single guarded block at `at` and notes it opened
/// (`Guards::opened`) while holding only its shard lock when unaliased.
pub(super) fn open_fault_block(at: usize) -> bool {
    let block = at / BLOCK;
    let s = guard_shard(block);
    {
        let mut g = guard_lock(s);
        if !g.aliased.contains(block) {
            if !g.protected.contains(block) {
                return false;
            }
            g.protected.remove(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
            unprotect_blocks(&[block]);
            g.opened(block);
            return true;
        }
    }
    let mut mask = 1u64 << s;
    loop {
        let mut set = GuardSet::lock(mask);
        match try_open_in_set(&mut set, at, at + 1) {
            Ok(opened) => {
                if opened != 0 {
                    set.shard_mut(s).opened(block);
                }
                return opened != 0;
            }
            Err(extra) => mask |= extra,
        }
    }
}

/// Gives write access back to `blocks` across `set`, clearing `protected`,
/// `clean`, and `PUBLISHED` for all of them before any `VirtualProtect(RW)`.
pub(super) fn unguard_set(set: &mut GuardSet, blocks: &mut [usize]) {
    if blocks.is_empty() {
        return;
    }
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks.iter() {
        let g = set.for_block_mut(block);
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    if blocks.len() > 1 {
        blocks.sort_unstable();
    }
    unprotect_blocks(blocks);
}

/// Restores `PAGE_READWRITE` and clears `PROTECTED` for `blocks` (sorted when
/// length > 1), coalescing contiguous runs into single `VirtualProtect` calls.
fn unprotect_blocks(blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if blocks.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // Coalesce contiguous runs into a single VirtualProtect call (falling back
    // block-by-block if a run crosses allocation boundaries or unexpected protection).
    let unprotect_one = |block: usize| {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    };
    let mut i = 0;
    while i < blocks.len() {
        let from = blocks[i];
        let mut to = from + 1;
        i += 1;
        while i < blocks.len() && blocks[i] <= to {
            if blocks[i] == to {
                to += 1;
            }
            i += 1;
        }
        if to - from == 1 {
            unprotect_one(from);
            continue;
        }
        let mut old = 0;
        // SAFETY: contiguous blocks we made read-only.
        let ok = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READWRITE, &mut old) } != 0;
        if ok && matches!(old, PAGE_READONLY | PAGE_READWRITE) {
            PROTECTED.clear_range(from, to);
        } else {
            if ok {
                // SAFETY: restore unexpected protection on the first block; other
                // blocks in the run were ours and are handled block-by-block below.
                unsafe { VirtualProtect((from * BLOCK) as *const _, BLOCK, old, &mut old) };
            }
            for block in from..to {
                unprotect_one(block);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    tally(8, started.elapsed().as_nanos() as u64);
}

