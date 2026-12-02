use super::*;

/// The numbers of [`HostList::epoch`].
pub(super) fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
#[cfg(feature = "diagnostics")]
pub(super) static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
#[cfg(feature = "diagnostics")]
pub(super) static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts into [`SPLIT`].
#[cfg(feature = "diagnostics")]
pub(super) struct Split(pub(super) std::cell::Cell<std::time::Instant>);

#[cfg(feature = "diagnostics")]
impl Split {
    pub(super) fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    pub(super) fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    pub(super) fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the preparing, per frame, for the frame-rate line.
#[cfg(feature = "diagnostics")]
pub(super) fn split_line(frames: f64) {
    let ms: Vec<f64> = SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let f: Vec<f64> = FLUSHES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    tracing::info!(
        "preparing per frame, the submitting thread: {:.1} ms asking the write watch ({:.1} of them finding what to ask), {:.1} putting the title's bytes under flights' \
         writes, {:.1} in the lists' steps (refreshes {:.1} in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on \
         several threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies in the \
         card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the submission lock, {:.1} \
         planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is swept; at the end {:.1} waiting \
         for the heaps' records; asked early by a thread of its own {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
        e[0],
        e[1] / 1e3,
    );
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
pub(super) fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

pub(super) fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}


/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(super) struct Batch {
    pub(super) refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    pub(super) index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be, mapped to their title-memory `[from, to)` span.
    pub(super) textures: ByCopy<(usize, usize)>,
    /// Those due ([`Batch::refresh_textures`]).
    pub(super) due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    pub(super) placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    pub(super) fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    pub(super) ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    pub(super) front: bool,
    /// Per-shadow sorted disjoint title-address ranges populated on the GPU by
    /// `card_steps` in this submission, skipped during CPU refreshes so CPU
    /// never overwrites or races GPU-populated sub-ranges.
    pub(super) own_covered: Option<std::sync::Arc<ByCopy<Vec<(usize, usize)>>>>,
    /// 1-entry cache of the last `(shadow_key, from, to)` hit in `ahead`.
    last_ahead: (usize, usize, usize),
    /// Deduplicated `(shadow_ptr, address, len)` `Step::GpuWrite` declarations
    /// recorded during `run_deferred`, fused with `declared` to avoid a
    /// redundant `declared_writes(runs)` pass and duplicate `Shadow::writing` locks.
    seen_writes: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    declared_places: ByCopy<usize>,
    declared: Vec<Declared>,
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
pub(super) fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
pub(super) fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
#[cfg(test)]
pub(super) fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// What a step is to the copies' refreshes, for [`written_spans`].
pub(super) enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    Title,
    Nothing,
    /// Another part of the submission begins.
    #[cfg_attr(not(test), allow(dead_code))]
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
pub(super) fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}


/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
pub(super) fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
pub(super) fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

/// Partitions `spans` in O(N) so all entries with `to - from >= min_len` come
/// first, then sorts only that large prefix descending by span length.
/// Avoids sorting thousands of `< 512 KiB` spans on every world submission.
fn partition_large_first(
    spans: &mut [(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
    min_len: usize,
) -> usize {
    let mut split = 0usize;
    for i in 0..spans.len() {
        if spans[i].2 - spans[i].1 >= min_len {
            if i != split {
                spans.swap(i, split);
            }
            split += 1;
        }
    }
    if split > 1 {
        spans[..split].sort_unstable_by_key(|&(_, from, to)| std::cmp::Reverse(to - from));
    }
    split
}

impl Batch {
    pub(super) fn set_own_covered(&mut self, own: Option<&card_steps::Taken>) {
        if let Some(own) = own
            && !own.covered_map().is_empty()
        {
            self.own_covered = Some(std::sync::Arc::new(own.covered_map().clone()));
        }
    }

    #[inline]
    fn covered_of(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &[(usize, usize)] {
        let Some(map) = &self.own_covered else {
            return &[];
        };
        map.get(&(std::sync::Arc::as_ptr(shadow) as usize)).map_or(&[], Vec::as_slice)
    }

    pub(super) fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if key == self.last_ahead.0 && self.last_ahead.1 <= address && end <= self.last_ahead.2 {
            return;
        }
        if let Some(&(from, to)) = self.ahead.get(&key)
            && from <= address
            && end <= to
        {
            self.last_ahead = (key, from, to);
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Records a `Step::GpuWrite` declaration for this submission, returning
    /// `true` only the first time `(shadow, address, len)` is seen so
    /// duplicate `Shadow::writing` locks and a separate `declared_writes(runs)`
    /// scan are both eliminated.
    pub(super) fn note_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.seen_writes.insert((key, address, len)) {
            return false;
        }
        let i = *self.declared_places.entry(key).or_insert_with(|| {
            self.declared.push((shadow.clone(), Vec::new()));
            self.declared.len() - 1
        });
        self.declared[i].1.push((address, address + len));
        true
    }

    /// Takes the deduplicated shader-write declarations collected during
    /// `run_deferred`.
    pub(super) fn take_declared(&mut self) -> Vec<Declared> {
        std::mem::take(&mut self.declared)
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    pub(super) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        if self.front && self.refreshes.is_empty() {
            return;
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead.remove(&key);
            if self.last_ahead.0 == key {
                self.last_ahead = (0, 0, 0);
            }
        }
        let Some(at) = self.index.remove(&key) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let skip = self.covered_of(&shadow);
        if !(crate::watch::light() && shadow.nothing_new_excluding(from, to - from, skip)) {
            Self::update_excluding(&shadow, from, to, skip);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, excluding `skip` sub-ranges, timed.
    pub(super) fn update_excluding(shadow: &crate::shadow::Shadow, from: usize, to: usize, skip: &[(usize, usize)]) {
        let started = std::time::Instant::now();
        let copied = shadow.update_excluding(from, to - from, skip);
        let us = started.elapsed().as_micros() as u64;
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    #[cfg(test)]
    pub(super) fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures
            .insert(std::sync::Arc::as_ptr(staging) as *const () as usize, (0, usize::MAX))
            .is_none()
    }

    /// As [`Batch::texture_due`], recording the staging texture's title-memory
    /// range so [`Batch::title_written_range`] only invalidates overlapping textures.
    pub(super) fn texture_due_staging(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        let (at, len) = staging.memory();
        self.textures
            .insert(std::sync::Arc::as_ptr(staging) as usize, (at, at.saturating_add(len)))
            .is_none()
    }

    /// Before a step that writes title memory anywhere: pending refreshes are
    /// done first, and textures are checked again after it.
    pub(super) fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.textures.clear();
    }

    /// Before a step that writes only `[dst, end)` in title memory: flushes
    /// pending refreshes/textures only if any overlap `[dst, end)` (or its
    /// aliased views), and retains all non-overlapping `ahead` and `textures`
    /// entries so later lists do not trigger redundant refresh flushes.
    pub(super) fn title_written_range(&mut self, dst: usize, end: usize) {
        if dst >= end {
            return;
        }
        const BLOCK: usize = 64 << 10;
        let mut written: Vec<(usize, usize)> = vec![(dst, end)];
        for (_, others) in crate::views::shown_elsewhere(dst & !(BLOCK - 1), end) {
            for other in others {
                written.push((other, other.saturating_add(BLOCK)));
            }
        }
        let hits = |from: usize, to: usize| written.iter().any(|&(a, b)| a < to && from < b);
        if self.due.iter().any(|s| {
            let (at, len) = s.memory();
            hits(at, at.saturating_add(len))
        }) {
            self.refresh_textures();
        }
        if self.refreshes.iter().any(|&(_, from, to)| hits(from, to)) {
            self.flush();
        }
        self.ahead.retain(|_, &mut (from, to)| !hits(from, to));
        self.last_ahead = (0, 0, 0);
        self.textures.retain(|_, &mut (at, to)| !hits(at, to));
    }
}

/// Pre-collected `refresh_front` refresh spans and candidate texture stagings
/// gathered during the submission's `pre_ask_ranges` pass so `refresh_front`
/// avoids re-locking and re-scanning all lists when `card_steps` did not alter
/// `Step::Refresh` / `Step::GpuWrite` ordering.
pub(super) struct PreFront {
    pub(super) spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

impl Batch {
    /// Runs [`Self::refresh_front`] using spans/textures already collected in
    /// the submission's single pre-scan pass, folding in `own.list()`'s
    /// refreshes when present.
    pub(super) fn refresh_front_precollected(&mut self, pre: PreFront, own: Option<&card_steps::Taken>) {
        let mut spans = pre.spans;
        if let Some(own) = own {
            for step in &own.list().deferred().copies {
                if let Step::Refresh(shadow, at, len) = step {
                    let end = *at + *len;
                    if let Some((_, from, to)) = spans.iter_mut().find(|(s, ..)| std::sync::Arc::ptr_eq(s, shadow)) {
                        *from = (*from).min(*at);
                        *to = (*to).max(end);
                    } else {
                        spans.push((shadow.clone(), *at, end));
                    }
                }
            }
        }
        let mut due = Vec::new();
        if wide_textures() {
            for staging in pre.textures {
                if self.texture_due_staging(&staging) {
                    due.push(staging);
                }
            }
        }
        self.refresh_front_exec(spans, due);
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    pub(super) fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize], own: Option<&card_steps::Taken>) {
        // Stream directly into per-copy `(shadow, from, to)` spans without
        // allocating an intermediate `Vec<Touch>` or hashing each copy twice.
        let mut at_idx: ByCopy<usize> = ByCopy::default();
        let mut entries: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u32)> = Vec::new();
        let mut due = Vec::new();
        let mut part = 1u32;
        let mut last_key = 0usize;
        let mut last_i = usize::MAX;
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            let own_bits = own.and_then(|o| o.bits_for(list));
            for (i, step) in list.deferred().copies.iter().enumerate() {
                match step {
                    Step::Refresh(..) if card_steps::Taken::bit_set(own_bits, i) => {}
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let idx = if key == last_key && last_i != usize::MAX {
                            last_i
                        } else {
                            let idx = *at_idx.entry(key).or_insert_with(|| {
                                entries.push((shadow.clone(), usize::MAX, 0, 0));
                                entries.len() - 1
                            });
                            last_key = key;
                            last_i = idx;
                            idx
                        };
                        let e = &mut entries[idx];
                        if e.3 != part {
                            e.1 = e.1.min(*at);
                            e.2 = e.2.max(*at + *len);
                        }
                    }
                    Step::GpuWrite(shadow, ..) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let idx = if key == last_key && last_i != usize::MAX {
                            last_i
                        } else {
                            let idx = *at_idx.entry(key).or_insert_with(|| {
                                entries.push((shadow.clone(), usize::MAX, 0, 0));
                                entries.len() - 1
                            });
                            last_key = key;
                            last_i = idx;
                            idx
                        };
                        entries[idx].3 = part;
                    }
                    Step::Texture(staging) if wide_textures() && self.texture_due_staging(staging) => {
                        due.push(staging.clone());
                    }
                    _ => {}
                }
            }
        }
        let spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = entries
            .into_iter()
            .filter_map(|(shadow, from, to, _)| (from < to).then_some((shadow, from, to)))
            .collect();
        self.refresh_front_exec(spans, due);
    }

    fn refresh_front_exec(
        &mut self,
        mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
    ) {
        self.front = true;
        self.ahead.reserve(spans.len());
        for (shadow, from, to) in &spans {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        }
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless there are very
        // many: then beside the others.
        const FEW: usize = 32;
        let many = spans.len() > FEW;
        let own_covered = self.own_covered.as_deref();
        if !many {
            #[cfg(feature = "diagnostics")]
            let all = spans.len();
            spans.retain(|(shadow, from, to)| {
                let skip = own_covered
                    .and_then(|m| m.get(&(std::sync::Arc::as_ptr(shadow) as usize)))
                    .map_or(&[][..], Vec::as_slice);
                !shadow.nothing_new_excluding(*from, *to - *from, skip)
            });
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        // Schedule largest spans (e.g. the 174 MiB heap) first so workers never
        // stall waiting on a large span started near the tail of the flush.
        // When `many`, partition `>= LARGE_SPAN` in O(N) and sort only those
        // large spans instead of sorting thousands of small spans.
        const LARGE_SPAN: usize = 512 << 10;
        let large_count = if many {
            partition_large_first(&mut spans, LARGE_SPAN)
        } else {
            if spans.len() > 1 {
                spans.sort_unstable_by_key(|&(_, from, to)| std::cmp::Reverse(to - from));
            }
            spans.len()
        };
        let ahead = !crate::watch::is_kept() && spans.len() > 1;
        if ahead {
            let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
            crate::watch::ask_ahead(&ranges);
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let small_count = spans.len() - large_count;
        const SMALL_CHUNK: usize = 16;
        let small_jobs = small_count.div_ceil(SMALL_CHUNK);
        crate::shadow::wide_each(due.len() + large_count + small_jobs, |i| {
            // The textures first: they are the longer pieces.
            let Some(j) = i.checked_sub(due.len()) else {
                due[i].refresh();
                return;
            };
            let skip_of = |shadow: &std::sync::Arc<crate::shadow::Shadow>| -> &[(usize, usize)] {
                own_covered
                    .and_then(|m| m.get(&(std::sync::Arc::as_ptr(shadow) as usize)))
                    .map_or(&[], Vec::as_slice)
            };
            if j < large_count {
                let (shadow, from, to) = &spans[j];
                let skip = skip_of(shadow);
                if many && shadow.nothing_new_excluding(*from, *to - *from, skip) {
                    #[cfg(feature = "diagnostics")]
                    FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Self::update_excluding(shadow, *from, *to, skip);
                return;
            }
            let k = j - large_count;
            let start = large_count + k * SMALL_CHUNK;
            let end = (start + SMALL_CHUNK).min(spans.len());
            #[cfg(feature = "diagnostics")]
            let mut skipped = 0u64;
            for (shadow, from, to) in &spans[start..end] {
                let skip = skip_of(shadow);
                if many && shadow.nothing_new_excluding(*from, *to - *from, skip) {
                    #[cfg(feature = "diagnostics")]
                    {
                        skipped += 1;
                    }
                    continue;
                }
                Self::update_excluding(shadow, *from, *to, skip);
            }
            #[cfg(feature = "diagnostics")]
            if skipped > 0 {
                FLUSHES[2].fetch_add(skipped, Ordering::Relaxed);
            }
        });
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed0 = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before[0]);
        let summed2 = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before[1]);
        PREPARING[2].fetch_sub(summed2, Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed0, Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `own` names are not done on the CPU.
    pub(super) fn refresh_ahead(&mut self, runs: &[&HostList], own: Option<&card_steps::Taken>) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            let own_bits = own.and_then(|o| o.bits_for(list));
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(..) if card_steps::Taken::bit_set(own_bits, i) => Touch::Nothing,
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if card_steps::Taken::bit_set(own_bits, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => {
                        touches.push(Touch::Title);
                        break 'steps;
                    }
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        let own_covered = self.own_covered.as_deref();
        crate::shadow::wide_each(due.len(), |i| {
            let (shadow, from, to) = &due[i];
            let skip = own_covered
                .and_then(|m| m.get(&(std::sync::Arc::as_ptr(shadow) as usize)))
                .map_or(&[][..], Vec::as_slice);
            if !shadow.nothing_new_excluding(*from, *to - *from, skip) {
                Self::update_excluding(shadow, *from, *to, skip);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    pub(super) fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 32;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW || !wide_refresh() {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            // Fills are pure title->upload reads (zero `VirtualProtect` /
            // `JOURNAL` locks), so fan out across the 16-thread `victory-under`
            // pool instead of the 6-thread `victory-wide` pool.
            let fills = std::mem::take(&mut self.fills);
            let part = (fills.len() / 16).clamp(16, 64);
            crate::land::each_under(fills.len().div_ceil(part), &|i| {
                let start = i * part;
                let end = (start + part).min(fills.len());
                for &(dst, src, len) in &fills[start..end] {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    pub(super) fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    pub(super) fn flush(&mut self) {
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 32;
        let light = crate::watch::light();
        let own_covered = self.own_covered.as_deref();
        if light && self.refreshes.len() <= FEW {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            self.refreshes.retain(|(shadow, from, to)| {
                let skip = own_covered
                    .and_then(|m| m.get(&(std::sync::Arc::as_ptr(shadow) as usize)))
                    .map_or(&[][..], Vec::as_slice);
                !shadow.nothing_new_excluding(*from, *to - *from, skip)
            });
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = !crate::watch::is_kept() && self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 2 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // Schedule largest spans first with dedicated 1-span jobs for
                // `>= 512 KiB` ranges ahead of 16-span small chunks (matching
                // `refresh_front`) so a huge heap never stalls behind small work.
                let mut refreshes = std::mem::take(&mut self.refreshes);
                let many = refreshes.len() > FEW;
                const LARGE_SPAN: usize = 512 << 10;
                let large_count = if many {
                    partition_large_first(&mut refreshes, LARGE_SPAN)
                } else {
                    if refreshes.len() > 1 {
                        refreshes.sort_unstable_by_key(|&(_, from, to)| std::cmp::Reverse(to - from));
                    }
                    refreshes.len()
                };
                let small_count = refreshes.len() - large_count;
                const SMALL_CHUNK: usize = 16;
                let small_jobs = small_count.div_ceil(SMALL_CHUNK);
                crate::shadow::wide_each(large_count + small_jobs, |j| {
                    let skip_of = |shadow: &std::sync::Arc<crate::shadow::Shadow>| -> &[(usize, usize)] {
                        own_covered
                            .and_then(|m| m.get(&(std::sync::Arc::as_ptr(shadow) as usize)))
                            .map_or(&[], Vec::as_slice)
                    };
                    if j < large_count {
                        let (shadow, from, to) = &refreshes[j];
                        let skip = skip_of(shadow);
                        if many && shadow.nothing_new_excluding(*from, *to - *from, skip) {
                            #[cfg(feature = "diagnostics")]
                            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        Self::update_excluding(shadow, *from, *to, skip);
                        return;
                    }
                    let k = j - large_count;
                    let start = large_count + k * SMALL_CHUNK;
                    let end = (start + SMALL_CHUNK).min(refreshes.len());
                    #[cfg(feature = "diagnostics")]
                    let mut skipped = 0u64;
                    for (shadow, from, to) in &refreshes[start..end] {
                        let skip = skip_of(shadow);
                        if many && shadow.nothing_new_excluding(*from, *to - *from, skip) {
                            #[cfg(feature = "diagnostics")]
                            {
                                skipped += 1;
                            }
                            continue;
                        }
                        Self::update_excluding(shadow, *from, *to, skip);
                    }
                    #[cfg(feature = "diagnostics")]
                    if skipped > 0 {
                        FLUSHES[2].fetch_add(skipped, Ordering::Relaxed);
                    }
                });
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| {
                        let skip = own_covered
                            .and_then(|m| m.get(&(std::sync::Arc::as_ptr(&shadow) as usize)))
                            .map_or_else(Vec::new, Clone::clone);
                        Box::new(move || Self::update_excluding(&shadow, from, to, &skip)) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            let refreshes = std::mem::take(&mut self.refreshes);
            for (shadow, from, to) in refreshes {
                let skip = own_covered
                    .and_then(|m| m.get(&(std::sync::Arc::as_ptr(&shadow) as usize)))
                    .map_or(&[][..], Vec::as_slice);
                Self::update_excluding(&shadow, from, to, skip);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    let since = if title_dst { crate::watch::changes() } else { 0 };
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
pub(super) fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is a valid local buffer of `size_of_val(&info)` bytes.
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

pub(super) fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
pub(super) fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::views::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
pub(super) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    pub(super) fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
pub(super) fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
pub(super) fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}
