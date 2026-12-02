//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; default `2` outside tests, `0` in tests): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    crate::config::get().card_steps
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER`, on by default; `=0`: wherever it stands), and
/// a submission where it does is cut behind the copy's list ([`cut_for`]).
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. Without ordering, the whole submission was refused for it,
/// and stood 40 to 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_ORDER").is_none_or(|v| v != "0"))
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// Why [`plan`] refuses when a non-taken CPU step behind a `Step::Placed` reads
/// the destination that `Placed::prepare(false)` left unwritten in title memory.
const PLACED_UNWRITTEN: &str = "a CPU step reads what a copy at its place left out of title memory";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 16 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 32768;

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
#[derive(Clone)]
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

/// Deduplicates and merges overlapping or adjacent ranges with the same
/// `(shadow_ptr, copy)` so downstream checks scan ~10–25 entries instead of
/// thousands of repeated per-flight declarations.
fn compact_writers(mut out: Vec<Writer>) -> Vec<Writer> {
    if out.len() <= 1 {
        return out;
    }
    let key = |w: &Writer| (w.shadow.as_ref().map_or(0, |s| Arc::as_ptr(s) as usize), w.copy);
    out.sort_unstable_by_key(|w| (key(w), w.from, w.to));
    let mut merged: Vec<Writer> = Vec::with_capacity(out.len().min(64));
    for w in out {
        if let Some(last) = merged.last_mut()
            && key(last) == key(&w)
            && w.from <= last.to
        {
            last.to = last.to.max(w.to);
        } else {
            merged.push(w);
        }
    }
    merged
}

/// What `items` of the line write, compacted by `(shadow, copy)`.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    compact_writers(out)
}

/// Incrementally merges newly pushed `items` into `Line::writers_cached`
/// when populated, avoiding full `line.line` rescans on every submission.
pub(super) fn append_cached_writers(cached: &mut Option<Arc<Vec<Writer>>>, new_items: &[Late]) {
    let Some(existing) = cached.as_mut() else {
        return;
    };
    let added = writers(new_items);
    if added.is_empty() {
        return;
    }
    let mut combined = Arc::unwrap_or_clone(std::mem::replace(existing, Arc::new(Vec::new())));
    combined.extend(added);
    *existing = Arc::new(compact_writers(combined));
}

/// Returns compacted writers for `line`, populating and reusing
/// `Line::writers_cached` across consecutive submissions via O(1) `Arc::clone`.
pub(super) fn flight_writers_cached(line: &mut Line) -> Arc<Vec<Writer>> {
    if let Some(cached) = &line.writers_cached {
        return cached.clone();
    }
    let built = Arc::new(flight_writers(line));
    line.writers_cached = Some(built.clone());
    built
}

/// Outcome of [`Host::card_steps`]: lets the caller skip a redundant
/// `late_blocked` scan when `scan_for_steps` already proved no step is blocked
/// and no cross-copy refresh collides with in-flight writers.
pub(super) enum CardSteps {
    /// No in-flight writes, or no step in `runs` is blocked or collides.
    Clear,
    /// Steps were moved to the card in `Taken`.
    Taken(Box<Taken>),
    /// Steps were blocked/colliding and could not be moved to the card (or disabled).
    Refused,
}

/// Fused single-pass scan of `runs` for `Host::card_steps`: locks each list's
/// `deferred()` once to determine whether any step is blocked by `written` or
/// triggers a cross-copy refresh against `writers`, while simultaneously
/// building `(does, steps)`, sparse `fill_tos`, and per-shadow colliding
/// refreshes (`cross_by_dst`) without a second pass over `runs`.
type CrossByDst = ByCopy<(Arc<Shadow>, Vec<(usize, usize, u32, u32)>)>;

enum ScanPlan {
    /// Fast path (~99.9% of submissions): no `Step::Copy` or `Step::Placed`
    /// appears in `runs`, so non-asked steps are never stored and `plan()` is
    /// bypassed completely with zero upfront allocations on `CardSteps::Clear`.
    FillsOnly {
        early_refusal: Option<&'static str>,
        fill_no_to: bool,
        asked_count: usize,
        /// `(src, len, list_idx, step_idx, FillTo)` for asked fills with `to.is_some()`.
        fills: Vec<(usize, usize, u32, u32, FillTo)>,
    },
    /// Full dependency-planning path (~0.1% of submissions containing `Copy` or `Placed`).
    Full {
        does: Vec<Does>,
        /// `(list_idx_in_runs, step_idx_in_list)` — 8 bytes per entry, O(1) indexing into `runs`.
        steps: Vec<(u32, u32)>,
        /// Sparse `(does_index, FillTo)` entries for asked `Step::Fill` steps only.
        fill_tos: Vec<(usize, FillTo)>,
    },
}

struct ScannedSteps {
    has_blocked: bool,
    has_cross: bool,
    cross_refusal: Option<&'static str>,
    cross_by_dst: CrossByDst,
    plan: ScanPlan,
}

fn scan_for_steps(written: &[(usize, usize)], writers: &[Writer], runs: &[&HostList]) -> ScannedSteps {
    let min_w = written[0].0;
    let max_w = written.last().map_or(0, |r| r.1);
    let fill_title_on = fill_is_titles_on();
    // Cache the last matching `written` span so thousands of fills inside the
    // 174 MiB heap hit in 2 integer compares without binary-searching `written`.
    let mut last_w = written[0];
    let mut quick_touches = |at: usize, to: usize| -> bool {
        if to <= min_w || at >= max_w {
            return false;
        }
        if at >= last_w.0 && to <= last_w.1 {
            return true;
        }
        let i = written.partition_point(|r| r.1 <= at);
        if let Some(&r) = written.get(i)
            && r.0 < to
        {
            last_w = r;
            return true;
        }
        false
    };

    let any_copy = writers.iter().any(|w| w.copy);
    let refresh_writers: Vec<(usize, usize, usize)> = writers
        .iter()
        .filter_map(|w| match &w.shadow {
            Some(s) => Some((Arc::as_ptr(s) as usize, w.from, w.to)),
            None if w.copy => Some((0, w.from, w.to)),
            None => None,
        })
        .collect();
    let check_cross = !refresh_writers.is_empty() || any_copy;
    // 1-entry cache of the last shadow whose full span overlaps no *other* writer
    // in `refresh_writers`: skips `touches` + `refresh_writers` scans on repeated
    // `Step::Refresh` steps targeting the same shadow.
    let mut last_safe_refresh: (usize, usize, usize) = (0, 0, 0);

    let mut has_blocked = false;
    let mut has_cross = false;
    let mut cross_refusal: Option<&'static str> = None;
    let mut cross_by_dst: CrossByDst = ByCopy::default();
    let mut early_refusal: Option<&'static str> = None;
    let mut fill_no_to = false;
    let mut asked_count = 0usize;
    let mut fills: Vec<(usize, usize, u32, u32, FillTo)> = Vec::new();

    for (list_idx, list) in runs.iter().enumerate() {
        let list_idx = list_idx as u32;
        let deferred = list.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            let step_idx = i as u32;
            match step {
                Step::Copy(..) | Step::Placed(..) => {
                    drop(deferred);
                    return scan_for_steps_full(written, writers, runs);
                }
                Step::Fill(_, src, len, to) => {
                    if quick_touches(*src, *src + *len) && (!fill_title_on || !fill_is_titles(*src, *len)) {
                        has_blocked = true;
                        asked_count += 1;
                        if let Some(fto) = to {
                            if fills.is_empty() {
                                fills.reserve(256);
                            }
                            fills.push((*src, *len, list_idx, step_idx, fto.clone()));
                        } else {
                            fill_no_to = true;
                        }
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if quick_touches(at, at + len) {
                        has_blocked = true;
                        early_refusal.get_or_insert("a texture reads it");
                    }
                }
                &Step::Plane((at, len), _) => {
                    let to = at.saturating_add(len);
                    if quick_touches(at, to) {
                        has_blocked = true;
                        early_refusal.get_or_insert("a texture reads it");
                        if any_copy && writers.iter().any(|w| w.copy && w.from < to && at < w.to) {
                            has_cross = true;
                            cross_refusal.get_or_insert("a copy done on the card is read by a plane step");
                        }
                    }
                }
                &Step::Host(_, (from, to)) => {
                    if any_copy && quick_touches(from, to) && writers.iter().any(|w| w.copy && w.from < to && from < w.to) {
                        has_cross = true;
                        cross_refusal.get_or_insert("a copy done on the card is read by a host step");
                    }
                }
                Step::Run(_) => {
                    has_blocked = true;
                    early_refusal.get_or_insert("a step of ours runs");
                }
                Step::Refresh(shadow, at, len) if check_cross => {
                    let to = *at + *len;
                    let rptr = Arc::as_ptr(shadow) as usize;
                    if rptr == last_safe_refresh.0 && *at >= last_safe_refresh.1 && to <= last_safe_refresh.2 {
                        continue;
                    }
                    if refresh_writers.len() == 1 && refresh_writers[0].0 == rptr {
                        let (s_start, s_len) = shadow.span();
                        last_safe_refresh = (rptr, s_start as usize, (s_start + s_len) as usize);
                        continue;
                    }
                    if quick_touches(*at, to) {
                        if refresh_writers.iter().any(|&(wptr, wfrom, wto)| wptr != rptr && wfrom < to && *at < wto) {
                            has_cross = true;
                            cross_by_dst
                                .entry(rptr)
                                .or_insert_with(|| (shadow.clone(), Vec::new()))
                                .1
                                .push((*at, to, list_idx, step_idx));
                        } else {
                            let (s_start, s_len) = shadow.span();
                            let (s_lo, s_hi) = (s_start as usize, (s_start + s_len) as usize);
                            if !refresh_writers.iter().any(|&(wptr, wfrom, wto)| wptr != rptr && wfrom < s_hi && s_lo < wto) {
                                last_safe_refresh = (rptr, s_lo, s_hi);
                            }
                        }
                    }
                }
                Step::Refresh(..) | Step::GpuWrite(..) => {}
            }
        }
    }

    ScannedSteps {
        has_blocked,
        has_cross,
        cross_refusal,
        cross_by_dst,
        plan: ScanPlan::FillsOnly {
            early_refusal,
            fill_no_to,
            asked_count,
            fills,
        },
    }
}

fn scan_for_steps_full(written: &[(usize, usize)], writers: &[Writer], runs: &[&HostList]) -> ScannedSteps {
    let min_w = written[0].0;
    let max_w = written.last().map_or(0, |r| r.1);
    let fill_title_on = fill_is_titles_on();
    let mut last_w = written[0];
    let mut quick_touches = |at: usize, to: usize| -> bool {
        if to <= min_w || at >= max_w {
            return false;
        }
        if at >= last_w.0 && to <= last_w.1 {
            return true;
        }
        let i = written.partition_point(|r| r.1 <= at);
        if let Some(&r) = written.get(i)
            && r.0 < to
        {
            last_w = r;
            return true;
        }
        false
    };

    let any_copy = writers.iter().any(|w| w.copy);
    let refresh_writers: Vec<(usize, usize, usize)> = writers
        .iter()
        .filter_map(|w| match &w.shadow {
            Some(s) => Some((Arc::as_ptr(s) as usize, w.from, w.to)),
            None if w.copy => Some((0, w.from, w.to)),
            None => None,
        })
        .collect();
    let check_cross = !refresh_writers.is_empty() || any_copy;
    let mut last_safe_refresh: (usize, usize, usize) = (0, 0, 0);

    let mut has_blocked = false;
    let mut has_cross = false;
    let mut cross_refusal: Option<&'static str> = None;
    let mut placed: Vec<(usize, usize)> = Vec::new();
    let mut cross_by_dst: CrossByDst = ByCopy::default();
    let cap = (runs.len() * 16).min(16384);
    let mut does = Vec::with_capacity(cap);
    let mut steps = Vec::with_capacity(cap);
    let mut fill_tos = Vec::new();

    for (list_idx, list) in runs.iter().enumerate() {
        let list_idx = list_idx as u32;
        let deferred = list.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            let step_idx = i as u32;
            if !has_blocked && !placed.is_empty() && place::step_reads(step, &placed) {
                has_blocked = true;
            }
            match step {
                &Step::Copy(dst, src, len) => {
                    let src_hit = quick_touches(src, src + len) && (!fill_title_on || !fill_is_titles(src, len));
                    let dst_hit = !src_hit && quick_touches(dst, dst + len);
                    let asked = src_hit || dst_hit;
                    if asked {
                        has_blocked = true;
                    }
                    does.push(Does::Copy { dst, src, len, asked });
                    steps.push((list_idx, step_idx));
                }
                Step::Fill(_, src, len, to) => {
                    let asked = quick_touches(*src, *src + *len) && (!fill_title_on || !fill_is_titles(*src, *len));
                    if asked {
                        has_blocked = true;
                    }
                    let idx = does.len();
                    does.push(Does::Fill {
                        src: *src,
                        len: *len,
                        asked,
                        to: to.is_some(),
                    });
                    steps.push((list_idx, step_idx));
                    if asked
                        && let Some(fto) = to
                    {
                        fill_tos.push((idx, fto.clone()));
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    let asked = quick_touches(at, at + len);
                    if asked {
                        has_blocked = true;
                    }
                    does.push(Does::Read { from: at, to: at + len, asked });
                    steps.push((list_idx, step_idx));
                }
                &Step::Plane((at, len), _) => {
                    let to = at.saturating_add(len);
                    let asked = quick_touches(at, to);
                    if asked {
                        has_blocked = true;
                    }
                    if any_copy && asked && writers.iter().any(|w| w.copy && w.from < to && at < w.to) {
                        has_cross = true;
                        cross_refusal.get_or_insert("a copy done on the card is read by a plane step");
                    }
                    does.push(Does::Read { from: at, to, asked });
                    steps.push((list_idx, step_idx));
                }
                &Step::Host(_, (from, to)) => {
                    if any_copy && quick_touches(from, to) && writers.iter().any(|w| w.copy && w.from < to && from < w.to) {
                        has_cross = true;
                        cross_refusal.get_or_insert("a copy done on the card is read by a host step");
                    }
                    if from < to {
                        does.push(Does::Read { from, to, asked: false });
                        steps.push((list_idx, step_idx));
                    }
                }
                Step::Run(_) => {
                    has_blocked = true;
                    does.push(Does::Run);
                    steps.push((list_idx, step_idx));
                }
                Step::Placed(p) => {
                    let waits = p.waits(written);
                    match waits {
                        place::Waits::No => {}
                        place::Waits::ForReaders => join_ranges(&mut placed, [(p.dst, p.dst + p.len)]),
                        place::Waits::Yes => has_blocked = true,
                    }
                    does.push(Does::Placed {
                        dst: p.dst,
                        src: p.src,
                        len: p.len,
                        waits_yes: matches!(waits, place::Waits::Yes),
                        waits_readers: matches!(waits, place::Waits::ForReaders),
                        from_cpu: p.reads_from_cpu(),
                    });
                    steps.push((list_idx, step_idx));
                }
                Step::Refresh(shadow, at, len) if check_cross => {
                    let to = *at + *len;
                    let rptr = Arc::as_ptr(shadow) as usize;
                    if rptr == last_safe_refresh.0 && *at >= last_safe_refresh.1 && to <= last_safe_refresh.2 {
                        continue;
                    }
                    if refresh_writers.len() == 1 && refresh_writers[0].0 == rptr {
                        let (s_start, s_len) = shadow.span();
                        last_safe_refresh = (rptr, s_start as usize, (s_start + s_len) as usize);
                        continue;
                    }
                    if quick_touches(*at, to) {
                        if refresh_writers.iter().any(|&(wptr, wfrom, wto)| wptr != rptr && wfrom < to && *at < wto) {
                            has_cross = true;
                            cross_by_dst
                                .entry(rptr)
                                .or_insert_with(|| (shadow.clone(), Vec::new()))
                                .1
                                .push((*at, to, list_idx, step_idx));
                        } else {
                            let (s_start, s_len) = shadow.span();
                            let (s_lo, s_hi) = (s_start as usize, (s_start + s_len) as usize);
                            if !refresh_writers.iter().any(|&(wptr, wfrom, wto)| wptr != rptr && wfrom < s_hi && s_lo < wto) {
                                last_safe_refresh = (rptr, s_lo, s_hi);
                            }
                        }
                    }
                }
                Step::Refresh(..) | Step::GpuWrite(..) => {}
            }
        }
    }

    ScannedSteps {
        has_blocked,
        has_cross,
        cross_refusal,
        cross_by_dst,
        plan: ScanPlan::Full {
            does,
            steps,
            fill_tos,
        },
    }
}

/// What flights currently landing and flights still in the air write,
/// compacted by `(shadow, copy)` before cloning `Arc<Shadow>` handles.
pub(super) fn flight_writers<'a>(line: &'a Line) -> Vec<Writer> {
    if let Some(cached) = &line.writers_cached {
        return (**cached).clone();
    }
    // Borrow shadows first and merge identical `(shadow_ptr, copy)` ranges so we
    // only clone each distinct shadow once instead of once per in-flight range.
    let mut raw: Vec<(usize, bool, usize, usize, Option<&'a Arc<Shadow>>)> = Vec::new();
    let mut push = |shadow: Option<&'a Arc<Shadow>>, copy: bool, from: usize, to: usize| {
        if from < to {
            raw.push((shadow.map_or(0, |s| Arc::as_ptr(s) as usize), copy, from, to, shadow));
        }
    };
    for w in &line.landing {
        push(w.shadow.as_ref(), w.copy, w.from, w.to);
    }
    for item in &line.line {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    for &(from, to) in ranges {
                        push(Some(shadow), false, from, to);
                    }
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        push(None, false, at, at + rows.saturating_sub(1) * pitch + row);
                    }
                }
                if let Some(own) = &flight.own {
                    for (shadow, from, to) in &own.copied {
                        push(Some(shadow), true, *from, *to);
                    }
                }
            }
            Late::Write(at, _, bytes) => push(None, false, *at, *at + *bytes),
            Late::Signal(..) => {}
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable_by_key(|&(ptr, copy, from, to, _)| (ptr, copy, from, to));
    let mut out: Vec<Writer> = Vec::with_capacity(raw.len().min(64));
    let mut i = 0;
    while i < raw.len() {
        let (ptr, copy, from, mut to, shadow) = raw[i];
        i += 1;
        while i < raw.len() && raw[i].0 == ptr && raw[i].1 == copy && raw[i].2 <= to {
            to = to.max(raw[i].3);
            i += 1;
        }
        out.push(Writer {
            shadow: shadow.cloned(),
            from,
            to,
            copy,
        });
    }
    out
}

/// Whether `runs` refresh a host copy over title memory that a flight in the
/// air (or currently landing) writes through a *different* host copy (or a
/// copy done on the card that has not landed), or read a card-step copy's
/// destination in a step that flights are not waited for otherwise.
pub(super) fn copied_read(written: &[(usize, usize)], writers: &[Writer], runs: &[&HostList]) -> bool {
    if writers.is_empty() || written.is_empty() {
        return false;
    }
    let any_copy = writers.iter().any(|w| w.copy);
    // Pre-extract `(shadow_ptr, from, to)` for entries that can trigger a Refresh
    // collision (non-None shadow or `copy == true`) so the inner loop does pure
    // integer comparisons on ~10–25 compacted spans.
    let refresh_writers: Vec<(usize, usize, usize, usize)> = writers
        .iter()
        .enumerate()
        .filter_map(|(idx, w)| match &w.shadow {
            Some(s) => Some((Arc::as_ptr(s) as usize, w.from, w.to, idx)),
            None if w.copy => Some((0, w.from, w.to, idx)),
            None => None,
        })
        .collect();
    if refresh_writers.is_empty() && !any_copy {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    let note_hit = |kind: &'static str, w: &Writer, shadow: Option<&Arc<Shadow>>, at: usize, len: usize| {
        static SEEN: Mutex<Vec<(u64, u64, u64, u64)>> = Mutex::new(Vec::new());
        let ws = w.shadow.as_ref().map_or((w.from as u64, (w.to - w.from) as u64), |s| s.span());
        let rs = shadow.map_or((at as u64, len as u64), |s| s.span());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let key = (ws.0, ws.1, rs.0, rs.1);
        if seen.len() < 32 && !seen.contains(&key) {
            seen.push(key);
            tracing::debug!(
                kind,
                writer_span = format_args!("{:#x}+{:#x}", ws.0, ws.1),
                writer_carded = w.shadow.as_ref().is_some_and(|s| s.carded()),
                writer_range = format_args!("{:#x}..{:#x}", w.from, w.to),
                writer_copy = w.copy,
                reader_span = format_args!("{:#x}+{:#x}", rs.0, rs.1),
                reader_carded = shadow.is_some_and(|s| s.carded()),
                reader_range = format_args!("{:#x}..{:#x}", at, at.saturating_add(len)),
                "card_steps::copied_read collision"
            );
        }
    };
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => {
                let to = *at + *len;
                if !touches(written, *at, to) {
                    return false;
                }
                let rptr = Arc::as_ptr(shadow) as usize;
                refresh_writers.iter().any(|&(wptr, wfrom, wto, idx)| {
                    let hit = wptr != rptr && wfrom < to && *at < wto;
                    #[cfg(feature = "diagnostics")]
                    if hit {
                        note_hit("Refresh", &writers[idx], Some(shadow), *at, *len);
                    }
                    let _ = idx;
                    hit
                })
            }
            Step::Host(_, (from, to)) if any_copy && touches(written, *from, *to) => writers.iter().any(|w| {
                let hit = w.copy && w.from < *to && *from < w.to;
                #[cfg(feature = "diagnostics")]
                if hit {
                    note_hit("Host", w, None, *from, to.saturating_sub(*from));
                }
                hit
            }),
            Step::Plane((at, len), _) if any_copy && touches(written, *at, at.saturating_add(*len)) => writers.iter().any(|w| {
                let hit = w.copy && w.from < at.saturating_add(*len) && *at < w.to;
                #[cfg(feature = "diagnostics")]
                if hit {
                    note_hit("Plane", w, None, *at, *len);
                }
                hit
            }),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    /// `waits_yes`: reads `src` on the CPU while a flight may write it (`Waits::Yes`).
    /// `waits_readers`: a flight may write `src` or `dst`, so `prepare(false)` does
    /// not write `dst` to title memory (`Waits::ForReaders`); any non-taken CPU
    /// reader of `dst` in the submission would read stale title memory.
    /// `from_cpu`: `prepare` reads `src` from title memory on the CPU.
    Placed {
        dst: usize,
        src: usize,
        len: usize,
        waits_yes: bool,
        waits_readers: bool,
        from_cpu: bool,
    },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut more = Vec::new();
    let mut has_copy = false;
    let mut has_placed = false;
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Placed { waits_yes: true, .. } => return Err("a copy at its place reads what a flight writes"),
            Does::Placed { .. } => has_placed = true,
            Does::Copy { asked: true, .. } => {
                has_copy = true;
                more.push(i);
            }
            Does::Copy { .. } => has_copy = true,
            Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    // Common fast path (~99.9% of submissions): no `Does::Copy` steps exist,
    // so `written` is empty, every taken step is strictly in `more` at level 0,
    // and we never need `taken` bitmaps or sorting thousands of fill ranges.
    if !has_copy {
        if more.len() > MOST {
            return Err("too many steps depend on it");
        }
        for &i in &more {
            takes(&does[i])?;
        }
        if has_placed {
            let mut placed_all: Vec<(usize, (usize, usize))> = Vec::new();
            let mut placed_unwritten: Vec<(usize, (usize, usize))> = Vec::new();
            for (p, d) in does.iter().enumerate() {
                if let Does::Placed { dst, len, waits_readers, .. } = *d {
                    let span = (dst, dst + len);
                    placed_all.push((p, span));
                    if waits_readers {
                        placed_unwritten.push((p, span));
                    }
                }
            }
            for &(p, to) in &placed_all {
                let any_hit = if by_order {
                    // Only steps behind `p` (`i > p`) conflict when `by_order` is on.
                    let start = more.partition_point(|&i| i <= p);
                    more[start..].iter().copied().find(|&i| {
                        matches!(does[i], Does::Fill { src, len, .. } if meet((src, src + len), to))
                    })
                } else {
                    more.iter().copied().find(|&i| {
                        matches!(does[i], Does::Fill { src, len, .. } if meet((src, src + len), to))
                    })
                };
                if let Some(hit) = any_hit {
                    *behind = if hit > p {
                        Some((p, hit))
                    } else {
                        let start = more.partition_point(|&i| i <= p);
                        more[start..]
                            .iter()
                            .copied()
                            .find(|&i| matches!(does[i], Does::Fill { src, len, .. } if meet((src, src + len), to)))
                            .map(|i| (p, i))
                    };
                    return Err(BEHIND_PLACED);
                }
            }
            if !placed_unwritten.is_empty() {
                let first_p = placed_unwritten[0].0;
                let mut active = 0usize;
                for (i, d) in does.iter().enumerate().skip(first_p) {
                    if active < placed_unwritten.len() && placed_unwritten[active].0 == i {
                        active += 1;
                        continue;
                    }
                    // Asked fills are taken in `more` (not left on the CPU).
                    if matches!(*d, Does::Fill { asked: true, .. }) {
                        continue;
                    }
                    let read_range = match *d {
                        Does::Fill { src, len, .. } => Some((src, src + len)),
                        Does::Read { from, to, .. } => Some((from, to)),
                        Does::Placed { src, len, from_cpu: true, .. } => Some((src, src + len)),
                        _ => None,
                    };
                    if let Some(r) = read_range
                        && let Some(&(p, _)) = placed_unwritten[..active].iter().find(|&&(_, u)| meet(u, r))
                    {
                        *behind = Some((p, i));
                        return Err(PLACED_UNWRITTEN);
                    }
                }
            }
        }
        return Ok(more.into_iter().map(|i| (i, 0)).collect());
    }
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut taken_count = 0usize;
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let need_ranges = has_copy || has_placed;
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            if !taken[i] {
                taken[i] = true;
                taken_count += 1;
            }
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                if need_ranges {
                    reads.push(r);
                    if w.0 < w.1 {
                        writes.push(w);
                    }
                }
            }
        }
        if taken_count > MOST {
            return Err("too many steps depend on it");
        }
        if need_ranges {
            join_ranges(&mut read, reads);
            if !writes.is_empty() {
                join_ranges(&mut written, writes);
            }
        }
        if !has_copy {
            // Without any `Does::Copy`, `written` is empty and no step writes
            // what `read` reads, so no additional steps can become dependent.
            break;
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes. Also, if a flight in the air may
    // write its source or destination (`waits_readers`), `Placed::prepare(false)`
    // leaves title memory at `dst` untouched, so any non-taken CPU reader *behind*
    // it in this submission would read stale bytes (steps *ahead* of it rightly
    // read pre-copy title memory).
    if has_placed {
        for (p, d) in does.iter().enumerate() {
            if let Does::Placed { dst, src, len, .. } = *d
                && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
            {
                let (to, from) = ((dst, dst + len), (src, src + len));
                let in_the_way = |i: usize| {
                    reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
                };
                let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
                *behind = found.map(|i| (p, i));
                if !by_order || found.is_some() {
                    return Err(BEHIND_PLACED);
                }
            }
        }
        let mut placed_unwritten: Vec<(usize, (usize, usize))> = Vec::new();
        for (i, d) in does.iter().enumerate() {
            if let Does::Placed { dst, len, waits_readers: true, .. } = *d {
                placed_unwritten.push((i, (dst, dst + len)));
                continue;
            }
            if taken[i] || placed_unwritten.is_empty() {
                continue;
            }
            let read_range = match *d {
                Does::Copy { src, len, .. } | Does::Fill { src, len, .. } => Some((src, src + len)),
                Does::Read { from, to, .. } => Some((from, to)),
                Does::Placed { src, len, from_cpu: true, .. } => Some((src, src + len)),
                _ => None,
            };
            if let Some(r) = read_range
                && let Some(&(p, _)) = placed_unwritten.iter().find(|&&(_, u)| meet(u, r))
            {
                *behind = Some((p, i));
                return Err(PLACED_UNWRITTEN);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    if has_copy {
        let mut behind: Vec<(usize, usize)> = Vec::new();
        for (i, d) in does.iter().enumerate() {
            if taken[i] {
                if let Some((_, w)) = reads_writes(d)
                    && w.0 < w.1
                {
                    join_ranges(&mut behind, [w]);
                }
                continue;
            }
            match *d {
                Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                    return Err("a texture or expanded vertices read what it writes");
                }
                Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                    return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
                }
                _ => {}
            }
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        if writes {
            for &(j, at) in &out {
                if at >= level
                    && let Some((jr, jw)) = reads_writes(&does[j])
                    && (meet(jw, r) || meet(jw, w) || meet(jr, w))
                {
                    level = at + 1;
                }
            }
            copies.push(out.len());
        } else if !copies.is_empty() {
            for &k in &copies {
                let (j, at) = out[k];
                if at >= level
                    && let Some((_, jw)) = reads_writes(&does[j])
                    && meet(jw, r)
                {
                    level = at + 1;
                }
            }
        }
        out.push((i, level));
    }
    Ok(out)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
#[cfg(test)]
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// Whether any `Step::Refresh` in `runs` refreshes a host copy other than
/// `shadow` overlapping `[from, to)`.
fn elsewhere_runs(runs: &[&HostList], shadow: usize, from: usize, to: usize) -> bool {
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(s, at, len) => Arc::as_ptr(s) as usize != shadow && meet((*at, *at + *len), (from, to)),
            _ => false,
        })
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// What the steps of `runs` do, which step each is (its list by address, its
/// place in it), and (when `with_fill_to` is true) each `Step::Fill`'s target
/// extracted under the same single list lock. `written`: what flights may write.
fn does_of(
    written: &[(usize, usize)],
    runs: &[&HostList],
    with_fill_to: bool,
) -> (Vec<Does>, Vec<(usize, usize)>, Vec<Option<FillTo>>) {
    // `Does::Refresh` is only consulted by `elsewhere()` when a `Does::Copy` is
    // taken; skipping refreshes when no `Step::Copy` exists shrinks `does` ~10x.
    let has_copy = runs
        .iter()
        .any(|list| list.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..))));
    let mut does = Vec::new();
    // Which step each is. One list's lock at a time: a submission may
    // name a list twice.
    let mut steps = Vec::new();
    let mut fill_tos = Vec::new();
    for list in runs {
        let list_ptr = std::ptr::from_ref::<HostList>(list) as usize;
        let deferred = list.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            let mut fto = None;
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to) => {
                    if with_fill_to && to.is_some() {
                        fto = to.clone();
                    }
                    Does::Fill {
                        src: *src,
                        len: *len,
                        asked: read_blocked(written, *src, *len),
                        to: to.is_some(),
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Plane((at, len), _) => Does::Read {
                    from: at,
                    to: at.saturating_add(len),
                    asked: touches(written, at, at.saturating_add(len)),
                },
                &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                Step::Refresh(shadow, at, len) if has_copy => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => {
                    let waits = p.waits(written);
                    Does::Placed {
                        dst: p.dst,
                        src: p.src,
                        len: p.len,
                        waits_yes: matches!(waits, place::Waits::Yes),
                        waits_readers: matches!(waits, place::Waits::ForReaders),
                        from_cpu: p.reads_from_cpu(),
                    }
                }
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((list_ptr, i));
            if with_fill_to {
                fill_tos.push(fto);
            }
        }
    }
    (does, steps, fill_tos)
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || runs.len() < 2 {
        return None;
    }
    let written = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        line.written.clone()
    };
    // (Most submissions have no placed copy that could trigger a split.)
    let by_order = placed_order();
    let first = runs.iter().position(|l| {
        l.deferred().copies.iter().any(|s| match s {
            Step::Placed(p) => by_order || matches!(p.waits(&written), place::Waits::ForReaders),
            _ => false,
        })
    })?;
    if first + 1 == runs.len() {
        return None;
    }
    blocked_by(&written, runs, false)?;
    let (does, steps, _) = does_of(&written, runs, false);
    let mut behind = None;
    let err = plan(&does, stage(), by_order, &mut behind).err()?;
    if err != PLACED_UNWRITTEN && !(by_order && err == BEHIND_PLACED) {
        return None;
    }
    let (placed, reader) = behind?;
    let place = |i: usize| runs.iter().position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0);
    let cut = place(placed)? + 1;
    let out = (place(reader)? >= cut).then_some(cut);
    #[cfg(feature = "diagnostics")]
    if let Some(cut) = out {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if COUNT.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::debug!(err, cut, lists = runs.len(), placed, reader, "card_steps::cut_for split submission");
        }
    }
    out
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// `known`: pages that could be, of the same submission: its fills' places
/// lie eight to a page, and each was read whole to find out.
fn mapped(from: usize, to: usize, known: &mut MappedPages) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        if known.last == page {
            return true;
        }
        let slot = (page ^ (page >> 8)) & (MAPPED_RING - 1);
        if known.ring[slot] == page {
            known.last = page;
            return true;
        }
        if known.pages.contains(&page) {
            known.ring[slot] = page;
            known.last = page;
            return true;
        }
        let page_va = page * PAGE;
        // Stage C (`VICTORY_LAZY_LAND=1`): an armed `PAGE_NOACCESS` demand
        // block is guaranteed mapped (and unmap disarms it); report mapped
        // lock-free without probing so we neither trigger spurious VRAM pulls
        // nor misclassify it as unmapped under `ReadProcessMemory`.
        if crate::watch::has_demand_in(page_va, PAGE) {
            known.ring[slot] = page;
            known.pages.insert(page);
            known.last = page;
            return true;
        }
        let src = page_va.max(from) as *const u8;
        let mut byte = 0u8;
        let there = if known.safe_copy {
            // SAFETY: 1-byte destination on stack; unmapped source returns false via VEH.
            unsafe { crate::safecopy::copy(&mut byte, src, 1) }
        } else {
            read_into(src, std::slice::from_mut(&mut byte))
        };
        if there {
            known.ring[slot] = page;
            known.pages.insert(page);
            known.last = page;
        }
        there
    })
}

const MAPPED_RING: usize = 256;

/// Fast-path set of verified readable 4 KiB pages within one submission: inline
/// 1-entry `last` + 256-entry direct-mapped ring before falling back to `HashSet`.
struct MappedPages {
    last: usize,
    safe_copy: bool,
    ring: [usize; MAPPED_RING],
    pages: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
}

impl Default for MappedPages {
    fn default() -> Self {
        Self {
            last: usize::MAX,
            safe_copy: crate::safecopy::on(),
            ring: [usize::MAX; MAPPED_RING],
            pages: Default::default(),
        }
    }
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// A step done on the card.
struct Op {
    /// Index into `shadow_pool` for the source shadow, and the title source address.
    from: (usize, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    /// True for the first op that populates `(from, len, level)` in `between`.
    first_read: bool,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A cross-copy refresh: copies flight-written bytes from another host copy
    /// directly into this read-only host copy on the card (no CPU refresh).
    Refresh(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// SM 6.0 compute shader replacing thousands of individual 4B-aligned
/// `CopyBufferRegion` fills into `between` with one dispatch per unique source
/// buffer. One wave32 threadgroup processes one `(src_off, dst_off, len)` job
/// with coalesced 16-byte `Load4`/`Store4` loops (512 B/iter) and a 4-byte tail.
const BATCH_COPY: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), SRV(t0), SRV(t1)"
cbuffer Base : register(b0) { uint base_off; };
RWByteAddressBuffer dst : register(u0);
ByteAddressBuffer src : register(t0);
ByteAddressBuffer jobs : register(t1);
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint4 job = jobs.Load4(base_off + gid.x * 16u);
    uint src_off = job.x;
    uint dst_off = job.y;
    uint len = job.z;
    uint vec_end = len & ~15u;
    for (uint i = tid * 16u; i < vec_end; i += 512u) {
        dst.Store4(dst_off + i, src.Load4(src_off + i));
    }
    uint tail = vec_end + tid * 4u;
    if (tail < len) {
        dst.Store(dst_off + tail, src.Load(src_off + tail));
    }
}
"#;

struct BatchCopy {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline state objects are immutable and
// free-threaded.
unsafe impl Send for BatchCopy {}
// SAFETY: D3D12 root signatures and pipeline state objects are immutable and
// free-threaded.
unsafe impl Sync for BatchCopy {}

fn batch_copy_pass(host: &Host) -> Option<&'static BatchCopy> {
    static PASS: OnceLock<Option<BatchCopy>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(BATCH_COPY, windows::core::s!("main"), windows::core::s!("cs_6_0")).ok()?;
        let bytes = code.as_slice();
        // SAFETY: `bytes` is DXC-compiled bytecode with an embedded root signature.
        let made: windows::core::Result<BatchCopy> = unsafe {
            (|| {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes)?;
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                #[cfg(feature = "diagnostics")]
                name(&pso, || "card steps batch copy".into());
                Ok(BatchCopy { root, pso })
            })()
        };
        match made {
            Ok(pass) => Some(pass),
            Err(e) => {
                tracing::warn!(error = %e, "card steps batch copy shader could not be built; falling back to CopyBufferRegion");
                None
            }
        }
    })
    .as_ref()
}

/// Records a level of what [`stage`] describes into `own.list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    host: &Host,
    first: bool,
    own: &HostList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let list = &own.list;
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, out) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !out.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                out.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let constants = source
        | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

    // Partition 4B-aligned reads suitable for the `BATCH_COPY` compute pass
    // from any unaligned or >4 GiB reads that use `CopyBufferRegion`.
    let is_compute = |&(_, off, at, len): &(&ID3D12Resource, u64, u64, u64)| {
        off & 3 == 0
            && at & 3 == 0
            && len & 3 == 0
            && off.checked_add(len).is_some_and(|e| e <= u64::from(u32::MAX))
            && at.checked_add(len).is_some_and(|e| e <= u64::from(u32::MAX))
    };
    let compute_count = reads.iter().filter(|r| is_compute(r)).count();
    let compute_pass = (compute_count >= 4)
        .then(|| batch_copy_pass(host))
        .flatten()
        .and_then(|pass| own.scratch_at((compute_count * 16) as u64).map(|scratch| (pass, scratch)));

    // Per-resource UAV barriers for only the buffers touched by this level
    // (both sources for RAW and dests for WAW) instead of a global NULL stall.
    let mut uav_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
    if first {
        let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(sources.len() + dests.len());
        for &buf in sources.iter().chain(dests.iter()) {
            let raw = buf.as_raw();
            if !seen.contains(&raw) {
                seen.push(raw);
                uav_barriers.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            // SAFETY: borrowed pointer; caller keeps `buf` alive through execution and barrier never releases it.
                            pResource: unsafe { std::mem::transmute_copy(buf) },
                        }),
                    },
                });
            }
        }
    }

    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if let Some((pass, (job_buf, job_off, job_ptr))) = compute_pass {
            let mut groups: Vec<(&ID3D12Resource, u32, u32)> = Vec::with_capacity(sources.len());
            let mut copy_reads: Vec<(&ID3D12Resource, u64, u64, u64)> = Vec::new();
            let mut copy_sources: Vec<*mut std::ffi::c_void> = Vec::new();
            let mut compute_sources: Vec<*mut std::ffi::c_void> = Vec::with_capacity(sources.len());
            let mut dst_jobs = job_ptr.cast::<[u32; 4]>();
            let mut written_jobs: u32 = 0;
            if sources.len() == 1 {
                let src_buf = sources[0];
                let raw = src_buf.as_raw();
                for &r in reads {
                    if is_compute(&r) {
                        dst_jobs.write([r.1 as u32, r.2 as u32, r.3 as u32, 0]);
                        dst_jobs = dst_jobs.add(1);
                        written_jobs += 1;
                    } else {
                        copy_reads.push(r);
                        if copy_sources.is_empty() {
                            copy_sources.push(raw);
                        }
                    }
                }
                if written_jobs > 0 {
                    compute_sources.push(raw);
                    groups.push((src_buf, 0, written_jobs));
                }
            } else {
                let mut by_source: Vec<Vec<usize>> = (0..sources.len()).map(|_| Vec::new()).collect();
                for (ri, r) in reads.iter().enumerate() {
                    let raw = r.0.as_raw();
                    if is_compute(r) {
                        if let Some(si) = sources.iter().position(|s| s.as_raw() == raw) {
                            by_source[si].push(ri);
                        }
                    } else {
                        copy_reads.push(*r);
                        if !copy_sources.contains(&raw) {
                            copy_sources.push(raw);
                        }
                    }
                }
                for (&src_buf, indices) in sources.iter().zip(by_source) {
                    if indices.is_empty() {
                        continue;
                    }
                    let group_start = written_jobs;
                    for ri in indices {
                        let r = &reads[ri];
                        dst_jobs.write([r.1 as u32, r.2 as u32, r.3 as u32, 0]);
                        dst_jobs = dst_jobs.add(1);
                        written_jobs += 1;
                    }
                    compute_sources.push(src_buf.as_raw());
                    groups.push((src_buf, group_start * 16, written_jobs - group_start));
                }
            }
            if first {
                if !uav_barriers.is_empty() {
                    list.ResourceBarrier(&uav_barriers);
                }
            } else {
                list.ResourceBarrier(&[transition(between, constants, uav)]);
            }
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(1, between.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, job_buf.GetGPUVirtualAddress() + job_off);
            const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
            for &(src_buf, group_off, group_cnt) in &groups {
                list.SetComputeRootShaderResourceView(2, src_buf.GetGPUVirtualAddress());
                let mut done_jobs = 0u32;
                while done_jobs < group_cnt {
                    let n = (group_cnt - done_jobs).min(MOST);
                    let base = group_off + done_jobs * 16;
                    list.SetComputeRoot32BitConstants(0, 1, (&raw const base).cast(), 0);
                    list.Dispatch(n, 1, 1);
                    done_jobs += n;
                }
            }
            if !copy_reads.is_empty() {
                let mut mid = Vec::with_capacity(1 + copy_sources.len());
                mid.push(transition(between, uav, dest));
                for &src_buf in &sources {
                    let raw = src_buf.as_raw();
                    if copy_sources.contains(&raw) && compute_sources.contains(&raw) {
                        mid.push(transition(src_buf, srv, source));
                    }
                }
                list.ResourceBarrier(&mid);
                for &(buffer, offset, at, len) in &copy_reads {
                    list.CopyBufferRegion(between, at, buffer, offset, len);
                }
                let mut barriers = Vec::with_capacity(1 + sources.len());
                barriers.push(transition(between, dest, constants));
                for &b in &sources {
                    let from_state = if copy_sources.contains(&b.as_raw()) { source } else { srv };
                    barriers.push(transition(b, from_state, if both(b) { dest } else { common }));
                }
                list.ResourceBarrier(&barriers);
            } else {
                let mut barriers = Vec::with_capacity(1 + sources.len());
                barriers.push(transition(between, uav, constants));
                for &b in &sources {
                    barriers.push(transition(b, srv, if both(b) { dest } else { common }));
                }
                list.ResourceBarrier(&barriers);
            }
        } else {
            let mut barriers = vec![transition(between, dest, constants)];
            barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
            if first {
                if !uav_barriers.is_empty() {
                    list.ResourceBarrier(&uav_barriers);
                }
            } else {
                list.ResourceBarrier(&[transition(between, constants, dest)]);
            }
            for &(buffer, offset, at, len) in reads {
                list.CopyBufferRegion(between, at, buffer, offset, len);
            }
            list.ResourceBarrier(&barriers);
        }
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check.
static DONE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line: refusal reasons when `take_steps` returns `Err(why)`.
static REFUSED: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

fn note_refused(why: &'static str) {
    let mut list = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, count)) = list.iter_mut().find(|(s, _)| *s == why) {
        *count += 1;
    } else {
        list.push((why, 1));
    }
}

/// Diagnostics: microseconds per `take_steps` phase (`0`: does_of+plan, `1`: holder+mapped,
/// `2`: record+close, `3`: constant_slots).
#[cfg(feature = "diagnostics")]
static PHASE_US: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (per
/// list by address, a compact bitset of step indices — avoids thousands of
/// `HashSet` inserts and ~75,000 lookups per frame).
pub(super) struct Taken {
    own: Own,
    steps: Vec<(usize, Vec<u64>)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
    refreshed: Vec<(Arc<Shadow>, usize, usize)>,
    covered: ByCopy<Vec<(usize, usize)>>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Returns the bitset slice of taken step indices for `list` once per list
    /// so per-step checks avoid repeating the linear scan over `self.steps`.
    #[inline]
    pub(super) fn bits_for(&self, list: &HostList) -> Option<&[u64]> {
        let ptr = std::ptr::from_ref(list) as usize;
        self.steps.iter().find(|&&(p, _)| p == ptr).map(|(_, bits)| bits.as_slice())
    }

    /// Tests whether step `i` is set in a slice returned by [`Self::bits_for`].
    #[inline]
    pub(super) fn bit_set(bits: Option<&[u64]>, i: usize) -> bool {
        bits.and_then(|b| b.get(i / 64)).is_some_and(|&w| (w >> (i % 64)) & 1 != 0)
    }

    /// Whether step `i` of `list` is done by this.
    #[inline]
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        Self::bit_set(self.bits_for(list), i)
    }

    /// Sorted disjoint title-address intervals of `shadow` that `own.list`
    /// GPU-copies in this submission (empty if none), so CPU refreshes skip
    /// overwriting those sub-ranges.
    pub(super) fn covered_for(&self, shadow: &Arc<Shadow>) -> &[(usize, usize)] {
        let ptr = Arc::as_ptr(shadow) as usize;
        self.covered.get(&ptr).map_or(&[], Vec::as_slice)
    }

    pub(super) fn covered_map(&self) -> &ByCopy<Vec<(usize, usize)>> {
        &self.covered
    }

    /// Whether `own.list` performed any GPU buffer copy (`Step::GpuWrite`) or
    /// replaced any `Step::Refresh` in `runs` (rare ~1–2% of submissions);
    /// when `false`, pre-collected `refresh_front` spans remain exact after
    /// folding in `own.list`'s refreshes.
    pub(super) fn affects_front(&self) -> bool {
        !self.copied.is_empty() || !self.refreshed.is_empty()
    }

    /// Records the submission number and exact GPU-copied range on each shadow
    /// whose buffer `own.list` populates on the GPU, so later CPU refreshes only
    /// wait if they would write into a cache-line-overlapping sub-range.
    pub(super) fn mark_submission(&self, submission: u64) {
        for (shadow, from, to) in &self.refreshed {
            shadow.note_gpu_refresh(submission, *from, *to);
        }
    }

    /// Raw `ID3D12Resource` pointers of carded shadows whose buffer `own.list`
    /// populates via GPU cross-copy refresh.
    pub(super) fn refreshed_buffer_ptrs(&self) -> impl Iterator<Item = usize> + '_ {
        self.refreshed
            .iter()
            .filter(|(s, ..)| s.carded())
            .map(|(s, ..)| s.buffer.as_raw() as usize)
    }

    fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        POOL.lock().unwrap_or_else(|e| e.into_inner()).push(self.own);
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> CardSteps {
        if stage() == 0 || !relay_exact() {
            return CardSteps::Refused;
        }
        let (written, writers) = {
            let mut line = line();
            if line.written.is_empty() {
                return CardSteps::Clear;
            }
            let written = line.written.clone();
            let writers = flight_writers_cached(&mut line);
            (written, writers)
        };
        #[cfg(feature = "diagnostics")]
        let phase_t = std::time::Instant::now();
        let scanned = scan_for_steps(&written, &writers, runs);
        if !scanned.has_blocked && !scanned.has_cross {
            return CardSteps::Clear;
        }
        let taken = self.take_steps(
            scanned,
            writers,
            runs,
            #[cfg(feature = "diagnostics")]
            phase_t,
        );
        match taken {
            Ok(Some(taken)) => CardSteps::Taken(Box::new(taken)),
            Ok(None) => CardSteps::Clear,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                note_refused(why);
                #[cfg(feature = "diagnostics")]
                refused(why);
                CardSteps::Refused
            }
        }
    }

    fn take_steps(
        &self,
        scanned: ScannedSteps,
        writers: Arc<Vec<Writer>>,
        runs: &[&HostList],
        #[cfg(feature = "diagnostics")] mut phase_t: std::time::Instant,
    ) -> Result<Option<Taken>, &'static str> {
        let ScannedSteps {
            has_cross,
            cross_refusal,
            cross_by_dst,
            plan: scan_plan,
            ..
        } = scanned;
        enum ChosenSteps {
            FillsOnly(Vec<(usize, usize, u32, u32, FillTo)>),
            Full {
                chosen: Vec<(usize, u32)>,
                does: Vec<Does>,
                steps: Vec<(u32, u32)>,
                fill_tos: Vec<(usize, FillTo)>,
            },
        }
        let chosen_steps = match scan_plan {
            ScanPlan::FillsOnly {
                early_refusal,
                fill_no_to,
                asked_count,
                fills,
            } => {
                if let Some(why) = early_refusal {
                    return Err(why);
                }
                if asked_count > MOST {
                    return Err("too many steps depend on it");
                }
                if fill_no_to {
                    return Err("a fill of memory the card cannot be given the bytes of");
                }
                ChosenSteps::FillsOnly(fills)
            }
            ScanPlan::Full {
                does,
                steps,
                fill_tos,
            } => {
                let mut behind = None;
                let chosen = match plan(&does, stage(), placed_order(), &mut behind) {
                    Ok(chosen) => chosen,
                    Err(why) => {
                        #[cfg(feature = "diagnostics")]
                        if why == PLACED_UNWRITTEN
                            && let Some((p, r)) = behind
                        {
                            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                            if COUNT.fetch_add(1, Ordering::Relaxed) < 16 {
                                let place = |i: usize| Some(steps[i].0 as usize);
                                let reader_kind = runs
                                    .get(steps[r].0 as usize)
                                    .and_then(|l| {
                                        l.deferred().copies.get(steps[r].1 as usize).map(|s| match s {
                                            Step::Copy(..) => "Copy",
                                            Step::Fill(_, _, _, Some(FillTo::Slot(..))) => "Fill(Slot)",
                                            Step::Fill(_, _, _, Some(FillTo::Buffer(..))) => "Fill(Buffer)",
                                            Step::Fill(_, _, _, None) => "Fill(None)",
                                            Step::Texture(..) => "Texture",
                                            Step::Plane(..) => "Plane",
                                            Step::Host(..) => "Host",
                                            Step::Placed(..) => "Placed",
                                            _ => "Other",
                                        })
                                    })
                                    .unwrap_or("?");
                                tracing::debug!(
                                    lists = runs.len(),
                                    placed_list = ?place(p),
                                    reader_list = ?place(r),
                                    placed_step = ?does[p],
                                    reader_step = ?does[r],
                                    reader_kind,
                                    "card_steps PLACED_UNWRITTEN refusal detail"
                                );
                            }
                        }
                        return Err(why);
                    }
                };
                ChosenSteps::Full {
                    chosen,
                    does,
                    steps,
                    fill_tos,
                }
            }
        };

        // Cross-copy refreshes: a submission refreshes a read-only shadow (e.g.
        // a small `shadow::exact` view inside the 174 MiB heap) while an in-flight
        // shader writes those bytes through another host copy. Copy the bytes on
        // the GPU in `own.list` instead of stalling the CPU for the flight to land.
        let mut cross_targets: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
        let mut cross_steps: Vec<(u32, u32)> = Vec::new();
        let mut cross_covered: ByCopy<Vec<(usize, usize)>> = ByCopy::default();
        if has_cross {
            if let Some(why) = cross_refusal {
                return Err(why);
            }
            if !cross_by_dst.is_empty() {
                let mut gpu_written: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>> = Default::default();
                for list in runs {
                    for step in &list.deferred().copies {
                        if let Step::GpuWrite(shadow, ..) = step {
                            gpu_written.insert(Arc::as_ptr(shadow) as usize);
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                let log_cross_refusal = |why: &'static str, shadow: &Arc<Shadow>, len: usize, carded: bool, pending: bool, gw: bool| {
                    static SEEN: Mutex<Vec<(u64, u64, usize)>> = Mutex::new(Vec::new());
                    let span = shadow.span();
                    let key = (span.0, span.1, len);
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if seen.len() < 16 && !seen.contains(&key) {
                        seen.push(key);
                        let has_before = shadow.card_sides().is_some_and(|(_, b, _)| b.is_some());
                        let w = writers.iter().find(|w| {
                            w.from < (span.0 as usize).saturating_add(span.1 as usize)
                                && (span.0 as usize) < w.to
                                && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))
                        });
                        let w_span = w.and_then(|w| w.shadow.as_ref()).map(|s| s.span());
                        let w_carded = w.and_then(|w| w.shadow.as_ref()).is_some_and(|s| s.carded());
                        tracing::debug!(
                            why,
                            dst = format_args!("{:#x}+{:#x}", span.0, span.1),
                            refresh_len = len,
                            carded,
                            has_before,
                            pending,
                            gpu_written = gw,
                            writer = format_args!("{w_span:?}"),
                            writer_carded = w_carded,
                            "card_steps cross-copy refusal"
                        );
                    }
                };
                const CROSS_MAX: usize = 8 << 20;
                for (ptr, (dst_shadow, refreshes)) in cross_by_dst {
                    let carded = dst_shadow.carded();
                    let gw = gpu_written.contains(&ptr);
                    if carded || gw {
                        let why = if carded {
                            "a carded host copy refreshes memory a flight writes through another host copy"
                        } else {
                            "a written host copy refreshes memory a flight writes through another host copy"
                        };
                        #[cfg(feature = "diagnostics")]
                        let first_len = refreshes.first().map_or(0, |&(a, b, _, _)| b - a);
                        #[cfg(feature = "diagnostics")]
                        log_cross_refusal(why, &dst_shadow, first_len, carded, false, gw);
                        return Err(why);
                    }
                    // Clip to exact writer-overlapping sub-ranges grouped by writer shadow so
                    // large read-only windows overlapping a small carded writer only GPU-copy
                    // the overlapping sub-range(s) instead of staging the entire window.
                    let mut raw_overlaps: Vec<(usize, usize, usize)> = Vec::new();
                    for &(r_from, r_to, _, _) in &refreshes {
                        for w in writers.iter() {
                            let collides = w.from < r_to
                                && r_from < w.to
                                && match &w.shadow {
                                    Some(s) => !Arc::ptr_eq(s, &dst_shadow),
                                    None => w.copy,
                                };
                            if collides {
                                let w_ptr = w.shadow.as_ref().map_or(0, |s| Arc::as_ptr(s) as usize);
                                raw_overlaps.push((w_ptr, r_from.max(w.from), r_to.min(w.to)));
                            }
                        }
                    }
                    raw_overlaps.sort_unstable();
                    let mut per_writer: Vec<(usize, usize)> = Vec::new();
                    let mut i = 0;
                    while i < raw_overlaps.len() {
                        let (w_ptr, from, mut to) = raw_overlaps[i];
                        i += 1;
                        while i < raw_overlaps.len() && raw_overlaps[i].0 == w_ptr && raw_overlaps[i].1 <= to {
                            to = to.max(raw_overlaps[i].2);
                            i += 1;
                        }
                        per_writer.push((from, to));
                    }
                    let mut covered = per_writer.clone();
                    covered.sort_unstable();
                    let mut merged_covered: Vec<(usize, usize)> = Vec::with_capacity(covered.len());
                    for (from, to) in covered {
                        match merged_covered.last_mut() {
                            Some(last) if from <= last.1 => last.1 = last.1.max(to),
                            _ => merged_covered.push((from, to)),
                        }
                    }
                    for (from, to) in per_writer {
                        let len = to.saturating_sub(from);
                        if len == 0 || len > CROSS_MAX {
                            let why = "a large host copy refreshes memory a flight writes through another host copy";
                            #[cfg(feature = "diagnostics")]
                            log_cross_refusal(why, &dst_shadow, len, false, false, false);
                            return Err(why);
                        }
                        if dst_shadow.writes_pending_in(from, to) {
                            let why = "a busy host copy refreshes memory a flight writes through another host copy";
                            #[cfg(feature = "diagnostics")]
                            log_cross_refusal(why, &dst_shadow, len, false, true, false);
                            return Err(why);
                        }
                        // Refuse if any step in this submission writes into the refreshed range.
                        let written_here = match &chosen_steps {
                            ChosenSteps::FillsOnly(_) => false,
                            ChosenSteps::Full { does, .. } => does.iter().any(|d| match *d {
                                Does::Run => true,
                                Does::Copy { dst, len, .. } | Does::Placed { dst, len, .. } => meet((dst, dst + len), (from, to)),
                                _ => false,
                            }),
                        };
                        if written_here {
                            return Err("a step writes what a cross-copy refresh reads");
                        }
                        cross_targets.push((dst_shadow.clone(), from, to));
                    }
                    // Skip colliding refreshes wholly covered by GPU copies, and always
                    // record `merged_covered` so any remaining partial or bracketing CPU
                    // refresh on `dst_shadow` leaves GPU-populated sub-ranges untouched.
                    for (r_from, r_to, list_idx, step_idx) in refreshes {
                        if merged_covered.iter().any(|&(c_from, c_to)| c_from <= r_from && r_to <= c_to) {
                            cross_steps.push((list_idx, step_idx));
                        }
                    }
                    if !merged_covered.is_empty() {
                        cross_covered.insert(ptr, merged_covered);
                    }
                }
            }
        }

        let chosen_count = match &chosen_steps {
            ChosenSteps::FillsOnly(fills) => fills.len(),
            ChosenSteps::Full { chosen, .. } => chosen.len(),
        };
        if chosen_count == 0 && cross_targets.is_empty() {
            return Ok(None);
        }
        #[cfg(feature = "diagnostics")]
        {
            PHASE_US[0].fetch_add(phase_t.elapsed().as_micros() as u64, Ordering::Relaxed);
            phase_t = std::time::Instant::now();
        }
        // Pool unique source shadows by index to avoid thousands of atomic
        // `Arc::clone`/`Drop` refcount bounces on the 174 MiB heap shadow.
        let mut shadow_pool: Vec<Arc<Shadow>> = Vec::with_capacity(8);
        let intern_shadow = |pool: &mut Vec<Arc<Shadow>>, s: &Arc<Shadow>| -> usize {
            let ptr = Arc::as_ptr(s);
            if let Some(idx) = pool.iter().position(|p| Arc::as_ptr(p) == ptr) {
                idx
            } else {
                pool.push(s.clone());
                pool.len() - 1
            }
        };
        // Precompute non-overlapping single-owner writer spans whose shadow
        // covers `[w.from, w.to)`, subtracting any conflicting writer intervals
        // (such as 4–8 byte bottom-of-pipe `Late::Write` fences inside the
        // 174 MiB heap) so 99.99%+ of fills resolve in O(1) without calling
        // `holder()`, cloning `Arc<Shadow>`, or allocating `held`.
        let mut fast_writers: Vec<(usize, usize, usize)> = Vec::new();
        let mut conflicts: Vec<(usize, usize)> = Vec::new();
        for (wi, w) in writers.iter().enumerate() {
            let Some(s) = &w.shadow else {
                continue;
            };
            let (s_start, s_len) = s.span();
            if (w.from as u64) < s_start || (w.to as u64) > s_start + s_len {
                continue;
            }
            conflicts.clear();
            for (oj, other) in writers.iter().enumerate() {
                if oj != wi
                    && meet((w.from, w.to), (other.from, other.to))
                    && !other.shadow.as_ref().is_some_and(|os| Arc::ptr_eq(os, s))
                {
                    conflicts.push((other.from.max(w.from), other.to.min(w.to)));
                }
            }
            let idx = intern_shadow(&mut shadow_pool, s);
            if conflicts.is_empty() {
                fast_writers.push((w.from, w.to, idx));
            } else {
                conflicts.sort_unstable();
                let mut at = w.from;
                for &(c_lo, c_hi) in &conflicts {
                    if c_lo > at {
                        fast_writers.push((at, c_lo, idx));
                    }
                    at = at.max(c_hi);
                }
                if at < w.to {
                    fast_writers.push((at, w.to, idx));
                }
            }
        }
        if fast_writers.len() > 1 {
            fast_writers.sort_unstable();
            let mut write = 0usize;
            for read in 0..fast_writers.len() {
                let (lo, hi, idx) = fast_writers[read];
                if write > 0 && fast_writers[write - 1].2 == idx && lo <= fast_writers[write - 1].1 {
                    fast_writers[write - 1].1 = fast_writers[write - 1].1.max(hi);
                } else {
                    fast_writers[write] = (lo, hi, idx);
                    write += 1;
                }
            }
            fast_writers.truncate(write);
        }
        let mut last_fast: Option<(usize, usize, usize)> = None;

        let mut ops: Vec<Op> = Vec::with_capacity(chosen_count + cross_targets.len());
        // The places read, packed as `(src, (from_idx << 48) | (level << 32) | len)`:
        // `len <= BETWEEN` (32 MiB) and `from_idx, level < 65536`, hashing 2 words instead of 4.
        let mut places: HashMap<(u64, u64), u64> =
            HashMap::with_capacity_and_hasher(chosen_count.min(4096), Default::default());
        let pack_place = |from_idx: usize, src: usize, len: usize, level: u32| -> (u64, u64) {
            debug_assert!(from_idx <= u16::MAX as usize && level <= u16::MAX as u32 && len <= u32::MAX as usize);
            (
                src as u64,
                ((from_idx as u64) << 48) | (u64::from(level) << 32) | (len as u64),
            )
        };
        // Fallback cache when a range is not covered by a single fast writer.
        let mut held: HashMap<(usize, usize), usize> = HashMap::default();
        let mut room = MappedPages::default();
        let mut end = 0u64;
        // Lazily cloned copy of `writers` only if a `Does::Copy` appends a new writer.
        let mut extra_writers: Option<Vec<Writer>> = None;
        let mut refreshed_shadows: Vec<(Arc<Shadow>, usize, usize)> = Vec::with_capacity(cross_targets.len());
        for (dst_shadow, from, to) in cross_targets {
            let len = to - from;
            let src_shadow = holder(&writers, from, to)?;
            if Arc::ptr_eq(&src_shadow, &dst_shadow) {
                continue;
            }
            let from_idx = intern_shadow(&mut shadow_pool, &src_shadow);
            let place = pack_place(from_idx, from, len, 0);
            let (at, first_read) = match places.entry(place) {
                std::collections::hash_map::Entry::Occupied(e) => (*e.get(), false),
                std::collections::hash_map::Entry::Vacant(e) => {
                    if end + len as u64 > BETWEEN {
                        return Err("too much at once");
                    }
                    if !mapped(from, to, &mut room) {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    e.insert(at);
                    (at, true)
                }
            };
            refreshed_shadows.push((dst_shadow.clone(), from, to));
            ops.push(Op {
                from: (from_idx, from),
                len,
                at,
                level: 0,
                first_read,
                to: To::Refresh(dst_shadow, from),
            });
        }
        let mut taken_pairs: Vec<(u32, u32)> = Vec::with_capacity(chosen_count);
        let mut max_level = 0u32;
        match chosen_steps {
            ChosenSteps::FillsOnly(fills) => {
                for (src, len, list_idx, step_idx, fto) in fills {
                    if len == 0 {
                        return Err("nothing to read");
                    }
                    let src_end = src + len;
                    let from_idx = if let Some((f_lo, f_hi, f_idx)) = last_fast
                        && src >= f_lo
                        && src_end <= f_hi
                    {
                        f_idx
                    } else if let Some(&hit) = {
                        let pos = fast_writers.partition_point(|&(lo, _, _)| lo <= src);
                        pos.checked_sub(1).and_then(|p| fast_writers.get(p)).filter(|&&(_, hi, _)| hi >= src_end)
                    } {
                        last_fast = Some(hit);
                        hit.2
                    } else if let Some(&idx) = held.get(&(src, len)) {
                        idx
                    } else {
                        let s = holder(&writers, src, src_end)?;
                        let idx = intern_shadow(&mut shadow_pool, &s);
                        held.insert((src, len), idx);
                        idx
                    };
                    let place = pack_place(from_idx, src, len, 0);
                    let (at, first_read) = match places.entry(place) {
                        std::collections::hash_map::Entry::Occupied(e) => (*e.get(), false),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            if end + len as u64 > BETWEEN {
                                return Err("too much at once");
                            }
                            if !mapped(src, src_end, &mut room) {
                                return Err("not all of what it reads is mapped");
                            }
                            let at = end;
                            end = (end + len as u64).next_multiple_of(256);
                            e.insert(at);
                            (at, true)
                        }
                    };
                    let to = match fto {
                        FillTo::Slot(heap, index) => To::Slot(heap, index),
                        FillTo::Buffer(buffer) => To::Buffer(buffer),
                    };
                    taken_pairs.push((list_idx, step_idx));
                    ops.push(Op {
                        from: (from_idx, src),
                        len,
                        at,
                        level: 0,
                        first_read,
                        to,
                    });
                }
            }
            ChosenSteps::Full {
                chosen,
                does,
                steps,
                mut fill_tos,
            } => {
                // Cursor into sorted sparse `fill_tos` (entries are in strictly ascending `does` index order).
                let mut fill_cursor = 0usize;
                for &(i, level) in &chosen {
                    max_level = max_level.max(level);
                    taken_pairs.push(steps[i]);
                    let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                        continue;
                    };
                    let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                        continue;
                    };
                    if len == 0 {
                        return Err("nothing to read");
                    }
                    let src_end = src + len;
                    let cur_writers: &[Writer] = extra_writers.as_deref().unwrap_or(&writers);
                    let from_idx = if let Some((f_lo, f_hi, f_idx)) = last_fast
                        && src >= f_lo
                        && src_end <= f_hi
                    {
                        f_idx
                    } else if let Some(&hit) = {
                        let pos = fast_writers.partition_point(|&(lo, _, _)| lo <= src);
                        pos.checked_sub(1).and_then(|p| fast_writers.get(p)).filter(|&&(_, hi, _)| hi >= src_end)
                    } {
                        last_fast = Some(hit);
                        hit.2
                    } else if let Some(&idx) = held.get(&(src, len)) {
                        idx
                    } else {
                        let s = holder(cur_writers, src, src_end)?;
                        let idx = intern_shadow(&mut shadow_pool, &s);
                        held.insert((src, len), idx);
                        idx
                    };
                    let place = pack_place(from_idx, src, len, level);
                    let (at, first_read) = match places.entry(place) {
                        std::collections::hash_map::Entry::Occupied(e) => (*e.get(), false),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            if end + len as u64 > BETWEEN {
                                return Err("too much at once");
                            }
                            if !mapped(src, src_end, &mut room) {
                                return Err("not all of what it reads is mapped");
                            }
                            let at = end;
                            end = (end + len as u64).next_multiple_of(256);
                            e.insert(at);
                            (at, true)
                        }
                    };
                    let to = match does[i] {
                        Does::Copy { .. } => {
                            let cur_w: &[Writer] = extra_writers.as_deref().unwrap_or(&writers);
                            let to = holder(cur_w, dst, dst + len)?;
                            if elsewhere_runs(runs, Arc::as_ptr(&to) as usize, dst, dst + len) {
                                return Err("another host copy of what it writes is read");
                            }
                            if !mapped(dst, dst + len, &mut room) {
                                return Err("not all of what it writes is mapped");
                            }
                            // What the steps behind it read of it is in that host
                            // copy, or nowhere.
                            extra_writers.get_or_insert_with(|| (*writers).clone()).push(Writer {
                                shadow: Some(to.clone()),
                                from: dst,
                                to: dst + len,
                                copy: true,
                            });
                            held.clear();
                            fast_writers.clear();
                            last_fast = None;
                            To::Copy(to, dst)
                        }
                        _ => {
                            while fill_cursor < fill_tos.len() && fill_tos[fill_cursor].0 < i {
                                fill_cursor += 1;
                            }
                            let fto = if fill_cursor < fill_tos.len() && fill_tos[fill_cursor].0 == i {
                                let got = std::mem::replace(&mut fill_tos[fill_cursor].1, FillTo::Slot(0, 0));
                                fill_cursor += 1;
                                Some(got)
                            } else {
                                let (list_idx, step_idx) = steps[i];
                                runs.get(list_idx as usize).and_then(|l| match l.deferred().copies.get(step_idx as usize) {
                                    Some(Step::Fill(_, _, _, to)) => to.clone(),
                                    _ => None,
                                })
                            };
                            match fto {
                                Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                                Some(FillTo::Buffer(buffer)) => To::Buffer(buffer),
                                None => continue,
                            }
                        }
                    };
                    ops.push(Op {
                        from: (from_idx, src),
                        len,
                        at,
                        level,
                        first_read,
                        to,
                    });
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        PHASE_US[1].fetch_add(phase_t.elapsed().as_micros() as u64, Ordering::Relaxed);
        let Some(own) = self.own_list() else {
            return Err("no host list or buffer for it");
        };
        // SAFETY: a live buffer; its GPU VA is immutable.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        // Fuse span tracking, copy collection, level-0 read/write extraction,
        // and descriptor-slot bucketing into a single cache-hot pass over `ops`
        // (11,000+ entries/frame on the 99.9% `max_level == 0` fast path).
        let parts = if ops.len() < 32 { 1 } else { (ops.len() / 32).min(16) };
        let mut buckets: Vec<Vec<(usize, u32, u64, u32)>> =
            (0..parts).map(|_| Vec::with_capacity(ops.len() / parts + 16)).collect();
        let mut pool_spans: Vec<(usize, usize)> = vec![(usize::MAX, 0); shadow_pool.len()];
        let mut extra_spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
        let mut copied: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
        let mut level0_reads: Vec<(&ID3D12Resource, u64, u64, u64)> =
            Vec::with_capacity(if max_level == 0 { places.len() } else { 0 });
        let mut level0_writes: Vec<(&ID3D12Resource, u64, u64, u64)> = Vec::new();
        let mut slot_ops = 0usize;
        let mut copies = 0usize;
        let mut total_bytes = 0u64;
        for op in &ops {
            let ps = &mut pool_spans[op.from.0];
            ps.0 = ps.0.min(op.from.1);
            ps.1 = ps.1.max(op.from.1 + op.len);
            let len_u64 = op.len as u64;
            total_bytes += len_u64;
            if max_level == 0 && op.first_read {
                let src_shadow = &shadow_pool[op.from.0];
                level0_reads.push((&src_shadow.buffer, src_shadow.offset(op.from.1 as u64), op.at, len_u64));
            }
            match &op.to {
                To::Slot(heap, index) => {
                    let bucket = *index as usize / 64 % parts;
                    buckets[bucket].push((*heap, *index, gpu + op.at, op.len as u32));
                    slot_ops += 1;
                }
                To::Copy(to, dst) => {
                    let span = extra_spans.entry(Arc::as_ptr(to) as usize).or_insert_with(|| (to.clone(), *dst, *dst + op.len));
                    (span.1, span.2) = (span.1.min(*dst), span.2.max(*dst + op.len));
                    copied.push((to.clone(), *dst, *dst + op.len));
                    copies += 1;
                    if max_level == 0 {
                        level0_writes.push((&to.buffer, to.offset(*dst as u64), op.at, len_u64));
                    }
                }
                To::Refresh(to, dst) => {
                    copies += 1;
                    if max_level == 0 {
                        level0_writes.push((&to.buffer, to.offset(*dst as u64), op.at, len_u64));
                    }
                }
                To::Buffer(buffer) => {
                    if max_level == 0 {
                        level0_writes.push((buffer, 0, op.at, len_u64));
                    }
                }
            }
        }
        // First every refresh, then the writes: the bytes compared with are
        // the title's.
        for (shadow, (from, to)) in shadow_pool.iter().zip(pool_spans) {
            if from < to {
                if let Some((_, efrom, eto)) = extra_spans.remove(&(Arc::as_ptr(shadow) as usize)) {
                    let lo = from.min(efrom);
                    let hi = to.max(eto);
                    shadow.refresh(&own.list, lo as u64, (hi - lo) as u64);
                } else {
                    shadow.refresh(&own.list, from as u64, (to - from) as u64);
                }
            }
        }
        for (shadow, from, to) in extra_spans.into_values() {
            shadow.refresh(&own.list, from as u64, (to - from) as u64);
        }
        for (to, dst, dst_end) in &copied {
            to.gpu_writes(&own.list, *dst as u64, (*dst_end - *dst) as u64);
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let record_and_close = || {
            #[cfg(feature = "diagnostics")]
            let rec_t = std::time::Instant::now();
            if max_level == 0 {
                record(self, true, &own.list, &own.between, &level0_reads, &level0_writes);
            } else {
                for level in 0..=max_level {
                    let mut reads = Vec::new();
                    let mut writes = Vec::new();
                    for op in ops.iter().filter(|op| op.level == level) {
                        let len = op.len as u64;
                        if op.first_read {
                            let src_shadow = &shadow_pool[op.from.0];
                            reads.push((&src_shadow.buffer, src_shadow.offset(op.from.1 as u64), op.at, len));
                        }
                        match &op.to {
                            To::Copy(to, dst) | To::Refresh(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                            To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                            To::Slot(..) => {}
                        }
                    }
                    record(self, level == 0, &own.list, &own.between, &reads, &writes);
                }
            }
            own.list.close();
            #[cfg(feature = "diagnostics")]
            PHASE_US[2].fetch_add(rec_t.elapsed().as_micros() as u64, Ordering::Relaxed);
        };
        if slot_ops > 0 {
            // Overlap recording + closing `own.list` (task 0, started immediately
            // on this thread) with the parallel descriptor `constant_slots`
            // buckets (tasks 1..=parts) on `victory-under`: `own.list` is only
            // touched by task 0 and `own.between` is an immutable COM resource.
            struct SyncTask<F>(F);
            // SAFETY: `task == 0` runs at most once inside `each_under` (which
            // joins before returning), exclusively accessing `own.list` and the
            // read-only slices while tasks `1..=parts` only touch `buckets` and
            // immutable `&own.between`.
            unsafe impl<F> Sync for SyncTask<F> {}
            impl<F: Fn()> SyncTask<F> {
                fn run(&self) {
                    (self.0)();
                }
            }
            let rec_task = SyncTask(record_and_close);
            #[cfg(feature = "diagnostics")]
            let slots_t = std::time::Instant::now();
            crate::land::each_under(parts + 1, &|task| {
                if task == 0 {
                    rec_task.run();
                } else {
                    let part = task - 1;
                    if !buckets[part].is_empty() {
                        crate::descriptor::constant_slots(&buckets[part], &own.between, gpu);
                    }
                }
            });
            #[cfg(feature = "diagnostics")]
            PHASE_US[3].fetch_add(slots_t.elapsed().as_micros() as u64, Ordering::Relaxed);
        } else {
            record_and_close();
        }
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(total_bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops, &shadow_pool);
        let mut bits_by_list: Vec<Vec<u64>> = vec![Vec::new(); runs.len()];
        let mut mark = |(list_idx, step_idx): (u32, u32)| {
            let bits = &mut bits_by_list[list_idx as usize];
            let step_idx = step_idx as usize;
            let word = step_idx / 64;
            if bits.len() <= word {
                bits.resize(word + 1, 0);
            }
            bits[word] |= 1u64 << (step_idx % 64);
        };
        for pair in taken_pairs {
            mark(pair);
        }
        for pair in cross_steps {
            mark(pair);
        }
        let mut taken_steps: Vec<(usize, Vec<u64>)> = Vec::with_capacity(runs.len());
        for (list, bits) in runs.iter().zip(bits_by_list) {
            if bits.is_empty() {
                continue;
            }
            let ptr = std::ptr::from_ref::<HostList>(list) as usize;
            if let Some((_, existing)) = taken_steps.iter_mut().find(|(p, _)| *p == ptr) {
                if existing.len() < bits.len() {
                    existing.resize(bits.len(), 0);
                }
                for (dst, src) in existing.iter_mut().zip(bits) {
                    *dst |= src;
                }
            } else {
                taken_steps.push((ptr, bits));
            }
        }
        Ok(Some(Taken {
            own,
            steps: taken_steps,
            copied,
            refreshed: refreshed_shadows,
            covered: cross_covered,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer_local(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        let list = self.new_list().ok()?;
        Some(Own { list, between })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op], shadow_pool: &[Arc<Shadow>]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) | To::Refresh(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, shadow_pool[op.from.0].span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let refused = std::mem::take(&mut *REFUSED.lock().unwrap_or_else(|e| e.into_inner()));
    let why = if refused.is_empty() {
        String::new()
    } else {
        let mut parts: Vec<String> = refused.into_iter().map(|(s, n)| format!("{s} ({:.2})", n as f64 / frames)).collect();
        parts.sort();
        format!(" [{}]", parts.join("; "))
    };
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited{why}",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
    );
    #[cfg(feature = "diagnostics")]
    {
        let p: Vec<f64> = PHASE_US.iter().map(|u| u.swap(0, Ordering::Relaxed) as f64 / (frames * 1000.0)).collect();
        tracing::info!(
            "steps on the card breakdown per frame: plan {:.2} ms, holder+mapped {:.2} ms, record {:.2} ms, slots {:.2} ms",
            p[0],
            p[1],
            p[2],
            p[3],
        );
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed {
            dst: 2000,
            src: 3000,
            len: 64,
            waits_yes: false,
            waits_readers: false,
            from_cpu: false,
        };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));

        // A placed copy with `Waits::Yes` refuses even when another fill is taken.
        let placed_yes = Does::Placed {
            dst: 2000,
            src: 3000,
            len: 64,
            waits_yes: true,
            waits_readers: false,
            from_cpu: true,
        };
        assert!(plan(&[fill(5000, 64, true), placed_yes], 2, true, &mut None).is_err());

        // A placed copy with `Waits::ForReaders` (`prepare(false)` skips title memory)
        // refuses when any non-taken CPU step *behind* it reads `dst` (recording the
        // cut pair in `behind`), while steps *ahead* of it legitimately read pre-copy
        // title memory.
        let placed_readers = Does::Placed {
            dst: 2000,
            src: 3000,
            len: 64,
            waits_yes: false,
            waits_readers: true,
            from_cpu: false,
        };
        let mut cut = None;
        assert_eq!(plan(&[fill(5000, 64, true), placed_readers, fill(2016, 16, false)], 2, true, &mut cut), Err(PLACED_UNWRITTEN));
        assert_eq!(cut, Some((1, 2)));
        assert!(plan(&[fill(2016, 16, false), fill(5000, 64, true), placed_readers], 2, true, &mut None).is_ok());
        assert!(plan(&[fill(5000, 64, true), placed_readers, fill(6000, 16, false)], 2, true, &mut None).is_ok());
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            host,
            true,
            &own.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(host, false, &own.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1077, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list().unwrap();
        own.list.close();
    }

    #[test]
    fn batch_copy_matches_exact_bytes() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        const SIZE: usize = 1 << 16;
        let (src0, src0_ptr) = host.shared_buffer(SIZE as u64).unwrap();
        let (src1, src1_ptr) = host.shared_buffer(SIZE as u64).unwrap();
        let (dst, dst_ptr) = host.shared_buffer(SIZE as u64).unwrap();
        // SAFETY: mappings of `SIZE` bytes.
        let (s0, s1, d) = unsafe {
            (
                std::slice::from_raw_parts_mut(src0_ptr, SIZE),
                std::slice::from_raw_parts_mut(src1_ptr, SIZE),
                std::slice::from_raw_parts_mut(dst_ptr, SIZE),
            )
        };
        for i in 0..SIZE {
            s0[i] = ((i.wrapping_mul(37)) ^ (i >> 5) ^ 0xA5) as u8;
            s1[i] = ((i.wrapping_mul(73)) ^ (i >> 3) ^ 0x5A) as u8;
            d[i] = 0xCC;
        }
        let own = host.own_list().unwrap();
        // Mix of 4B, 12B, 16B, 20B, 512B, 524B, 4096B aligned reads across two
        // sources plus one unaligned read to exercise both `BATCH_COPY` and the
        // mixed fallback path.
        let reads: [(&ID3D12Resource, u64, u64, u64); 8] = [
            (&src0, 4, 0, 4),
            (&src1, 12, 256, 12),
            (&src0, 32, 512, 16),
            (&src1, 64, 768, 20),
            (&src0, 1024, 1024, 512),
            (&src1, 2048, 2048, 524),
            (&src0, 8192, 4096, 4096),
            (&src1, 5001, 10240, 7),
        ];
        let writes: [(&ID3D12Resource, u64, u64, u64); 8] = [
            (&dst, 0, 0, 4),
            (&dst, 256, 256, 12),
            (&dst, 512, 512, 16),
            (&dst, 768, 768, 20),
            (&dst, 1024, 1024, 512),
            (&dst, 2048, 2048, 524),
            (&dst, 4096, 4096, 4096),
            (&dst, 10240, 10240, 7),
        ];
        record(host, true, &own.list, &own.between, &reads, &writes);
        // Second level exercising pure aligned `BATCH_COPY` after `constants -> UAV`.
        let reads2: [(&ID3D12Resource, u64, u64, u64); 4] = [
            (&dst, 1024, 16384, 512),
            (&dst, 2048, 17408, 524),
            (&src0, 4096, 18432, 256),
            (&src1, 12288, 18944, 1024),
        ];
        let writes2: [(&ID3D12Resource, u64, u64, u64); 4] = [
            (&dst, 20480, 16384, 512),
            (&dst, 21504, 17408, 524),
            (&dst, 22528, 18432, 256),
            (&dst, 23040, 18944, 1024),
        ];
        record(host, false, &own.list, &own.between, &reads2, &writes2);
        own.list.close();
        host.execute(&[&own.list]);
        assert_eq!(host.log_messages(), None);
        assert_eq!(&d[0..4], &s0[4..8]);
        assert_eq!(&d[256..268], &s1[12..24]);
        assert_eq!(&d[512..528], &s0[32..48]);
        assert_eq!(&d[768..788], &s1[64..84]);
        assert_eq!(&d[1024..1536], &s0[1024..1536]);
        assert_eq!(&d[2048..2572], &s1[2048..2572]);
        assert_eq!(&d[4096..8192], &s0[8192..12288]);
        assert_eq!(&d[10240..10247], &s1[5001..5008]);
        assert_eq!(&d[20480..20992], &s0[1024..1536]);
        assert_eq!(&d[21504..22028], &s1[2048..2572]);
        assert_eq!(&d[22528..22784], &s0[4096..4352]);
        assert_eq!(&d[23040..24064], &s1[12288..13312]);
        POOL.lock().unwrap().push(own);
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list
                    .CopyBufferRegion(&first.buffer, first.offset(start as u64 + 4500), &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }
}
