//! Buffer registry, window grid, tail folding, and address lookup.

use super::*;

pub(super) struct Entry {
    pub(super) end: u64,
    pub(super) shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
pub(super) static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

pub(super) fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
pub(super) static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
pub(super) const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
pub(super) type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
pub(super) fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

pub(super) fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
pub(super) fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
pub(super) fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

pub(super) fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

pub(super) fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // Compare the title buffer's actual byte length `len` against
        // `card_limits().0` (not the 64-KiB-rounded `size`) so small buffers
        // (< `VICTORY_CARD_BUFFERS_MIN_KB`) can fold into their 4 MiB window
        // instead of creating thousands of 64 KiB card buffers that collide
        // with loose windows in `card_steps::copied_read`.
        let big = cards() && (len >= card_limits().0 || card_all());
        // Folded (`VICTORY_FOLD_BUFFERS`, on unless 0): a buffer inside one
        // window takes the window of the title's memory around it as its
        // copy, the one asks by address outside buffers are given, instead
        // of a second copy of the same bytes. Two copies of one range made
        // every submission that refreshed one while a flight's shaders wrote
        // the other wait for the card to drain (Neptune: 179.2 -> 160.1 ms
        // a frame, settles 4.5 -> 1.0; viyourmom a540bb8, by way of
        // meeyao/victory-8gb-linux). Not one that crosses a grid line: its
        // window would be two cells no other ask names, a third copy.
        // (`let_go_idle` keeps a window a buffer holds.)
        // Never fold into a CPU-mapped ReBAR window (`mapped == true`, slow CPU
        // readback if shader-written), and allow folding even `big` buffers into
        // a card-backed VRAM window (`window.carded() == true`) so both buffer
        // and loose-window accesses share one VRAM copy with GPU hash/compare.
        if fold_buffers()
            && folds(key.0, entry.end, window())
            && let Some(window) = loose_for_fold(key.0, entry.end, big)
        {
            if FOLDED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    carded = window.carded(),
                    "a buffer's copy is its window's (VICTORY_FOLD_BUFFERS)"
                );
            }
            entry.shadow = Some(window);
            return entry.shadow.clone();
        }
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the CPU-side staging buffer is never read by shaders
        // directly (so it skips `mapped()` via `shared_buffer_local`).
        let on_card = card_for(size);
        let host = host()?;
        let (buffer, data) = if on_card.is_some() {
            host.shared_buffer_local(size)?
        } else {
            host.shared_buffer(size)?
        };
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        let (buffer, card) = match on_card {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    self_weak: std::sync::OnceLock::new(),
                    pending_rehash: Mutex::default(),
                    size,
                    vram_counted: true,
                    by_address_vram: false,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            register_carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
pub(super) const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
pub(super) fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// Whether a buffer that fits in one window takes the window of the title's
/// memory it lies in as its copy, rather than a copy of its own (on unless
/// `VICTORY_FOLD_BUFFERS=0`, which gives every buffer its own copy, as
/// before).
pub(super) fn fold_buffers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fold_setting(std::env::var_os("VICTORY_FOLD_BUFFERS").as_deref()))
}

/// [`fold_buffers`] for a value of `VICTORY_FOLD_BUFFERS`.
pub(super) fn fold_setting(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether the buffer `[start, end)` lies in one window of the `grid`
/// ([`window_of`]), and so can take that window as its copy.
pub(super) fn folds(start: u64, end: u64, grid: u64) -> bool {
    end > start && window_of(start, end, grid).1 == grid
}

/// Buffers that took a window as their copy since the start
/// ([`fold_buffers`]).
pub(crate) static FOLDED: AtomicU64 = AtomicU64::new(0);

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
pub(super) fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
pub(super) fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
pub(super) const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
pub(super) fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
pub(super) fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
pub(super) fn fine() -> bool {
    tails() || window() < WINDOW
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
pub(super) fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = host.shared_buffer_local(len)?;
    let mut on_card = None;
    if room {
        let prev = BY_ADDRESS_USED.fetch_add(len, Ordering::Relaxed);
        if prev.saturating_add(len) <= most {
            on_card = host.uav_buffer(len);
        }
        if on_card.is_none() {
            BY_ADDRESS_USED.fetch_sub(len, Ordering::Relaxed);
        }
    }
    let has_vram = on_card.is_some();
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // Count only actual VRAM-backed allocations in `WINDOW_CARD_BYTES` so RAM
    // fallbacks never poison VRAM window budgeting.
    if has_vram {
        WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    }
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        self_weak: std::sync::OnceLock::new(),
        pending_rehash: Mutex::default(),
        size: len,
        vram_counted: has_vram,
        by_address_vram: has_vram,
    });
    let shadow = Arc::new(shadow);
    register_carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
pub(super) static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

pub(super) fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    loose_inner(address, end, unsized_ask, any, true, false)
}

/// Returns a loose window suitable for folding a title buffer `[address, end)`
/// into (`VICTORY_FOLD_BUFFERS`). Never folds into a CPU-mapped ReBAR window
/// (`mapped == true`) because shader writes there would compare over PCIe.
/// When `big` is true, folds only if the window is (or can be created as) a
/// card-backed VRAM window (`carded() == true`) with GPU hash/compare.
pub(super) fn loose_for_fold(address: u64, end: u64, big: bool) -> Option<Arc<Shadow>> {
    if big && window_card_most() == 0 {
        return None;
    }
    loose_inner(address, end, false, false, false, big)
}

pub(super) fn loose_inner(address: u64, end: u64, unsized_ask: bool, any: bool, allow_mapped: bool, require_card: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&named) {
            if (!allow_mapped && shadow.mapped) || (require_card && !shadow.carded()) {
                return None;
            }
            note(shadow);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        if (!allow_mapped && shadow.mapped) || (require_card && !shadow.carded()) {
            return None;
        }
        note(shadow);
        return Some(shadow.clone());
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if allow_mapped && !require_card && let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        let shadow = Arc::new(shadow);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let on_card = window_card_for(len);
    if require_card && on_card.is_none() {
        return None;
    }
    let host = host()?;
    let (buffer, data) = if on_card.is_some() {
        host.shared_buffer_local(len)?
    } else if let Some(reused) = take_loose_spare(len) {
        reused
    } else {
        host.shared_buffer(len)?
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    let (buffer, card) = match on_card {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                self_weak: std::sync::OnceLock::new(),
                pending_rehash: Mutex::default(),
                size: len,
                vram_counted: true,
                by_address_vram: false,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        register_carded(&shadow);
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; plus the asking counter
/// and next eviction watermark (avoids O(N) scans on every miss when active
/// entries exceed `MANY`).
#[allow(clippy::type_complexity)]
pub(super) static EXACT: Mutex<(u64, usize, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> =
    Mutex::new((0, 512, BTreeMap::new()));

/// Reusable pool of already-mapped L0 `shared_buffer`s retired from [`exact`],
/// keyed by exact 256-byte-aligned allocation size (`<= 1 MiB`, capped at 32 MiB).
/// Reusing rested buffers eliminates synchronous `host::mapped()` Copy-queue
/// fence stalls when fixed-size ring-buffer views churn across offsets every frame.
const EXACT_POOL_MAX: u64 = 1 << 20;
const EXACT_POOL_BYTES_MAX: u64 = 32 << 20;

pub(super) struct ExactSpare {
    pub(super) ready_after: u64,
    alloc: u64,
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: `ID3D12Resource` is free-threaded and `data` is its persistent CPU mapping.
unsafe impl Send for ExactSpare {}

pub(super) static EXACT_SPARE: Mutex<(Vec<ExactSpare>, u64)> = Mutex::new((Vec::new(), 0));

/// Reusable pool of already-mapped L0 `shared_buffer`s retired from idle
/// non-carded `LOOSE` windows (`<= 4 MiB`, capped at 64 MiB; trimmed to 0 under
/// host memory pressure). Eliminates `CreateCommittedResource` + `resident()` +
/// `host::mapped()` Copy-queue stalls when 4 MiB loose windows churn past the
/// 1024 MiB VRAM window cap (`made_sh`).
const LOOSE_POOL_MAX: u64 = WINDOW;
const LOOSE_POOL_BYTES_MAX: u64 = 64 << 20;
static LOOSE_SPARE: Mutex<(Vec<ExactSpare>, u64)> = Mutex::new((Vec::new(), 0));

fn take_loose_spare(len: u64) -> Option<(ID3D12Resource, *mut u8)> {
    take_loose_spare_at(len, crate::host::submissions().1)
}

fn take_loose_spare_at(len: u64, finished: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if len == 0 || len > LOOSE_POOL_MAX {
        return None;
    }
    let entry = {
        let mut guard = LOOSE_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let pos = guard
            .0
            .iter()
            .rposition(|e| e.alloc == len && e.ready_after <= finished)?;
        let entry = guard.0.swap_remove(pos);
        guard.1 = guard.1.saturating_sub(entry.alloc);
        entry
    };
    let ptr = entry.data as *mut u8;
    // Match fresh D3D12 zero-initialized buffer semantics outside the pool lock.
    // SAFETY: `entry` is rested past `finished`, uniquely owned, and persistently mapped for `len` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, len as usize) };
    Some((entry.buffer, ptr))
}

pub(super) fn recycle_loose_windows(evicted: Vec<Arc<Shadow>>) {
    if evicted.is_empty() {
        return;
    }
    if crate::residency::pressured() {
        for shadow in evicted {
            crate::host::retire(shadow);
        }
        return;
    }
    let ready_after = crate::host::submissions()
        .0
        .saturating_add(crate::queue::queued())
        .saturating_add(crate::host::bury_lag());
    let mut to_keep = Vec::new();
    let mut to_retire = Vec::new();
    for shadow in evicted {
        if shadow.mapped || shadow.card.is_some() || shadow.len == 0 || shadow.len > LOOSE_POOL_MAX {
            to_retire.push(shadow);
            continue;
        }
        match Arc::try_unwrap(shadow) {
            Ok(owned) => {
                let alloc = owned.len;
                let buffer = owned.buffer.clone();
                let data = owned.data as usize;
                drop(owned);
                to_keep.push(ExactSpare {
                    ready_after,
                    alloc,
                    buffer,
                    data,
                });
            }
            Err(shadow) => to_retire.push(shadow),
        }
    }
    if !to_keep.is_empty() {
        let mut overflow = Vec::new();
        {
            let mut guard = LOOSE_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            for entry in to_keep {
                if guard.1 + entry.alloc <= LOOSE_POOL_BYTES_MAX {
                    guard.1 += entry.alloc;
                    guard.0.push(entry);
                } else {
                    overflow.push(entry.buffer);
                }
            }
        }
        crate::host::retire_resources(overflow);
    }
    for shadow in to_retire {
        crate::host::retire(shadow);
    }
}

fn exact_bucket(len: u64) -> Option<u64> {
    if len == 0 || len > EXACT_POOL_MAX {
        return None;
    }
    Some(len.next_multiple_of(256))
}

fn take_exact_spare(alloc: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let finished = crate::host::submissions().1;
    let mut guard = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let pos = guard
        .0
        .iter()
        .rposition(|e| e.alloc == alloc && e.ready_after <= finished)?;
    let entry = guard.0.swap_remove(pos);
    guard.1 = guard.1.saturating_sub(entry.alloc);
    Some((entry.buffer, entry.data as *mut u8))
}

fn recycle_exact_shadows(evicted: Vec<Arc<Shadow>>) {
    if evicted.is_empty() {
        return;
    }
    let ready_after = crate::host::submissions()
        .0
        .saturating_add(crate::queue::queued())
        .saturating_add(crate::host::bury_lag());
    let mut to_keep = Vec::new();
    let mut to_retire = Vec::new();
    for shadow in evicted {
        let Some(alloc) = exact_bucket(shadow.len) else {
            to_retire.push(shadow);
            continue;
        };
        match Arc::try_unwrap(shadow) {
            Ok(owned) => {
                let buffer = owned.buffer.clone();
                let data = owned.data as usize;
                drop(owned);
                to_keep.push(ExactSpare { ready_after, alloc, buffer, data });
            }
            Err(shadow) => to_retire.push(shadow),
        }
    }
    if !to_keep.is_empty() {
        let mut overflow = Vec::new();
        {
            let mut guard = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            for entry in to_keep {
                if guard.1 + entry.alloc <= EXACT_POOL_BYTES_MAX {
                    guard.1 += entry.alloc;
                    guard.0.push(entry);
                } else {
                    overflow.push(entry.buffer);
                }
            }
        }
        crate::host::retire_resources(overflow);
    }
    if !to_retire.is_empty() {
        crate::host::retire(to_retire);
    }
}

/// Opportunistically sweeps idle [`exact`] entries into [`EXACT_SPARE`] so
/// their buffers rest ahead of time and are ready for zero-stall reuse; trims
/// [`EXACT_SPARE`] under host memory pressure.
pub(super) fn sweep_exact(pressured: bool) {
    const LATELY: u64 = 2048;
    const MANY: usize = 512;
    let evicted: Vec<Arc<Shadow>> = {
        let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        let (tick, next_evict, map) = &mut *guard;
        let now = *tick;
        let mut out = Vec::new();
        if !map.is_empty() {
            let idle_keys: Vec<(u64, u64)> = map
                .iter()
                .filter(|(_, (shadow, used))| {
                    *used + LATELY <= now
                        && Arc::strong_count(shadow) == 1
                        && crate::host::references(&shadow.buffer) == 1
                })
                .map(|(&k, _)| k)
                .collect();
            for k in idle_keys {
                if let Some((shadow, _)) = map.remove(&k) {
                    out.push(shadow);
                }
            }
            *next_evict = (map.len() + 256).max(MANY);
        }
        out
    };
    if pressured {
        if !evicted.is_empty() {
            crate::host::retire(evicted);
        }
        let dropped: Vec<ExactSpare> = {
            let mut guard = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            guard.1 = 0;
            std::mem::take(&mut guard.0)
        };
        if !dropped.is_empty() {
            crate::host::retire(dropped);
        }
        let dropped_loose: Vec<ExactSpare> = {
            let mut guard = LOOSE_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            guard.1 = 0;
            std::mem::take(&mut guard.0)
        };
        if !dropped_loose.is_empty() {
            crate::host::retire(dropped_loose);
        }
    } else {
        recycle_exact_shadows(evicted);
    }
}

/// Since the last frame line: askings for such copies, and copies made.
pub(super) static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately are recycled into [`EXACT_SPARE`] once there
/// are many (ring positions change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 512;
    const LATELY: u64 = 2048;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let evicted: Vec<Arc<Shadow>>;
    let now: u64;
    {
        let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        let (tick, next_evict, map) = &mut *guard;
        *tick += 1;
        now = *tick;
        if let Some((shadow, used)) = map.get_mut(&(address, len)) {
            *used = now;
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
        evicted = if map.len() >= *next_evict {
            let idle_keys: Vec<(u64, u64)> = map
                .iter()
                .filter(|(_, (shadow, used))| {
                    *used + LATELY <= now
                        && Arc::strong_count(shadow) == 1
                        && crate::host::references(&shadow.buffer) == 1
                })
                .map(|(&k, _)| k)
                .collect();
            let mut out = Vec::with_capacity(idle_keys.len());
            for k in idle_keys {
                if let Some((shadow, _)) = map.remove(&k) {
                    out.push(shadow);
                }
            }
            *next_evict = (map.len() + 256).max(MANY);
            out
        } else {
            Vec::new()
        };
    }
    if !evicted.is_empty() {
        recycle_exact_shadows(evicted);
    }
    let alloc = exact_bucket(len).unwrap_or_else(|| len.next_multiple_of(256));
    let (buffer, data) = match exact_bucket(len).and_then(take_exact_spare) {
        Some((buffer, data)) => {
            // Zero the logical span so reused buffers match fresh committed memory
            // even if part of the title range is unmapped.
            // SAFETY: `data` is a live persistent mapping of at least `alloc >= len` bytes.
            unsafe { std::ptr::write_bytes(data, 0, len as usize) };
            (buffer, data)
        }
        None => {
            let (buffer, data) = host()?.shared_buffer(alloc)?;
            crate::host::name(&buffer, || format!("title view {address:#x}+{alloc:#x}"));
            (buffer, data)
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((existing, used)) = guard.2.get_mut(&(address, len)) {
        *used = now;
        existing.used.store(crate::host::moment(), Ordering::Relaxed);
        let existing = existing.clone();
        drop(guard);
        recycle_exact_shadows(vec![shadow]);
        return Some(existing);
    }
    guard.2.insert((address, len), (shadow.clone(), now));
    drop(guard);
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).2.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}


/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `LOOSE_SPARE` GPU-rest safety gate, zero-fill reuse semantics,
    /// zero new `host::mapped()` Copy-queue stalls on reuse, and pressure trim.
    #[test]
    fn loose_spare_recycles_zeroed_l0_window_without_mapped_stall() {
        let Some(host) = host() else { return };
        // Use a distinctive non-standard 192 KiB size so concurrent tests never collide.
        let len = 192u64 << 10;
        let Some((buffer, data)) = host.shared_buffer(len) else { return };
        // SAFETY: live resource & persistent mapping of `len` bytes.
        let orig_gpu = unsafe {
            std::ptr::write_bytes(data, 0xAB, len as usize);
            buffer.GetGPUVirtualAddress()
        };
        let shadow = Arc::new(Shadow::new(buffer, data, orig_gpu, 0x7000_0000, len));
        let ready_after = crate::host::submissions()
            .0
            .saturating_add(crate::queue::queued())
            .saturating_add(crate::host::bury_lag());
        recycle_loose_windows(vec![shadow]);

        // Must NOT hand back before `ready_after` completes.
        assert!(
            take_loose_spare_at(len, ready_after.saturating_sub(1)).is_none(),
            "LOOSE_SPARE must respect GPU bury_lag rest gate"
        );
        // Once rested, must hand back the exact recycled buffer with all bytes zeroed.
        let (reused, reused_ptr) = take_loose_spare_at(len, ready_after.saturating_add(16))
            .expect("rested loose window must be recycled from LOOSE_SPARE");
        // SAFETY: live recycled resource & persistent mapping of `len` bytes.
        let (reused_gpu, all_zero) = unsafe {
            let slice = std::slice::from_raw_parts(reused_ptr, len as usize);
            (reused.GetGPUVirtualAddress(), slice.iter().all(|&b| b == 0))
        };
        assert_eq!(reused_gpu, orig_gpu, "reuse must return the same host GPU buffer without realloc");
        assert!(all_zero, "recycled loose window must be zero-filled to match fresh D3D12 buffers");

        // Recycle again and verify pressured `sweep_exact(true)` drains `LOOSE_SPARE`.
        let shadow2 = Arc::new(Shadow::new(reused, reused_ptr, reused_gpu, 0x7000_0000, len));
        recycle_loose_windows(vec![shadow2]);
        sweep_exact(true);
        assert!(
            take_loose_spare_at(len, u64::MAX).is_none(),
            "pressured sweep must drain LOOSE_SPARE"
        );
        // SAFETY: plain device-removed query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
