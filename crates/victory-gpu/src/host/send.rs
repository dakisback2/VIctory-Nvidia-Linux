//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped (either SysRAM `UPLOAD` or
/// device-local ReBAR `GPU_UPLOAD` when `on_card` is true).
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    on_card: bool,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.on_card {
            BAR_SEND_BYTES.fetch_sub(self.size, Ordering::Relaxed);
        }
    }
}

/// What submissions that have run gave back (SysRAM `UPLOAD` heap).
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());
/// What submissions that have run gave back (`GPU_UPLOAD` ReBAR VRAM heap).
static SPARE_BAR: Mutex<Vec<Memory>> = Mutex::new(Vec::new());
/// Live VRAM bytes across all active and pooled `GPU_UPLOAD` BAR send buffers.
static BAR_SEND_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const BAR_POOL_MOST: u64 = 384 << 20;
const BAR_POOL_PRESSURED: u64 = 192 << 20;

/// Live VRAM bytes currently held by `VICTORY_SEND_BAR=1` send buffers.
pub(super) fn bar_vram_bytes() -> u64 {
    BAR_SEND_BYTES.load(Ordering::Relaxed)
}

/// At most this much SysRAM upload memory is kept. Keeping 768 MiB on >32 GiB
/// hosts prevents per-frame upload-buffer thrashing across 16+ in-flight
/// submissions (`landed_lag`).
fn kept() -> u64 {
    if crate::residency::limited_host_ram() {
        256 << 20
    } else {
        768 << 20
    }
}

/// Drops idle upload buffers kept in [`SPARE`], idle BAR upload buffers kept
/// in [`SPARE_BAR`], and idle VRAM staging buffers kept in [`VRAM_STAGES`]
/// when host/card memory is pressured.
pub(super) fn trim_spare() {
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *spare)
    };
    drop(freed);
    trim_bar_spare_to(0);
    trim_vram_stages_to(0);
}

/// Trims idle pooled `GPU_UPLOAD` BAR send buffers in [`SPARE_BAR`] down to at
/// most `max_bytes` outside the lock.
pub(crate) fn trim_bar_spare_to(max_bytes: u64) {
    let mut evicted = Vec::new();
    {
        let mut spare = SPARE_BAR.lock().unwrap_or_else(|e| e.into_inner());
        if max_bytes == 0 {
            evicted = std::mem::take(&mut *spare);
        } else {
            let mut total: u64 = spare.iter().map(|m| m.size).sum();
            while total > max_bytes && !spare.is_empty() {
                let old = spare.remove(0);
                total = total.saturating_sub(old.size);
                evicted.push(old);
            }
        }
    }
    drop(evicted);
}

/// Private device-local `DEFAULT` staging buffer used by async Copy-Queue H2D
/// DMA (`CopyQueue` writes SysRAM `UPLOAD` -> `VramStage`, then Direct-Queue
/// `sync` reads `VramStage` at full GDDR7 bandwidth). Tracks live bytes in
/// [`VRAM_STAGE_BYTES`] automatically across drop.
pub(super) struct VramStage {
    pub(super) buffer: ID3D12Resource,
    pub(super) size: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded with exclusive ownership here.
unsafe impl Send for VramStage {}

impl Drop for VramStage {
    fn drop(&mut self) {
        VRAM_STAGE_BYTES.fetch_sub(self.size, Ordering::Relaxed);
    }
}

const VRAM_STAGE_POOL_MOST: u64 = 256 << 20;
const VRAM_STAGE_POOL_PRESSURED: u64 = 192 << 20;
static VRAM_STAGES: Mutex<Vec<VramStage>> = Mutex::new(Vec::new());
static VRAM_STAGE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Live VRAM bytes across all active and pooled [`VramStage`] buffers.
pub(super) fn vram_stage_bytes() -> u64 {
    VRAM_STAGE_BYTES.load(Ordering::Relaxed)
}

/// Takes a pooled `COMMON`-state device-local staging buffer of at least `size`
/// bytes, or allocates a power-of-two `DEFAULT` buffer (`>= 4 MiB`).
pub(super) fn take_vram_stage(host: &Host, size: u64) -> Option<VramStage> {
    {
        let mut spare = VRAM_STAGES.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, s)| s.size >= size)
            .min_by_key(|(_, s)| s.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    let alloc = size.max(4 << 20).next_power_of_two();
    let buffer = host.default_buffer_local(alloc)?;
    name(&buffer, || format!("send vram stage {alloc:#x}"));
    VRAM_STAGE_BYTES.fetch_add(alloc, Ordering::Relaxed);
    Some(VramStage { buffer, size: alloc })
}

/// Returns a GPU-completed `COMMON`-state [`VramStage`] to [`VRAM_STAGES`],
/// evicting oldest entries past the pool cap outside the lock.
pub(super) fn give_vram_stage(stage: VramStage) {
    if crate::residency::pressured() {
        drop(stage);
        return;
    }
    let limit = if keep_freed() {
        VRAM_STAGE_POOL_MOST
    } else {
        VRAM_STAGE_POOL_PRESSURED
    };
    let mut evicted = Vec::new();
    {
        let mut spare = VRAM_STAGES.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(stage);
        let mut total: u64 = spare.iter().map(|s| s.size).sum();
        while total > limit && !spare.is_empty() {
            let old = spare.remove(0);
            total = total.saturating_sub(old.size);
            evicted.push(old);
        }
    }
    drop(evicted);
}

/// Trims idle pooled [`VRAM_STAGES`] down to at most `max_bytes` outside lock.
pub(crate) fn trim_vram_stages_to(max_bytes: u64) {
    let mut evicted = Vec::new();
    {
        let mut spare = VRAM_STAGES.lock().unwrap_or_else(|e| e.into_inner());
        if max_bytes == 0 {
            evicted = std::mem::take(&mut *spare);
        } else {
            let mut total: u64 = spare.iter().map(|s| s.size).sum();
            while total > max_bytes && !spare.is_empty() {
                let old = spare.remove(0);
                total = total.saturating_sub(old.size);
                evicted.push(old);
            }
        }
    }
    drop(evicted);
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn bar_room_available(host: &Host, alloc: u64) -> bool {
    if crate::residency::pressured() {
        return false;
    }
    if BAR_SEND_BYTES.load(Ordering::Relaxed).saturating_add(alloc) > BAR_POOL_MOST {
        return false;
    }
    host.video_memory()
        .is_none_or(|[budget, used, ..]| budget == 0 || u128::from(used + alloc) * 100 < u128::from(budget) * 82)
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    if on_card() {
        // Power-of-two BAR buckets starting at 1 MiB (instead of 8 MiB) let 20+
        // in-flight submissions fit in ~64–128 MiB of VRAM with zero churn.
        let alloc = size.max(1 << 20).next_power_of_two();
        let max_reuse = alloc.saturating_mul(4);
        {
            let mut spare = SPARE_BAR.lock().unwrap_or_else(|e| e.into_inner());
            let fit = spare
                .iter()
                .enumerate()
                .filter(|(_, m)| m.size >= size && m.size <= max_reuse)
                .min_by_key(|(_, m)| m.size)
                .map(|(i, _)| i)
                .or_else(|| {
                    (BAR_SEND_BYTES.load(Ordering::Relaxed).saturating_add(alloc) > BAR_POOL_MOST)
                        .then(|| {
                            spare
                                .iter()
                                .enumerate()
                                .filter(|(_, m)| m.size >= size)
                                .min_by_key(|(_, m)| m.size)
                                .map(|(i, _)| i)
                        })
                        .flatten()
                });
            if let Some(i) = fit {
                return Some(spare.swap_remove(i));
            }
        }
        if bar_room_available(host, alloc)
            && let Some((buffer, data)) = host.mapped_card_buffer_local(alloc, false)
        {
            BAR_SEND_BYTES.fetch_add(alloc, Ordering::Relaxed);
            name(&buffer, || format!("bytes a submission sends up (BAR {alloc:#x})"));
            return Some(Memory {
                buffer,
                data: data as usize,
                size: alloc,
                on_card: true,
            });
        }
    }
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, m)| m.size >= size)
            .min_by_key(|(_, m)| m.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        on_card: false,
    })
}

/// The submission has run: keep recently used upload/BAR buffers up to their
/// respective caps, evicting the oldest entries first and dropping COM resources
/// outside the lock.
pub(super) fn give_back(memory: Memory) {
    if memory.on_card {
        if crate::residency::pressured() {
            drop(memory);
            return;
        }
        let limit = if keep_freed() {
            BAR_POOL_MOST
        } else {
            BAR_POOL_PRESSURED
        };
        let mut evicted = Vec::new();
        {
            let mut spare = SPARE_BAR.lock().unwrap_or_else(|e| e.into_inner());
            spare.push(memory);
            let mut total: u64 = spare.iter().map(|m| m.size).sum();
            while total > limit && !spare.is_empty() {
                let old = spare.remove(0);
                total = total.saturating_sub(old.size);
                evicted.push(old);
            }
        }
        drop(evicted);
        return;
    }
    let limit = kept();
    let mut evicted = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        let mut total: u64 = spare.iter().map(|m| m.size).sum();
        while total > limit && !spare.is_empty() {
            let old = spare.remove(0);
            total = total.saturating_sub(old.size);
            evicted.push(old);
        }
    }
    drop(evicted);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    total_bytes: u64,
    used_bytes: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Packs short dirty ranges (`short(a, b - a)`) from CPU-side mapping `from`
/// into Write-Combined `UPLOAD`/`GPU_UPLOAD` memory `to` via a 64-byte-aligned
/// 4 KiB L1 stack staging buffer so WC memory receives full cache-line streaming
/// writes instead of 8-byte scalar stores.
///
/// # Safety
/// - `from + offset` must be readable for every 4-byte word in every short range of `ranges`.
/// - `to` must point to writable non-overlapping memory with exact room for every
///   `[offset, word]` pair produced by `ranges`.
unsafe fn pack_short_pairs_wc(from: usize, ranges: &[(usize, usize)], mut to: *mut [u32; 2]) {
    #[repr(align(64))]
    struct PairStage([[u32; 2]; 512]);
    let mut stage = PairStage([[0u32; 2]; 512]);
    let mut staged = 0usize;
    for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
        let mut offset = a;
        while offset < b {
            // SAFETY: caller guarantees `from + offset` is readable for 4 bytes.
            let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
            stage.0[staged] = [offset as u32, word];
            staged += 1;
            if staged == stage.0.len() {
                // SAFETY: caller guarantees `to` has room for every staged pair.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage.0.as_ptr(), to, staged);
                    to = to.add(staged);
                }
                staged = 0;
            }
            offset += 4;
        }
    }
    if staged > 0 {
        // SAFETY: caller guarantees `to` has room for the final `staged` pairs.
        unsafe {
            std::ptr::copy_nonoverlapping(stage.0.as_ptr(), to, staged);
        }
    }
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    // `(copy_idx, range_chunk, byte_offset_within_pairs)` built in the first pass
    // so we never re-scan 70k–80k dirty ranges a second time.
    let mut work_plan: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    let mut copy_bytes = 0u64;
    let mut copy_runs = 0u64;
    let mut pair_words = 0u64;
    for (ci, (_, ranges)) in dirty.iter().enumerate() {
        let mut runs = Vec::new();
        let mut words = 0usize;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words_before = words;
            for &(a, b) in chunk {
                if short(&(a, b)) {
                    words += (b - a) / 4;
                } else {
                    let len = b - a;
                    runs.push((a, at, len));
                    copy_bytes += len as u64;
                    at += (len as u64).next_multiple_of(16);
                }
            }
            if words > words_before {
                work_plan.push((ci, chunk, words_before * 8));
            }
        }
        copy_runs += runs.len() as u64;
        pair_words += words as u64;
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    const COPY_CHUNK: usize = 128 << 10;
    let mut move_jobs: Vec<(usize, usize, usize)> = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        for &(a, to, n) in &copy.runs {
            let mut off = 0;
            while off < n {
                let len = (n - off).min(COPY_CHUNK);
                move_jobs.push((from + a + off, memory.data + to as usize + off, len));
                off += len;
            }
        }
    }
    let work: Vec<(usize, &[(usize, usize)], usize)> = work_plan
        .into_iter()
        .map(|(ci, chunk, rel_off)| {
            let from = dirty[ci].0.card_data() as usize;
            let to = memory.data + copies[ci].pairs.0 as usize + rel_off;
            (from, chunk, to)
        })
        .collect();
    // Group tiny consecutive move chunks into ~256 KiB batches so workers don't
    // fight over `next` for hundreds of 1 KiB copies while large copies stay split.
    let mut move_batches: Vec<std::ops::Range<usize>> = Vec::new();
    let mut m_start = 0usize;
    let mut m_bytes = 0usize;
    for (idx, &(_, _, len)) in move_jobs.iter().enumerate() {
        m_bytes += len;
        if m_bytes >= COPY_CHUNK {
            move_batches.push(m_start..idx + 1);
            m_start = idx + 1;
            m_bytes = 0;
        }
    }
    if m_start < move_jobs.len() {
        move_batches.push(m_start..move_jobs.len());
    }
    let n_work = work.len();
    let total_jobs = n_work + move_batches.len();
    // Run scatter-pair packing and bulk copies together in one parallel wave on
    // the `victory-under` pool (eliminates the second thread-pool barrier).
    // Stage scatter pairs in a 64-byte-aligned 4 KiB L1 stack buffer and flush
    // in sequential bursts so Write-Combined `UPLOAD`/`GPU_UPLOAD` BAR memory
    // receives full cache-line streaming writes instead of 8-byte scalar stores.
    let run_job = |i: usize| {
        if i < n_work {
            let (from, ranges, to) = work[i];
            // SAFETY: `from` is inside the copy's CPU-side mapping (exclusively
            // read here) and `to` points inside `memory.data` with exact room
            // reserved for every pair in `ranges`, disjoint across jobs.
            unsafe { pack_short_pairs_wc(from, ranges, to as *mut [u32; 2]) };
        } else {
            for &(src, dst, len) in &move_jobs[move_batches[i - n_work].clone()] {
                // SAFETY: non-overlapping CPU-side mapping and submission upload buffer.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
        }
    };
    if total_jobs == 1 {
        run_job(0);
    } else if total_jobs > 1 {
        crate::land::each_under(total_jobs, &run_job);
    }
    STATS[0].fetch_add(copy_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(copy_runs, Ordering::Relaxed);
    STATS[2].fetch_add(pair_words, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own {
        memory,
        copies,
        total_bytes: copy_bytes + pair_words * 4,
        used_bytes: at,
    })
}

impl Own {
    /// Total dirty bytes taken across all copies (bulk runs + scatter words).
    pub(super) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Packed upload buffer and exact byte extent (`used_bytes <= memory.size`)
    /// needed to stage this submission onto a Copy-Queue VRAM buffer.
    pub(super) fn upload_slice(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used_bytes)
    }

    /// Records the sends into `list`, starting from the common state. Shadows
    /// whose buffer raw pointer is in `rehashed` are left readable by compute
    /// shaders; all other buffers decay back to `COMMON` at list submission end.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)],
        rehashed: &[*mut std::ffi::c_void],
    ) {
        // SAFETY: `self.memory.buffer` is either an `UPLOAD` heap (`GENERIC_READ`,
        // no transition needed) or a `GPU_UPLOAD` BAR buffer (`COMMON`, transitions
        // `COPY_SOURCE -> NON_PIXEL_SHADER_RESOURCE` when both runs and pairs exist).
        unsafe { self.record_from(host, list, dirty, rehashed, &self.memory.buffer, self.memory.on_card) };
    }

    /// As [`Self::record`], reading bulk runs and `SCATTER` word pairs from
    /// `src` (either `self.memory.buffer` or a Copy-Queue-staged `DEFAULT`
    /// `VramStage` buffer in `COMMON`). When `transition_src` is `true` and
    /// both bulk runs and scatter pairs are present, inserts a
    /// `COPY_SOURCE -> NON_PIXEL_SHADER_RESOURCE` barrier on `src` before
    /// `SCATTER` reads it.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this, and
    /// a live `src` buffer holding `self.used_bytes` of packed send data in
    /// `COMMON` (if `transition_src`) or `GENERIC_READ`.
    pub(super) unsafe fn record_from(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)],
        rehashed: &[*mut std::ffi::c_void],
        src: &ID3D12Resource,
        transition_src: bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        let mut has_runs = false;
        let mut has_pairs = false;
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            if !copy.runs.is_empty() {
                has_runs = true;
            }
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, src, from, n as u64) };
            }
            let mut state = (!copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                has_pairs = true;
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = rehashed.contains(&shadow.buffer.as_raw());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        if transition_src && has_runs && has_pairs {
            first.push(transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, read));
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if has_pairs && let Some(pass) = pass(host) {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 256 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(256), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_stage_pool_accounts_bytes_and_trims() {
        let Some(host) = host() else { return };
        let Some(stage) = take_vram_stage(host, 1 << 20) else { return };
        assert_eq!(stage.size, 4 << 20);
        assert!(vram_stage_bytes() >= 4 << 20);
        give_vram_stage(stage);
        if let Some(reused) = take_vram_stage(host, 2 << 20) {
            assert!(reused.size >= 4 << 20);
            give_vram_stage(reused);
        }
        trim_vram_stages_to(0);
        // SAFETY: plain device-removed query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn bar_send_pool_accounts_bytes_and_stages_pairs() {
        // 1. Pure check of 64-byte-aligned 4 KiB L1 PairStage packing across >512 pairs
        //    (multiple full-stage flushes + partial tail flush + skipping long runs).
        let src_words: Vec<u32> = (0..1200u32).map(|i| 0xA500_0000 ^ i.wrapping_mul(2654435761)).collect();
        let src_bytes: Vec<u8> = src_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Mix short ranges (1..4 words = 4..16 B) totaling 600 words with one long 1024 B run (skipped).
        let mut ranges = Vec::new();
        let mut expected = Vec::new();
        for i in 0..300usize {
            let off = i * 8; // 2 words = 8 B (short)
            ranges.push((off, off + 8));
            expected.push([off as u32, src_words[i * 2]]);
            expected.push([(off + 4) as u32, src_words[i * 2 + 1]]);
        }
        // Long range >= 256 B must be skipped by `pack_short_pairs_wc`.
        ranges.push((2400, 3424));
        // Tail words past the 512-pair flush boundary.
        for i in 0..50usize {
            let off = 3424 + i * 4;
            ranges.push((off, off + 4));
            expected.push([off as u32, src_words[off / 4]]);
        }
        let mut dst = vec![[0u32; 2]; expected.len()];
        // SAFETY: `src_bytes` covers all offsets in `ranges` and `dst` has exact capacity.
        unsafe { pack_short_pairs_wc(src_bytes.as_ptr() as usize, &ranges, dst.as_mut_ptr()) };
        assert_eq!(dst, expected);

        // 2. Live RTX 5080 D3D12 HW check: `mapped_card_buffer_local` + `BAR_SEND_BYTES`
        //    + `give_back` + `trim_bar_spare_to(0)` accounting.
        let Some(host) = host() else { return };
        const TEST_BAR_BYTES: u64 = 1 << 20;
        let Some((buf, data)) = host.mapped_card_buffer_local(TEST_BAR_BYTES, true) else {
            return;
        };
        BAR_SEND_BYTES.fetch_add(TEST_BAR_BYTES, Ordering::Relaxed);
        let mem = Memory {
            buffer: buf,
            data: data as usize,
            size: TEST_BAR_BYTES,
            on_card: true,
        };
        assert!(bar_vram_bytes() >= TEST_BAR_BYTES);
        give_back(mem);
        trim_bar_spare_to(0);
        // SAFETY: plain device-removed query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
