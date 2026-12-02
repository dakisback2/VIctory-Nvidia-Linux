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

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`], or
/// system RAM otherwise). Keeping 768 MiB on >32 GiB hosts prevents per-frame
/// upload-buffer thrashing across 16+ in-flight submissions (`landed_lag`).
fn kept() -> u64 {
    if on_card() || crate::residency::limited_host_ram() {
        256 << 20
    } else {
        768 << 20
    }
}

/// Drops idle upload buffers kept in [`SPARE`] and idle VRAM staging buffers
/// kept in [`VRAM_STAGES`] when host/card memory is pressured.
pub(super) fn trim_spare() {
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *spare)
    };
    drop(freed);
    trim_vram_stages_to(0);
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

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run: keep recently used upload buffers up to [`kept`],
/// evicting the oldest entries first and dropping COM resources outside the lock.
pub(super) fn give_back(memory: Memory) {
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
    const COPY_CHUNK: usize = 256 << 10;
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
    let run_job = |i: usize| {
        if i < n_work {
            let (from, ranges, to) = work[i];
            let mut to = to as *mut [u32; 2];
            for &(a, b) in ranges.iter().filter(|r| short(r)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside the copy's mapping (its CPU side, which
                    // the thread that asked, and waits, alone writes in these
                    // ranges) and inside the memory, which has room for every
                    // pair, a piece of work's behind the last one's.
                    unsafe {
                        let word = ((from + offset) as *const u32).read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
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
        // SAFETY: `self.memory.buffer` is an UPLOAD heap (`GENERIC_READ`), so
        // no `COPY_SOURCE -> NON_PIXEL_SHADER_RESOURCE` transition is needed.
        unsafe { self.record_from(host, list, dirty, rehashed, &self.memory.buffer, false) };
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
}
