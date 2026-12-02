use super::*;

/// Minimum compared 64 KiB pieces (`64` = 4 MiB) before offloading
/// post-submission `CARD_COMPARE` to the async compute queue; tiny compares
/// stay inline on the direct queue to avoid cross-queue fence ping-pong.
const ASYNC_COMPARE_MIN_PIECES: u32 = 64;

#[inline]
fn should_async_compare(pieces: u32) -> bool {
    pieces >= ASYNC_COMPARE_MIN_PIECES
}

/// Minimum packed `send::Own` byte count (`64 KiB`) before staging H2D uploads
/// through the async Copy queue into a private `DEFAULT` VRAM buffer.
const ASYNC_UPLOAD_MIN_BYTES: u64 = 64 << 10;

#[inline]
fn should_async_upload(used_bytes: u64) -> bool {
    used_bytes >= ASYNC_UPLOAD_MIN_BYTES
}

struct AsyncCompareState {
    queue: ID3D12CommandQueue,
    sent: u64,
    pool: Vec<Prelude>,
    /// Per compared shadow buffer raw pointer: the highest compute-queue fence
    /// value currently reading `shadow.buffer` and updating `shadow.before`.
    pending: ByCopy<u64>,
}

// SAFETY: D3D12 command queues, allocators, and command lists are free-threaded
// COM objects; `AsyncCompareState` is synchronized by `AsyncCompare::state`.
unsafe impl Send for AsyncCompareState {}

/// Dedicated `NORMAL`-priority async compute queue for large post-submission
/// `CARD_COMPARE` dispatches when [`relay`] and [`async_compare_on`] are active.
struct AsyncCompare {
    fence: ID3D12Fence,
    /// Dedicated 1 MiB Compute-Queue-exclusive results UAV so `work.differs_vram`
    /// stays 100% Direct-Queue-exclusive (eliminating cross-queue state hazards
    /// between direct `sync`/small compares and async compute compares).
    differs_vram: ID3D12Resource,
    state: Mutex<AsyncCompareState>,
}

// SAFETY: `fence` and `differs_vram` are immutable free-threaded D3D12 COM
// objects (only read-only/thread-safe D3D12 calls are made on them); mutable
// queue/pool/pending state is guarded by `state`.
unsafe impl Send for AsyncCompare {}
// SAFETY: see `Send` above.
unsafe impl Sync for AsyncCompare {}

static ASYNC_COMPARE: OnceLock<Option<AsyncCompare>> = OnceLock::new();

fn async_compare(host: &Host) -> Option<&'static AsyncCompare> {
    ASYNC_COMPARE
        .get_or_init(|| {
            // SAFETY: plain D3D12 NORMAL-priority compute queue + fence creation on `host.device`.
            // NORMAL priority avoids hardware GR/DXR context-switch preemption timeouts (Xid 109).
            let created = unsafe {
                (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
                    let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                        ..Default::default()
                    })?;
                    let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    Ok((queue, fence))
                })()
            };
            let (queue, fence) = match created {
                Ok(pair) => pair,
                Err(e) => {
                    tracing::warn!(error = %e, "no async compute queue for card compare; running compares on direct queue");
                    return None;
                }
            };
            const RESULTS: u64 = 1 << 20;
            let Some(differs_vram) = host.uav_buffer_local(RESULTS) else {
                tracing::warn!("no async results UAV buffer for card compare; running compares on direct queue");
                return None;
            };
            name(&differs_vram, || "card compare async results vram".into());
            tracing::info!(
                min_pieces = ASYNC_COMPARE_MIN_PIECES,
                "async compute queue enabled for post-submission card compares (VICTORY_ASYNC_COMPARE=1)"
            );
            Some(AsyncCompare {
                fence,
                differs_vram,
                state: Mutex::new(AsyncCompareState {
                    queue,
                    sent: 0,
                    pool: Vec::new(),
                    pending: ByCopy::default(),
                }),
            })
        })
        .as_ref()
}

fn async_compare_ref() -> Option<&'static AsyncCompare> {
    ASYNC_COMPARE.get().and_then(Option::as_ref)
}

/// Completed fence value on the async compute `CARD_COMPARE` queue (`0` if not initialized).
pub(super) fn async_compare_completed() -> u64 {
    let Some(cmp) = async_compare_ref() else {
        return 0;
    };
    // SAFETY: plain free-threaded fence query.
    unsafe { cmp.fence.GetCompletedValue() }
}

/// Async compute `CARD_COMPARE` fence for `relay_worker` waits (`None` if not initialized).
pub(super) fn async_compare_fence() -> Option<ID3D12Fence> {
    async_compare_ref().map(|cmp| cmp.fence.clone())
}

fn return_async_compare_list(list: Prelude) {
    if let Some(cmp) = async_compare_ref() {
        let mut st = cmp.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.pool.len() < 32 {
            st.pool.push(list);
        }
    }
}

/// Private VRAM staging buffer and Copy-queue allocator/list held on a
/// [`Flight`] until the direct queue finishes consuming the staged upload.
pub(super) struct AsyncUploadHeld {
    stage: send::VramStage,
    list: Prelude,
}

// SAFETY: `VramStage` and D3D12 `Prelude` COM objects are free-threaded and uniquely owned.
unsafe impl Send for AsyncUploadHeld {}

struct AsyncUploadState {
    queue: ID3D12CommandQueue,
    sent: u64,
    pool: Vec<Prelude>,
}

// SAFETY: D3D12 command queues, allocators, and command lists are free-threaded
// COM objects; `AsyncUploadState` is synchronized by `AsyncUpload::state`.
unsafe impl Send for AsyncUploadState {}

/// Dedicated `NORMAL`-priority Copy queue that DMAs `send::Own`'s packed SysRAM
/// `UPLOAD` slice into a private pooled `DEFAULT` VRAM buffer ahead of
/// Direct-queue `sync` (pure 1-way DAG: CopyQueue never waits on DirectQueue).
struct AsyncUpload {
    fence: ID3D12Fence,
    state: Mutex<AsyncUploadState>,
}

// SAFETY: `fence` is an immutable free-threaded D3D12 COM object; mutable
// queue/pool state is guarded by `state`.
unsafe impl Send for AsyncUpload {}
// SAFETY: see `Send` above.
unsafe impl Sync for AsyncUpload {}

static ASYNC_UPLOAD: OnceLock<Option<AsyncUpload>> = OnceLock::new();

/// Immutable `(cpu_ptr, dword_count)` of `CardWork::differs`, cached once
/// [`Host::card_ready`] initializes `CARD_WORK` so `relay_card_back` reads
/// compare results without locking `CARD_WORK`.
static CARD_DIFFERS: OnceLock<(usize, usize)> = OnceLock::new();

fn async_upload(host: &Host) -> Option<&'static AsyncUpload> {
    ASYNC_UPLOAD
        .get_or_init(|| {
            // SAFETY: plain D3D12 NORMAL-priority copy queue + fence creation on `host.device`.
            let created = unsafe {
                (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
                    let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                        ..Default::default()
                    })?;
                    let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    Ok((queue, fence))
                })()
            };
            match created {
                Ok((queue, fence)) => {
                    tracing::info!(
                        min_kb = ASYNC_UPLOAD_MIN_BYTES >> 10,
                        "async copy queue enabled for send::Own VRAM staging (VICTORY_ASYNC_UPLOAD=1)"
                    );
                    Some(AsyncUpload {
                        fence,
                        state: Mutex::new(AsyncUploadState {
                            queue,
                            sent: 0,
                            pool: Vec::new(),
                        }),
                    })
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no async copy queue for send::Own VRAM staging; uploading on direct queue");
                    None
                }
            }
        })
        .as_ref()
}

fn async_upload_ref() -> Option<&'static AsyncUpload> {
    ASYNC_UPLOAD.get().and_then(Option::as_ref)
}

/// Stages `src[0..used_bytes]` (SysRAM `UPLOAD`, `GENERIC_READ`) into a private
/// pooled `DEFAULT` VRAM buffer on the async Copy queue, returning the held
/// stage + copy list and the `upload.fence` value the Direct queue must wait on.
fn begin_async_upload(host: &Host, src: &ID3D12Resource, used_bytes: u64) -> Option<(AsyncUploadHeld, u64)> {
    let up = async_upload(host)?;
    let stage = send::take_vram_stage(host, used_bytes)?;
    let copy_list = {
        let pooled = up.state.lock().unwrap_or_else(|e| e.into_inner()).pool.pop();
        match pooled.or_else(|| host.make_copy_prelude()) {
            Some(list) => list,
            None => {
                send::give_vram_stage(stage);
                return None;
            }
        }
    };
    let (allocator, list) = &copy_list;
    // SAFETY: `copy_list` finished its previous flight; `src` (`UPLOAD`,
    // `GENERIC_READ`) and `stage.buffer` (`DEFAULT`, `COMMON`) are live and
    // `used_bytes <= stage.size`.
    let recorded = unsafe {
        (|| -> windows::core::Result<ID3D12CommandList> {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            list.CopyBufferRegion(&stage.buffer, 0, src, 0, used_bytes);
            list.Close()?;
            list.cast()
        })()
    };
    let cmd = match recorded {
        Ok(cmd) => cmd,
        Err(e) => {
            tracing::warn!(error = %e, "async upload copy list could not be recorded; uploading on direct queue");
            send::give_vram_stage(stage);
            let mut st = up.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.pool.len() < 32 {
                st.pool.push(copy_list);
            }
            return None;
        }
    };
    let mut st = up.state.lock().unwrap_or_else(|e| e.into_inner());
    let seq = st.sent + 1;
    // SAFETY: closed copy command list; queue and fence belong to `AsyncUpload`.
    let signalled = unsafe {
        st.queue.ExecuteCommandLists(&[Some(cmd)]);
        st.queue.Signal(&up.fence, seq)
    };
    match signalled {
        Ok(()) => {
            st.sent = seq;
            Some((AsyncUploadHeld { stage, list: copy_list }, seq))
        }
        Err(e) => {
            fail(format_args!("async copy-queue upload could not be signalled ({e})"));
        }
    }
}

fn return_async_upload(held: AsyncUploadHeld) {
    send::give_vram_stage(held.stage);
    if let Some(up) = async_upload_ref() {
        let mut st = up.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.pool.len() < 32 {
            st.pool.push(held.list);
        }
    }
}

pub(super) struct CardBefore {
    pub(super) plan: Option<CardPlan>,
    /// `(closed_compute_list, compute_prelude, compared_shadow_buf_ptrs)` when
    /// the post-submission compare will be submitted on the async compute queue.
    pub(super) async_check: Option<(ID3D12CommandList, Prelude, Vec<usize>)>,
    /// Private VRAM staging buffer and Copy-queue prelude held until this
    /// submission finishes on the direct queue (`VICTORY_ASYNC_UPLOAD=1`).
    pub(super) upload_held: Option<AsyncUploadHeld>,
    /// Async compute compare fence value the Direct queue must wait on before
    /// executing this submission's `runs` (`0` if none needed).
    pub(super) runs_wait_compare: u64,
}

fn own_refresh_compare_wait(own: Option<&card_steps::Taken>) -> u64 {
    let Some(own) = own else {
        return 0;
    };
    let Some(cmp) = async_compare_ref() else {
        return 0;
    };
    let mut ptrs = own.refreshed_buffer_ptrs().peekable();
    if ptrs.peek().is_none() {
        return 0;
    }
    // SAFETY: plain free-threaded fence query.
    let done = unsafe { cmp.fence.GetCompletedValue() };
    let mut st = cmp.state.lock().unwrap_or_else(|e| e.into_inner());
    st.pending.retain(|_, &mut v| v > done);
    ptrs.filter_map(|ptr| st.pending.get(&ptr).copied()).max().unwrap_or(0)
}

#[inline]
fn small_back_range(at: usize, [row, rows, pitch]: [usize; 3]) -> (usize, usize) {
    if row == 0 || rows == 0 {
        (at, at)
    } else {
        (at, at.saturating_add((rows - 1).saturating_mul(pitch).saturating_add(row)))
    }
}

/// Classifies chronological per-list `(item_idx, tex_backs, small_backs)` into
/// `(hoisted_tex, hoisted_small, deferred_backs)` against `base_blocked`
/// (`Late::Write` and non-carded shadow writes) union `actual_card_ranges` (the
/// actual changed card pieces this landing wave will merge into title memory).
/// Preserves `card/write -> deferred`, transitive `deferred -> later`, and
/// `hoisted_small -> later tex_back` (`SB1 -> TB2`) ordering.
fn partition_hoisted_backs<T, S>(
    pending: Vec<(usize, Vec<T>, Vec<S>)>,
    base_blocked: &[(usize, usize)],
    actual_card_ranges: &[(usize, usize)],
    tex_range: impl Fn(&T) -> (usize, usize),
    small_range: impl Fn(&S) -> (usize, usize),
) -> (Vec<T>, Vec<S>, Vec<(usize, Vec<T>, Vec<S>)>) {
    let mut blocked: Vec<(usize, usize)> = base_blocked.to_vec();
    if !actual_card_ranges.is_empty() {
        join_ranges(&mut blocked, actual_card_ranges.iter().copied());
    }
    let mut hoisted_tex: Vec<T> = Vec::new();
    let mut hoisted_small: Vec<S> = Vec::new();
    let mut hoisted_small_ranges: Vec<(usize, usize)> = Vec::new();
    let mut deferred_backs: Vec<(usize, Vec<T>, Vec<S>)> = Vec::new();
    for (item_idx, tex_list, small_list) in pending {
        let mut def_tex = Vec::new();
        let mut def_small = Vec::new();
        for tb in tex_list {
            let (a, b) = tex_range(&tb);
            if touches(&blocked, a, b) || touches(&hoisted_small_ranges, a, b) {
                if a < b {
                    join_ranges(&mut blocked, [(a, b)]);
                }
                def_tex.push(tb);
            } else {
                hoisted_tex.push(tb);
            }
        }
        for sb in small_list {
            let (at, end) = small_range(&sb);
            if touches(&blocked, at, end) {
                if at < end {
                    join_ranges(&mut blocked, [(at, end)]);
                }
                def_small.push(sb);
            } else {
                if at < end {
                    join_ranges(&mut hoisted_small_ranges, [(at, end)]);
                }
                hoisted_small.push(sb);
            }
        }
        if !def_tex.is_empty() || !def_small.is_empty() {
            deferred_backs.push((item_idx, def_tex, def_small));
        }
    }
    (hoisted_tex, hoisted_small, deferred_backs)
}

/// Scans queued `line` items to find `(ahead_fence, copy_after_sent_as)` for a
/// relay fetch. Stops before any flight with `fence > completed_limit`, before
/// any `Late::Write`, and after any flight that will perform post-card title
/// writes (`texture_backs`, `small_backs`, or non-carded `back`) so `Had`
/// never skips a later flight past an intervening title write.
fn scan_relay_ahead(items: &[Late], completed_limit: u64, behind: u64) -> (u64, u64) {
    let mut best_fence = 0u64;
    let mut best_sent = behind;
    for item in items {
        match item {
            Late::Write(..) => break,
            Late::Signal(..) => {}
            Late::Run(flight) => {
                if flight.fence > completed_limit {
                    break;
                }
                best_fence = best_fence.max(flight.fence);
                if let Some(card) = &flight.card {
                    best_sent = best_sent.max(card.sent_as);
                }
                let has_post_card_writes = !flight.texture_back_ranges.is_empty()
                    || flight.has_small_backs
                    || flight.back.iter().any(|(s, _)| !s.carded());
                if has_post_card_writes {
                    break;
                }
            }
        }
    }
    (best_fence, best_sent)
}

struct CheckBatch {
    shadow_buf: ID3D12Resource,
    before: ID3D12Resource,
    skew: u32,
    hash_size: u32,
    /// `(first, pieces, at, from, to)` for each span in this disjoint-piece batch.
    spans: Vec<(u32, u32, u32, u32, u32)>,
}

struct CheckJob {
    check: Prelude,
    is_compute: bool,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    differs: ID3D12Resource,
    differs_vram: ID3D12Resource,
    piece_list: Option<(ID3D12Resource, usize, u64)>,
    batches: Vec<CheckBatch>,
    mode: u32,
    check_start_at: u32,
    at: u32,
}

// SAFETY: D3D12 COM objects are free-threaded; `check` and `piece_list` are
// uniquely owned for the duration of recording.
unsafe impl Send for CheckJob {}

struct CheckDone {
    recorded: windows::core::Result<ID3D12CommandList>,
    check: Prelude,
    piece_list: Option<(ID3D12Resource, usize, u64)>,
}

// SAFETY: D3D12 COM objects are free-threaded and uniquely owned.
unsafe impl Send for CheckDone {}

fn record_check_job(job: CheckJob) -> CheckDone {
    let CheckJob {
        check,
        is_compute,
        root,
        pso,
        differs,
        differs_vram,
        piece_list,
        batches,
        mode,
        check_start_at,
        at,
    } = job;
    let (allocator, list) = &check;
    // SAFETY: the list's last run finished (its submission was waited for, and
    // it came back after that); live buffers; the compare's own root signature.
    let recorded = unsafe {
        (|| -> windows::core::Result<ID3D12CommandList> {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            // Per-resource UAV barriers: on the Direct queue, order prior shader
            // UAV writes to `shadow_buf` before SRV reads; on the Compute queue,
            // `queue.Wait(&direct_fence)` already flushes `shadow_buf`, while
            // UAV barriers on `batch.before` order consecutive compute-queue
            // updates to the hash table.
            let mut uav_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(batches.len());
            let mut seen_bufs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(batches.len());
            for batch in &batches {
                let target = if is_compute { &batch.before } else { &batch.shadow_buf };
                let raw = target.as_raw();
                if !seen_bufs.contains(&raw) {
                    seen_bufs.push(raw);
                    uav_barriers.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                // SAFETY: borrowed pointer; `target` stays alive and the barrier never releases it.
                                pResource: std::mem::transmute_copy(target),
                            }),
                        },
                    });
                }
            }
            if !uav_barriers.is_empty() {
                list.ResourceBarrier(&uav_barriers);
            }
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(3, differs_vram.GetGPUVirtualAddress());
            let list_gpu = piece_list.as_ref().map(|(b, _, _)| b.GetGPUVirtualAddress());
            if let Some(gpu) = list_gpu {
                list.SetComputeRootShaderResourceView(4, gpu);
            }
            let mut cur_off = 0usize;
            for batch in &batches {
                let buf_gpu = batch.shadow_buf.GetGPUVirtualAddress();
                list.SetComputeRootShaderResourceView(1, buf_gpu);
                list.SetComputeRootUnorderedAccessView(2, batch.before.GetGPUVirtualAddress());
                if list_gpu.is_none() {
                    list.SetComputeRootShaderResourceView(4, buf_gpu);
                }
                let total_pieces: u32 = batch.spans.iter().map(|&(_, ecnt, ..)| ecnt).sum();
                let need_bytes = total_pieces as usize * 8;
                if batch.spans.len() >= 2
                    && let Some((_, ptr, cap)) = &piece_list
                    && (cur_off + need_bytes) as u64 <= *cap
                {
                    let byte_off = cur_off;
                    let mut dst = (*ptr + byte_off) as *mut [u32; 2];
                    for &(efirst, ecnt, eat, _, _) in &batch.spans {
                        for p in 0..ecnt {
                            dst.write([efirst + p, (eat + p) * 4]);
                            dst = dst.add(1);
                        }
                    }
                    cur_off += need_bytes;
                    card_pass_list(list, byte_off as u32, batch.skew, batch.hash_size, total_pieces, mode);
                    CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                } else {
                    for &(efirst, ecnt, eat, from, to) in &batch.spans {
                        let sub = crate::shadow::CardSpan {
                            first: efirst,
                            pieces: ecnt,
                            skew: batch.skew,
                            from,
                            to,
                        };
                        card_pass(list, &sub, batch.hash_size, eat, mode);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            // Copy this submission's VRAM results to CPU-readable `work.differs`
            // in one coalesced DMA instead of PCIe shader UAV writes.
            if at > check_start_at {
                let byte_off = u64::from(check_start_at) * 4;
                let byte_len = u64::from(at - check_start_at) * 4;
                list.ResourceBarrier(&[transition(
                    &differs_vram,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&differs, byte_off, &differs_vram, byte_off, byte_len);
                list.ResourceBarrier(&[transition(
                    &differs_vram,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            list.Close()?;
            list.cast()
        })()
    };
    CheckDone {
        recorded,
        check,
        piece_list,
    }
}

struct CheckWorkerState {
    asked: u64,
    done: u64,
    job: Option<CheckJob>,
    result: Option<CheckDone>,
}

static CHECK_WORKER: (Mutex<CheckWorkerState>, std::sync::Condvar) = (
    Mutex::new(CheckWorkerState {
        asked: 0,
        done: 0,
        job: None,
        result: None,
    }),
    std::sync::Condvar::new(),
);

struct RecordingCheck(Option<u64>);

impl RecordingCheck {
    fn finish(mut self) -> Option<CheckDone> {
        let mine = self.0.take()?;
        let mut st = CHECK_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
        while st.done < mine {
            st = CHECK_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.result.take()
    }
}

impl Drop for RecordingCheck {
    fn drop(&mut self) {
        if let Some(mine) = self.0.take() {
            let mut st = CHECK_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
            while st.done < mine {
                st = CHECK_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            let _ = st.result.take();
        }
    }
}

fn begin_record_check(job: CheckJob) -> Result<RecordingCheck, CheckDone> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-check".into()).spawn(|| {
            crate::cores::keep_helper_on_fast_cores("victory-check");
            crate::texture::ahead::pin_off_title_ccd();
            loop {
                let job = {
                    let mut st = CHECK_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
                    while st.asked == st.done {
                        st = CHECK_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.job.take()
                };
                let res = job.and_then(|j| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| record_check_job(j))).ok());
                let mut st = CHECK_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
                st.result = res;
                st.done += 1;
                CHECK_WORKER.1.notify_all();
            }
        });
        THREAD.store(made.is_ok(), Ordering::Release);
    });
    if !THREAD.load(Ordering::Acquire) {
        return Err(record_check_job(job));
    }
    let mut st = CHECK_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
    while st.done < st.asked {
        st = CHECK_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.asked += 1;
    let mine = st.asked;
    st.job = Some(job);
    drop(st);
    CHECK_WORKER.1.notify_all();
    Ok(RecordingCheck(Some(mine)))
}

struct SendCmd(Option<ID3D12CommandList>);
// SAFETY: D3D12 command lists are free-threaded COM objects, transferred
// cleanly once recording completes.
unsafe impl Send for SendCmd {}

type PreludeJobList = Vec<(usize, usize, super::list::PreludePlan)>;

struct PreludeWorkerState {
    asked: u64,
    done: u64,
    jobs: Option<PreludeJobList>,
    results: Vec<(usize, SendCmd)>,
}

static PRELUDE_WORKER: (Mutex<PreludeWorkerState>, std::sync::Condvar) = (
    Mutex::new(PreludeWorkerState {
        asked: 0,
        done: 0,
        jobs: None,
        results: Vec::new(),
    }),
    std::sync::Condvar::new(),
);

struct RecordingPreludes(Option<u64>);

impl RecordingPreludes {
    fn finish(mut self) -> Vec<(usize, SendCmd)> {
        let Some(mine) = self.0.take() else {
            return Vec::new();
        };
        let mut st = PRELUDE_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
        while st.done < mine {
            st = PRELUDE_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        std::mem::take(&mut st.results)
    }
}

impl Drop for RecordingPreludes {
    fn drop(&mut self) {
        if let Some(mine) = self.0.take() {
            let mut st = PRELUDE_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
            while st.done < mine {
                st = PRELUDE_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.results.clear();
        }
    }
}

/// Records `jobs` sequentially on a dedicated `victory-prelude` worker thread
/// so prelude `Reset`/`ResourceBarrier`/`Close` overlaps `batch.fill()`,
/// `batch.flush()`, and `card_before()` without contending on `each_under`.
///
/// # Safety
/// Every `list_ptr` in `jobs` must remain a live `&HostList` with exclusive
/// access to its `prelude` until the returned [`RecordingPreludes`] is finished
/// or dropped.
unsafe fn begin_record_preludes(jobs: PreludeJobList) -> Result<RecordingPreludes, Vec<(usize, SendCmd)>> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-prelude".into()).spawn(|| {
            crate::cores::keep_helper_on_fast_cores("victory-prelude");
            crate::texture::ahead::pin_off_title_ccd();
            loop {
                let jobs = {
                    let mut st = PRELUDE_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
                    while st.asked == st.done {
                        st = PRELUDE_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.jobs.take()
                };
                let results = jobs
                    .and_then(|jobs| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut out = Vec::with_capacity(jobs.len());
                            for (slot, list_ptr, plan) in jobs {
                                // SAFETY: caller's contract + `RecordingPreludes::drop` waits.
                                let list = unsafe { &*(list_ptr as *const HostList) };
                                out.push((slot, SendCmd(list.record_prelude(&plan))));
                            }
                            out
                        }))
                        .ok()
                    })
                    .unwrap_or_default();
                let mut st = PRELUDE_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
                st.results = results;
                st.done += 1;
                PRELUDE_WORKER.1.notify_all();
            }
        });
        THREAD.store(made.is_ok(), Ordering::Release);
    });
    if !THREAD.load(Ordering::Acquire) {
        let mut out = Vec::with_capacity(jobs.len());
        for (slot, list_ptr, plan) in jobs {
            // SAFETY: caller's contract.
            let list = unsafe { &*(list_ptr as *const HostList) };
            out.push((slot, SendCmd(list.record_prelude(&plan))));
        }
        return Err(out);
    }
    let mut st = PRELUDE_WORKER.0.lock().unwrap_or_else(|e| e.into_inner());
    while st.done < st.asked {
        st = PRELUDE_WORKER.1.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.asked += 1;
    let mine = st.asked;
    st.jobs = Some(jobs);
    drop(st);
    PRELUDE_WORKER.1.notify_all();
    Ok(RecordingPreludes(Some(mine)))
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        list
    }

    /// An allocator and a closed list for a prelude.
    pub(super) fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    /// A compute-type allocator and closed list for async `CARD_COMPARE`.
    fn make_compute_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no compute list for async card compare");
                None
            }
        }
    }

    /// A copy-type allocator and closed list for async `send::Own` VRAM staging.
    fn make_copy_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no copy list for async send::Own VRAM staging");
                None
            }
        }
    }

    pub(super) fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            if !lazy_prelude() {
                let _ = prelude.set(self.make_prelude());
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                    ),
                );
            }
            Ok(HostList {
                allocator,
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                alias_writes: Mutex::default(),
                has_writing_aliases: std::sync::atomic::AtomicBool::new(false),
                has_dirty_aliases: std::sync::atomic::AtomicBool::new(false),
                plane_clobbered: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                place_between: Mutex::default(),
                place_cbv: Mutex::default(),
                has_placed: std::sync::atomic::AtomicBool::new(false),
                uav_dirty: std::sync::atomic::AtomicBool::new(true),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                breadcrumbs: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || {
                crate::texture::ahead::pin_off_title_ccd();
                card_clock_watch(clock)
            }) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    pub(super) fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                let _ = CARD_DIFFERS.set((work.differs.1, (work.differs.2 / 4) as usize));
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    pub(super) fn make_card_work(&self) -> windows::core::Result<CardWork> {
        // The system's compiler, else DXC: SM 6.0 wave intrinsics compile via DXC.
        // Pick the 128 B LDS wave32 shader on fixed-32-lane GPUs (e.g. NVIDIA).
        let mut opts1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: plain feature query into a stack struct of the exact size.
        let wave32 = unsafe {
            self.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut opts1).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32,
                )
                .is_ok()
        } && opts1.WaveOps.as_bool()
            && opts1.WaveLaneCountMin == 32
            && opts1.WaveLaneCountMax == 32;
        let shader = if wave32 { CARD_COMPARE_WAVE32 } else { CARD_COMPARE };
        let code = compile(shader, windows::core::s!("main"), windows::core::s!("cs_6_0"))?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer_local(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let differs_vram = self.uav_buffer_local(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs_vram, || "card compare results vram".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = code.as_slice();
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || "card compare".into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                differs_vram,
                fetched: None,
                taken: 0,
                out: 0,
                piece_lists: Vec::new(),
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    pub(super) fn card_before(
        &self,
        declared: &[Declared],
        own: Option<&card_steps::Taken>,
        flown: bool,
    ) -> CardBefore {
        use std::sync::Arc;
        let none_with_wait = || CardBefore {
            plan: None,
            async_check: None,
            upload_held: None,
            runs_wait_compare: own_refresh_compare_wait(own),
        };
        if !crate::shadow::cards() {
            return none_with_wait();
        }
        // The ranges this submission's shaders may write, per copy (borrowed; no Vec/Arc clone).
        let declared: Vec<&Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let dirty = crate::shadow::card_dirty(sent_as);
        if declared.is_empty() && dirty.is_empty() {
            drop(order);
            return none_with_wait();
        }
        let use_async_cmp = (flown && async_compare_on()).then(|| async_compare(self)).flatten();
        let wait_cmp = async_compare_ref().or(use_async_cmp);
        if CARD_DIFFERS.get().is_none() {
            drop(order);
            return none_with_wait();
        }
        // A copy whose shader writes are declared for the first time gets
        // its "before" hash table allocated with every piece marked pending
        // re-hash; pieces are hashed lazily only when declared for compare.
        // Done outside `CARD_WORK` so `victory-relay::card_done` never stalls.
        for shadow in declared.iter().map(|d| &d.0) {
            shadow.card_make_before(|size| {
                let before = self.uav_buffer_local(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            });
        }
        // Mark CPU-dirty pieces as needing lazy re-hash before their next
        // compare; pieces not declared by this submission wait until a future
        // submission actually declares them.
        for (shadow, ranges) in &dirty {
            if !ranges.is_empty() && shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) {
                shadow.mark_pending_rehash_ranges(ranges);
            }
        }
        // Take pending re-hash pieces only for shadows and ranges this
        // submission is actually about to compare.
        let mut sync_plan: Vec<(Arc<crate::shadow::Shadow>, Vec<u32>, u32)> = Vec::new();
        for &(shadow, ranges) in &declared {
            if shadow.card_sides().is_none_or(|(_, before, _)| before.is_none()) {
                continue;
            }
            let pieces = shadow.take_pending_rehash_for(ranges);
            if pieces.is_empty() {
                continue;
            }
            if let Some((_, existing, _)) = sync_plan.iter_mut().find(|(s, ..)| Arc::ptr_eq(s, shadow)) {
                existing.extend(pieces);
                existing.sort_unstable();
                existing.dedup();
            } else {
                let skew = shadow.card_run(0, 1).skew;
                sync_plan.push((shadow.clone(), pieces, skew));
            }
        }
        let mut sync_list_u32s: usize = 0;
        for (_, pieces, _) in &sync_plan {
            let contiguous = pieces.len() <= 1 || pieces[pieces.len() - 1] - pieces[0] + 1 == pieces.len() as u32;
            if !contiguous {
                sync_list_u32s += pieces.len();
            }
        }
        let rehashed_ptrs: Vec<*mut std::ffi::c_void> = sync_plan.iter().map(|(s, ..)| s.buffer.as_raw()).collect();
        // When async compute compares are in flight, compute the highest
        // compute-queue fence touching any buffer that `sync` (dirty copies /
        // hash re-syncs) or `runs` (declared GPU writes / `card_steps`
        // cross-copy refreshes) will mutate on the Direct queue.
        let (sync_wait_compare, runs_wait_raw) = if let Some(cmp) = wait_cmp {
            // SAFETY: plain free-threaded fence query.
            let done = unsafe { cmp.fence.GetCompletedValue() };
            let mut st = cmp.state.lock().unwrap_or_else(|e| e.into_inner());
            st.pending.retain(|_, &mut v| v > done);
            let mut sw = 0u64;
            for (shadow, ranges) in &dirty {
                if !ranges.is_empty()
                    && let Some(&v) = st.pending.get(&(shadow.buffer.as_raw() as usize))
                {
                    sw = sw.max(v);
                }
            }
            for (shadow, ..) in &sync_plan {
                if let Some(&v) = st.pending.get(&(shadow.buffer.as_raw() as usize)) {
                    sw = sw.max(v);
                }
            }
            let mut rw = 0u64;
            for &(shadow, _) in &declared {
                if let Some(&v) = st.pending.get(&(shadow.buffer.as_raw() as usize)) {
                    rw = rw.max(v);
                }
            }
            if let Some(own) = own {
                for ptr in own.refreshed_buffer_ptrs() {
                    if let Some(&v) = st.pending.get(&ptr) {
                        rw = rw.max(v);
                    }
                }
            }
            (sw, rw)
        } else {
            (0, 0)
        };
        let has_sync = !dirty.is_empty() || !sync_plan.is_empty();
        let sync_piece_need = if sync_list_u32s > 0 {
            ((sync_list_u32s * 4) as u64).next_multiple_of(16)
        } else {
            0
        };

        // Brief `CARD_WORK` critical section: reserve `[check_start_at .. at]`
        // in `work.differs`, bump `work.out += 1` atomically (so `card_done()`
        // on `victory-relay` never resets `work.taken = 0` mid-submission), pop
        // pooled lists/buffers, and clone the 4 immutable COM handles. All heavy
        // work (`send::take`, Copy-Queue staging, `sync`/`check` D3D12 recording,
        // `ExecuteCommandLists`, and fallback buffer allocations) runs with
        // `CARD_WORK` unlocked so `victory-relay::card_done()` never blocks.
        let (
            work_root,
            work_pso,
            work_differs,
            work_differs_vram,
            pooled_sync_pl,
            pooled_check_pl,
            pooled_sync,
            pooled_check,
            check_start_at,
            at,
            plan_ranges,
            check_batches,
            check_pair_count,
            mut compared_bufs,
            offload_compute,
            has_compared,
        ) = {
            let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = guard.as_mut() else {
                drop(guard);
                drop(order);
                return none_with_wait();
            };
            let pop_piece_list = |pool: &mut Vec<(ID3D12Resource, usize, u64)>, need: u64| {
                pool.iter().position(|b| b.2 >= need).map(|pos| pool.swap_remove(pos))
            };
            let pooled_sync_pl = if sync_piece_need > 0 {
                pop_piece_list(&mut work.piece_lists, sync_piece_need)
            } else {
                None
            };
            let check_start_at = work.taken;
            let mut at = check_start_at;
            let mut plan_ranges: Vec<CardRange> = Vec::with_capacity(declared.len());
            let mut skip_first: Vec<bool> = Vec::with_capacity(declared.len());
            let mut sorted: Vec<(usize, usize)> = Vec::new();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for &(shadow, ranges) in &declared {
                sorted.clear();
                sorted.extend_from_slice(ranges);
                if sorted.len() > 1 && !sorted.windows(2).all(|w| w[0] <= w[1]) {
                    sorted.sort_unstable();
                }
                spans.clear();
                for &(from, to) in &sorted {
                    match spans.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => spans.push((from, to)),
                    }
                }
                let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                let mut prev_last: Option<(u32, u32)> = None;
                for &(from, to) in &spans {
                    let Some(span) = shadow.card_span(from, to) else {
                        continue;
                    };
                    let dup_first = twin && prev_last.is_some_and(|(last_p, _)| last_p == span.first);
                    let new_slots = if dup_first { span.pieces - 1 } else { span.pieces };
                    let compared = twin && u64::from(at + new_slots) * 4 <= work.differs.2;
                    let slot_at = if compared && dup_first {
                        prev_last.unwrap().1
                    } else {
                        at
                    };
                    if compared {
                        if new_slots > 0 {
                            prev_last = Some((span.first + span.pieces - 1, at + new_slots - 1));
                        }
                        at += new_slots;
                        skip_first.push(dup_first);
                    } else {
                        if twin {
                            for p in 0..span.pieces {
                                shadow.mark_pending_rehash_piece(span.first + p);
                            }
                        }
                        prev_last = None;
                        skip_first.push(false);
                    }
                    plan_ranges.push(CardRange {
                        shadow: shadow.clone(),
                        span,
                        at: slot_at,
                        compared,
                    });
                }
            }
            // Align next submission's offset to 64 dwords (256 bytes) so concurrent
            // Direct-queue and Async-Compute copies into READBACK `work.differs`
            // never share a hardware cache line.
            work.taken = at.next_multiple_of(64);
            work.out += 1;

            let compared_pieces = at - check_start_at;
            let offload_compute = use_async_cmp.is_some() && should_async_compare(compared_pieces);
            let has_compared = plan_ranges.iter().any(|r| r.compared);
            let mut check_batches: Vec<CheckBatch> = Vec::new();
            let mut check_pair_count: usize = 0;
            let mut compared_bufs: Vec<usize> = Vec::new();
            if has_compared {
                let emit_span = |idx: usize| -> (u32, u32, u32, u32, u32) {
                    let r = &plan_ranges[idx];
                    let skip = u32::from(skip_first[idx]);
                    (r.span.first + skip, r.span.pieces - skip, r.at + skip, r.span.from, r.span.to)
                };
                let mut i = 0;
                while i < plan_ranges.len() {
                    let (first_i, cnt_i, eat_i, from_i, to_i) = emit_span(i);
                    if !plan_ranges[i].compared || cnt_i == 0 {
                        i += 1;
                        continue;
                    }
                    let first_r = &plan_ranges[i];
                    let shadow_ptr = Arc::as_ptr(&first_r.shadow) as usize;
                    let mut group_spans = vec![(first_i, cnt_i, eat_i, from_i, to_i)];
                    let mut prev_end = first_i + cnt_i;
                    let mut j = i + 1;
                    while j < plan_ranges.len()
                        && plan_ranges[j].compared
                        && Arc::as_ptr(&plan_ranges[j].shadow) as usize == shadow_ptr
                    {
                        let (first_j, cnt_j, eat_j, from_j, to_j) = emit_span(j);
                        if cnt_j == 0 {
                            j += 1;
                            continue;
                        }
                        if first_j < prev_end {
                            break;
                        }
                        prev_end = first_j + cnt_j;
                        group_spans.push((first_j, cnt_j, eat_j, from_j, to_j));
                        j += 1;
                    }
                    if let (Some((_, Some(before), _)), size) = (first_r.shadow.card_sides(), first_r.shadow.card_hash_size()) {
                        if group_spans.len() >= 2 {
                            check_pair_count += group_spans.iter().map(|&(_, ecnt, ..)| ecnt as usize).sum::<usize>();
                        }
                        if offload_compute {
                            let raw = first_r.shadow.buffer.as_raw() as usize;
                            if !compared_bufs.contains(&raw) {
                                compared_bufs.push(raw);
                            }
                        }
                        check_batches.push(CheckBatch {
                            shadow_buf: first_r.shadow.buffer.clone(),
                            before: before.clone(),
                            skew: first_r.span.skew,
                            hash_size: size as u32,
                            spans: group_spans,
                        });
                    }
                    i = j;
                }
            }
            let pooled_check_pl = if check_pair_count > 0 {
                pop_piece_list(&mut work.piece_lists, (check_pair_count * 8) as u64)
            } else {
                None
            };
            let pooled_sync = has_sync.then(|| work.sync.pop()).flatten();
            let pooled_check = (has_compared && !offload_compute).then(|| work.check.pop()).flatten();
            (
                work.root.clone(),
                work.pso.clone(),
                work.differs.0.clone(),
                work.differs_vram.clone(),
                pooled_sync_pl,
                pooled_check_pl,
                pooled_sync,
                pooled_check,
                check_start_at,
                at,
                plan_ranges,
                check_batches,
                check_pair_count,
                compared_bufs,
                offload_compute,
                has_compared,
            )
        };

        let alloc_piece_list = |need: u64| -> Option<(ID3D12Resource, usize, u64)> {
            let alloc = need.max(256 << 10).next_power_of_two();
            let (buf, ptr) = self.upload_buffer(alloc)?;
            name(&buf, || "card compare piece list".into());
            Some((buf, ptr as usize, alloc))
        };
        let sync_piece_list: Option<(ID3D12Resource, usize, u64)> = if sync_piece_need > 0 {
            pooled_sync_pl.or_else(|| alloc_piece_list(sync_piece_need))
        } else {
            None
        };
        let mut sync_piece_off: usize = 0;
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut piece_lists: Vec<(ID3D12Resource, usize, u64)> = Vec::new();

        // Launch the post-submission `check` compare D3D12 command-list
        // recording on `victory-check` ahead of `send::take` + `sync` so
        // `check_rec` (~0.8 ms) runs in parallel with `send::take` + `sync_rec`.
        let mut check_job: Option<CheckJob> = None;
        let mut check_is_compute = false;
        if has_compared {
            let check_piece_list = if check_pair_count > 0 {
                pooled_check_pl.or_else(|| alloc_piece_list((check_pair_count * 8) as u64))
            } else {
                None
            };
            let check = if offload_compute && let Some(cmp) = use_async_cmp {
                let pooled = cmp.state.lock().unwrap_or_else(|e| e.into_inner()).pool.pop();
                if let Some(list) = pooled.or_else(|| self.make_compute_prelude()) {
                    check_is_compute = true;
                    list
                } else {
                    compared_bufs.clear();
                    let popped = CARD_WORK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_mut()
                        .and_then(|w| w.check.pop());
                    let Some(list) = popped.or_else(|| self.make_prelude()) else {
                        fail(format_args!("no host list for the compare of host copies in the card's memory"));
                    };
                    list
                }
            } else {
                let Some(list) = pooled_check.or_else(|| self.make_prelude()) else {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"));
                };
                list
            };
            let differs_vram = if check_is_compute && let Some(cmp) = use_async_cmp {
                cmp.differs_vram.clone()
            } else {
                work_differs_vram.clone()
            };
            check_job = Some(CheckJob {
                check,
                is_compute: check_is_compute,
                root: work_root.clone(),
                pso: work_pso.clone(),
                differs: work_differs,
                differs_vram,
                piece_list: check_piece_list,
                batches: check_batches,
                mode: if flown { 2 } else { 1 },
                check_start_at,
                at,
            });
        }
        let mut check_async: Option<RecordingCheck> = None;
        let mut check_inline: Option<CheckDone> = None;
        if let Some(job) = check_job {
            if has_sync {
                match begin_record_check(job) {
                    Ok(handle) => check_async = Some(handle),
                    Err(done) => check_inline = Some(done),
                }
            } else {
                check_inline = Some(record_check_job(job));
            }
        }

        // The bytes as they are now, whatever later submissions put there.
        let own_send = if !dirty.is_empty() && send::own() { send::take(self, &dirty) } else { None };
        // Kick off Copy-Queue H2D DMA (`SysRAM UPLOAD -> private DEFAULT VRAM`)
        // ahead of Direct-Queue `sync` recording so PCIe transfer overlaps prior
        // Direct-Queue flights and `sync` recording, letting Direct-Queue `sync`
        // fan out runs + `SCATTER` at full GDDR7 bandwidth.
        let mut upload_held: Option<AsyncUploadHeld> = None;
        let mut upload_wait: u64 = 0;
        if flown
            && async_upload_on()
            && let Some(own_send) = &own_send
        {
            let (src_buf, used_bytes) = own_send.upload_slice();
            if should_async_upload(used_bytes)
                && let Some((held, seq)) = begin_async_upload(self, src_buf, used_bytes)
            {
                upload_held = Some(held);
                upload_wait = seq;
            }
        }
        let mut waited_on_direct = 0u64;
        if has_sync {
            let Some(sync) = pooled_sync.or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own_send) = &own_send {
                        if let Some(held) = &upload_held {
                            own_send.record_from(self, list, &dirty, &rehashed_ptrs, &held.stage.buffer, true);
                        } else {
                            own_send.record(self, list, &dirty, &rehashed_ptrs);
                        }
                        crate::shadow::CARD_STATS[0].fetch_add(own_send.total_bytes(), Ordering::Relaxed);
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((staging, _, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own_send.is_none() {
                            for &(a, b) in ranges.iter() {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                            let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                            crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        }
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        if own_send.is_none() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if rehashed_ptrs.contains(&raw) && !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    if !sync_plan.is_empty() {
                        list.SetComputeRootSignature(&work_root);
                        list.SetPipelineState(&work_pso);
                        list.SetComputeRootUnorderedAccessView(3, work_differs_vram.GetGPUVirtualAddress());
                        let list_gpu = sync_piece_list.as_ref().map(|(b, _, _)| b.GetGPUVirtualAddress());
                        if let Some(gpu) = list_gpu {
                            list.SetComputeRootShaderResourceView(4, gpu);
                        }
                        for (shadow, pieces, skew) in &sync_plan {
                            let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                                continue;
                            };
                            let total_pieces = pieces.len() as u32;
                            let buf_gpu = shadow.buffer.GetGPUVirtualAddress();
                            list.SetComputeRootShaderResourceView(1, buf_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                            if list_gpu.is_none() {
                                list.SetComputeRootShaderResourceView(4, buf_gpu);
                            }
                            CARD_PASSES[1].fetch_add(u64::from(total_pieces), Ordering::Relaxed);
                            let contiguous = pieces.len() <= 1 || pieces[pieces.len() - 1] - pieces[0] + 1 == total_pieces;
                            let need_bytes = pieces.len() * 4;
                            if contiguous {
                                let span = crate::shadow::CardSpan {
                                    first: pieces[0],
                                    pieces: total_pieces,
                                    skew: *skew,
                                    from: 0,
                                    to: 0,
                                };
                                CARD_PASSES[0].fetch_add(1, Ordering::Relaxed);
                                card_pass(list, &span, size as u32, 0, 0);
                            } else if let Some((_, ptr, cap)) = &sync_piece_list
                                && (sync_piece_off + need_bytes) as u64 <= *cap
                            {
                                let byte_off = sync_piece_off;
                                let mut dst = (*ptr + byte_off) as *mut u32;
                                for &p in pieces {
                                    dst.write(p);
                                    dst = dst.add(1);
                                }
                                sync_piece_off += need_bytes;
                                CARD_PASSES[0].fetch_add(1, Ordering::Relaxed);
                                card_pass_list(list, byte_off as u32, *skew, size as u32, total_pieces, 0);
                            } else {
                                // Fallback without upload piece list: dispatch contiguous runs.
                                let mut i = 0;
                                while i < pieces.len() {
                                    let start_p = pieces[i];
                                    let mut len = 1u32;
                                    while i + (len as usize) < pieces.len() && pieces[i + len as usize] == start_p + len {
                                        len += 1;
                                    }
                                    let span = crate::shadow::CardSpan {
                                        first: start_p,
                                        pieces: len,
                                        skew: *skew,
                                        from: 0,
                                        to: 0,
                                    };
                                    CARD_PASSES[0].fetch_add(1, Ordering::Relaxed);
                                    card_pass(list, &span, size as u32, 0, 0);
                                    i += len as usize;
                                }
                            }
                        }
                    }
                    list.Close()?;
                    if sync_wait_compare > 0
                        && let Some(cmp) = wait_cmp
                    {
                        if cmp.fence.GetCompletedValue() < sync_wait_compare {
                            self.queue.Wait(&cmp.fence, sync_wait_compare)?;
                        }
                        waited_on_direct = sync_wait_compare;
                    }
                    if upload_wait > 0
                        && let Some(up) = async_upload_ref()
                        && up.fence.GetCompletedValue() < upload_wait
                    {
                        self.queue.Wait(&up.fence, upload_wait)?;
                    }
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        drop(order);
        if let Some(spl) = sync_piece_list {
            piece_lists.push(spl);
        }
        let mut synced: Vec<Arc<crate::shadow::Shadow>> = dirty.into_iter().map(|(shadow, _)| shadow).collect();
        for (shadow, ..) in sync_plan {
            if !synced.iter().any(|s| Arc::ptr_eq(s, &shadow)) {
                synced.push(shadow);
            }
        }
        let check_done = check_inline.or_else(|| check_async.take().and_then(RecordingCheck::finish));
        let mut plan = CardPlan {
            ranges: plan_ranges,
            check: None,
            _synced: synced,
            lists: used,
            sent_as,
            sends: own_send.map(send::Own::memory),
            piece_lists,
        };
        let mut async_check = None;
        if let Some(done) = check_done {
            let cmd = match done.recorded {
                Ok(list) => list,
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            };
            if let Some(cpl) = done.piece_list {
                plan.piece_lists.push(cpl);
            }
            if check_is_compute {
                async_check = Some((cmd, done.check, compared_bufs));
            } else {
                plan.check = Some(cmd);
                plan.lists.push((true, done.check));
            }
        }
        let runs_wait_compare = if runs_wait_raw > waited_on_direct { runs_wait_raw } else { 0 };
        CardBefore {
            plan: Some(plan),
            async_check,
            upload_held,
            runs_wait_compare,
        }
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    pub(super) fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(super) fn card_done(&self, plan: CardPlan) {
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut dropped_lists = Vec::new();
        {
            let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = guard.as_mut() else {
                return;
            };
            for (check, list) in plan.lists {
                if check { work.check.push(list) } else { work.sync.push(list) }
            }
            for list in plan.piece_lists {
                if work.piece_lists.len() < 32 {
                    work.piece_lists.push(list);
                } else {
                    dropped_lists.push(list);
                }
            }
            work.out = work.out.saturating_sub(1);
            // With the relay other plans may be on the card, their results
            // not read yet: the area starts again only when none is out.
            if !relay() || work.out == 0 {
                work.taken = 0;
            }
        }
        drop(dropped_lists);
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    pub(super) fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                // NORMAL priority avoids hardware GR/DXR context-switch preemption timeouts (Xid 109).
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    ..Default::default()
                })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    pub(super) fn relay_card_back(
        &self,
        plans: Vec<(CardPlan, u64)>,
        fetch: &mut Option<RelayFetch>,
        meanwhile: &mut dyn FnMut(&[(usize, usize)]),
    ) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut piece_behind: Vec<u64> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        {
            let differs = CARD_DIFFERS.get().copied().or_else(|| {
                let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
                work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
            });
            // SAFETY: the mapping of the results. The compares of these plans
            // have run, and their dwords are given to no other plan before
            // `card_done` runs below (strictly after this scope ends).
            let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
            if let Some(differs) = differs {
                type FastSet<T> = std::collections::HashSet<T, std::hash::BuildHasherDefault<AddressHash>>;
                type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;
                let mut seen: FastMap<(usize, usize, usize), usize> = FastMap::default();
                let mut flagged: FastSet<(usize, u32)> = FastSet::default();
                let mut flagged_shadows: FastSet<usize> = FastSet::default();
                let has_had = fetch.as_ref().is_some_and(|f| !f.had.is_empty());
                let mut total_compared = 0u64;
                for (plan, flight_fence) in &plans {
                    let flight_fence = *flight_fence;
                    let sent_as = plan.sent_as;
                    flagged.clear();
                    flagged_shadows.clear();
                    for r in &plan.ranges {
                        total_compared += u64::from(r.span.pieces);
                        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        let mut any = false;
                        if !r.compared {
                            for p in 0..r.span.pieces {
                                flagged.insert((copy, r.span.first + p));
                                any = true;
                            }
                        } else {
                            let base = r.at as usize;
                            let count = r.span.pieces as usize;
                            if base + count <= differs.len() {
                                for (p, &d) in differs[base..base + count].iter().enumerate() {
                                    if d & 1 != 0 {
                                        flagged.insert((copy, r.span.first + p as u32));
                                        any = true;
                                    }
                                }
                            } else {
                                for p in 0..r.span.pieces {
                                    if differs.get(base + p as usize).is_none_or(|&d| d & 1 != 0) {
                                        flagged.insert((copy, r.span.first + p));
                                        any = true;
                                    }
                                }
                            }
                        }
                        if any {
                            flagged_shadows.insert(copy);
                        }
                    }
                    if flagged.is_empty() {
                        continue;
                    }
                    for r in &plan.ranges {
                        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        if !flagged_shadows.contains(&copy) {
                            continue;
                        }
                        for p in 0..r.span.pieces {
                            if !flagged.contains(&(copy, r.span.first + p)) {
                                continue;
                            }
                            let (lo, hi) = r.shadow.card_piece(&r.span, p);
                            if lo < hi {
                                if let Some(&idx) = seen.get(&(copy, lo, hi)) {
                                    piece_behind[idx] = piece_behind[idx].max(sent_as);
                                    continue;
                                }
                                if has_had {
                                    let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                    if fetch.as_ref().is_some_and(|f| f.had.holds(flight_fence, key)) {
                                        land::count(land::stat::HAD, 1);
                                        land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                        if land::skip_on() {
                                            continue;
                                        }
                                    }
                                }
                                seen.insert((copy, lo, hi), pieces.len());
                                pieces.push((r.shadow.clone(), lo, hi, total));
                                piece_behind.push(sent_as);
                                total += (hi - lo) as u64;
                            }
                        }
                    }
                }
                if total_compared > 0 {
                    crate::shadow::CARD_STATS[2].fetch_add(total_compared, Ordering::Relaxed);
                }
            }
        }
        // Stage C (`VICTORY_LAZY_LAND=1`): defer cold interior 64 KiB blocks of
        // `>= 16 MiB` carded shadows by arming them `PAGE_NOACCESS` instead of
        // eagerly DMA-fetching and 16-thread CPU-merging them on every flight.
        let mut deferred_ranges: Vec<(usize, usize)> = Vec::new();
        if crate::config::get().lazy_land && land::on() && !pieces.is_empty() {
            let mut eager = Vec::with_capacity(pieces.len());
            for ((shadow, lo, hi, _), sent_behind) in pieces.into_iter().zip(piece_behind) {
                if crate::shadow::lazy_try_defer_piece(&shadow, lo, hi, sent_behind) {
                    let base = shadow.span().0 as usize;
                    deferred_ranges.push((base + lo, base + hi));
                    continue;
                }
                eager.push((shadow, lo, hi, 0));
            }
            pieces = eager;
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        // `differs` is no longer borrowed and every copy-buffer is strongly held
        // by `pieces`: return `plans` to `CARD_WORK` as soon as the copy list is
        // submitted (overlapped with PCIe DMA) or immediately if nothing is fetched.
        let mut done_plans: Vec<CardPlan> = plans.into_iter().map(|(p, _)| p).collect();
        if pieces.is_empty() {
            for plan in done_plans {
                self.card_done(plan);
            }
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let mut actual_card_ranges: Vec<(usize, usize)> = Vec::new();
        join_ranges(
            &mut actual_card_ranges,
            pieces
                .iter()
                .map(|(shadow, lo, hi, _)| {
                    let base = shadow.span().0 as usize;
                    (base + *lo, base + *hi)
                })
                .chain(deferred_ranges),
        );
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer_local(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by `pieces`); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<(u64, u64)> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let mut i = 0;
                while i < pieces.len() {
                    let (ref shadow, lo, mut hi, at) = pieces[i];
                    let mut j = i + 1;
                    while j < pieces.len()
                        && std::sync::Arc::ptr_eq(shadow, &pieces[j].0)
                        && pieces[j].1 == hi
                        && pieces[j].3 == at + (hi - lo) as u64
                    {
                        hi = pieces[j].2;
                        j += 1;
                    }
                    list.CopyBufferRegion(&buffer, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                    i = j;
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                if let Some(queue) = &copy_queue {
                    // Sample the direct-queue fence right before submitting the
                    // copy list so any queued flight already completed on GPU
                    // is strictly happens-before this copy in VRAM.
                    let completed_now = self.fence.GetCompletedValue();
                    let (ahead, copy_after) = scan_relay_ahead(&line().line, completed_now, behind);
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    for plan in std::mem::take(&mut done_plans) {
                        self.card_done(plan);
                    }
                    meanwhile(&actual_card_ranges);
                    fence.SetEventOnCompletion(sent, event)?;
                    if self.wait_fence_event(event, |elapsed| {
                        tracing::warn!(
                            elapsed_ms = elapsed.as_millis() as u64,
                            "relay copy-queue fetch fence wait stalled; GPU may have hung"
                        );
                    }) {
                        return Err(self.device.GetDeviceRemovedReason().unwrap_err());
                    }
                    return Ok((copy_after, ahead));
                }
                let ahead = scan_relay_ahead(&line().line, u64::MAX, behind).0;
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                for plan in std::mem::take(&mut done_plans) {
                    self.card_done(plan);
                }
                meanwhile(&actual_card_ranges);
                fence.SetEventOnCompletion(sent, event)?;
                if self.wait_fence_event(event, |elapsed| {
                    tracing::warn!(
                        elapsed_ms = elapsed.as_millis() as u64,
                        "relay direct-queue fetch fence wait stalled; GPU may have hung"
                    );
                }) {
                    return Err(self.device.GetDeviceRemovedReason().unwrap_err());
                }
                Ok((after, ahead))
            })()
        };
        let (after, ahead) = match ran {
            Ok(pair) => pair,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        // Stage C (`VICTORY_LAZY_LAND=1`): pre-pull any armed demand blocks
        // overlapping eager `pieces` strictly outside `shadow.merging` and
        // `MAPPING.read()`, preventing `views::beside` from writing past an
        // overlapping shadow's `PAGE_NOACCESS` block.
        if crate::watch::title_memory_demand_active() {
            for (shadow, lo, hi, _) in &pieces {
                let title = shadow.span().0 as usize + *lo;
                let len = *hi - *lo;
                if len > 0 && crate::watch::has_demand_in(title, len) {
                    crate::watch::pull_demand_range(title, len);
                }
            }
        }
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            let all_notes: Vec<Mutex<Option<land::Notes>>> = (0..jobs.len()).map(|_| Mutex::new(None)).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                let mut addressed: Vec<(usize, usize, usize)> = Vec::new();
                let mut my_put = 0u64;
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    addressed.clear();
                    addressed.extend(run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)));
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    my_put += unsafe { run[0].0.land_card(&addressed, after, &mut notes) };
                }
                if my_put != 0 {
                    put.fetch_add(my_put, Ordering::Relaxed);
                }
                *all_notes[j].lock().unwrap_or_else(|e| e.into_inner()) = Some(notes);
                land::spent(land::stat::CARD_ALL, working);
            });
            let batch_notes: Vec<land::Notes> = all_notes
                .into_iter()
                .filter_map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect();
            land::Notes::flush_batch(batch_notes);
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (shadow, lo, hi, at) in &pieces {
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if ahead > 0 && let Some(f) = fetch.as_mut() {
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `behind` (or direct-queue `after`) are of no use to any
        // later merge; keep copy-queue pruning conservative at `behind` so
        // queued flights still in `line.line` retain their `sent` notes until
        // they land.
        let pruned = if copy_queue.is_some() { behind } else { after };
        crate::shadow::relay_fetched(pruned);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    pub(super) fn relay_land(&self, mut items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        type SmallBack = (ID3D12Resource, usize, [usize; 3]);
        let mut deferred_backs: Vec<(usize, Vec<crate::texback::Back>, Vec<SmallBack>)> = Vec::new();
        // Ranges written to title memory outside `relay_card_back` in this wave
        // (non-carded `hand_back`, `tex_backs`/`small_backs`, and `Late::Write`):
        // invalidated in `fetch.had` so no future flight skips a carded piece
        // whose title bytes were overwritten after an earlier fetch.
        let mut post_card_writes: Vec<(usize, usize)> = Vec::new();
        for item in &items {
            if let &Late::Write(at, _, bytes) = item
                && bytes > 0
            {
                post_card_writes.push((at, at.saturating_add(bytes)));
            }
        }
        {
            let has_flights = items.iter().any(|l| matches!(l, Late::Run(_)));
            if has_flights {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let flight_count = items.iter().filter(|l| matches!(l, Late::Run(_))).count();
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|l| match l {
                            Late::Run(flight) => Some(flight.as_ref()),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flight_count,
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                // All flights in `items` have already finished on the Direct queue.
                // Extract completed descriptor tables, card plans, and host pools
                // up front so they recycle inside `relay_card_back`'s `meanwhile()`
                // (overlapped with PCIe Copy-Queue DMA, freeing dynamic slots and
                // pools 10-15 ms earlier instead of stalling title fence wakeups).
                let mut plans: Vec<(CardPlan, u64)> = Vec::new();
                let mut pending_tables: Vec<(usize, u32, u32)> = Vec::new();
                let mut pending_compare_lists: Vec<Prelude> = Vec::new();
                let mut pending_upload_held: Vec<AsyncUploadHeld> = Vec::new();
                let mut pending_owns: Vec<card_steps::Taken> = Vec::new();
                for item in &mut items {
                    if let Late::Run(flight) = item {
                        if let Some(card) = flight.card.take() {
                            plans.push((card, flight.fence));
                        }
                        if let Some(compare_list) = flight.compare_list.take() {
                            pending_compare_lists.push(compare_list);
                        }
                        if let Some(upload_held) = flight.upload_held.take() {
                            pending_upload_held.push(upload_held);
                        }
                        if let Some(own) = flight.own.take() {
                            pending_owns.push(own);
                        }
                        for detached in &mut flight.lists {
                            detached.take_tables(&mut pending_tables);
                        }
                    }
                }
                let flights: Vec<(usize, &Flight)> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, l)| match l {
                        Late::Run(flight) => Some((idx, flight.as_ref())),
                        _ => None,
                    })
                    .collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                // Base title ranges written outside `relay_card_back` (`Late::Write`
                // and non-carded shadow writes). Carded shadows are intersected
                // against `actual_card_ranges` (only pieces actually modified by
                // shaders, not whole 182 MB declared heaps) inside `meanwhile()` so
                // disjoint texture/small readbacks overlap the Copy-Queue DMA wait.
                let mut base_blocked: Vec<(usize, usize)> = post_card_writes.clone();
                for &(_, flight) in &flights {
                    for (shadow, ranges) in &flight.back {
                        if !shadow.carded() {
                            base_blocked.extend_from_slice(ranges);
                            post_card_writes.extend_from_slice(ranges);
                            match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                                Some((_, all)) => all.extend_from_slice(ranges),
                                None => back.push((shadow.clone(), ranges.clone())),
                            }
                        }
                    }
                }
                if !base_blocked.is_empty() {
                    let raw = std::mem::take(&mut base_blocked);
                    join_ranges(&mut base_blocked, raw);
                }
                let mut pending_backs: Vec<(usize, Vec<crate::texback::Back>, Vec<SmallBack>)> = Vec::new();
                for &(item_idx, flight) in &flights {
                    for &i in &flight.order {
                        // Lock one list at a time: a submission may name a list twice.
                        let mut d = flight.lists[i].host().deferred();
                        let tex_list: Vec<crate::texback::Back> = std::mem::take(&mut d.texture_backs);
                        let small_list: Vec<SmallBack> = std::mem::take(&mut d.backs);
                        for tb in &tex_list {
                            let (a, b) = tb.range();
                            if a < b {
                                post_card_writes.push((a, b));
                            }
                        }
                        for sb in &small_list {
                            let (at, end) = small_back_range(sb.1, sb.2);
                            if at < end {
                                post_card_writes.push((at, end));
                            }
                        }
                        if !tex_list.is_empty() || !small_list.is_empty() {
                            pending_backs.push((item_idx, tex_list, small_list));
                        }
                    }
                }
                let mut release_pending_pools = || {
                    if !pending_tables.is_empty() {
                        let mut tables = std::mem::take(&mut pending_tables);
                        crate::list::coalesce_dynamic_ranges(&mut tables);
                        for (heap, first, n) in tables {
                            crate::descriptor::release_dynamic(heap, first, n);
                        }
                    }
                    for compare_list in std::mem::take(&mut pending_compare_lists) {
                        return_async_compare_list(compare_list);
                    }
                    for upload_held in std::mem::take(&mut pending_upload_held) {
                        return_async_upload(upload_held);
                    }
                    for own in std::mem::take(&mut pending_owns) {
                        own.landed();
                    }
                };
                let mut pending_slot = (!pending_backs.is_empty()).then_some(pending_backs);
                let mut dispatch_backs = |actual_card_ranges: &[(usize, usize)]| {
                    let Some(pending) = pending_slot.take() else {
                        return;
                    };
                    let (tex_backs, small_backs, deferred) = partition_hoisted_backs(
                        pending,
                        &base_blocked,
                        actual_card_ranges,
                        crate::texback::Back::range,
                        |sb| small_back_range(sb.1, sb.2),
                    );
                    deferred_backs = deferred;
                    if !tex_backs.is_empty() || !small_backs.is_empty() {
                        let rb_t = std::time::Instant::now();
                        if !tex_backs.is_empty() {
                            let refs: Vec<&crate::texback::Back> = tex_backs.iter().collect();
                            crate::texback::land_batch(&refs);
                        }
                        if !small_backs.is_empty() {
                            read_backs_small(&small_backs);
                        }
                        crate::land::spent(crate::land::stat::READ_BACKS, rb_t);
                    }
                };
                let mut hand_back = relay_hand_back(&back);
                self.relay_card_back(plans, fetch, &mut |actual_card_ranges| {
                    // Release coalesced dynamic descriptor slots and host pools
                    // FIRST while Copy-Queue DMA runs on GPU, immediately
                    // unblocking `victory-list` workers and `dynamic_tight()`.
                    release_pending_pools();
                    if crate::land::on() {
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                    dispatch_backs(actual_card_ranges);
                });
                hand_back.merge();
                // If `relay_card_back` had no card pieces to fetch, `meanwhile`
                // did not run: release pending pools and land readbacks now
                // before any title notification.
                release_pending_pools();
                dispatch_backs(&[]);
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for &(_, flight) in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        if !post_card_writes.is_empty()
            && let Some(f) = fetch.as_mut()
            && !f.had.is_empty()
        {
            let mut joined = Vec::new();
            join_ranges(&mut joined, post_card_writes);
            f.had.invalidate_ranges(&joined);
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        let mut def_cursor = 0usize;
        let mut iter = items.into_iter().enumerate().peekable();
        while let Some((item_idx, item)) = iter.next() {
            telling = match item {
                Late::Run(flight) => {
                    // Batch consecutive flights before any title write/signal so
                    // any remaining overlapping readbacks still batch cleanly,
                    // flushing whenever a later flight's `def_tex` overlaps an
                    // earlier flight's `def_small` to preserve `SB1 -> TB2` order.
                    let mut group = vec![(item_idx, flight)];
                    while matches!(iter.peek(), Some((_, Late::Run(_)))) {
                        if let Some((next_idx, Late::Run(next))) = iter.next() {
                            group.push((next_idx, next));
                        }
                    }
                    if def_cursor < deferred_backs.len() {
                        let mut tex_backs: Vec<crate::texback::Back> = Vec::new();
                        let mut small_backs: Vec<SmallBack> = Vec::new();
                        let mut small_ranges: Vec<(usize, usize)> = Vec::new();
                        let flush_batch = |tex: &mut Vec<crate::texback::Back>,
                                           small: &mut Vec<SmallBack>,
                                           ranges: &mut Vec<(usize, usize)>| {
                            if !tex.is_empty() {
                                let refs: Vec<&crate::texback::Back> = tex.iter().collect();
                                crate::texback::land_batch(&refs);
                                tex.clear();
                            }
                            if !small.is_empty() {
                                read_backs_small(small);
                                small.clear();
                            }
                            ranges.clear();
                        };
                        for &(idx, _) in &group {
                            while def_cursor < deferred_backs.len() && deferred_backs[def_cursor].0 < idx {
                                def_cursor += 1;
                            }
                            while def_cursor < deferred_backs.len() && deferred_backs[def_cursor].0 == idx {
                                let entry = &mut deferred_backs[def_cursor];
                                if !small_ranges.is_empty()
                                    && entry.1.iter().any(|tb| {
                                        let (a, b) = tb.range();
                                        touches(&small_ranges, a, b)
                                    })
                                {
                                    flush_batch(&mut tex_backs, &mut small_backs, &mut small_ranges);
                                }
                                tex_backs.append(&mut entry.1);
                                for sb in &entry.2 {
                                    let (at, end) = small_back_range(sb.1, sb.2);
                                    join_ranges(&mut small_ranges, [(at, end)]);
                                }
                                small_backs.append(&mut entry.2);
                                def_cursor += 1;
                            }
                        }
                        flush_batch(&mut tex_backs, &mut small_backs, &mut small_ranges);
                    }
                    for (_, flight) in group {
                        last = flight.number;
                        landed.push((flight.lists, flight.order));
                    }
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    if bytes > 0 && crate::watch::has_demand_in(at, bytes) {
                        crate::watch::pull_demand_range(at, bytes);
                    }
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            if !LATE_HELPER_UP.load(Ordering::Acquire) {
                bury(last);
            }
        }
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                writers_cached,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            *writers_cached = None;
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    pub(super) fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = guard.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] & 1 == 0 {
                    continue;
                }
                if r.compared {
                    // Non-relay `mode == 1` compare does not update `before`, so
                    // mark differing pieces pending re-hash before their next compare.
                    r.shadow.mark_pending_rehash_piece(r.span.first + p);
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer_local(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let mut p = 0;
                    while p < pieces.len() {
                        let (i, lo, mut hi, at) = pieces[p];
                        let shadow = &plan.ranges[i].shadow;
                        let mut q = p + 1;
                        while q < pieces.len()
                            && std::sync::Arc::ptr_eq(shadow, &plan.ranges[pieces[q].0].shadow)
                            && pieces[q].1 == hi
                            && pieces[q].3 == at + (hi - lo) as u64
                        {
                            hi = pieces[q].2;
                            q += 1;
                        }
                        list.CopyBufferRegion(fetched, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                        p = q;
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let (fetched_buf, fetched_data) = (fetched.clone(), *data);
            drop(guard);
            if crate::watch::title_memory_demand_active() {
                for &(i, lo, hi, _) in &pieces {
                    let title = plan.ranges[i].shadow.span().0 as usize + lo;
                    let len = hi - lo;
                    if len > 0 && crate::watch::has_demand_in(title, len) {
                        crate::watch::pull_demand_range(title, len);
                    }
                }
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = fetched_data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((fetched_data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    written[i] += merged;
                }
            }
            drop(fetched_buf);
        }
        for (_, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `VICTORY_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], &[], false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    pub(super) fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, writers_cached, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = *submitted;
            let prev_len = items.len();
            items.push(Late::Run(Box::new(Flight {
                number: sent.number,
                fence: *target,
                compare_fence: sent.compare_fence,
                compare_list: sent.compare_list,
                upload_held: sent.upload_held,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                has_small_backs: sent.has_small_backs,
            })));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            card_steps::append_cached_writers(writers_cached, &items[prev_len..]);
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // When `victory-late-wait` is running alongside the relay, let it
        // recycle `line.landed` off the critical `victory-submit` thread
        // (`relay_land` pokes `LINE_MOVED` on every landing wave).
        if !LATE_HELPER_UP.load(Ordering::Acquire) || !relay() {
            land();
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    pub(super) fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, writers_cached, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            let prev_len = items.len();
            items.push(Late::Run(Box::new(Flight {
                number,
                fence: *target,
                compare_fence: sent.compare_fence,
                compare_list: sent.compare_list,
                upload_held: sent.upload_held,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                has_small_backs: sent.has_small_backs,
            })));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            card_steps::append_cached_writers(writers_cached, &items[prev_len..]);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    pub(super) fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                line.writers_cached = None;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            let _ = self.wait_fence_event(self.event, |elapsed| {
                                tracing::warn!(
                                    elapsed_ms = elapsed.as_millis() as u64,
                                    flights,
                                    "settle fence wait stalled; GPU may have hung"
                                );
                            });
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f.as_ref()),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            let mut settle_tables: Vec<(usize, u32, u32)> = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(compare_list) = flight.compare_list {
                            return_async_compare_list(compare_list);
                        }
                        if let Some(upload_held) = flight.upload_held {
                            return_async_upload(upload_held);
                        }
                        for detached in &mut flight.lists {
                            detached.take_tables(&mut settle_tables);
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => {
                        if bytes > 0 && crate::watch::has_demand_in(at, bytes) {
                            crate::watch::pull_demand_range(at, bytes);
                        }
                        what.write(at as *mut u8, bytes);
                    }
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if !settle_tables.is_empty() {
                crate::list::coalesce_dynamic_ranges(&mut settle_tables);
                for (heap, first, n) in settle_tables {
                    crate::descriptor::release_dynamic(heap, first, n);
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    pub(super) fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    pub(super) fn submit<'a>(&'a self, runs: &[&HostList], parts: &[usize], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let was_working = working(true);
        submitting(1, runs.len());
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // Start background descriptor heap sync AND background write-watch
        // `ask_once` ahead of `card_steps` when submitting asynchronously so
        // both overlap the 5–8 ms of `card_steps` preparation (re-synced /
        // re-asked below only if a flight settle/wait occurs).
        let mut heaps_synced = late.then(crate::descriptor::begin_sync_heaps);
        let mut pre_ask_ranges: Option<std::sync::Arc<Vec<(usize, usize)>>> = None;
        let mut pre_stale_spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        let mut pre_stale_places: ByCopy<Option<usize>> = ByCopy::default();
        let mut pre_front: Option<PreFront> = None;
        let mut asked_once = if late && crate::watch::once() {
            #[cfg(feature = "diagnostics")]
            let collect_t = std::time::Instant::now();
            let may_behind = flying();
            let do_front = refresh_front();
            let do_tex = do_front && wide_textures();
            struct ScanShadow {
                shadow: std::sync::Arc<crate::shadow::Shadow>,
                ask_from: usize,
                ask_to: usize,
                front_from: usize,
                front_to: usize,
                write_part: u32,
                asked_ahead: bool,
                pending: bool,
            }
            let mut at_idx: ByCopy<usize> = ByCopy::default();
            let mut entries: Vec<ScanShadow> = Vec::new();
            let mut pre_textures: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
            let mut part = 1u32;
            let mut last_key = 0usize;
            let mut last_i = usize::MAX;
            for (n, list) in runs.iter().enumerate() {
                if do_front && parts.contains(&n) {
                    part += 1;
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, address, len) => {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            let end = *address + *len;
                            let idx = if key == last_key && last_i != usize::MAX {
                                last_i
                            } else {
                                let idx = *at_idx.entry(key).or_insert_with(|| {
                                    entries.push(ScanShadow {
                                        shadow: shadow.clone(),
                                        ask_from: usize::MAX,
                                        ask_to: 0,
                                        front_from: usize::MAX,
                                        front_to: 0,
                                        write_part: 0,
                                        asked_ahead: shadow.asked_ahead(),
                                        pending: may_behind && shadow.writes_pending(),
                                    });
                                    entries.len() - 1
                                });
                                last_key = key;
                                last_i = idx;
                                idx
                            };
                            let e = &mut entries[idx];
                            e.ask_from = e.ask_from.min(*address);
                            e.ask_to = e.ask_to.max(end);
                            if do_front && e.write_part != part {
                                e.front_from = e.front_from.min(*address);
                                e.front_to = e.front_to.max(end);
                            }
                        }
                        Step::GpuWrite(shadow, ..) if do_front => {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            let idx = if key == last_key && last_i != usize::MAX {
                                last_i
                            } else {
                                let idx = *at_idx.entry(key).or_insert_with(|| {
                                    entries.push(ScanShadow {
                                        shadow: shadow.clone(),
                                        ask_from: usize::MAX,
                                        ask_to: 0,
                                        front_from: usize::MAX,
                                        front_to: 0,
                                        write_part: 0,
                                        asked_ahead: false,
                                        pending: false,
                                    });
                                    entries.len() - 1
                                });
                                last_key = key;
                                last_i = idx;
                                idx
                            };
                            entries[idx].write_part = part;
                        }
                        Step::Texture(staging) if do_tex => {
                            pre_textures.push(staging.clone());
                        }
                        _ => {}
                    }
                }
            }
            let mut ranges_vec: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
            let mut front_spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> =
                if do_front { Vec::with_capacity(entries.len()) } else { Vec::new() };
            for e in entries {
                if e.ask_from < e.ask_to {
                    if e.asked_ahead {
                        ranges_vec.push((e.ask_from, e.ask_to));
                    }
                    if e.pending {
                        let ptr = std::sync::Arc::as_ptr(&e.shadow) as usize;
                        pre_stale_places.insert(ptr, Some(pre_stale_spans.len()));
                        pre_stale_spans.push((e.shadow.clone(), e.ask_from, e.ask_to));
                    }
                }
                if do_front && e.front_from < e.front_to {
                    front_spans.push((e.shadow, e.front_from, e.front_to));
                }
            }
            if do_front {
                pre_front = Some(PreFront {
                    spans: front_spans,
                    textures: pre_textures,
                });
            }
            let ranges = std::sync::Arc::new(ranges_vec);
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(collect_t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let handle = crate::watch::begin_ask_once(std::sync::Arc::clone(&ranges));
            pre_ask_ranges = Some(ranges);
            Some(handle)
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let card_res = if late { self.card_steps(runs) } else { card_steps::CardSteps::Refused };
        let (own, card_clear) = match card_res {
            card_steps::CardSteps::Taken(t) => (Some(*t), false),
            card_steps::CardSteps::Clear => (None, true),
            card_steps::CardSteps::Refused => (None, false),
        };
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        let mut resync_heaps = !late;
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if card_clear {
            // `card_steps` already proved no step is blocked by `line.written`
            // and no cross-copy refresh collides: only check pending GPU refreshes.
            if gpu_refresh_busy(runs, None) {
                relay_wait(WHY_READ, |_| !gpu_refresh_busy(runs, None));
                resync_heaps = true;
            }
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&line.written, &card_steps::flight_writers(line), runs)
                        && !gpu_refresh_busy(runs, None)
                });
            } else {
                self.settle(&mut submitted, why);
            }
            resync_heaps = true;
        } else if own.is_some() && gpu_refresh_busy(runs, own.as_ref()) {
            relay_wait(WHY_READ, |_| !gpu_refresh_busy(runs, own.as_ref()));
            resync_heaps = true;
        }
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. If a settle/wait
        // landed flights above, re-sync so any landed writes to heaps are seen.
        if resync_heaps {
            drop(heaps_synced.take());
            heaps_synced = Some(crate::descriptor::begin_sync_heaps());
        }
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        let settled_before_prep = resync_heaps;
        // Trigger the once-per-second background sweep without draining the GPU
        // pipeline: every resource let go by `sweep()` retires through
        // `crate::host::retire()` (waiting for all in-flight submissions +
        // `bury_lag`) or is already post-fence, so `victory-submit` never needs
        // a 1.5 s synchronous `settle()` stall.
        trigger_sweep();
        let behind = late && flying();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::default();
        batch.set_own_covered(own.as_ref());
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): overlapped with `card_steps` when `late`, else
        // collected and asked here.
        if crate::watch::once() {
            let (ranges_arc, stale_spans) = if let Some(ranges) = pre_ask_ranges.take() {
                if let Some(handle) = asked_once.take() {
                    handle.finish();
                }
                if settled_before_prep {
                    crate::watch::ask_once(&ranges);
                }
                // Fold `own.list`'s refreshes (prepended after the pre-scan) into `pre_stale_spans`.
                if behind
                    && let Some(own_taken) = &own
                {
                    for step in &own_taken.list().deferred().copies {
                        if let Step::Refresh(shadow, address, len) = step {
                            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                            let end = *address + *len;
                            let place = pre_stale_places.entry(ptr).or_insert_with(|| {
                                shadow.writes_pending().then(|| {
                                    pre_stale_spans.push((shadow.clone(), *address, end));
                                    pre_stale_spans.len() - 1
                                })
                            });
                            if let Some(idx) = *place {
                                let s = &mut pre_stale_spans[idx];
                                (s.1, s.2) = (s.1.min(*address), s.2.max(end));
                            }
                        }
                    }
                }
                (ranges, if behind { pre_stale_spans } else { Vec::new() })
            } else {
                let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
                let mut stale_spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                let mut stale_places: ByCopy<Option<usize>> = ByCopy::default();
                for list in runs {
                    let own_bits = own.as_ref().and_then(|o| o.bits_for(list));
                    for (i, step) in list.deferred().copies.iter().enumerate() {
                        if let Step::Refresh(shadow, address, len) = step {
                            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                            let end = *address + *len;
                            if !card_steps::Taken::bit_set(own_bits, i) && shadow.asked_ahead() {
                                let span = spans.entry(ptr).or_insert((*address, end));
                                *span = (span.0.min(*address), span.1.max(end));
                            }
                            if behind {
                                let place = stale_places.entry(ptr).or_insert_with(|| {
                                    shadow.writes_pending().then(|| {
                                        stale_spans.push((shadow.clone(), *address, end));
                                        stale_spans.len() - 1
                                    })
                                });
                                if let Some(idx) = *place {
                                    let s = &mut stale_spans[idx];
                                    (s.1, s.2) = (s.1.min(*address), s.2.max(end));
                                }
                            }
                        }
                    }
                }
                let ranges = std::sync::Arc::new(spans.into_values().collect::<Vec<_>>());
                #[cfg(feature = "diagnostics")]
                SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                crate::watch::ask_once(&ranges);
                (ranges, stale_spans)
            };
            #[cfg(feature = "diagnostics")]
            split.part(0);
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            let stale = if behind { stale_under_flights_spans(stale_spans) } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges_arc);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        drop(asked_once);
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        if refresh_front() {
            if let Some(pre) = pre_front.take()
                && !own.as_ref().is_some_and(card_steps::Taken::affects_front)
            {
                batch.refresh_front_precollected(pre, own.as_ref());
            } else {
                batch.refresh_front(runs, &parts, own.as_ref());
            }
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, own.as_ref());
        }
        // Stage C (`VICTORY_LAZY_LAND=1`): pre-pull any armed demand blocks
        // read or written by CPU-executed steps (`Copy`, `Fill`, `Placed`,
        // `Plane`, `Host`) BEFORE `run_deferred`, strictly outside `list.deferred`,
        // `CARD_WORK`, `QUEUE_ORDER`, and `shadow` locks. `Step::Refresh` is
        // deliberately skipped here because `Shadow::update` pulls only CPU-stale
        // pages (`shadow/ops.rs`).
        if crate::watch::title_memory_demand_active() {
            let mut to_pull: Vec<(usize, usize)> = Vec::new();
            for list in runs {
                let own_bits = own.as_ref().and_then(|o| o.bits_for(list));
                let d = list.deferred();
                for (i, step) in d.copies.iter().enumerate() {
                    if matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Refresh(..))
                        && card_steps::Taken::bit_set(own_bits, i)
                    {
                        continue;
                    }
                    match step {
                        &Step::Copy(dst, src, len) if len > 0 => {
                            if crate::watch::has_demand_in(src, len) {
                                to_pull.push((src, len));
                            }
                            if crate::watch::has_demand_in(dst, len) {
                                to_pull.push((dst, len));
                            }
                        }
                        &Step::Fill(_, src, len, _) if len > 0 => {
                            if crate::watch::has_demand_in(src, len) {
                                to_pull.push((src, len));
                            }
                        }
                        Step::Placed(p) if p.len > 0 => {
                            if crate::watch::has_demand_in(p.src, p.len) {
                                to_pull.push((p.src, p.len));
                            }
                            if crate::watch::has_demand_in(p.dst, p.len) {
                                to_pull.push((p.dst, p.len));
                            }
                        }
                        &Step::Plane((at, len), _) if len > 0 => {
                            if crate::watch::has_demand_in(at, len) {
                                to_pull.push((at, len));
                            }
                        }
                        &Step::Host(_, (from, to)) if from < to => {
                            let len = to - from;
                            if crate::watch::has_demand_in(from, len) {
                                to_pull.push((from, len));
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (at, len) in to_pull {
                if crate::watch::has_demand_in(at, len) {
                    crate::watch::pull_demand_range(at, len);
                }
            }
        }
        let mut prelude_jobs: PreludeJobList = Vec::new();
        for list in runs {
            let own_bits = own.as_ref().and_then(|o| o.bits_for(list));
            list.run_deferred(&mut batch, &air, own_bits);
            firsts.push(lists.len());
            if let Some(plan) = list.plan_prelude() {
                prelude_jobs.push((lists.len(), std::ptr::from_ref::<HostList>(*list) as usize, plan));
                lists.push(None);
            }
            lists.push(list.list.cast().ok());
        }
        // Record planned preludes asynchronously on `victory-prelude` so
        // `Reset`/`ResourceBarrier`/`Close` overlaps `batch.fill()`,
        // `batch.flush()`, `card_before()`, and `heaps_synced` without
        // contending on `each_under`.
        let mut prelude_async: Option<RecordingPreludes> = None;
        if !prelude_jobs.is_empty() {
            // SAFETY: `runs` stays borrowed for the rest of `submit`, each
            // prelude is joined before `ExecuteCommandLists` (and `Drop` waits
            // on early exit/panic), and nothing else touches `HostList::prelude`.
            match unsafe { begin_record_preludes(prelude_jobs) } {
                Ok(handle) => prelude_async = Some(handle),
                Err(done) => {
                    for (slot, cmd) in done {
                        lists[slot] = cmd.0;
                    }
                }
            }
        }
        batch.fill();
        batch.flush();
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        split.part(2);
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        crate::shadow::take_snapshots();
        #[cfg(feature = "diagnostics")]
        split.part(3);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        let declared = batch.take_declared();
        #[cfg(feature = "diagnostics")]
        let sync_cpu_t = std::time::Instant::now();
        let CardBefore {
            plan: card,
            async_check,
            upload_held,
            runs_wait_compare,
        } = self.card_before(&declared, own.as_ref(), flown);
        #[cfg(feature = "diagnostics")]
        if timing() {
            let cpu_ms = sync_cpu_t.elapsed().as_secs_f64() * 1e3;
            if card.is_some() {
                gpu_profile_add("card_before: cpu", cpu_ms);
            }
            if card.as_ref().is_some_and(|c| c.lists.iter().any(|(is_check, _)| !is_check)) {
                let gpu_t = std::time::Instant::now();
                *submitted += 1;
                // SAFETY: fence and event are ours under the submission lock.
                unsafe {
                    if self.queue.Signal(&self.fence, *submitted).is_ok()
                        && self.fence.SetEventOnCompletion(*submitted, self.event).is_ok()
                    {
                        let _ = self.wait_fence_event(self.event, |_| {});
                    }
                }
                gpu_profile_add("card_before: gpu", gpu_t.elapsed().as_secs_f64() * 1e3);
            }
            if let Some(c) = &card {
                gpu_profile_compare_ranges(&c.ranges);
            }
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        // A title list can leave a buffer promoted to COPY_DEST. Buffers
        // decay to COMMON between ExecuteCommandLists calls, so submit
        // the compare separately before signalling this submission's fence.
        // Keep it in the list array so the timing end markers follow it.
        let compare_at = card.as_ref().and_then(|c| c.check.clone()).map(|list| {
            let at = lists.len();
            lists.push(Some(list));
            at
        });
        #[cfg(feature = "diagnostics")]
        split.part(4);
        drop(heaps_synced);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        if let Some(handle) = prelude_async.take() {
            for (slot, cmd) in handle.finish() {
                lists[slot] = cmd.0;
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        if late {
            *submitted += 1;
            let (lists, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            if runs_wait_compare > 0
                && let Some(cmp) = async_compare_ref()
            {
                // SAFETY: free-threaded fence query and direct-queue wait before
                // title lists mutate any buffer still being compared on Compute.
                unsafe {
                    if cmp.fence.GetCompletedValue() < runs_wait_compare
                        && let Err(e) = self.queue.Wait(&cmp.fence, runs_wait_compare)
                    {
                        fail(format_args!("direct queue could not wait on async card compare ({e})"));
                    }
                }
            }
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                let mut from = 0;
                for to in cuts.into_iter().chain([lists.len()]) {
                    self.queue.ExecuteCommandLists(&lists[from..to]);
                    from = to;
                }
                if !compare.is_empty() {
                    self.queue.ExecuteCommandLists(compare);
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            awake::sent(&self.device);
            self.card_sent();
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            let mut compare_fence = 0u64;
            let mut compare_list = None;
            if let Some((check_cmd, check_prelude, compared_bufs)) = async_check
                && let Some(cmp) = async_compare_ref()
            {
                let mut st = cmp.state.lock().unwrap_or_else(|e| e.into_inner());
                let seq = st.sent + 1;
                // SAFETY: compute queue waits for this submission's direct-queue
                // fence before executing its closed compute compare list and
                // signalling `cmp.fence`.
                let ok = unsafe {
                    st.queue.Wait(&self.fence, *submitted).and_then(|()| {
                        st.queue.ExecuteCommandLists(&[Some(check_cmd)]);
                        st.queue.Signal(&cmp.fence, seq)
                    })
                };
                match ok {
                    Ok(()) => {
                        st.sent = seq;
                        for ptr in compared_bufs {
                            st.pending.insert(ptr, seq);
                        }
                        compare_fence = seq;
                        compare_list = Some(check_prelude);
                    }
                    Err(e) => {
                        fail(format_args!("async compute card compare could not be submitted ({e})"));
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let mut texture_back_ranges = Vec::new();
            let mut has_small_backs = false;
            let mut writes = Vec::new();
            for list in runs {
                let d = list.deferred();
                texture_back_ranges.extend(d.texture_backs.iter().map(crate::texback::Back::range));
                has_small_backs |= !d.backs.is_empty();
                writes.extend_from_slice(&d.writes);
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            if let Some(own) = &own {
                own.mark_submission(this_submission);
            }
            let sent = Sent {
                number: this_submission,
                card,
                compare_fence,
                compare_list,
                upload_held,
                back: declared,
                own,
                texture_back_ranges,
                has_small_backs,
                writes,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        let (lists, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .enumerate()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|((i, &a), &b)| &lists[if i == 0 { 0 } else { a }..b])
                .collect()
        } else {
            vec![lists]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [lists];
        #[cfg(feature = "diagnostics")]
        let timing_freq = if timing() {
            // SAFETY: a plain query.
            unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1)
        } else {
            1
        };
        #[cfg(feature = "diagnostics")]
        let separate_compare = timing() && !compare.is_empty();
        #[cfg(not(feature = "diagnostics"))]
        let separate_compare = false;
        submitting(2, runs.len());
        if runs_wait_compare > 0
            && let Some(cmp) = async_compare_ref()
        {
            // SAFETY: free-threaded fence query and direct-queue wait before
            // synchronous title lists mutate any buffer still compared on Compute.
            unsafe {
                if cmp.fence.GetCompletedValue() < runs_wait_compare
                    && let Err(e) = self.queue.Wait(&cmp.fence, runs_wait_compare)
                {
                    fail(format_args!("direct queue could not wait on async card compare ({e})"));
                }
            }
        }
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                if !separate_compare && i + 1 == groups.len() && !compare.is_empty() {
                    self.queue.ExecuteCommandLists(compare);
                }
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                match waited {
                    Ok(()) => {
                        working(false);
                        let _ = self.wait_fence_event(self.event, |elapsed| {
                            let pipelines: std::collections::BTreeSet<String> = runs
                                .iter()
                                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                                .collect();
                            tracing::warn!(
                                elapsed_ms = elapsed.as_millis() as u64,
                                lists = runs.len(),
                                ?pipelines,
                                "synchronous submission fence wait stalled; GPU may have hung"
                            );
                        });
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() {
                let wall_ms = started.elapsed().as_secs_f64() * 1e3;
                let (stamped_ms, samples) = runs[i].timing_samples(timing_freq);
                gpu_profile_samples(wall_ms, stamped_ms, &samples);
                if started.elapsed() > std::time::Duration::from_millis(50) {
                    let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                    tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                    for (ms, op) in runs[i].slowest(timing_freq, 6) {
                        tracing::warn!("slow list command, {ms:.1} ms: {op}");
                    }
                }
            }
            let _ = (i, started);
        }
        #[cfg(feature = "diagnostics")]
        if separate_compare {
            *submitted += 1;
            let cmp_t = std::time::Instant::now();
            // SAFETY: closed compare list; fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(compare);
                self.card_sent();
                if self.queue.Signal(&self.fence, *submitted).is_ok()
                    && self.fence.SetEventOnCompletion(*submitted, self.event).is_ok()
                {
                    let _ = self.wait_fence_event(self.event, |_| {});
                }
            }
            gpu_profile_add("card_after: compare", cmp_t.elapsed().as_secs_f64() * 1e3);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        hand_back(&declared);
        if let Some(card) = card {
            self.card_done(card);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                if bytes > 0 && crate::watch::has_demand_in(at, bytes) {
                    crate::watch::pull_demand_range(at, bytes);
                }
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// Waits on `event` (armed via `SetEventOnCompletion`) in 2-second slices,
    /// polling `GetDeviceRemovedReason()` between slices so a Linux/vkd3d GPU
    /// hang (e.g. NVIDIA Xid 109) reports DRED/pipeline diagnostics immediately
    /// instead of sitting silently until the title's 30-second hang watchdog
    /// terminates the process. Invokes `on_stall` once if waiting exceeds 8 s.
    /// Returns `true` if the host device was removed.
    pub(super) fn wait_fence_event(&self, event: HANDLE, mut on_stall: impl FnMut(std::time::Duration)) -> bool {
        const SLICE_MS: u32 = 2_000;
        const WAIT_TIMEOUT: u32 = 0x0000_0102;
        let started = std::time::Instant::now();
        let mut warned = false;
        loop {
            // SAFETY: `event` is a valid event handle owned by the caller.
            let rc = unsafe { WaitForSingleObject(event, SLICE_MS) }.0;
            if rc != WAIT_TIMEOUT {
                // SAFETY: a plain query.
                return unsafe { self.device.GetDeviceRemovedReason() }.is_err();
            }
            // SAFETY: a plain query.
            if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                return true;
            }
            let elapsed = started.elapsed();
            if !warned && elapsed >= std::time::Duration::from_secs(8) {
                warned = true;
                on_stall(elapsed);
            }
        }
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    pub(super) fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct GpuProfile {
    frames: u64,
    lists: u64,
    list_wall_ms: f64,
    list_stamped_ms: f64,
    ops: std::collections::HashMap<String, (f64, u64)>,
    /// Per shadow buffer `(start, len)`: `(pieces_compared, compare_calls)`.
    compare_buffers: std::collections::HashMap<(u64, u64), (u64, u64)>,
}

#[cfg(feature = "diagnostics")]
fn gpu_profile_compare_ranges(ranges: &[CardRange]) {
    let mut guard = GPU_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    let prof = guard.get_or_insert_with(Default::default);
    for r in ranges.iter().filter(|r| r.compared) {
        let key = r.shadow.span();
        let e = prof.compare_buffers.entry(key).or_default();
        e.0 += u64::from(r.span.pieces);
        e.1 += 1;
    }
}

#[cfg(feature = "diagnostics")]
static GPU_PROFILE: Mutex<Option<GpuProfile>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn normalize_gpu_op(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("dispatch ") {
        let mut parts = rest.splitn(2, ' ');
        let _dims = parts.next();
        let name = parts.next().unwrap_or(rest);
        return format!("dispatch {name}");
    }
    if let Some(rest) = raw.strip_prefix("mesh ") {
        let mut parts = rest.splitn(2, ' ');
        let _dims = parts.next();
        let name = parts.next().unwrap_or(rest);
        return format!("mesh {name}");
    }
    if let Some(rest) = raw.strip_prefix("draw ") {
        let mut parts = rest.splitn(2, ' ');
        let _dims = parts.next();
        let name = parts.next().unwrap_or(rest);
        return format!("draw {name}");
    }
    if let Some(rest) = raw.strip_prefix("indexed ") {
        let mut parts = rest.splitn(2, ' ');
        let _dims = parts.next();
        let name = parts.next().unwrap_or(rest);
        return format!("indexed {name}");
    }
    if let Some(rest) = raw.strip_prefix("indirect kind ") {
        // "indirect kind <k> max <m> at <addr> <pipeline>"
        let tokens: Vec<&str> = rest.splitn(6, ' ').collect();
        if tokens.len() == 6 {
            return format!("indirect(k{}) {}", tokens[0], tokens[5]);
        }
        return "indirect".into();
    }
    if raw.contains("VICTORY_CARD_STEPS") {
        return "card_steps".into();
    }
    if raw.starts_with("hwrt ") || raw.starts_with("indirect clamp") {
        return raw.to_owned();
    }
    if raw.starts_with("copy resource") {
        return "copy_resource".into();
    }
    if raw.starts_with("alias copy") {
        return "alias_copy".into();
    }
    if raw.starts_with("resolve ") {
        return "resolve".into();
    }
    if raw.starts_with("copy ") {
        return "copy_texture_region".into();
    }
    raw.chars().take(64).collect()
}

#[cfg(feature = "diagnostics")]
fn gpu_profile_add(key: &str, ms: f64) {
    let mut guard = GPU_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    let prof = guard.get_or_insert_with(Default::default);
    let entry = prof.ops.entry(key.to_owned()).or_default();
    entry.0 += ms;
    entry.1 += 1;
}

#[cfg(feature = "diagnostics")]
fn gpu_profile_samples(wall_ms: f64, stamped_ms: f64, samples: &[(f64, String)]) {
    let mut guard = GPU_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    let prof = guard.get_or_insert_with(Default::default);
    prof.lists += 1;
    prof.list_wall_ms += wall_ms;
    prof.list_stamped_ms += stamped_ms;
    for (ms, raw) in samples {
        let key = normalize_gpu_op(raw);
        let entry = prof.ops.entry(key).or_default();
        entry.0 += *ms;
        entry.1 += 1;
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn gpu_profile_frame() {
    if !timing() {
        return;
    }
    let mut guard = GPU_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).frames += 1;
}

#[cfg(feature = "diagnostics")]
pub(super) fn log_gpu_profile() {
    if !timing() {
        return;
    }
    let Some(prof) = GPU_PROFILE.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    if prof.frames == 0 {
        return;
    }
    let f = prof.frames as f64;
    let mut cats: std::collections::BTreeMap<&'static str, f64> = std::collections::BTreeMap::new();
    let mut entries: Vec<(String, f64, u64)> = prof
        .ops
        .into_iter()
        .map(|(k, (ms, n))| {
            let cat = if k.starts_with("dispatch ") {
                "dispatch"
            } else if k.starts_with("mesh ") {
                "mesh"
            } else if k.starts_with("draw ") || k.starts_with("indexed ") {
                "draw"
            } else if k.starts_with("indirect(") {
                "indirect_exec"
            } else if k.starts_with("indirect clamp") {
                "indirect_clamp"
            } else if k.starts_with("hwrt ") {
                "hwrt"
            } else if k.starts_with("card_before") {
                "card_before"
            } else if k.starts_with("card_after") {
                "card_after"
            } else if k == "card_steps" {
                "card_steps"
            } else {
                "copies_other"
            };
            *cats.entry(cat).or_default() += ms / f;
            (k, ms / f, n)
        })
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cat_str: Vec<String> = cats.into_iter().map(|(c, ms)| format!("{c}={ms:.2}ms")).collect();
    tracing::info!(
        "GPU_PROFILE ({} frames, {:.1} lists/f): list_wall={:.2}ms stamped={:.2}ms | {}",
        prof.frames,
        prof.lists as f64 / f,
        prof.list_wall_ms / f,
        prof.list_stamped_ms / f,
        cat_str.join(", "),
    );
    for (rank, (name, ms, n)) in entries.into_iter().take(35).enumerate() {
        let calls = n as f64 / f;
        let avg_us = if n > 0 { ms * f * 1e3 / n as f64 } else { 0.0 };
        tracing::info!("GPU_TOP #{:02}: {:6.2} ms/f ({:6.1} calls/f, {:7.1} us/call) {}", rank + 1, ms, calls, avg_us, name);
    }
    let mut cmp_bufs: Vec<((u64, u64), (u64, u64))> = prof.compare_buffers.into_iter().collect();
    cmp_bufs.sort_by_key(|(_, (pieces, _))| std::cmp::Reverse(*pieces));
    for (rank, ((start, len), (pieces, calls))) in cmp_bufs.into_iter().take(10).enumerate() {
        let pieces_f = pieces as f64 / f;
        let mb_f = pieces_f * 65536.0 / 1e6;
        tracing::info!(
            "GPU_CMP #{:02}: {:7.1} pieces/f ({:6.1} MB/f, {:5.1} calls/f) buf={:#x} size={:.1}MB",
            rank + 1,
            pieces_f,
            mb_f,
            calls as f64 / f,
            start,
            len as f64 / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_flight(fence: u64, texture_back_ranges: Vec<(usize, usize)>, has_small_backs: bool) -> Late {
        Late::Run(Box::new(Flight {
            number: fence,
            fence,
            compare_fence: 0,
            compare_list: None,
            upload_held: None,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            texture_back_ranges,
            has_small_backs,
        }))
    }

    #[test]
    fn scan_relay_ahead_stops_at_writes_readbacks_and_incomplete_fences() {
        let items = vec![
            dummy_flight(10, Vec::new(), false),
            Late::Signal(0x1000, 1),
            dummy_flight(11, Vec::new(), false),
            Late::Write(0x2000, crate::queue::Written::Value(7), 8),
            dummy_flight(12, Vec::new(), false),
        ];
        // Stops before incomplete fence 11.
        assert_eq!(scan_relay_ahead(&items, 10, 5), (10, 5));
        // Stops before `Late::Write` even when fence 12 is already completed.
        assert_eq!(scan_relay_ahead(&items, 12, 5), (11, 5));
        assert_eq!(scan_relay_ahead(&items, u64::MAX, 5), (11, 5));

        // Stops right after a flight carrying texture_backs or small_backs so
        // no later flight skips past that flight's post-card readback writes.
        let with_tex = vec![
            dummy_flight(20, vec![(0x3000, 0x4000)], false),
            dummy_flight(21, Vec::new(), false),
        ];
        assert_eq!(scan_relay_ahead(&with_tex, 25, 9), (20, 9));

        let with_small = vec![
            dummy_flight(30, Vec::new(), true),
            dummy_flight(31, Vec::new(), false),
        ];
        assert_eq!(scan_relay_ahead(&with_small, 35, 9), (30, 9));
    }

    #[test]
    fn small_back_range_computes_exact_strided_span() {
        assert_eq!(small_back_range(0x1000, [0, 4, 256]), (0x1000, 0x1000));
        assert_eq!(small_back_range(0x1000, [64, 0, 256]), (0x1000, 0x1000));
        assert_eq!(small_back_range(0x1000, [64, 1, 256]), (0x1000, 0x1040));
        assert_eq!(small_back_range(0x1000, [64, 4, 256]), (0x1000, 0x1340));
    }

    #[test]
    fn async_compare_and_upload_thresholds_keep_tiny_work_on_direct_queue() {
        assert!(!should_async_compare(0));
        assert!(!should_async_compare(1));
        assert!(!should_async_compare(ASYNC_COMPARE_MIN_PIECES - 1));
        assert!(should_async_compare(ASYNC_COMPARE_MIN_PIECES));
        assert!(should_async_compare(2048));

        assert!(!should_async_upload(0));
        assert!(!should_async_upload(ASYNC_UPLOAD_MIN_BYTES - 1));
        assert!(should_async_upload(ASYNC_UPLOAD_MIN_BYTES));
        assert!(should_async_upload(16 << 20));
    }

    #[test]
    fn partition_hoisted_backs_respects_actual_card_writes_and_ordering() {
        // Pending per-list `(item_idx, tex_backs, small_backs)` where each item
        // carries `(id, range)`.
        let pending = vec![
            // Disjoint from `actual_card_ranges` (even if inside a huge heap) -> hoisted.
            (0, vec![(1, (0x50_0000, 0x54_0000))], vec![(2, (0x60_0000, 0x60_1000))]),
            // `TB3` overlaps `SB2` -> must defer (`SB2 -> TB3`) and block later overlapping `SB4`.
            (1, vec![(3, (0x60_0000, 0x60_2000))], vec![(4, (0x60_1800, 0x60_2000))]),
            // `TB5` overlaps an actual changed card piece `[0x10_0000, 0x11_0000)` -> must defer.
            // `TB6` overlaps `TB5` transitively -> must also defer.
            (2, vec![(5, (0x10_8000, 0x12_0000)), (6, (0x11_8000, 0x13_0000))], vec![]),
            // `SB7` overlaps `base_blocked` (`Late::Write` at `[0x80_0000, 0x80_0008)`) -> must defer.
            (3, vec![], vec![(7, (0x80_0000, 0x80_0100))]),
        ];
        let base_blocked = [(0x80_0000, 0x80_0008)];
        let actual_card = [(0x10_0000, 0x11_0000)];
        let (h_tex, h_small, deferred) =
            partition_hoisted_backs(pending, &base_blocked, &actual_card, |&(_, r)| r, |&(_, r)| r);
        assert_eq!(h_tex, vec![(1, (0x50_0000, 0x54_0000))]);
        assert_eq!(h_small, vec![(2, (0x60_0000, 0x60_1000))]);
        assert_eq!(deferred.len(), 3);
        assert_eq!(deferred[0], (1, vec![(3, (0x60_0000, 0x60_2000))], vec![(4, (0x60_1800, 0x60_2000))]));
        assert_eq!(deferred[1], (2, vec![(5, (0x10_8000, 0x12_0000)), (6, (0x11_8000, 0x13_0000))], vec![]));
        assert_eq!(deferred[2], (3, vec![], vec![(7, (0x80_0000, 0x80_0100))]));
    }
}
