//! Frame-time statistics, hitch tracking, hardware identity, memory/system
//! telemetry parsing, and multi-factor bottleneck classification for the
//! in-game performance overlay.

use std::collections::VecDeque;
use std::sync::OnceLock;

/// Number of recent presented frames retained for rolling percentiles and the
/// live frame-time sparkline (covers a full 1.0 s window even at 240 FPS).
pub(crate) const HISTORY_LEN: usize = 240;

/// Rolling wall-clock window (milliseconds) used for responsive FPS, average
/// frametime, and pipeline breakdown averages (1.0 s, matching `Meter::frame`).
pub(crate) const AVG_WINDOW_MS: f64 = 1_000.0;

/// Consecutive diagnosis ticks a non-urgent bottleneck must win before replacing
/// the displayed badge (prevents flickering on single outlier frames).
const HYSTERESIS_TICKS: u8 = 3;

/// Frame-time threshold (milliseconds) above which a frame counts as a hitch.
pub(crate) const HITCH_MS: f64 = 80.0;

/// Rolling window (milliseconds) for counting recent hitches (`10 s`).
pub(crate) const HITCH_WINDOW_MS: u64 = 10_000;

/// Maximum age (milliseconds) before `live-sys.txt` sensor data expires.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const MAX_SYS_TELEMETRY_AGE_MS: u64 = 5_000;

/// Per-frame timing and workload telemetry captured at `Present`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameSample {
    pub(crate) frame_ms: f64,
    pub(crate) target_interval_ms: f64,
    pub(crate) submit_busy_ms: f64,
    pub(crate) gpu_idle_ms: f64,
    pub(crate) gpu_idle_behind_us_ms: f64,
    pub(crate) waits_for_gpu_ms: f64,
    pub(crate) title_copy_ms: f64,
    pub(crate) title_copy_mb: f64,
    pub(crate) texture_refresh_ms: f64,
    pub(crate) texture_mb: f64,
    pub(crate) copy_back_ms: f64,
    pub(crate) copy_back_mb: f64,
    pub(crate) card_up_mb: f64,
    pub(crate) heap_buf_ms: f64,
    pub(crate) draws: u64,
    pub(crate) draws_dropped: u64,
    pub(crate) indirect_dropped: u64,
    pub(crate) mesh_groups: u64,
    pub(crate) pipelines_queued: u64,
    pub(crate) pipelines_made: u64,
    pub(crate) hwrt_blas_ops: u64,
    pub(crate) hwrt_tlas_ops: u64,
    pub(crate) hwrt_prep_ms: f64,
    /// Delta `host::mapped()` residency barrier wait count during this frame.
    pub(crate) mapped_wait_count: u64,
    /// Delta `host::mapped()` residency barrier wait duration (ms) during this frame.
    pub(crate) mapped_wait_ms: f64,
    /// Delta `resource::SWEPT_US` idle-texture sweep duration (ms) during this frame.
    pub(crate) sweep_ms: f64,
}

/// Internal VIctory + DXGI + Win32 memory and engine state snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MemorySnapshot {
    pub(crate) vram_local_used_mb: f64,
    pub(crate) vram_local_budget_mb: f64,
    pub(crate) vram_nonlocal_budget_mb: f64,
    pub(crate) vram_nonlocal_used_mb: f64,
    /// VRAM breakdown by resource kind (MiB).
    pub(crate) vram_rt_mb: f64,
    pub(crate) vram_tex_mb: f64,
    pub(crate) vram_buf_mb: f64,
    pub(crate) vram_bvh_mb: f64,
    /// Live host texture handles (`resource::HOST_TEXTURES[0]`).
    pub(crate) tex_handles_alive: u64,
    /// Live host command lists (`host::ALIVE[0]`).
    pub(crate) host_lists_alive: u64,
    pub(crate) ram_total_mb: f64,
    pub(crate) ram_avail_mb: f64,
    pub(crate) commit_avail_mb: f64,
    pub(crate) proc_working_set_mb: f64,
    pub(crate) proc_private_mb: f64,
    pub(crate) residency_pressured: bool,
    pub(crate) residency_critical: bool,
    pub(crate) shadow_card_mb: f64,
    pub(crate) shadow_window_mb: f64,
    pub(crate) tex_pool_held_mb: f64,
    pub(crate) tex_pool_free_mb: f64,
    pub(crate) tex_staging_mb: f64,
    pub(crate) scratch_live_mb: f64,
    pub(crate) xmem_sections_mb: f64,
    pub(crate) xmem_views: u64,
    pub(crate) xmem_aliased_pages: u64,
    pub(crate) bindless_queued: u64,
    pub(crate) bindless_due: u64,
    pub(crate) bindless_waiting: u64,
    pub(crate) dyn_desc_used: u32,
    pub(crate) dyn_desc_total: u32,
    pub(crate) flights_in_air: u64,
    pub(crate) queue_depth: u64,
    pub(crate) hwrt_active: bool,
    pub(crate) bvh_sw: bool,
    pub(crate) ambient_active: bool,
    /// Whether `VICTORY_RELAY` is active (copy-back runs concurrently on the
    /// relay landing thread beside `victory-submit` rather than serially inside
    /// `submit_busy_ms`).
    pub(crate) relay_active: bool,
    pub(crate) pipelines_total_made: u64,
    /// Cumulative `host::mapped()` residency barrier wait stats since start.
    pub(crate) mapped_wait_total_count: u64,
    pub(crate) mapped_wait_total_ms: f64,
    pub(crate) mapped_wait_max_ms: f64,
    /// Cumulative `resource::SWEPT_US` texture sweep latency stats since start.
    pub(crate) sweep_total_count: u64,
    pub(crate) sweep_total_ms: f64,
    pub(crate) sweep_max_ms: f64,
}

/// Host hardware/OS sensors (populated via Linux `VICTORY_SYS_TELEMETRY`
/// sidecar from `victory-sampler.sh` and/or Win32 system/process queries).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SystemTelemetry {
    pub(crate) has_gpu_hw: bool,
    pub(crate) gpu_util_pct: f32,
    pub(crate) gpu_mem_util_pct: f32,
    pub(crate) gpu_clock_mhz: u32,
    pub(crate) gpu_temp_c: f32,
    pub(crate) gpu_power_w: f32,
    pub(crate) nvidia_vram_used_mb: f64,
    pub(crate) nvidia_vram_total_mb: f64,
    pub(crate) has_cpu_hw: bool,
    pub(crate) cpu_busy_pct: f32,
    pub(crate) cpu_busiest_core_pct: f32,
    pub(crate) cpu_temp_c: f32,
    pub(crate) has_proc_cpu: bool,
    pub(crate) proc_cpu_pct: f32,
    /// VIctory process CPU usage expressed in active logical cores (e.g. `4.5`).
    pub(crate) proc_cpu_cores: f32,
    pub(crate) has_linux_mem: bool,
    pub(crate) linux_rss_mb: f64,
    pub(crate) linux_swap_mb: f64,
    pub(crate) sys_swap_mb: f64,
    pub(crate) linux_mem_avail_mb: f64,
    pub(crate) ts_ms: u64,
}

/// Primary diagnosed performance limiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bottleneck {
    WarmingUp,
    FramePaced,
    GpuBound,
    CpuSubmitBound,
    CpuGameBound,
    MemSyncBound,
    MemVramBound,
    MemRamBound,
    ShaderCompile,
    Balanced,
}

impl Bottleneck {
    pub(crate) const fn badge(self) -> &'static str {
        match self {
            Self::WarmingUp => "WARMING UP",
            Self::FramePaced => "FRAME PACED",
            Self::GpuBound => "GPU BOUND",
            Self::CpuSubmitBound => "CPU BOUND: SUBMIT",
            Self::CpuGameBound => "CPU BOUND: GAME",
            Self::MemSyncBound => "MEM BOUND: SYNC/BW",
            Self::MemVramBound => "MEM BOUND: VRAM",
            Self::MemRamBound => "MEM BOUND: RAM/SWAP",
            Self::ShaderCompile => "SHADER COMPILE",
            Self::Balanced => "BALANCED CPU/GPU",
        }
    }

    pub(crate) const fn short_tag(self) -> &'static str {
        match self {
            Self::WarmingUp => "WARM",
            Self::FramePaced => "PACED",
            Self::GpuBound => "GPU",
            Self::CpuSubmitBound => "CPU-SUB",
            Self::CpuGameBound => "CPU-GAME",
            Self::MemSyncBound => "MEM-SYNC",
            Self::MemVramBound => "VRAM",
            Self::MemRamBound => "RAM/SWP",
            Self::ShaderCompile => "PSO",
            Self::Balanced => "BALANCED",
        }
    }

    /// Urgent bottlenecks override hysteresis immediately.
    pub(crate) const fn is_urgent(self) -> bool {
        matches!(
            self,
            Self::MemVramBound | Self::MemRamBound | Self::ShaderCompile
        )
    }
}

/// Complete, formatted-ready telemetry snapshot consumed by the canvas renderer.
#[derive(Clone, Debug)]
pub(crate) struct OverlaySnapshot {
    /// Actual swapchain backbuffer dimensions `(width, height)` presented by the title.
    pub(crate) resolution: (u32, u32),
    /// Configured DXGI display mode reported to the title (`VICTORY_DISPLAY_MODE`).
    pub(crate) display_mode: (u32, u32),
    pub(crate) cpu_name: &'static str,
    pub(crate) gpu_name: String,
    pub(crate) total_frames: u64,
    pub(crate) fps: f64,
    /// Most recent valid presented frame interval (milliseconds).
    pub(crate) cur_ms: f64,
    pub(crate) avg_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) worst_ms: f64,
    pub(crate) low_1pct_fps: f64,
    pub(crate) low_01pct_fps: f64,
    pub(crate) stutters: u32,
    pub(crate) hitches_10s: u32,
    pub(crate) last_hitch_ms: f64,
    pub(crate) last_hitch_ago_s: Option<u64>,
    pub(crate) target_interval_ms: f64,
    // Fast-window averages (DIAG_WINDOW frames) for responsive breakdown
    pub(crate) gpu_busy_ms: f64,
    pub(crate) gpu_busy_pct: f64,
    pub(crate) submit_busy_ms: f64,
    pub(crate) gpu_idle_ms: f64,
    pub(crate) gpu_idle_behind_ms: f64,
    /// GPU idle time spent sleeping at the active frame-rate cap (`SetFrameIntervalX` / `VICTORY_FPS`).
    pub(crate) gpu_idle_paced_ms: f64,
    /// Remaining unpaced GPU idle outside `victory-submit` (title CPU waits plus off-submit
    /// emulator workers such as `thin` recording, `relay` landing, HWRT prep, or I/O/PSO stalls).
    pub(crate) gpu_idle_other_ms: f64,
    pub(crate) waits_for_gpu_ms: f64,
    pub(crate) title_copy_ms: f64,
    pub(crate) title_copy_mb: f64,
    pub(crate) texture_refresh_ms: f64,
    pub(crate) texture_mb: f64,
    pub(crate) copy_back_ms: f64,
    pub(crate) copy_back_mb: f64,
    pub(crate) card_up_mb: f64,
    pub(crate) heap_buf_ms: f64,
    pub(crate) mapped_wait_ms: f64,
    pub(crate) mapped_stalls_per_s: f64,
    pub(crate) sweep_ms: f64,
    pub(crate) mem_sync_ms: f64,
    pub(crate) draws_per_frame: f64,
    pub(crate) draws_dropped_per_frame: f64,
    pub(crate) indirect_dropped_per_frame: f64,
    pub(crate) mesh_groups_per_frame: f64,
    pub(crate) pipelines_queued: u64,
    pub(crate) pipelines_made_per_s: f64,
    pub(crate) hwrt_blas_per_frame: f64,
    pub(crate) hwrt_tlas_per_frame: f64,
    pub(crate) hwrt_prep_ms: f64,
    /// Self-measured overlay CPU overhead in microseconds per frame.
    pub(crate) hud_cost_us: f64,
    /// Active manual scale override (`None` = Auto).
    pub(crate) active_scale: Option<f32>,
    pub(crate) bottleneck: Bottleneck,
    pub(crate) bottleneck_detail: String,
    pub(crate) bottleneck_right_tag: String,
    pub(crate) memory: MemorySnapshot,
    pub(crate) sys: SystemTelemetry,
    /// Recent frame times (oldest -> newest, up to [`HISTORY_LEN`]) for graphing.
    pub(crate) frame_history: Vec<f32>,
}

impl Default for OverlaySnapshot {
    fn default() -> Self {
        Self {
            resolution: (2560, 1440),
            display_mode: (2560, 1440),
            cpu_name: "",
            gpu_name: String::new(),
            total_frames: 0,
            fps: 0.0,
            cur_ms: 0.0,
            avg_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            worst_ms: 0.0,
            low_1pct_fps: 0.0,
            low_01pct_fps: 0.0,
            stutters: 0,
            hitches_10s: 0,
            last_hitch_ms: 0.0,
            last_hitch_ago_s: None,
            target_interval_ms: 0.0,
            gpu_busy_ms: 0.0,
            gpu_busy_pct: 0.0,
            submit_busy_ms: 0.0,
            gpu_idle_ms: 0.0,
            gpu_idle_behind_ms: 0.0,
            gpu_idle_paced_ms: 0.0,
            gpu_idle_other_ms: 0.0,
            waits_for_gpu_ms: 0.0,
            title_copy_ms: 0.0,
            title_copy_mb: 0.0,
            texture_refresh_ms: 0.0,
            texture_mb: 0.0,
            copy_back_ms: 0.0,
            copy_back_mb: 0.0,
            card_up_mb: 0.0,
            heap_buf_ms: 0.0,
            mapped_wait_ms: 0.0,
            mapped_stalls_per_s: 0.0,
            sweep_ms: 0.0,
            mem_sync_ms: 0.0,
            draws_per_frame: 0.0,
            draws_dropped_per_frame: 0.0,
            indirect_dropped_per_frame: 0.0,
            mesh_groups_per_frame: 0.0,
            pipelines_queued: 0,
            pipelines_made_per_s: 0.0,
            hwrt_blas_per_frame: 0.0,
            hwrt_tlas_per_frame: 0.0,
            hwrt_prep_ms: 0.0,
            hud_cost_us: 0.0,
            active_scale: None,
            bottleneck: Bottleneck::WarmingUp,
            bottleneck_detail: "Collecting frame telemetry...".to_owned(),
            bottleneck_right_tag: String::new(),
            memory: MemorySnapshot::default(),
            sys: SystemTelemetry::default(),
            frame_history: Vec::new(),
        }
    }
}

/// CPU brand string from CPUID leaves `0x8000_0002..=0x8000_0004`, trimmed of
/// trademark glyphs, ` Processor`, and Intel's ` CPU @ <clock>` suffix.
pub(crate) fn cpu_brand_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            let max = __cpuid(0x8000_0000).eax;
            if max >= 0x8000_0004 {
                let mut bytes = Vec::with_capacity(48);
                for leaf in 0x8000_0002u32..=0x8000_0004 {
                    let r = __cpuid(leaf);
                    for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                        bytes.extend_from_slice(&reg.to_le_bytes());
                    }
                }
                let raw = String::from_utf8_lossy(&bytes).replace('\0', " ");
                let cleaned = clean_cpu_brand(&raw);
                if !cleaned.is_empty() {
                    return cleaned;
                }
            }
        }
        "Unknown CPU".to_owned()
    })
}

fn clean_cpu_brand(raw: &str) -> String {
    let mut name = raw
        .replace("(R)", "")
        .replace("(TM)", "")
        .replace("(tm)", "");
    if let Some(at) = name.find(" CPU @") {
        name.truncate(at);
    }
    let collapsed = name.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .strip_suffix(" Processor")
        .unwrap_or(&collapsed)
        .to_owned()
}

/// Shortens `"AMD Ryzen 7 9800X3D 8-Core"` -> `"AMD Ryzen 7 9800X3D"`.
pub(crate) fn short_cpu_name(name: &str) -> &str {
    match name.rsplit_once(' ') {
        Some((head, last)) if last.ends_with("-Core") => head,
        _ => name,
    }
}

/// Shortens `"NVIDIA GeForce RTX 5080"` -> `"RTX 5080"`.
pub(crate) fn short_gpu_name(name: &str) -> &str {
    [
        "NVIDIA GeForce ",
        "AMD Radeon ",
        "Intel(R) Arc(TM) ",
        "Intel Arc ",
    ]
    .iter()
    .find_map(|prefix| name.strip_prefix(prefix))
    .unwrap_or(name)
}

/// Rolling telemetry accumulator and bottleneck classifier.
pub(crate) struct MetricsTracker {
    history: VecDeque<FrameSample>,
    hitches: VecDeque<u64>,
    last_hitch: Option<(f64, u64)>,
    sim_now_us: u64,
    total_frames: u64,
    active_bottleneck: Bottleneck,
    candidate_bottleneck: Bottleneck,
    candidate_streak: u8,
}

impl MetricsTracker {
    pub(crate) fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(HISTORY_LEN),
            hitches: VecDeque::new(),
            last_hitch: None,
            sim_now_us: 0,
            total_frames: 0,
            active_bottleneck: Bottleneck::WarmingUp,
            candidate_bottleneck: Bottleneck::WarmingUp,
            candidate_streak: 0,
        }
    }

    /// Whether at least one valid positive frame-time sample has been recorded.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn has_samples(&self) -> bool {
        !self.history.is_empty()
    }

    /// Pushes one presented frame sample using an internal synthetic clock
    /// advanced by `sample.frame_ms` (convenient for deterministic unit tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn push(&mut self, sample: FrameSample) {
        if sample.frame_ms.is_finite() && sample.frame_ms > 0.0 {
            self.sim_now_us = self
                .sim_now_us
                .saturating_add((sample.frame_ms * 1000.0).round() as u64);
        }
        self.push_at(sample, self.sim_now_us / 1000);
    }

    /// Pushes one presented frame sample stamped with monotonic time `now_ms`.
    pub(crate) fn push_at(&mut self, mut sample: FrameSample, now_ms: u64) {
        self.total_frames += 1;
        // Guard against invalid/NaN frame times and the initial frame-0 delta.
        if !sample.frame_ms.is_finite() || sample.frame_ms <= 0.0 {
            self.prune_hitches(now_ms);
            return;
        }
        // Sanitize all sub-timings to non-negative finite values.
        sample.target_interval_ms = sanitize_nonneg(sample.target_interval_ms);
        sample.submit_busy_ms = sanitize_nonneg(sample.submit_busy_ms);
        sample.gpu_idle_ms = sanitize_nonneg(sample.gpu_idle_ms);
        sample.gpu_idle_behind_us_ms = sanitize_nonneg(sample.gpu_idle_behind_us_ms);
        sample.waits_for_gpu_ms = sanitize_nonneg(sample.waits_for_gpu_ms);
        sample.title_copy_ms = sanitize_nonneg(sample.title_copy_ms);
        sample.title_copy_mb = sanitize_nonneg(sample.title_copy_mb);
        sample.texture_refresh_ms = sanitize_nonneg(sample.texture_refresh_ms);
        sample.texture_mb = sanitize_nonneg(sample.texture_mb);
        sample.copy_back_ms = sanitize_nonneg(sample.copy_back_ms);
        sample.copy_back_mb = sanitize_nonneg(sample.copy_back_mb);
        sample.card_up_mb = sanitize_nonneg(sample.card_up_mb);
        sample.heap_buf_ms = sanitize_nonneg(sample.heap_buf_ms);
        sample.hwrt_prep_ms = sanitize_nonneg(sample.hwrt_prep_ms);
        sample.mapped_wait_ms = sanitize_nonneg(sample.mapped_wait_ms);
        sample.sweep_ms = sanitize_nonneg(sample.sweep_ms);

        if sample.frame_ms > HITCH_MS && sample.frame_ms < 10_000.0 {
            self.hitches.push_back(now_ms);
            self.last_hitch = Some((sample.frame_ms, now_ms));
        }
        self.prune_hitches(now_ms);

        if self.history.len() == HISTORY_LEN {
            self.history.pop_front();
        }
        self.history.push_back(sample);
    }

    fn prune_hitches(&mut self, now_ms: u64) {
        while self
            .hitches
            .front()
            .is_some_and(|&t| now_ms.saturating_sub(t) > HITCH_WINDOW_MS)
        {
            self.hitches.pop_front();
        }
    }

    /// Computes a full display snapshot using the internal synthetic clock.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn snapshot(
        &mut self,
        resolution: (u32, u32),
        memory: MemorySnapshot,
        sys: SystemTelemetry,
    ) -> OverlaySnapshot {
        let now_ms = self.sim_now_us / 1000;
        self.snapshot_at(resolution, memory, sys, now_ms)
    }

    /// Computes a full display snapshot stamped with monotonic time `now_ms`,
    /// expiring stale 10-second hitches and applying bottleneck hysteresis.
    pub(crate) fn snapshot_at(
        &mut self,
        resolution: (u32, u32),
        memory: MemorySnapshot,
        sys: SystemTelemetry,
        now_ms: u64,
    ) -> OverlaySnapshot {
        self.prune_hitches(now_ms);

        let mut snap = OverlaySnapshot {
            resolution,
            display_mode: resolution,
            cpu_name: cpu_brand_name(),
            total_frames: self.total_frames,
            hitches_10s: self.hitches.len() as u32,
            last_hitch_ms: self.last_hitch.map_or(0.0, |(ms, _)| ms),
            last_hitch_ago_s: self
                .last_hitch
                .map(|(_, at)| now_ms.saturating_sub(at) / 1000),
            memory,
            sys,
            frame_history: self.history.iter().map(|s| s.frame_ms as f32).collect(),
            ..Default::default()
        };

        if self.history.is_empty() {
            return snap;
        }

        // Percentiles, worst frame, and stutter counts over the full history window (HISTORY_LEN).
        let mut sorted_ms: Vec<f64> = self.history.iter().map(|s| s.frame_ms).collect();
        sorted_ms.sort_by(|a, b| a.total_cmp(b));
        let n_all = sorted_ms.len();
        let median_ms = sorted_ms[n_all / 2];
        snap.p95_ms = percentile_sorted(&sorted_ms, 95.0);
        snap.p99_ms = percentile_sorted(&sorted_ms, 99.0);
        snap.worst_ms = sorted_ms[n_all - 1];
        let p999_ms = percentile_sorted(&sorted_ms, 99.9);
        snap.low_1pct_fps = ms_to_fps(snap.p99_ms);
        snap.low_01pct_fps = ms_to_fps(p999_ms);
        // Scale stutter threshold with frame rate so 2x+ spikes at 100-240 FPS
        // are caught while ignoring small sub-8ms micro-jitter.
        let stutter_thresh = (median_ms * 2.0).max(median_ms + 8.0);
        snap.stutters = sorted_ms
            .iter()
            .filter(|&&ms| ms > stutter_thresh)
            .count() as u32;

        // Responsive wall-clock window (~1.0 s, matching `Meter::frame`) for
        // FPS, average frametime, and pipeline breakdown averages across the
        // full 10..240 FPS range.
        let mut diag_len = 0usize;
        let mut window_ms = 0.0f64;
        for s in self.history.iter().rev() {
            diag_len += 1;
            window_ms += s.frame_ms;
            if window_ms >= AVG_WINDOW_MS {
                break;
            }
        }
        let start = self.history.len() - diag_len;
        let d = diag_len as f64;

        let mut sum_frame = 0.0;
        let mut sum_submit = 0.0;
        let mut sum_idle = 0.0;
        let mut sum_idle_behind = 0.0;
        let mut sum_idle_paced = 0.0;
        let mut sum_idle_other = 0.0;
        let mut sum_waits = 0.0;
        let mut sum_copy_ms = 0.0;
        let mut sum_copy_mb = 0.0;
        let mut sum_tex_ms = 0.0;
        let mut sum_tex_mb = 0.0;
        let mut sum_back_ms = 0.0;
        let mut sum_back_mb = 0.0;
        let mut sum_card_up_mb = 0.0;
        let mut sum_heap_buf = 0.0;
        let mut sum_mapped_ms = 0.0;
        let mut sum_mapped_cnt = 0u64;
        let mut sum_sweep_ms = 0.0;
        let mut sum_draws = 0u64;
        let mut sum_dropped = 0u64;
        let mut sum_ind_dropped = 0u64;
        let mut sum_mesh = 0u64;
        let mut sum_pso_made = 0u64;
        let mut sum_blas = 0u64;
        let mut sum_tlas = 0u64;
        let mut sum_rt_prep = 0.0;

        for s in self.history.iter().skip(start) {
            let s_idle = s.gpu_idle_ms.min(s.frame_ms);
            let s_behind = s.gpu_idle_behind_us_ms.min(s_idle);
            let s_rem = (s_idle - s_behind).max(0.0);
            sum_frame += s.frame_ms;
            sum_submit += s.submit_busy_ms;
            sum_idle += s_idle;
            sum_idle_behind += s_behind;
            if sample_is_paced(s, s_idle) {
                sum_idle_paced += s_rem;
            } else {
                sum_idle_other += s_rem;
            }
            sum_waits += s.waits_for_gpu_ms;
            sum_copy_ms += s.title_copy_ms;
            sum_copy_mb += s.title_copy_mb;
            sum_tex_ms += s.texture_refresh_ms;
            sum_tex_mb += s.texture_mb;
            sum_back_ms += s.copy_back_ms;
            sum_back_mb += s.copy_back_mb;
            sum_card_up_mb += s.card_up_mb;
            sum_heap_buf += s.heap_buf_ms;
            sum_mapped_ms += s.mapped_wait_ms;
            sum_mapped_cnt = sum_mapped_cnt.saturating_add(s.mapped_wait_count);
            sum_sweep_ms += s.sweep_ms;
            sum_draws = sum_draws.saturating_add(s.draws);
            sum_dropped = sum_dropped.saturating_add(s.draws_dropped);
            sum_ind_dropped = sum_ind_dropped.saturating_add(s.indirect_dropped);
            sum_mesh = sum_mesh.saturating_add(s.mesh_groups);
            sum_pso_made = sum_pso_made.saturating_add(s.pipelines_made);
            sum_blas = sum_blas.saturating_add(s.hwrt_blas_ops);
            sum_tlas = sum_tlas.saturating_add(s.hwrt_tlas_ops);
            sum_rt_prep += s.hwrt_prep_ms;
        }

        let latest = self.history.back().copied().unwrap_or_default();
        snap.cur_ms = latest.frame_ms;
        snap.avg_ms = sum_frame / d;
        snap.fps = ms_to_fps(snap.avg_ms);
        snap.target_interval_ms = latest.target_interval_ms;
        snap.submit_busy_ms = sum_submit / d;
        snap.gpu_idle_ms = (sum_idle / d).min(snap.avg_ms);
        snap.gpu_idle_behind_ms = (sum_idle_behind / d).min(snap.gpu_idle_ms);
        snap.gpu_idle_paced_ms = (sum_idle_paced / d)
            .min((snap.gpu_idle_ms - snap.gpu_idle_behind_ms).max(0.0));
        snap.gpu_idle_other_ms = (sum_idle_other / d).min(
            (snap.gpu_idle_ms - snap.gpu_idle_behind_ms - snap.gpu_idle_paced_ms).max(0.0),
        );
        snap.gpu_busy_ms = (snap.avg_ms - snap.gpu_idle_ms).max(0.0);
        snap.gpu_busy_pct = if snap.avg_ms > 1e-6 {
            (100.0 * snap.gpu_busy_ms / snap.avg_ms).clamp(0.0, 100.0)
        } else {
            0.0
        };
        snap.waits_for_gpu_ms = sum_waits / d;
        snap.title_copy_ms = sum_copy_ms / d;
        snap.title_copy_mb = sum_copy_mb / d;
        snap.texture_refresh_ms = sum_tex_ms / d;
        snap.texture_mb = sum_tex_mb / d;
        snap.copy_back_ms = sum_back_ms / d;
        snap.copy_back_mb = sum_back_mb / d;
        snap.card_up_mb = sum_card_up_mb / d;
        snap.heap_buf_ms = sum_heap_buf / d;
        snap.mapped_wait_ms = sum_mapped_ms / d;
        snap.mapped_stalls_per_s = if sum_frame > 1e-3 {
            sum_mapped_cnt as f64 / (sum_frame / 1000.0)
        } else {
            0.0
        };
        snap.sweep_ms = sum_sweep_ms / d;
        // Under `VICTORY_RELAY`, `copy_back_ms` runs concurrently on the relay
        // landing thread beside `victory-submit` and the GPU — exclude it from
        // on-submit `mem_sync_ms` so parallel threads are never double-counted
        // against `submit_busy_ms` or single-frame wall time.
        snap.mem_sync_ms = if memory.relay_active {
            snap.title_copy_ms + snap.texture_refresh_ms + snap.mapped_wait_ms
        } else {
            snap.title_copy_ms + snap.texture_refresh_ms + snap.copy_back_ms + snap.mapped_wait_ms
        };
        snap.draws_per_frame = sum_draws as f64 / d;
        snap.draws_dropped_per_frame = sum_dropped as f64 / d;
        snap.indirect_dropped_per_frame = sum_ind_dropped as f64 / d;
        snap.mesh_groups_per_frame = sum_mesh as f64 / d;
        snap.pipelines_queued = latest.pipelines_queued;
        snap.pipelines_made_per_s = if sum_frame > 1e-3 {
            sum_pso_made as f64 / (sum_frame / 1000.0)
        } else {
            0.0
        };
        snap.hwrt_blas_per_frame = sum_blas as f64 / d;
        snap.hwrt_tlas_per_frame = sum_tlas as f64 / d;
        snap.hwrt_prep_ms = sum_rt_prep / d;

        // Pass total retained history length so a single >1 s loading hitch
        // (where the 1 s averaging window holds 1 frame) never reverts back to
        // WarmingUp mid-gameplay.
        let (raw, raw_detail, raw_tag) = classify_raw(&snap, self.history.len());
        let chosen = self.apply_hysteresis(raw);
        if chosen == raw {
            snap.bottleneck = chosen;
            snap.bottleneck_detail = raw_detail;
            snap.bottleneck_right_tag = raw_tag;
        } else {
            // Re-render detail text for the held active bottleneck so badge and
            // explanation always stay consistent during hysteresis transitions.
            let (detail, tag) = describe_bottleneck(chosen, &snap);
            snap.bottleneck = chosen;
            snap.bottleneck_detail = detail;
            snap.bottleneck_right_tag = tag;
        }

        snap
    }

    fn apply_hysteresis(&mut self, raw: Bottleneck) -> Bottleneck {
        if raw == self.active_bottleneck {
            self.candidate_bottleneck = raw;
            self.candidate_streak = 0;
            return self.active_bottleneck;
        }
        // Leave WarmingUp immediately and escalate urgent conditions immediately.
        if self.active_bottleneck == Bottleneck::WarmingUp || raw.is_urgent() {
            self.active_bottleneck = raw;
            self.candidate_bottleneck = raw;
            self.candidate_streak = 0;
            return self.active_bottleneck;
        }
        if raw == self.candidate_bottleneck {
            self.candidate_streak = self.candidate_streak.saturating_add(1);
        } else {
            self.candidate_bottleneck = raw;
            self.candidate_streak = 1;
        }
        if self.candidate_streak >= HYSTERESIS_TICKS {
            self.active_bottleneck = raw;
            self.candidate_streak = 0;
        }
        self.active_bottleneck
    }
}

fn sample_is_paced(s: &FrameSample, s_idle: f64) -> bool {
    if s.target_interval_ms < 1.0 || s.frame_ms <= 0.0 {
        return false;
    }
    let tol = (s.target_interval_ms * 0.08).max(0.4);
    let near_cap = (s.frame_ms - s.target_interval_ms).abs() <= tol;
    let gpu_busy_ratio = ((s.frame_ms - s_idle) / s.frame_ms).clamp(0.0, 1.0);
    let submit_ratio = (s.submit_busy_ms / s.frame_ms).clamp(0.0, 1.0);
    near_cap && gpu_busy_ratio < 0.85 && submit_ratio < 0.55
}

fn sanitize_nonneg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

fn ms_to_fps(ms: f64) -> f64 {
    if ms.is_finite() && ms > 1e-4 {
        (1000.0 / ms).min(9999.9)
    } else {
        0.0
    }
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted.len() - 1) as f64).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Core multi-factor bottleneck classifier. Pure function for deterministic testing.
pub(crate) fn classify_raw(snap: &OverlaySnapshot, samples: usize) -> (Bottleneck, String, String) {
    if samples < 3 || snap.avg_ms <= 0.0 {
        let (d, t) = describe_bottleneck(Bottleneck::WarmingUp, snap);
        return (Bottleneck::WarmingUp, d, t);
    }

    let mem = &snap.memory;
    let sys = &snap.sys;
    let frame = snap.avg_ms.max(1e-3);

    // 1. Critical VRAM capacity exhaustion (local VRAM pressure or shared-segment
    //    budget overrun). Normal DXGI NonLocal host-RAM staging/upload/readback
    //    usage (~5–8 GiB in VIctory) must NOT trigger a false alarm while local
    //    VRAM still has comfortable headroom.
    if is_vram_capacity_pressure(mem, sys) {
        let (d, t) = describe_bottleneck(Bottleneck::MemVramBound, snap);
        return (Bottleneck::MemVramBound, d, t);
    }

    // 2. Host RAM / commit pressure or active swapping.
    let swap_pressure =
        sys.has_linux_mem && (sys.linux_swap_mb >= 256.0 || sys.sys_swap_mb >= 2048.0);
    if mem.residency_critical || mem.residency_pressured || swap_pressure {
        let (d, t) = describe_bottleneck(Bottleneck::MemRamBound, snap);
        return (Bottleneck::MemRamBound, d, t);
    }

    // 3. Pipeline / shader compilation storms.
    if snap.pipelines_queued >= 16
        || (snap.draws_dropped_per_frame >= 10.0 && snap.pipelines_queued > 0)
        || (snap.pipelines_made_per_s >= 4.0 && snap.avg_ms > 20.0)
    {
        let (d, t) = describe_bottleneck(Bottleneck::ShaderCompile, snap);
        return (Bottleneck::ShaderCompile, d, t);
    }

    let submit_ratio = (snap.submit_busy_ms / frame).clamp(0.0, 1.0);
    let mem_sync_ratio = (snap.mem_sync_ms / frame).clamp(0.0, 1.0);
    let idle_ratio = (snap.gpu_idle_ms / frame).clamp(0.0, 1.0);
    let idle_behind_ratio = (snap.gpu_idle_behind_ms / frame).clamp(0.0, 1.0);
    let idle_other_ratio = (snap.gpu_idle_other_ms / frame).clamp(0.0, 1.0);

    // 4. Clean frame-rate cap / VSync / SetFrameIntervalX pacing (supports up to 1000 FPS).
    if snap.target_interval_ms >= 1.0 {
        let tol = (snap.target_interval_ms * 0.08).max(0.4);
        let near_cap = (snap.avg_ms - snap.target_interval_ms).abs() <= tol;
        let hw_low = !sys.has_gpu_hw || sys.gpu_util_pct < 85.0;
        if near_cap && snap.gpu_busy_pct < 82.0 && hw_low && submit_ratio < 0.55 {
            let (d, t) = describe_bottleneck(Bottleneck::FramePaced, snap);
            return (Bottleneck::FramePaced, d, t);
        }
    }

    // 5. VRAM memory-controller bandwidth saturation (from NVIDIA HW sensors).
    if sys.has_gpu_hw && sys.gpu_mem_util_pct >= 90.0 && sys.gpu_util_pct < 88.0 {
        let (d, t) = describe_bottleneck(Bottleneck::MemVramBound, snap);
        return (Bottleneck::MemVramBound, d, t);
    }

    let effective_gpu_pct = if sys.has_gpu_hw {
        snap.gpu_busy_pct.max(f64::from(sys.gpu_util_pct))
    } else {
        snap.gpu_busy_pct
    };

    // 6. Clear GPU-bound: card saturated and submitting thread waits for GPU
    //    or has ample headroom (scale the GPU-wait threshold down proportionally
    //    for 100–240+ FPS frames where 2 ms would exceed 25–50% of the frame).
    let wait_gpu_thresh = (frame * 0.12).clamp(0.3, 2.0);
    if (snap.gpu_busy_pct >= 88.0
        || (sys.has_gpu_hw && sys.gpu_util_pct >= 94.0 && idle_ratio < 0.14))
        && (snap.waits_for_gpu_ms >= wait_gpu_thresh
            || (submit_ratio < 0.65 && idle_behind_ratio < 0.12))
    {
        let (d, t) = describe_bottleneck(Bottleneck::GpuBound, snap);
        return (Bottleneck::GpuBound, d, t);
    }

    // 7. VIctory unified-memory sync / PCIe transfer / residency-barrier bound.
    //    With `VICTORY_RELAY` active, `copy_back_ms` runs concurrently on the
    //    relay worker thread, so test on-submit sync (`mem_sync_ms`) and async
    //    relay saturation (`copy_back_ms`) independently instead of summing two
    //    parallel threads against a single frame interval.
    let relay_back_ratio = if mem.relay_active {
        (snap.copy_back_ms / frame).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sync_dominates_submit = snap.mem_sync_ms >= 0.55 * snap.submit_busy_ms.max(1.0);
    let submit_sync_bound = mem_sync_ratio >= 0.45
        && sync_dominates_submit
        && (idle_behind_ratio >= 0.08 || snap.gpu_busy_pct < 92.0 || mem_sync_ratio >= 0.55);
    let relay_back_bound = mem.relay_active && relay_back_ratio >= 0.65 && snap.copy_back_ms >= 8.0;
    if submit_sync_bound || relay_back_bound {
        let (d, t) = describe_bottleneck(Bottleneck::MemSyncBound, snap);
        return (Bottleneck::MemSyncBound, d, t);
    }

    // 8. CPU-bound in VIctory's submission / translation thread (non-copy work).
    if submit_ratio >= 0.50 && idle_behind_ratio >= 0.10 {
        let (d, t) = describe_bottleneck(Bottleneck::CpuSubmitBound, snap);
        return (Bottleneck::CpuSubmitBound, d, t);
    }

    // 9. Unpaced non-submit CPU wait (title CPU or off-submit worker stalls).
    if (idle_other_ratio >= 0.20 && idle_other_ratio >= idle_behind_ratio)
        || (sys.has_cpu_hw && sys.cpu_busiest_core_pct >= 88.0 && effective_gpu_pct < 82.0)
    {
        let (d, t) = describe_bottleneck(Bottleneck::CpuGameBound, snap);
        return (Bottleneck::CpuGameBound, d, t);
    }

    // 10. High-overlap balanced CPU+GPU pipeline.
    if snap.gpu_busy_pct >= 82.0 && submit_ratio >= 0.60 {
        let (d, t) = describe_bottleneck(Bottleneck::Balanced, snap);
        return (Bottleneck::Balanced, d, t);
    }

    // Fallbacks by highest utilization.
    let kind = if effective_gpu_pct >= 80.0 {
        Bottleneck::GpuBound
    } else if submit_ratio >= idle_other_ratio {
        if mem_sync_ratio >= 0.35 {
            Bottleneck::MemSyncBound
        } else {
            Bottleneck::CpuSubmitBound
        }
    } else {
        Bottleneck::CpuGameBound
    };
    let (d, t) = describe_bottleneck(kind, snap);
    (kind, d, t)
}

fn is_vram_capacity_pressure(mem: &MemorySnapshot, sys: &SystemTelemetry) -> bool {
    let local_vram_ratio = if mem.vram_local_budget_mb > 1.0 {
        mem.vram_local_used_mb / mem.vram_local_budget_mb
    } else {
        0.0
    };
    let nvidia_vram_ratio = if sys.has_gpu_hw && sys.nvidia_vram_total_mb > 1.0 {
        sys.nvidia_vram_used_mb / sys.nvidia_vram_total_mb
    } else {
        0.0
    };
    let nonlocal_vram_ratio = if mem.vram_nonlocal_budget_mb > 1.0 {
        mem.vram_nonlocal_used_mb / mem.vram_nonlocal_budget_mb
    } else {
        0.0
    };
    local_vram_ratio >= 0.94
        || nvidia_vram_ratio >= 0.96
        || (local_vram_ratio >= 0.88 && mem.vram_nonlocal_used_mb >= 1024.0)
        || nonlocal_vram_ratio >= 0.92
}

fn describe_bottleneck(kind: Bottleneck, snap: &OverlaySnapshot) -> (String, String) {
    let mem = &snap.memory;
    let sys = &snap.sys;
    let frame = snap.avg_ms.max(1e-3);
    let submit_pct = (100.0 * snap.submit_busy_ms / frame).clamp(0.0, 100.0);
    let sync_pct = (100.0 * snap.mem_sync_ms / frame).clamp(0.0, 100.0);
    let xfer_mb = snap.title_copy_mb + snap.copy_back_mb;

    match kind {
        Bottleneck::WarmingUp => (
            "Collecting initial frame samples...".to_owned(),
            format!("F{}", snap.total_frames),
        ),
        Bottleneck::FramePaced => {
            let cap_fps = ms_to_fps(snap.target_interval_ms);
            let target_s = if snap.target_interval_ms < 9.995 {
                format!("{:.2}ms", snap.target_interval_ms)
            } else {
                format!("{:.1}ms", snap.target_interval_ms)
            };
            (
                format!(
                    "Paced at {:.0} FPS ({target_s}) | GPU {:.0}% | Sub {:.0}%",
                    cap_fps, snap.gpu_busy_pct, submit_pct
                ),
                format!("{:.0} FPS CAP", cap_fps),
            )
        }
        Bottleneck::GpuBound => {
            let hw = if sys.has_gpu_hw {
                format!("HW {:.0}%", sys.gpu_util_pct)
            } else {
                format!("Card {:.0}%", snap.gpu_busy_pct)
            };
            (
                format!(
                    "Card {:.0}% ({:.1}ms) | Wait {:.1}ms | Sub {:.1}ms",
                    snap.gpu_busy_pct, snap.gpu_busy_ms, snap.waits_for_gpu_ms, snap.submit_busy_ms
                ),
                hw,
            )
        }
        Bottleneck::CpuSubmitBound => (
            format!(
                "Submit {:.1}ms ({:.0}%) | Idle(Us) {:.1}ms | Draws {:.0}",
                snap.submit_busy_ms, submit_pct, snap.gpu_idle_behind_ms, snap.draws_per_frame
            ),
            format!("SUB {:.0}%", submit_pct),
        ),
        Bottleneck::CpuGameBound => {
            let peak = if sys.has_cpu_hw {
                format!("Peak {:.0}%", sys.cpu_busiest_core_pct)
            } else {
                format!("Other {:.1}ms", snap.gpu_idle_other_ms)
            };
            (
                format!(
                    "GPU idle {:.1}ms (title/workers) | Sub {:.1}ms",
                    snap.gpu_idle_other_ms, snap.submit_busy_ms
                ),
                peak,
            )
        }
        Bottleneck::MemSyncBound => {
            if mem.relay_active {
                let relay_pct = (100.0 * snap.copy_back_ms / frame).clamp(0.0, 100.0);
                if snap.copy_back_ms > snap.mem_sync_ms && relay_pct >= 65.0 {
                    (
                        format!(
                            "RelayBack {:.1}ms ({:.0}M/f) | Copy {:.1}ms | GPU {:.0}%",
                            snap.copy_back_ms,
                            snap.copy_back_mb,
                            snap.title_copy_ms,
                            snap.gpu_busy_pct
                        ),
                        format!("RELAY {:.0}%", relay_pct),
                    )
                } else if snap.mapped_wait_ms >= 1.5 {
                    (
                        format!(
                            "Copy {:.1} + MapW {:.1}ms | Relay {:.1}ms ({:.0}M/f)",
                            snap.title_copy_ms, snap.mapped_wait_ms, snap.copy_back_ms, xfer_mb
                        ),
                        format!("SYNC {:.0}%", sync_pct),
                    )
                } else {
                    (
                        format!(
                            "Copy {:.1}ms ({:.0}M/f) | Relay {:.1}ms | GPU {:.0}%",
                            snap.title_copy_ms,
                            snap.title_copy_mb,
                            snap.copy_back_ms,
                            snap.gpu_busy_pct
                        ),
                        format!("SYNC {:.0}%", sync_pct),
                    )
                }
            } else if snap.mapped_wait_ms >= 1.5 {
                (
                    format!(
                        "Copy {:.1} + Back {:.1} + MapW {:.1}ms ({:.0}M/f)",
                        snap.title_copy_ms, snap.copy_back_ms, snap.mapped_wait_ms, xfer_mb
                    ),
                    format!("SYNC {:.0}%", sync_pct),
                )
            } else {
                (
                    format!(
                        "Copy {:.1} + Back {:.1}ms ({:.0}MB/f) | GPU {:.0}%",
                        snap.title_copy_ms, snap.copy_back_ms, xfer_mb, snap.gpu_busy_pct
                    ),
                    format!("SYNC {:.0}%", sync_pct),
                )
            }
        }
        Bottleneck::MemVramBound => {
            if sys.has_gpu_hw
                && sys.gpu_mem_util_pct >= 90.0
                && !is_vram_capacity_pressure(mem, sys)
            {
                (
                    format!(
                        "VRAM BW MC {:.0}% | GPU {:.0}% | Local {:.1}G",
                        sys.gpu_mem_util_pct,
                        sys.gpu_util_pct,
                        mem.vram_local_used_mb / 1024.0
                    ),
                    format!("MC {:.0}%", sys.gpu_mem_util_pct),
                )
            } else {
                let (used_gb, budget_gb, pct) = if mem.vram_local_budget_mb > 1.0 {
                    (
                        mem.vram_local_used_mb / 1024.0,
                        mem.vram_local_budget_mb / 1024.0,
                        100.0 * mem.vram_local_used_mb / mem.vram_local_budget_mb,
                    )
                } else if sys.has_gpu_hw && sys.nvidia_vram_total_mb > 1.0 {
                    (
                        sys.nvidia_vram_used_mb / 1024.0,
                        sys.nvidia_vram_total_mb / 1024.0,
                        100.0 * sys.nvidia_vram_used_mb / sys.nvidia_vram_total_mb,
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                (
                    format!(
                        "VRAM {:.1}/{:.1}G ({:.0}%) | Shared {:.1}G",
                        used_gb,
                        budget_gb,
                        pct,
                        mem.vram_nonlocal_used_mb / 1024.0
                    ),
                    format!("VRAM {:.0}%", pct),
                )
            }
        }
        Bottleneck::MemRamBound => {
            let state = if mem.residency_critical {
                "CRITICAL"
            } else if mem.residency_pressured {
                "PRESSURE"
            } else {
                "SWAPPING"
            };
            let avail_gb = if sys.has_linux_mem && sys.linux_mem_avail_mb > 0.0 {
                sys.linux_mem_avail_mb / 1024.0
            } else {
                mem.ram_avail_mb / 1024.0
            };
            (
                format!(
                    "RAM {state} | Swap {:.0}M | Avail {:.1}G",
                    sys.linux_swap_mb.max(sys.sys_swap_mb),
                    avail_gb
                ),
                state.to_owned(),
            )
        }
        Bottleneck::ShaderCompile => (
            format!(
                "PSO {} queued ({:.1}/s made) | Drop {:.0}/f",
                snap.pipelines_queued, snap.pipelines_made_per_s, snap.draws_dropped_per_frame
            ),
            format!("PSO {}", snap.pipelines_queued),
        ),
        Bottleneck::Balanced => (
            format!(
                "GPU {:.0}% ({:.1}ms) + Sub {:.0}% (Sync {:.0}%)",
                snap.gpu_busy_pct, snap.gpu_busy_ms, submit_pct, sync_pct
            ),
            format!("GPU {:.0}%", snap.gpu_busy_pct),
        ),
    }
}

/// Returns `true` when `live-sys.txt`'s `ts_ms` epoch timestamp is recent
/// relative to `now_epoch_ms` (within `max_age_ms`, tolerating small forward
/// clock skew up to 2 s).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const fn is_sys_telemetry_fresh(
    ts_ms: u64,
    now_epoch_ms: u64,
    max_age_ms: u64,
) -> bool {
    if ts_ms == 0 {
        return false;
    }
    if now_epoch_ms >= ts_ms {
        now_epoch_ms - ts_ms <= max_age_ms
    } else {
        ts_ms - now_epoch_ms <= 2_000
    }
}

/// Parses key=value lines written by `scripts/victory-sampler.sh` (`live-sys.txt`).
pub(crate) fn parse_sys_telemetry(text: &str) -> SystemTelemetry {
    let mut out = SystemTelemetry::default();
    let parse_f64 = |v: &str| -> Option<f64> {
        let x: f64 = v.trim().parse().ok()?;
        (x.is_finite() && x >= 0.0).then_some(x)
    };
    let parse_f32 = |v: &str| -> Option<f32> {
        let x: f32 = v.trim().parse().ok()?;
        (x.is_finite() && x >= 0.0).then_some(x)
    };
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        match key {
            "ts_ms" => {
                if let Ok(x) = val.parse::<u64>() {
                    out.ts_ms = x;
                }
            }
            "rss_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.linux_rss_mb = x;
                    out.has_linux_mem = true;
                }
            }
            "proc_swap_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.linux_swap_mb = x;
                    out.has_linux_mem = true;
                }
            }
            "mem_avail_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.linux_mem_avail_mb = x;
                    out.has_linux_mem = true;
                }
            }
            "sys_swap_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.sys_swap_mb = x;
                    out.has_linux_mem = true;
                }
            }
            "vram_used_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.nvidia_vram_used_mb = x;
                    out.has_gpu_hw = true;
                }
            }
            "vram_total_mb" => {
                if let Some(x) = parse_f64(val) {
                    out.nvidia_vram_total_mb = x;
                }
            }
            "gpu_util_pct" => {
                if let Some(x) = parse_f32(val) {
                    out.gpu_util_pct = x.min(100.0);
                    out.has_gpu_hw = true;
                }
            }
            "gpu_mem_util_pct" => {
                if let Some(x) = parse_f32(val) {
                    out.gpu_mem_util_pct = x.min(100.0);
                    out.has_gpu_hw = true;
                }
            }
            "gpu_clock_mhz" => {
                if let Some(x) = parse_f64(val) {
                    out.gpu_clock_mhz = x as u32;
                    out.has_gpu_hw = true;
                }
            }
            "gpu_temp_c" => {
                if let Some(x) = parse_f32(val) {
                    out.gpu_temp_c = x;
                    out.has_gpu_hw = true;
                }
            }
            "gpu_power_w" => {
                if let Some(x) = parse_f32(val) {
                    out.gpu_power_w = x;
                    out.has_gpu_hw = true;
                }
            }
            "cpu_busy_pct" => {
                if let Some(x) = parse_f32(val) {
                    out.cpu_busy_pct = x.min(100.0);
                    out.has_cpu_hw = true;
                }
            }
            "cpu_busiest_core_pct" => {
                if let Some(x) = parse_f32(val) {
                    out.cpu_busiest_core_pct = x.min(100.0);
                    out.has_cpu_hw = true;
                }
            }
            "cpu_temp_c" => {
                if let Some(x) = parse_f32(val) {
                    out.cpu_temp_c = x;
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steady_sample(frame_ms: f64) -> FrameSample {
        FrameSample {
            frame_ms,
            ..Default::default()
        }
    }

    #[test]
    fn percentiles_stutters_and_ring_wraparound_are_accurate() {
        let mut tracker = MetricsTracker::new();
        // Frame 0 (zero) and NaN/negative inputs must be ignored safely.
        tracker.push(steady_sample(0.0));
        tracker.push(steady_sample(f64::NAN));
        tracker.push(steady_sample(-5.0));
        assert!(!tracker.has_samples());
        let empty =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(empty.fps, 0.0);
        assert_eq!(empty.bottleneck, Bottleneck::WarmingUp);

        // Push HISTORY_LEN + 40 frames (tests ring wraparound) with 3 big spikes
        // (> 1% of 240 frames) in the newest HISTORY_LEN window.
        let total_push = HISTORY_LEN + 40;
        for i in 0..total_push {
            let ms = if i == 100 || i == 150 || i == 180 {
                100.0
            } else {
                16.67
            };
            tracker.push(steady_sample(ms));
        }
        let snap =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(snap.frame_history.len(), HISTORY_LEN);
        assert_eq!(snap.stutters, 3);
        assert_eq!(snap.hitches_10s, 3);
        assert!((snap.cur_ms - 16.67).abs() < 0.01);
        assert!((snap.worst_ms - 100.0).abs() < 0.01);
        assert!((snap.last_hitch_ms - 100.0).abs() < 0.01);
        assert!(snap.last_hitch_ago_s.is_some());
        assert!((snap.fps - 60.0).abs() < 1.0, "fps={}", snap.fps);
        assert!(snap.p99_ms >= 99.0, "p99={}", snap.p99_ms);
        assert!(snap.low_1pct_fps <= 10.5, "1% low={}", snap.low_1pct_fps);
    }

    #[test]
    fn hitch_window_expires_after_10_seconds_and_reports_elapsed_age() {
        let mut tracker = MetricsTracker::new();
        tracker.push_at(steady_sample(20.0), 1_000);
        tracker.push_at(steady_sample(142.5), 2_000);
        tracker.push_at(steady_sample(95.0), 6_000);
        tracker.push_at(steady_sample(20.0), 9_000);

        let s1 = tracker.snapshot_at(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
            9_000,
        );
        assert_eq!(s1.hitches_10s, 2);
        assert!((s1.last_hitch_ms - 95.0).abs() < 0.01);
        assert_eq!(s1.last_hitch_ago_s, Some(3));
        assert!((s1.worst_ms - 142.5).abs() < 0.01);

        // At t = 13_000 ms, the hitch at t = 2_000 ms is 11 s old (expired),
        // while the hitch at t = 6_000 ms is 7 s old (still active).
        let s2 = tracker.snapshot_at(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
            13_000,
        );
        assert_eq!(s2.hitches_10s, 1);
        assert_eq!(s2.last_hitch_ago_s, Some(7));

        // At t = 20_000 ms, both hitches are >10 s old, but last_hitch still reports age.
        let s3 = tracker.snapshot_at(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
            20_000,
        );
        assert_eq!(s3.hitches_10s, 0);
        assert!((s3.last_hitch_ms - 95.0).abs() < 0.01);
        assert_eq!(s3.last_hitch_ago_s, Some(14));
    }

    #[test]
    fn classifies_gpu_bound_correctly() {
        let mut tracker = MetricsTracker::new();
        for _ in 0..10 {
            tracker.push(FrameSample {
                frame_ms: 40.0,
                submit_busy_ms: 14.0,
                gpu_idle_ms: 1.0,
                gpu_idle_behind_us_ms: 0.5,
                waits_for_gpu_ms: 18.0,
                draws: 9000,
                ..Default::default()
            });
        }
        let sys = SystemTelemetry {
            has_gpu_hw: true,
            gpu_util_pct: 99.0,
            gpu_mem_util_pct: 60.0,
            ..Default::default()
        };
        let snap = tracker.snapshot((2560, 1440), MemorySnapshot::default(), sys);
        assert_eq!(snap.bottleneck, Bottleneck::GpuBound);
    }

    #[test]
    fn classifies_gta6_mem_sync_bound_from_real_gameplay_profile() {
        // Real GTA 6 gameplay numbers observed on RTX 5080 (frames 3020-3098).
        let mut tracker = MetricsTracker::new();
        for _ in 0..15 {
            tracker.push(FrameSample {
                frame_ms: 51.0,
                target_interval_ms: 16.67,
                submit_busy_ms: 41.0,
                gpu_idle_ms: 8.5,
                gpu_idle_behind_us_ms: 8.0,
                waits_for_gpu_ms: 0.0,
                title_copy_ms: 17.0,
                title_copy_mb: 160.0,
                texture_refresh_ms: 0.4,
                texture_mb: 20.0,
                copy_back_ms: 19.8,
                copy_back_mb: 41.0,
                card_up_mb: 98.0,
                draws: 9500,
                ..Default::default()
            });
        }
        let mem = MemorySnapshot {
            vram_local_used_mb: 11650.0,
            vram_local_budget_mb: 15200.0,
            ..Default::default()
        };
        let sys = SystemTelemetry {
            has_gpu_hw: true,
            gpu_util_pct: 91.0,
            gpu_mem_util_pct: 55.0,
            cpu_busy_pct: 21.0,
            cpu_busiest_core_pct: 54.0,
            has_cpu_hw: true,
            ..Default::default()
        };
        let snap = tracker.snapshot((2560, 1440), mem, sys);
        assert_eq!(snap.bottleneck, Bottleneck::MemSyncBound);
        assert!(snap.bottleneck_detail.contains("Copy"));
    }

    #[test]
    fn mapped_residency_wait_stalls_surface_in_metrics_and_mem_sync() {
        let mut tracker = MetricsTracker::new();
        for _ in 0..10 {
            tracker.push(FrameSample {
                frame_ms: 50.0,
                submit_busy_ms: 32.0,
                gpu_idle_ms: 14.0,
                gpu_idle_behind_us_ms: 12.0,
                title_copy_ms: 4.0,
                copy_back_ms: 4.0,
                mapped_wait_count: 3,
                mapped_wait_ms: 20.0,
                sweep_ms: 2.5,
                ..Default::default()
            });
        }
        let snap =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(snap.bottleneck, Bottleneck::MemSyncBound);
        assert!(snap.bottleneck_detail.contains("MapW"));
        assert!((snap.mapped_wait_ms - 20.0).abs() < 0.01);
        assert!((snap.mapped_stalls_per_s - 60.0).abs() < 0.1);
        assert!((snap.sweep_ms - 2.5).abs() < 0.01);
    }

    #[test]
    fn classifies_cpu_submit_and_cpu_game_and_frame_paced() {
        // CPU Submit bound (non-copy heavy submit thread starving GPU).
        let mut sub_tracker = MetricsTracker::new();
        for _ in 0..10 {
            sub_tracker.push(FrameSample {
                frame_ms: 45.0,
                submit_busy_ms: 35.0,
                gpu_idle_ms: 18.0,
                gpu_idle_behind_us_ms: 16.0,
                title_copy_ms: 2.0,
                copy_back_ms: 1.5,
                ..Default::default()
            });
        }
        let s1 = sub_tracker.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert_eq!(s1.bottleneck, Bottleneck::CpuSubmitBound);

        // CPU Game bound (GPU idle waiting for title, not frame-paced).
        let mut game_tracker = MetricsTracker::new();
        for _ in 0..10 {
            game_tracker.push(FrameSample {
                frame_ms: 45.0,
                target_interval_ms: 16.67,
                submit_busy_ms: 6.0,
                gpu_idle_ms: 28.0,
                gpu_idle_behind_us_ms: 2.0,
                ..Default::default()
            });
        }
        let s2 = game_tracker.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert_eq!(s2.bottleneck, Bottleneck::CpuGameBound);

        // Frame-paced at 30 FPS (loading/menu screens).
        let mut cap_tracker = MetricsTracker::new();
        for _ in 0..10 {
            cap_tracker.push(FrameSample {
                frame_ms: 33.32,
                target_interval_ms: 33.33,
                submit_busy_ms: 0.6,
                gpu_idle_ms: 31.4,
                gpu_idle_behind_us_ms: 0.5,
                ..Default::default()
            });
        }
        let s3 = cap_tracker.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert_eq!(s3.bottleneck, Bottleneck::FramePaced);
    }

    #[test]
    fn classifies_vram_spill_ram_pressure_and_shader_compile_immediately() {
        let mut tracker = MetricsTracker::new();
        for _ in 0..10 {
            tracker.push(FrameSample {
                frame_ms: 30.0,
                submit_busy_ms: 10.0,
                gpu_idle_ms: 1.0,
                waits_for_gpu_ms: 12.0,
                ..Default::default()
            });
        }
        // Establish GpuBound baseline.
        let s0 =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(s0.bottleneck, Bottleneck::GpuBound);

        // Normal DXGI NonLocal host-RAM staging (~7 GiB) with healthy local VRAM
        // (78% = 11.4/14.6 GiB) must NOT trigger a false MemVramBound alarm.
        let healthy_shared_mem = MemorySnapshot {
            vram_local_used_mb: 11_670.0,
            vram_local_budget_mb: 14_950.0,
            vram_nonlocal_budget_mb: 65_536.0,
            vram_nonlocal_used_mb: 7_168.0,
            ..Default::default()
        };
        let s_ok =
            tracker.snapshot((3840, 2160), healthy_shared_mem, SystemTelemetry::default());
        assert_eq!(s_ok.bottleneck, Bottleneck::GpuBound);

        // VRAM memory-controller saturation with normal 7 GiB NonLocal must report
        // bandwidth (MC %), not capacity/spill (verify via classify_raw directly so
        // hysteresis cannot mask transitions).
        let mut mc_snap = s_ok.clone();
        mc_snap.sys = SystemTelemetry {
            has_gpu_hw: true,
            gpu_util_pct: 80.0,
            gpu_mem_util_pct: 95.0,
            nvidia_vram_used_mb: 11_670.0,
            nvidia_vram_total_mb: 16_303.0,
            ..Default::default()
        };
        let (mc_kind, mc_detail, mc_tag) = classify_raw(&mc_snap, 10);
        assert_eq!(mc_kind, Bottleneck::MemVramBound);
        assert!(
            mc_detail.contains("VRAM BW MC 95%"),
            "unexpected MC detail: {mc_detail}"
        );
        assert_eq!(mc_tag, "MC 95%");

        // NonLocal exceeding >= 92% of its own DXGI budget triggers MemVramBound.
        let mut nl_snap = s_ok.clone();
        nl_snap.memory = MemorySnapshot {
            vram_local_used_mb: 10_000.0,
            vram_local_budget_mb: 15_000.0,
            vram_nonlocal_budget_mb: 8_000.0,
            vram_nonlocal_used_mb: 7_500.0,
            ..Default::default()
        };
        assert_eq!(classify_raw(&nl_snap, 10).0, Bottleneck::MemVramBound);

        // Real local VRAM pressure (92% local + >= 1 GiB NonLocal) overrides
        // GpuBound immediately on the tracker (urgent).
        let pressured_mem = MemorySnapshot {
            vram_local_used_mb: 13800.0,
            vram_local_budget_mb: 15000.0,
            vram_nonlocal_budget_mb: 65_536.0,
            vram_nonlocal_used_mb: 1536.0,
            ..Default::default()
        };
        let s_vram = tracker.snapshot((2560, 1440), pressured_mem, SystemTelemetry::default());
        assert_eq!(s_vram.bottleneck, Bottleneck::MemVramBound);
        assert!(
            s_vram.bottleneck_detail.contains("Shared 1.5G"),
            "expected Shared label in {}",
            s_vram.bottleneck_detail
        );
        assert_eq!(s_vram.bottleneck_right_tag, "VRAM 92%");

        // Host RAM pressure overrides immediately.
        let ram_mem = MemorySnapshot {
            residency_pressured: true,
            ram_avail_mb: 2100.0,
            ..Default::default()
        };
        let s_ram = tracker.snapshot((2560, 1440), ram_mem, SystemTelemetry::default());
        assert_eq!(s_ram.bottleneck, Bottleneck::MemRamBound);

        // Shader compile queue overrides immediately.
        tracker.push(FrameSample {
            frame_ms: 35.0,
            pipelines_queued: 64,
            ..Default::default()
        });
        let s_pso =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(s_pso.bottleneck, Bottleneck::ShaderCompile);
    }

    #[test]
    fn hysteresis_prevents_single_tick_flicker_for_non_urgent_transitions() {
        let mut tracker = MetricsTracker::new();
        for _ in 0..10 {
            tracker.push(FrameSample {
                frame_ms: 40.0,
                submit_busy_ms: 10.0,
                gpu_idle_ms: 1.0,
                waits_for_gpu_ms: 15.0,
                ..Default::default()
            });
        }
        assert_eq!(
            tracker
                .snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default())
                .bottleneck,
            Bottleneck::GpuBound
        );

        // Switch underlying workload to CpuGameBound (>1 s of 45ms frames flushes the 1 s window).
        for _ in 0..30 {
            tracker.push(FrameSample {
                frame_ms: 45.0,
                target_interval_ms: 16.67,
                submit_busy_ms: 4.0,
                gpu_idle_ms: 30.0,
                gpu_idle_behind_us_ms: 1.0,
                ..Default::default()
            });
        }
        // First 2 ticks stay GpuBound; 3rd tick commits CpuGameBound.
        assert_eq!(
            tracker
                .snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default())
                .bottleneck,
            Bottleneck::GpuBound
        );
        assert_eq!(
            tracker
                .snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default())
                .bottleneck,
            Bottleneck::GpuBound
        );
        assert_eq!(
            tracker
                .snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default())
                .bottleneck,
            Bottleneck::CpuGameBound
        );
    }

    #[test]
    fn parses_linux_sidecar_telemetry_and_checks_staleness() {
        let raw = "\
ts_ms=1796177750123
rss_mb=32189
proc_swap_mb=12
mem_avail_mb=94760
sys_swap_mb=7
vram_used_mb=13302
vram_total_mb=16303
gpu_util_pct=93
gpu_mem_util_pct=68
gpu_clock_mhz=2827
gpu_temp_c=45.2
gpu_power_w=241.5
cpu_busy_pct=23
cpu_busiest_core_pct=55
cpu_temp_c=61.5
bad_val=NaN
unknown_key=123
";
        let t = parse_sys_telemetry(raw);
        assert!(t.has_gpu_hw);
        assert!(t.has_cpu_hw);
        assert!(t.has_linux_mem);
        assert_eq!(t.ts_ms, 1_796_177_750_123);
        assert_eq!(t.gpu_clock_mhz, 2827);
        assert!((t.gpu_util_pct - 93.0).abs() < 0.01);
        assert!((t.gpu_mem_util_pct - 68.0).abs() < 0.01);
        assert!((t.gpu_power_w - 241.5).abs() < 0.01);
        assert!((t.cpu_busiest_core_pct - 55.0).abs() < 0.01);
        assert!((t.cpu_temp_c - 61.5).abs() < 0.01);
        assert!((t.linux_rss_mb - 32189.0).abs() < 0.01);

        // Freshness / staleness validation.
        assert!(!is_sys_telemetry_fresh(0, 1_796_177_750_123, MAX_SYS_TELEMETRY_AGE_MS));
        assert!(is_sys_telemetry_fresh(
            t.ts_ms,
            t.ts_ms + 1_200,
            MAX_SYS_TELEMETRY_AGE_MS
        ));
        assert!(is_sys_telemetry_fresh(
            t.ts_ms,
            t.ts_ms + MAX_SYS_TELEMETRY_AGE_MS,
            MAX_SYS_TELEMETRY_AGE_MS
        ));
        assert!(!is_sys_telemetry_fresh(
            t.ts_ms,
            t.ts_ms + MAX_SYS_TELEMETRY_AGE_MS + 1,
            MAX_SYS_TELEMETRY_AGE_MS
        ));
        assert!(is_sys_telemetry_fresh(
            t.ts_ms + 500,
            t.ts_ms,
            MAX_SYS_TELEMETRY_AGE_MS
        ));
        assert!(!is_sys_telemetry_fresh(
            t.ts_ms + 10_000,
            t.ts_ms,
            MAX_SYS_TELEMETRY_AGE_MS
        ));

        // Malformed / negative values must not set garbage.
        let bad = "gpu_util_pct=-5\ngpu_temp_c=NaN\nrss_mb=inf\n";
        let b = parse_sys_telemetry(bad);
        assert!(!b.has_gpu_hw);
        assert!(!b.has_linux_mem);
    }

    #[test]
    fn cpu_and_gpu_name_cleaning_works() {
        assert_eq!(
            clean_cpu_brand("AMD Ryzen(TM) 7 9800X3D 8-Core Processor   "),
            "AMD Ryzen 7 9800X3D 8-Core"
        );
        assert_eq!(
            clean_cpu_brand("Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz"),
            "Intel Core i9-14900K"
        );
        assert_eq!(
            short_cpu_name("AMD Ryzen 7 9800X3D 8-Core"),
            "AMD Ryzen 7 9800X3D"
        );
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 5080"), "RTX 5080");
        assert_eq!(
            short_gpu_name("AMD Radeon RX 9070 XT (RADV GFX1201)"),
            "RX 9070 XT (RADV GFX1201)"
        );
        assert!(!cpu_brand_name().is_empty());
    }

    #[test]
    fn accurate_frametimes_fps_agreement_and_frame_paced_across_30_to_240_fps() {
        for (target_fps, expected_detail_ms) in [
            (30.0, "33.3ms"),
            (60.0, "16.7ms"),
            (100.0, "10.0ms"),
            (144.0, "6.94ms"),
            (240.0, "4.17ms"),
        ] {
            let interval_ms = 1000.0 / target_fps;
            let mut tracker = MetricsTracker::new();
            for _ in 0..HISTORY_LEN {
                tracker.push(FrameSample {
                    frame_ms: interval_ms,
                    target_interval_ms: interval_ms,
                    submit_busy_ms: interval_ms * 0.15,
                    gpu_idle_ms: interval_ms * 0.60,
                    gpu_idle_behind_us_ms: interval_ms * 0.05,
                    ..Default::default()
                });
            }
            let snap = tracker.snapshot(
                (2560, 1440),
                MemorySnapshot::default(),
                SystemTelemetry::default(),
            );
            assert!(
                (snap.avg_ms - interval_ms).abs() < 1e-4,
                "{target_fps} FPS avg_ms={}",
                snap.avg_ms
            );
            assert!(
                (snap.cur_ms - interval_ms).abs() < 1e-4,
                "{target_fps} FPS cur_ms={}",
                snap.cur_ms
            );
            assert!(
                (snap.fps - target_fps).abs() < 1e-3,
                "{target_fps} FPS got {}",
                snap.fps
            );
            assert!(
                (snap.fps * snap.avg_ms - 1000.0).abs() < 1e-6,
                "{target_fps} FPS/ms mismatch: fps={} avg_ms={}",
                snap.fps,
                snap.avg_ms
            );
            assert!(
                (snap.low_1pct_fps * snap.p99_ms - 1000.0).abs() < 1e-6,
                "{target_fps} 1%L/p99 mismatch"
            );
            assert_eq!(snap.stutters, 0, "{target_fps} FPS steady had stutters");
            assert_eq!(
                snap.bottleneck,
                Bottleneck::FramePaced,
                "{target_fps} FPS should classify as FramePaced"
            );
            assert!(
                snap.bottleneck_detail.contains(expected_detail_ms),
                "{target_fps} FPS detail {:?} missing {expected_detail_ms}",
                snap.bottleneck_detail
            );
        }
    }

    #[test]
    fn wall_clock_window_recovers_after_hitch_and_detects_high_fps_stutters() {
        let mut tracker = MetricsTracker::new();
        // Establish steady 20 FPS (50 ms) GPU-bound baseline.
        for _ in 0..20 {
            tracker.push(FrameSample {
                frame_ms: 50.0,
                submit_busy_ms: 15.0,
                gpu_idle_ms: 1.0,
                waits_for_gpu_ms: 20.0,
                ..Default::default()
            });
        }
        let base =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(base.bottleneck, Bottleneck::GpuBound);

        // Inject a 1200 ms loading hitch (> AVG_WINDOW_MS so the 1 s window holds 1 frame).
        // Must accurately reflect the hitch without reverting bottleneck to WarmingUp.
        tracker.push(FrameSample {
            frame_ms: 1200.0,
            submit_busy_ms: 150.0,
            gpu_idle_ms: 1000.0,
            ..Default::default()
        });
        let during =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert!((during.cur_ms - 1200.0).abs() < 0.01);
        assert!((during.avg_ms - 1200.0).abs() < 0.01);
        assert!((during.fps * during.avg_ms - 1000.0).abs() < 1e-6);
        assert_eq!(during.hitches_10s, 1);
        assert_ne!(during.bottleneck, Bottleneck::WarmingUp);

        // After 1.0 s (20 frames at 50 ms), FPS/AVG completely recover while
        // worst_ms & hitches_10s still retain the spike.
        for _ in 0..20 {
            tracker.push(FrameSample {
                frame_ms: 50.0,
                submit_busy_ms: 15.0,
                gpu_idle_ms: 1.0,
                waits_for_gpu_ms: 20.0,
                ..Default::default()
            });
        }
        let recovered =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert!((recovered.cur_ms - 50.0).abs() < 0.01);
        assert!((recovered.avg_ms - 50.0).abs() < 0.01);
        assert!((recovered.fps - 20.0).abs() < 0.01);
        assert!((recovered.worst_ms - 1200.0).abs() < 0.01);
        assert_eq!(recovered.hitches_10s, 1);

        // At 240 FPS (4.17 ms), a 20 ms (~5x) spike must be counted as a stutter.
        let mut hi = MetricsTracker::new();
        for i in 0..HISTORY_LEN {
            let ms = if i == 120 { 20.0 } else { 1000.0 / 240.0 };
            hi.push(steady_sample(ms));
        }
        let hi_snap =
            hi.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        assert_eq!(hi_snap.stutters, 1);
        assert!((hi_snap.worst_ms - 20.0).abs() < 0.01);
        assert!((hi_snap.cur_ms - 1000.0 / 240.0).abs() < 0.01);
    }

    #[test]
    fn separates_gpu_idle_into_behind_us_paced_and_other_cleanly() {
        // 1. 30 FPS paced menu/loading: idle outside submit goes to `paced`, NOT `other`.
        let mut paced30 = MetricsTracker::new();
        for _ in 0..30 {
            paced30.push(FrameSample {
                frame_ms: 33.33,
                target_interval_ms: 33.33,
                submit_busy_ms: 0.6,
                gpu_idle_ms: 31.5,
                gpu_idle_behind_us_ms: 0.5,
                ..Default::default()
            });
        }
        let s30 = paced30.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert_eq!(s30.bottleneck, Bottleneck::FramePaced);
        assert!((s30.gpu_idle_behind_ms - 0.5).abs() < 1e-4);
        assert!((s30.gpu_idle_paced_ms - 31.0).abs() < 1e-4);
        assert!(s30.gpu_idle_other_ms.abs() < 1e-6);
        assert!(
            ((s30.gpu_busy_ms
                + s30.gpu_idle_behind_ms
                + s30.gpu_idle_paced_ms
                + s30.gpu_idle_other_ms)
                - s30.avg_ms)
                .abs()
                < 1e-6
        );

        // 2. 240 FPS paced screen (4.17 ms): idle sleep goes to `paced`, zero `other`.
        let mut paced240 = MetricsTracker::new();
        for _ in 0..HISTORY_LEN {
            paced240.push(FrameSample {
                frame_ms: 4.17,
                target_interval_ms: 4.167,
                submit_busy_ms: 0.10,
                gpu_idle_ms: 3.92,
                gpu_idle_behind_us_ms: 0.06,
                ..Default::default()
            });
        }
        let s240 = paced240.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert_eq!(s240.bottleneck, Bottleneck::FramePaced);
        assert!((s240.gpu_idle_behind_ms - 0.06).abs() < 1e-4);
        assert!((s240.gpu_idle_paced_ms - 3.86).abs() < 1e-4);
        assert!(s240.gpu_idle_other_ms.abs() < 1e-6);

        // 3. Unpaced gameplay with off-submit worker/title idle: goes to `other`, zero `paced`.
        let mut unpaced = MetricsTracker::new();
        for _ in 0..25 {
            unpaced.push(FrameSample {
                frame_ms: 48.8,
                target_interval_ms: 4.167,
                submit_busy_ms: 31.7,
                gpu_idle_ms: 27.75,
                gpu_idle_behind_us_ms: 18.5,
                ..Default::default()
            });
        }
        let su = unpaced.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert!((su.gpu_idle_behind_ms - 18.5).abs() < 1e-4);
        assert!(su.gpu_idle_paced_ms.abs() < 1e-6);
        assert!((su.gpu_idle_other_ms - 9.25).abs() < 1e-4);
        assert!(
            ((su.gpu_busy_ms
                + su.gpu_idle_behind_ms
                + su.gpu_idle_paced_ms
                + su.gpu_idle_other_ms)
                - su.avg_ms)
                .abs()
                < 1e-6
        );

        // 4. Mixed transition window (half 30 FPS paced + half unpaced slow frames):
        // paced frames keep their idle in `paced`, unpaced frames in `other`, exact sum preserved.
        let mut mixed = MetricsTracker::new();
        for _ in 0..10 {
            mixed.push(FrameSample {
                frame_ms: 33.33,
                target_interval_ms: 33.33,
                submit_busy_ms: 0.6,
                gpu_idle_ms: 31.5,
                gpu_idle_behind_us_ms: 0.5,
                ..Default::default()
            });
        }
        for _ in 0..10 {
            mixed.push(FrameSample {
                frame_ms: 60.0,
                target_interval_ms: 33.33,
                submit_busy_ms: 20.0,
                gpu_idle_ms: 25.0,
                gpu_idle_behind_us_ms: 10.0,
                ..Default::default()
            });
        }
        let sm = mixed.snapshot(
            (2560, 1440),
            MemorySnapshot::default(),
            SystemTelemetry::default(),
        );
        assert!((sm.gpu_idle_behind_ms - 5.25).abs() < 1e-4);
        assert!((sm.gpu_idle_paced_ms - 15.5).abs() < 1e-4);
        assert!((sm.gpu_idle_other_ms - 7.5).abs() < 1e-4);
        assert!(
            ((sm.gpu_busy_ms
                + sm.gpu_idle_behind_ms
                + sm.gpu_idle_paced_ms
                + sm.gpu_idle_other_ms)
                - sm.avg_ms)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn high_fps_60_to_300_metrics_percentiles_and_gpu_bound_scale_cleanly() {
        for target_fps in [60.0f64, 90.0, 100.0, 120.0, 144.0, 180.0, 240.0, 300.0] {
            let base_ms = 1000.0 / target_fps;
            let p95_ms = base_ms * 1.15;
            let p99_ms = base_ms * 1.60;
            let spike_ms = (base_ms * 3.5).max(base_ms + 10.0);

            let mut tracker = MetricsTracker::new();
            // Fill full HISTORY_LEN (240):
            // - 227 frames at base_ms
            // - 10 frames at p95_ms (indices 227..=236 -> P95 at sorted[228])
            // - 2 frames at p99_ms (indices 237..=238 -> P99 at sorted[237])
            // - 1 frame at spike_ms (index 239 -> MAX & P99.9 at sorted[239])
            for i in 0..HISTORY_LEN {
                let frame_ms = if i == 10 {
                    spike_ms
                } else if i == 40 || i == 80 {
                    p99_ms
                } else if i % 24 == 5 {
                    p95_ms
                } else {
                    base_ms
                };
                tracker.push(FrameSample {
                    frame_ms,
                    target_interval_ms: base_ms,
                    submit_busy_ms: frame_ms * 0.70,
                    gpu_idle_ms: frame_ms * 0.04,
                    gpu_idle_behind_us_ms: frame_ms * 0.02,
                    waits_for_gpu_ms: frame_ms * 0.18,
                    ..Default::default()
                });
            }
            let snap = tracker.snapshot(
                (3840, 2160),
                MemorySnapshot::default(),
                SystemTelemetry::default(),
            );
            assert!(
                (snap.p95_ms - p95_ms).abs() < 1e-6,
                "{target_fps} FPS: expected p95={p95_ms:.3}, got {:.3}",
                snap.p95_ms
            );
            assert!(
                (snap.p99_ms - p99_ms).abs() < 1e-6,
                "{target_fps} FPS: expected p99={p99_ms:.3}, got {:.3}",
                snap.p99_ms
            );
            assert!(
                (snap.worst_ms - spike_ms).abs() < 1e-6,
                "{target_fps} FPS: expected worst={spike_ms:.3}, got {:.3}",
                snap.worst_ms
            );
            assert!(
                (snap.low_1pct_fps - 1000.0 / p99_ms).abs() < 1e-3,
                "{target_fps} FPS: 1%L mismatch"
            );
            assert!(
                (snap.low_01pct_fps - 1000.0 / spike_ms).abs() < 1e-3,
                "{target_fps} FPS: 0.1%L mismatch"
            );
            assert!(
                (snap.fps - 1000.0 / snap.avg_ms).abs() < 1e-6,
                "{target_fps} FPS: FPS/avg_ms disagreement"
            );
            assert_eq!(
                snap.stutters, 1,
                "{target_fps} FPS: expected only the single big spike to count as a stutter"
            );
            assert_eq!(
                snap.bottleneck,
                Bottleneck::GpuBound,
                "{target_fps} FPS: high-overlap GPU-waiting frame must classify as GpuBound"
            );
        }
    }

    #[test]
    fn async_relay_does_not_double_count_concurrent_copy_back_into_mem_sync() {
        let relay_mem = MemorySnapshot {
            vram_local_used_mb: 11_162.0,
            vram_local_budget_mb: 14_541.0,
            vram_nonlocal_budget_mb: 65_536.0,
            vram_nonlocal_used_mb: 7_066.0,
            relay_active: true,
            ..Default::default()
        };

        // 1. Exact Wave 3 `035439` f=7919 profile (`wave3-overlay.png`):
        //    Copy (11.38ms) + TexRef (0.15ms) + MapWait (0.28ms) = 11.81ms on `victory-submit`
        //    (40.6% of Submit=29.11ms), while RelayBack (14.95ms) runs concurrently on the relay
        //    thread. Must NOT sum to 26.8ms / SYNC 60%; true limiter is CpuSubmitBound (SUB 65%).
        let mut t1 = MetricsTracker::new();
        for _ in 0..23 {
            t1.push(FrameSample {
                frame_ms: 44.70,
                target_interval_ms: 4.167,
                submit_busy_ms: 29.11,
                gpu_idle_ms: 8.58,
                gpu_idle_behind_us_ms: 5.17,
                waits_for_gpu_ms: 1.53,
                title_copy_ms: 11.38,
                title_copy_mb: 132.9,
                texture_refresh_ms: 0.15,
                copy_back_ms: 14.95,
                copy_back_mb: 36.8,
                mapped_wait_ms: 0.28,
                draws: 8300,
                ..Default::default()
            });
        }
        let s1 = t1.snapshot((3840, 2160), relay_mem, SystemTelemetry::default());
        assert!((s1.mem_sync_ms - 11.81).abs() < 1e-4, "got {}", s1.mem_sync_ms);
        assert_eq!(s1.bottleneck, Bottleneck::CpuSubmitBound);
        assert_eq!(s1.bottleneck_right_tag, "SUB 65%");

        // 2. Steady `035439` median profile under async relay: Balanced CPU/GPU with
        //    honest on-submit `Sync 32%` (never summing concurrent RelayBack to `Sync 72%`).
        let mut t2 = MetricsTracker::new();
        for _ in 0..25 {
            t2.push(FrameSample {
                frame_ms: 35.13,
                submit_busy_ms: 28.17,
                gpu_idle_ms: 0.26,
                gpu_idle_behind_us_ms: 0.13,
                title_copy_ms: 11.32,
                copy_back_ms: 13.96,
                ..Default::default()
            });
        }
        let s2 = t2.snapshot((3840, 2160), relay_mem, SystemTelemetry::default());
        assert_eq!(s2.bottleneck, Bottleneck::Balanced);
        assert!(
            s2.bottleneck_detail.contains("Sync 32%"),
            "expected honest on-submit Sync 32% in {}",
            s2.bottleneck_detail
        );

        // 3. Heavy on-submit Copy under async relay still triggers MemSyncBound, with
        //    honest on-submit SYNC % and separated `| Relay` readout (never `Copy + Back`).
        let mut t3 = MetricsTracker::new();
        for _ in 0..15 {
            t3.push(FrameSample {
                frame_ms: 45.0,
                submit_busy_ms: 32.0,
                gpu_idle_ms: 7.0,
                gpu_idle_behind_us_ms: 6.0,
                title_copy_ms: 22.0,
                title_copy_mb: 160.0,
                copy_back_ms: 15.0,
                copy_back_mb: 40.0,
                ..Default::default()
            });
        }
        let s3 = t3.snapshot((3840, 2160), relay_mem, SystemTelemetry::default());
        assert_eq!(s3.bottleneck, Bottleneck::MemSyncBound);
        assert_eq!(s3.bottleneck_right_tag, "SYNC 49%");
        assert!(
            s3.bottleneck_detail.contains("Copy 22.0ms")
                && s3.bottleneck_detail.contains("Relay 15.0ms"),
            "unexpected relay sync detail: {}",
            s3.bottleneck_detail
        );

        // 4. Saturated async relay thread (>= 65% of frame, >= 8ms) with GPU not
        //    saturated triggers MemSyncBound with dedicated `RELAY XX%` tag.
        let mut t4 = MetricsTracker::new();
        for _ in 0..15 {
            t4.push(FrameSample {
                frame_ms: 30.0,
                submit_busy_ms: 14.0,
                gpu_idle_ms: 6.0,
                gpu_idle_behind_us_ms: 2.0,
                title_copy_ms: 5.0,
                copy_back_ms: 22.0,
                copy_back_mb: 48.0,
                ..Default::default()
            });
        }
        let s4 = t4.snapshot((3840, 2160), relay_mem, SystemTelemetry::default());
        assert_eq!(s4.bottleneck, Bottleneck::MemSyncBound);
        assert_eq!(s4.bottleneck_right_tag, "RELAY 73%");
        assert!(
            s4.bottleneck_detail.contains("RelayBack 22.0ms"),
            "unexpected relay-bound detail: {}",
            s4.bottleneck_detail
        );
    }
}
