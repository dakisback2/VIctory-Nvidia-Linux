//! Typed runtime configuration for `victory-gpu`.
//!
//! Centralizes active `VICTORY_*` environment knobs and their production
//! defaults (Linux / Proton + NVIDIA RTX). Every setting remains overridable
//! through its environment variable; unit-test builds keep background worker
//! threads and async flight modes off by default unless explicitly requested
//! via environment variables so GPU/CPU unit tests stay deterministic.

use std::sync::OnceLock;

/// Ambient indirect-lighting fallback mode (`VICTORY_AMBIENT`).
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum AmbientMode {
    Off,
    Estimate(f32),
    Constant(f32),
}

/// Frame-pacing override (`VICTORY_FPS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FramePace {
    /// Obey the frame interval the title sets via `SetFrameIntervalX` (`0` / `native`).
    Native,
    /// Unlock slower console caps (e.g. 30 Hz) up to at least `fps` Hz without slowing down
    /// titles that already request a higher refresh rate (production default: `AtLeast(240)`).
    AtLeast(u32),
    /// Pace explicitly at `fps` Hz regardless of what the title requested (`1..=1000`).
    Target(u32),
    /// Do not sleep on frame-event waits (`uncapped` / `unlimited` / `off`).
    Uncapped,
}

/// Parsed, immutable runtime configuration for `victory-gpu`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuConfig {
    /// Display mode reported to the title via DXGI (`VICTORY_DISPLAY_MODE`, default `2560x1440`).
    pub(crate) display_mode: (u32, u32),
    /// Frame-pacing target (`VICTORY_FPS`, default `AtLeast(240)` in non-test, `Native` in tests).
    pub(crate) frame_pace: FramePace,
    /// Whether hardware DXR 1.1 RT refit is enabled (`VICTORY_HW_RT_REFIT`, default `true`).
    #[cfg(windows)]
    pub(crate) hw_rt_refit: bool,
    /// Indirect-light stand-in mode (`VICTORY_AMBIENT`; default `Off` when HW RT is on,
    /// `Estimate(1.2)` when HW RT is off).
    #[cfg(windows)]
    pub(crate) ambient: AmbientMode,
    /// Air-scattering ceiling multiple (`VICTORY_AMBIENT_AIR`, default `1.5`).
    #[cfg(windows)]
    pub(crate) ambient_air: f32,
    /// Missed RT specular ceiling multiple (`VICTORY_AMBIENT_SPECULAR`, default `1.5`).
    #[cfg(windows)]
    pub(crate) ambient_specular: f32,
    /// 3D alpha/particle irradiance ceiling multiple (`VICTORY_AMBIENT_ALPHA`, default `1.5`).
    #[cfg(windows)]
    pub(crate) ambient_alpha: f32,
    /// Crease-shading strength and radius in metres (`VICTORY_AMBIENT_SHADE`, default `[1.0, 0.6]`).
    #[cfg(windows)]
    pub(crate) ambient_shade: [f32; 2],
    /// Force `CULL_MODE_NONE` on all graphics pipelines (`VICTORY_CULL_NONE`, default `false`).
    #[cfg(windows)]
    pub(crate) cull_none: bool,
    /// Record title pipelines for `victory warm --used` (`VICTORY_PIPELINE_BOOK`, default `true` in non-test).
    #[cfg(windows)]
    pub(crate) pipeline_book: bool,
    /// Relay stage (`VICTORY_RELAY`: `0` off, `1` whole-line waits, `2` targeted waits; default `2` in non-test).
    #[cfg(windows)]
    pub(crate) relay_stage: u8,
    /// Fetch card-copy writebacks on a dedicated copy queue (`VICTORY_RELAY_COPY`, default `true`).
    #[cfg(windows)]
    pub(crate) relay_copy: bool,
    /// Run post-submission `CARD_COMPARE` dispatches (`>= 64` pieces / 4 MiB) on
    /// a dedicated `NORMAL`-priority async compute queue when `VICTORY_RELAY` is
    /// active (`VICTORY_ASYNC_COMPARE=1`, default `false` — RTX 5080 A/B bisect
    /// in runs `20261202-033323` vs `033803` showed cross-queue fence waits
    /// regressed `p99` +33.7 ms and `idle` 2.5x despite zero Xids).
    #[cfg(windows)]
    pub(crate) async_compare: bool,
    /// Stage `send::Own` H2D uploads (`>= 64 KiB`) from SysRAM `UPLOAD` heap to
    /// a pooled private `DEFAULT` VRAM buffer on a dedicated `NORMAL`-priority
    /// Copy queue when `VICTORY_RELAY` is active (`VICTORY_ASYNC_UPLOAD=1`,
    /// default `false` — opt-in after RTX 5080 A/B runs `20261202-032810` vs
    /// `033323` showed neutral `gpuB` at `32.01 vs 32.08 ms`).
    #[cfg(windows)]
    pub(crate) async_upload: bool,
    /// Stage C lazy demand-readback (`VICTORY_LAZY_LAND=1`, default `false` —
    /// opt-in for RTX 5080 A/B verification): defers eager Copy-Queue DMA +
    /// 16-thread CPU merge on cold interior 64 KiB blocks of `>= 16 MiB` carded
    /// shadows by arming them `PAGE_NOACCESS` until actually touched on CPU.
    #[cfg(windows)]
    pub(crate) lazy_land: bool,
    /// Multi-threaded shadow copy-back scanning (`VICTORY_WIDE_BACK`, default `true`).
    #[cfg(windows)]
    pub(crate) wide_back: bool,
    /// Coalesce adjacent piece rehashes before submissions (`VICTORY_CARD_REHASH_RUNS`, default `true`).
    #[cfg(windows)]
    pub(crate) card_rehash_runs: bool,
    /// Coalesce contiguous recorded title buffer copies (`VICTORY_JOIN_COPIES`, default `true`).
    #[cfg(windows)]
    pub(crate) join_copies: bool,
    /// Max queued submission parts joined into one preparation (`VICTORY_JOIN_PARTS`, default `12`).
    #[cfg(windows)]
    pub(crate) join_parts: usize,
    /// Max lists joined into one preparation (`VICTORY_JOIN_LISTS`, default `64`).
    #[cfg(windows)]
    pub(crate) join_lists: usize,
    /// Card-side submission-step stage (`VICTORY_CARD_STEPS`: `0`/`1`/`2`; default `2` in non-test).
    #[cfg(windows)]
    pub(crate) card_steps: u32,
    /// Keep GPU clocks awake between submissions (`VICTORY_CARD_AWAKE`, default `true` in non-test).
    #[cfg(windows)]
    pub(crate) card_awake: bool,
    /// Settle in-flight submissions synchronously on present (`VICTORY_SETTLE_PRESENT`, default `false`).
    #[cfg(windows)]
    pub(crate) settle_present: bool,
    /// Record command-list calls into thin streams translated by worker threads (`VICTORY_THIN`, default `true` in non-test).
    #[cfg(windows)]
    pub(crate) thin: bool,
    /// Number of thin-list translation worker threads (`VICTORY_THIN_THREADS`, default up to `24` on high-core hosts, clamped `1..=32`).
    #[cfg(windows)]
    pub(crate) thin_threads: usize,
    /// Clamp indirect arguments in windows (`VICTORY_INDIRECT_WINDOW`, default `true`).
    #[cfg(windows)]
    pub(crate) indirect_window: bool,
    /// Batch indirect clamps (`VICTORY_INDIRECT_BATCH`: `0`/`1`/`2`, default `2`).
    #[cfg(windows)]
    pub(crate) indirect_batch: u8,
    /// Refresh textures without blocking on title-memory remapping lock (`VICTORY_TEXTURE_NO_WAIT`, default `true`).
    #[cfg(windows)]
    pub(crate) texture_no_wait: bool,
    /// Show placed textures only after their upload submission lands (`VICTORY_SHOW_AFTER`, default `true`).
    #[cfg(windows)]
    pub(crate) show_after: bool,
    /// Detile and upload placed textures ahead on worker threads (`VICTORY_UPLOAD_AHEAD`, default `true` in non-test).
    #[cfg(windows)]
    pub(crate) upload_ahead: bool,
    /// Minimum buffer size in KiB eligible for VRAM card copies (`VICTORY_CARD_BUFFERS_MIN_KB`, default `Some(64)` unless `MIN_MB` set).
    #[cfg(windows)]
    pub(crate) card_buffers_min_kb: Option<u64>,
    /// VRAM budget in MiB for card copies of loose 4 MiB windows (`VICTORY_CARD_WINDOWS_MB`, default `1024` in non-test).
    #[cfg(windows)]
    pub(crate) card_windows_mb: u64,
    /// ReBAR GPU-upload budget in MiB for loose 4 MiB windows (`VICTORY_WINDOWS_BAR_MB`, default `0`).
    #[cfg(windows)]
    pub(crate) windows_bar_mb: u64,
    /// Built-in D3D12 performance overlay configuration (`VICTORY_OVERLAY*`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) overlay: crate::overlay::OverlayConfig,
}

static CONFIG: OnceLock<GpuConfig> = OnceLock::new();

/// Returns the process-wide parsed GPU configuration.
pub(crate) fn get() -> &'static GpuConfig {
    CONFIG.get_or_init(GpuConfig::from_env)
}

impl GpuConfig {
    fn from_env() -> Self {
        let env = |name: &str| std::env::var(name).ok();
        let prod = !cfg!(test);
        let mangohud_active = env("MANGOHUD").as_deref().is_some_and(|v| v.trim() == "1");
        #[cfg(windows)]
        let hw_rt = victory_shader::emit::hw_rt();
        #[cfg(windows)]
        let min_kb = parse_card_min_kb(
            env("VICTORY_CARD_BUFFERS_MIN_KB").as_deref(),
            env("VICTORY_CARD_BUFFERS_MIN_MB").is_some_and(|v| !v.trim().is_empty()),
        );
        Self {
            display_mode: parse_display_mode(env("VICTORY_DISPLAY_MODE").as_deref()),
            frame_pace: parse_frame_pace(env("VICTORY_FPS").as_deref(), prod),
            #[cfg(windows)]
            hw_rt_refit: parse_bool(env("VICTORY_HW_RT_REFIT").as_deref(), true),
            #[cfg(windows)]
            ambient: parse_ambient_with_default(env("VICTORY_AMBIENT").as_deref(), hw_rt),
            #[cfg(windows)]
            ambient_air: parse_multiple(env("VICTORY_AMBIENT_AIR").as_deref(), 1.5),
            #[cfg(windows)]
            ambient_specular: parse_multiple(env("VICTORY_AMBIENT_SPECULAR").as_deref(), 1.5),
            #[cfg(windows)]
            ambient_alpha: parse_multiple(env("VICTORY_AMBIENT_ALPHA").as_deref(), 1.5),
            #[cfg(windows)]
            ambient_shade: parse_shade(env("VICTORY_AMBIENT_SHADE").as_deref()),
            #[cfg(windows)]
            cull_none: parse_bool(env("VICTORY_CULL_NONE").as_deref(), false),
            #[cfg(windows)]
            pipeline_book: parse_bool(env("VICTORY_PIPELINE_BOOK").as_deref(), prod),
            #[cfg(windows)]
            relay_stage: parse_relay_stage(env("VICTORY_RELAY").as_deref(), prod),
            #[cfg(windows)]
            relay_copy: parse_bool(env("VICTORY_RELAY_COPY").as_deref(), true),
            #[cfg(windows)]
            async_compare: parse_bool(env("VICTORY_ASYNC_COMPARE").as_deref(), false),
            #[cfg(windows)]
            async_upload: parse_bool(env("VICTORY_ASYNC_UPLOAD").as_deref(), false),
            #[cfg(windows)]
            lazy_land: parse_bool(env("VICTORY_LAZY_LAND").as_deref(), false),
            #[cfg(windows)]
            wide_back: parse_bool(env("VICTORY_WIDE_BACK").as_deref(), true),
            #[cfg(windows)]
            card_rehash_runs: parse_bool(env("VICTORY_CARD_REHASH_RUNS").as_deref(), true),
            #[cfg(windows)]
            join_copies: parse_bool(env("VICTORY_JOIN_COPIES").as_deref(), true),
            #[cfg(windows)]
            join_parts: parse_usize(env("VICTORY_JOIN_PARTS").as_deref(), 12).max(1),
            #[cfg(windows)]
            join_lists: parse_usize(env("VICTORY_JOIN_LISTS").as_deref(), 64).max(1),
            #[cfg(windows)]
            card_steps: parse_card_steps(env("VICTORY_CARD_STEPS").as_deref(), prod),
            #[cfg(windows)]
            card_awake: parse_bool(env("VICTORY_CARD_AWAKE").as_deref(), prod),
            #[cfg(windows)]
            settle_present: parse_bool(env("VICTORY_SETTLE_PRESENT").as_deref(), false),
            #[cfg(windows)]
            thin: parse_bool(env("VICTORY_THIN").as_deref(), prod),
            #[cfg(windows)]
            thin_threads: parse_usize(
                env("VICTORY_THIN_THREADS").as_deref(),
                std::thread::available_parallelism().map_or(8, |n| (n.get() / 2).clamp(8, 24)),
            )
            .clamp(1, 32),
            #[cfg(windows)]
            indirect_window: parse_bool(env("VICTORY_INDIRECT_WINDOW").as_deref(), true),
            #[cfg(windows)]
            indirect_batch: parse_indirect_batch(env("VICTORY_INDIRECT_BATCH").as_deref()),
            #[cfg(windows)]
            texture_no_wait: parse_bool(env("VICTORY_TEXTURE_NO_WAIT").as_deref(), true),
            #[cfg(windows)]
            show_after: parse_bool(env("VICTORY_SHOW_AFTER").as_deref(), true),
            #[cfg(windows)]
            upload_ahead: parse_bool(env("VICTORY_UPLOAD_AHEAD").as_deref(), prod),
            #[cfg(windows)]
            card_buffers_min_kb: min_kb,
            #[cfg(windows)]
            card_windows_mb: parse_u64(env("VICTORY_CARD_WINDOWS_MB").as_deref(), if prod { 1024 } else { 0 }),
            #[cfg(windows)]
            windows_bar_mb: parse_u64(env("VICTORY_WINDOWS_BAR_MB").as_deref(), 0),
            overlay: crate::overlay::OverlayConfig {
                mode: crate::overlay::parse_mode(env("VICTORY_OVERLAY").as_deref(), prod),
                pos: crate::overlay::parse_pos(
                    env("VICTORY_OVERLAY_POS").as_deref(),
                    mangohud_active,
                ),
                scale: crate::overlay::parse_scale(env("VICTORY_OVERLAY_SCALE").as_deref()),
                opacity: crate::overlay::parse_opacity(env("VICTORY_OVERLAY_ALPHA").as_deref()),
            },
        }
    }
}

pub(crate) fn parse_display_mode(raw: Option<&str>) -> (u32, u32) {
    let asked = raw.and_then(|v| {
        let (w, h) = v.trim().split_once(['x', 'X'])?;
        Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
    });
    match asked {
        Some((w, h)) if (640..=7680).contains(&w) && (360..=4320).contains(&h) => (w, h),
        _ => (2560, 1440),
    }
}

/// Parses `VICTORY_FPS`:
/// - `0` or `native` -> obey title's `SetFrameIntervalX` interval.
/// - `uncapped` / `unlimited` / `off` -> no frame-event sleep.
/// - `1..=1000` -> explicit target frame rate in Hz.
/// - Unset / invalid -> `AtLeast(240)` in production, `Native` in unit tests.
pub(crate) fn parse_frame_pace(raw: Option<&str>, prod: bool) -> FramePace {
    let default = if prod {
        FramePace::AtLeast(240)
    } else {
        FramePace::Native
    };
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    if raw.eq_ignore_ascii_case("native") || raw == "0" {
        return FramePace::Native;
    }
    if raw.eq_ignore_ascii_case("uncapped")
        || raw.eq_ignore_ascii_case("unlimited")
        || raw.eq_ignore_ascii_case("off")
    {
        return FramePace::Uncapped;
    }
    match raw.parse::<u32>() {
        Ok(fps) if (1..=1000).contains(&fps) => FramePace::Target(fps),
        _ => default,
    }
}

#[cfg(any(windows, test))]
pub(crate) fn parse_bool(raw: Option<&str>, default: bool) -> bool {
    match raw.map(str::trim) {
        Some("0") => false,
        Some(v) if !v.is_empty() => true,
        _ => default,
    }
}

#[cfg(any(windows, test))]
fn parse_u64(raw: Option<&str>, default: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
}

#[cfg(any(windows, test))]
fn parse_usize(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default)
}

#[cfg(any(windows, test))]
fn parse_relay_stage(raw: Option<&str>, prod: bool) -> u8 {
    match raw.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => if prod { 2 } else { 0 },
    }
}

#[cfg(any(windows, test))]
fn parse_card_steps(raw: Option<&str>, prod: bool) -> u32 {
    match raw.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => if prod { 2 } else { 0 },
    }
}

#[cfg(any(windows, test))]
fn parse_indirect_batch(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => 2,
    }
}

#[cfg(any(windows, test))]
fn parse_card_min_kb(raw_kb: Option<&str>, min_mb_set: bool) -> Option<u64> {
    if let Some(raw) = raw_kb {
        let kb = raw.trim().parse::<u64>().ok()?;
        return (kb > 0).then_some(kb);
    }
    if min_mb_set { None } else { Some(64) }
}

#[cfg(windows)]
pub(crate) fn parse_ambient(set: &str) -> AmbientMode {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(AmbientMode::Off, AmbientMode::Constant),
        None => number(set).map_or(AmbientMode::Off, AmbientMode::Estimate),
    }
}

#[cfg(windows)]
fn parse_ambient_with_default(raw: Option<&str>, hw_rt: bool) -> AmbientMode {
    match raw {
        Some(v) => parse_ambient(v),
        None if hw_rt => AmbientMode::Off,
        None => AmbientMode::Estimate(1.2),
    }
}

#[cfg(any(windows, test))]
pub(crate) fn parse_multiple(raw: Option<&str>, default: f32) -> f32 {
    match raw {
        Some(set) => {
            let trimmed = set.trim();
            if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
                0.0
            } else {
                trimmed
                    .parse()
                    .ok()
                    .filter(|v: &f32| v.is_finite() && *v > 0.0)
                    .unwrap_or(default)
            }
        }
        None => default,
    }
}

#[cfg(any(windows, test))]
fn parse_shade(raw: Option<&str>) -> [f32; 2] {
    let mut shade = [1.0, 0.6];
    if let Some(set) = raw {
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
    }
    shade
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_mode_defaults_to_1440p_and_validates_bounds() {
        assert_eq!(parse_display_mode(None), (2560, 1440));
        assert_eq!(parse_display_mode(Some("3840x2160")), (3840, 2160));
        assert_eq!(parse_display_mode(Some("1920X1080")), (1920, 1080));
        assert_eq!(parse_display_mode(Some("320x240")), (2560, 1440));
        assert_eq!(parse_display_mode(Some("bad")), (2560, 1440));
    }

    #[test]
    fn bool_and_numeric_defaults_match_production_tuning() {
        assert!(parse_bool(None, true));
        assert!(!parse_bool(Some("0"), true));
        assert!(parse_bool(Some("1"), false));
        assert!(!parse_bool(None, false)); // e.g. VICTORY_ASYNC_COMPARE & VICTORY_ASYNC_UPLOAD default off (opt-in =1)
        assert!(parse_bool(None, true));
        assert_eq!(parse_relay_stage(None, true), 2);
        assert_eq!(parse_relay_stage(None, false), 0);
        assert_eq!(parse_relay_stage(Some("1"), true), 1);
        assert_eq!(parse_card_steps(None, true), 2);
        assert_eq!(parse_card_steps(None, false), 0);
        assert_eq!(parse_card_steps(Some("0"), true), 0);
        assert_eq!(parse_indirect_batch(None), 2);
        assert_eq!(parse_indirect_batch(Some("0")), 0);
        assert_eq!(parse_card_min_kb(None, false), Some(64));
        assert_eq!(parse_card_min_kb(None, true), None);
        assert_eq!(parse_card_min_kb(Some("0"), false), None);
        assert_eq!(parse_card_min_kb(Some("128"), true), Some(128));
        assert_eq!(parse_u64(None, 1024), 1024);
        assert_eq!(parse_usize(None, 8), 8);
        assert_eq!(parse_multiple(None, 1.5), 1.5);
        assert_eq!(parse_multiple(Some("0"), 1.5), 0.0);
        assert_eq!(parse_shade(Some("0.5, 1.2")), [0.5, 1.2]);
    }

    #[test]
    fn frame_pace_parses_defaults_and_overrides() {
        assert_eq!(parse_frame_pace(None, true), FramePace::AtLeast(240));
        assert_eq!(parse_frame_pace(None, false), FramePace::Native);
        assert_eq!(parse_frame_pace(Some("0"), true), FramePace::Native);
        assert_eq!(parse_frame_pace(Some("native"), true), FramePace::Native);
        assert_eq!(parse_frame_pace(Some("60"), true), FramePace::Target(60));
        assert_eq!(parse_frame_pace(Some("30"), true), FramePace::Target(30));
        assert_eq!(parse_frame_pace(Some("120"), false), FramePace::Target(120));
        assert_eq!(parse_frame_pace(Some("240"), true), FramePace::Target(240));
        assert_eq!(parse_frame_pace(Some("uncapped"), true), FramePace::Uncapped);
        assert_eq!(parse_frame_pace(Some("UNLIMITED"), true), FramePace::Uncapped);
        assert_eq!(parse_frame_pace(Some("off"), true), FramePace::Uncapped);
        assert_eq!(parse_frame_pace(Some("bad"), true), FramePace::AtLeast(240));
        assert_eq!(parse_frame_pace(Some("5000"), true), FramePace::AtLeast(240));
    }
}
