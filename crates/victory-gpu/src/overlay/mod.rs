//! Built-in D3D12 in-game performance & bottleneck overlay.
//!
//! Renders FPS, 1%/0.1% lows, hitches (`>80 ms`), live frame-time sparkline,
//! multi-factor bottleneck diagnosis (GPU / CPU Submit / CPU Game / Mem Sync /
//! VRAM / RAM-Swap / Shader Compile / Frame Paced), hardware identity and live
//! sensors, VIctory VRAM kind breakdown (`RT / Tex / Buf / BVH`), memory-stall
//! telemetry (`host::mapped()` residency waits & `resource::SWEPT_US` sweeps),
//! XMem views, render workload counters, and self-measured HUD cost directly
//! onto the swap chain backbuffer.
//!
//! Runtime controls:
//! - `Shift+F11`: cycle display mode (`Full -> Compact -> Minimal -> Fps -> Hidden`)
//! - `Shift+F10`: cycle screen corner (`TopLeft -> TopRight -> BottomRight -> BottomLeft`)
//! - `Shift+F9`: cycle scale preset (`Auto -> 0.85x -> 1.0x -> 1.25x -> 1.5x -> 2.0x`)
//! - `Ctrl+Shift+` `+`/`=` or `-` (main row or keypad): step overlay scale up/down
//! - `Ctrl+Shift+` `0` (main row or keypad): reset overlay scale to startup default
//! - `VICTORY_OVERLAY=full|compact|minimal|fps|hidden|off` (`0` disables completely)
//! - `VICTORY_OVERLAY_POS=top-left|top-right|bottom-left|bottom-right`
//!   (defaults to `top-right` when `MANGOHUD=1` is active, else `top-left`)
//! - `VICTORY_OVERLAY_SCALE=auto|<0.5..3.0>`
//! - `VICTORY_OVERLAY_ALPHA=<0.15..1.0>` (default `0.95`)
//! - `VICTORY_SYS_TELEMETRY=<path>` (live Linux/NVIDIA sensor sidecar written by
//!   `scripts/victory-sampler.sh`)
//! - `VICTORY_OVERLAY_DUMP=<path>` (opt-in single-frame PNG/PPM canvas dump;
//!   zero overhead when unset; optional `VICTORY_OVERLAY_DUMP_AT=<secs>`)

pub(crate) mod canvas;
pub(crate) mod font;
pub(crate) mod metrics;
#[cfg(windows)]
mod render;

#[cfg(windows)]
pub(crate) use render::OverlayController;

pub(crate) const SCALE_MIN: f32 = 0.5;
pub(crate) const SCALE_MAX: f32 = 3.0;
pub(crate) const SCALE_STEP: f32 = 0.15;

/// Display density / visibility mode for the in-game overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OverlayMode {
    /// Completely disabled (no GPU pipeline, no background thread).
    Off,
    /// Enabled (hotkeys active) but currently hidden.
    Hidden,
    /// Ultra-compact FPS, frame-time, and bottleneck tag pill.
    Fps,
    /// Single two-row compact status strip.
    Minimal,
    /// Condensed FPS, bottleneck, graph, and hardware summary card.
    Compact,
    /// Complete VIctory profiler panel (pipeline, hardware, memory, stalls, engine).
    Full,
}

impl OverlayMode {
    pub(crate) const fn is_visible(self) -> bool {
        matches!(self, Self::Fps | Self::Minimal | Self::Compact | Self::Full)
    }

    pub(crate) const fn cycle_next(self) -> Self {
        match self {
            Self::Full => Self::Compact,
            Self::Compact => Self::Minimal,
            Self::Minimal => Self::Fps,
            Self::Fps => Self::Hidden,
            Self::Hidden => Self::Full,
            Self::Off => Self::Off,
        }
    }
}

/// Screen corner where the overlay panel docks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OverlayPos {
    TopLeft,
    TopRight,
    BottomRight,
    BottomLeft,
}

impl OverlayPos {
    pub(crate) const fn cycle_next(self) -> Self {
        match self {
            Self::TopLeft => Self::TopRight,
            Self::TopRight => Self::BottomRight,
            Self::BottomRight => Self::BottomLeft,
            Self::BottomLeft => Self::TopLeft,
        }
    }
}

/// Parsed immutable startup configuration for the performance overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OverlayConfig {
    pub(crate) mode: OverlayMode,
    pub(crate) pos: OverlayPos,
    pub(crate) scale: Option<f32>,
    pub(crate) opacity: f32,
}

impl OverlayConfig {
    pub(crate) const fn enabled(self) -> bool {
        !matches!(self.mode, OverlayMode::Off)
    }
}

pub(crate) fn parse_mode(raw: Option<&str>, prod: bool) -> OverlayMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "disabled" | "none") => OverlayMode::Off,
        Some("hidden" | "hide") => OverlayMode::Hidden,
        Some("fps") => OverlayMode::Fps,
        Some("minimal" | "min" | "strip") => OverlayMode::Minimal,
        Some("compact" | "med" | "short") => OverlayMode::Compact,
        Some("1" | "on" | "true" | "full") => OverlayMode::Full,
        _ => {
            if prod {
                OverlayMode::Full
            } else {
                OverlayMode::Off
            }
        }
    }
}

pub(crate) fn parse_pos(raw: Option<&str>, mangohud_active: bool) -> OverlayPos {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("top-left" | "topleft" | "tl") => OverlayPos::TopLeft,
        Some("top-right" | "topright" | "tr") => OverlayPos::TopRight,
        Some("bottom-left" | "bottomleft" | "bl") => OverlayPos::BottomLeft,
        Some("bottom-right" | "bottomright" | "br") => OverlayPos::BottomRight,
        _ => {
            if mangohud_active {
                OverlayPos::TopRight
            } else {
                OverlayPos::TopLeft
            }
        }
    }
}

pub(crate) fn parse_scale(raw: Option<&str>) -> Option<f32> {
    let s = raw?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return None;
    }
    let v: f32 = s.parse().ok()?;
    (v.is_finite() && (SCALE_MIN..=SCALE_MAX).contains(&v)).then_some(v)
}

pub(crate) fn parse_opacity(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(0.95, |v| v.clamp(0.15, 1.0))
}

/// Resolution-based automatic scale factor used when no manual scale is active.
pub(crate) const fn auto_scale_for_height(screen_h: u32) -> f32 {
    if screen_h >= 2000 {
        1.5
    } else if screen_h >= 900 {
        1.0
    } else {
        0.8
    }
}

/// Steps the interactive scale up or down by `delta_steps * SCALE_STEP`.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn step_scale(current: Option<f32>, screen_h: u32, delta_steps: i32) -> f32 {
    let base = current.unwrap_or_else(|| auto_scale_for_height(screen_h));
    let stepped = base + (delta_steps as f32) * SCALE_STEP;
    ((stepped * 100.0).round() / 100.0).clamp(SCALE_MIN, SCALE_MAX)
}

/// Cycles through clean preset scales (`Auto -> 0.85 -> 1.0 -> 1.25 -> 1.5 -> 2.0 -> Auto`).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn cycle_scale_preset(current: Option<f32>) -> Option<f32> {
    const PRESETS: [f32; 5] = [0.85, 1.0, 1.25, 1.5, 2.0];
    match current {
        None => Some(PRESETS[0]),
        Some(v) => PRESETS.iter().copied().find(|&p| p > v + 0.01),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_and_position_parsing_and_cycling() {
        assert_eq!(parse_mode(None, true), OverlayMode::Full);
        assert_eq!(parse_mode(None, false), OverlayMode::Off);
        assert_eq!(parse_mode(Some("0"), true), OverlayMode::Off);
        assert_eq!(parse_mode(Some("compact"), true), OverlayMode::Compact);
        assert_eq!(parse_mode(Some("minimal"), true), OverlayMode::Minimal);
        assert_eq!(parse_mode(Some("fps"), true), OverlayMode::Fps);
        assert_eq!(parse_mode(Some("FPS"), false), OverlayMode::Fps);
        assert_eq!(parse_mode(Some("hidden"), true), OverlayMode::Hidden);
        assert_eq!(parse_mode(Some("1"), false), OverlayMode::Full);

        assert_eq!(parse_pos(None, false), OverlayPos::TopLeft);
        assert_eq!(parse_pos(None, true), OverlayPos::TopRight);
        assert_eq!(parse_pos(Some("bl"), true), OverlayPos::BottomLeft);
        assert_eq!(
            parse_pos(Some("bottom-right"), false),
            OverlayPos::BottomRight
        );

        assert_eq!(OverlayMode::Full.cycle_next(), OverlayMode::Compact);
        assert_eq!(OverlayMode::Compact.cycle_next(), OverlayMode::Minimal);
        assert_eq!(OverlayMode::Minimal.cycle_next(), OverlayMode::Fps);
        assert_eq!(OverlayMode::Fps.cycle_next(), OverlayMode::Hidden);
        assert_eq!(OverlayMode::Hidden.cycle_next(), OverlayMode::Full);
        assert_eq!(OverlayMode::Off.cycle_next(), OverlayMode::Off);
        assert!(OverlayMode::Fps.is_visible());

        assert_eq!(OverlayPos::TopLeft.cycle_next(), OverlayPos::TopRight);
        assert_eq!(OverlayPos::TopRight.cycle_next(), OverlayPos::BottomRight);
        assert_eq!(OverlayPos::BottomRight.cycle_next(), OverlayPos::BottomLeft);
        assert_eq!(OverlayPos::BottomLeft.cycle_next(), OverlayPos::TopLeft);

        assert_eq!(parse_scale(None), None);
        assert_eq!(parse_scale(Some("auto")), None);
        assert_eq!(parse_scale(Some("1.5")), Some(1.5));
        assert_eq!(parse_scale(Some("99")), None);
        assert!((parse_opacity(None) - 0.95).abs() < 1e-6);
        assert!((parse_opacity(Some("0.5")) - 0.5).abs() < 1e-6);
        assert!((parse_opacity(Some("0.01")) - 0.15).abs() < 1e-6);
    }

    #[test]
    fn interactive_scale_step_and_preset_cycling() {
        assert!((auto_scale_for_height(720) - 0.8).abs() < 1e-6);
        assert!((auto_scale_for_height(1440) - 1.0).abs() < 1e-6);
        assert!((auto_scale_for_height(2160) - 1.5).abs() < 1e-6);

        assert!((step_scale(None, 1440, 1) - 1.15).abs() < 1e-6);
        assert!((step_scale(None, 1440, -1) - 0.85).abs() < 1e-6);
        assert!((step_scale(Some(0.5), 1440, -5) - SCALE_MIN).abs() < 1e-6);
        assert!((step_scale(Some(2.95), 1440, 5) - SCALE_MAX).abs() < 1e-6);

        assert_eq!(cycle_scale_preset(None), Some(0.85));
        assert_eq!(cycle_scale_preset(Some(0.85)), Some(1.0));
        assert_eq!(cycle_scale_preset(Some(1.0)), Some(1.25));
        assert_eq!(cycle_scale_preset(Some(1.25)), Some(1.5));
        assert_eq!(cycle_scale_preset(Some(1.5)), Some(2.0));
        assert_eq!(cycle_scale_preset(Some(2.0)), None);
        assert_eq!(cycle_scale_preset(Some(1.15)), Some(1.25));
    }
}
