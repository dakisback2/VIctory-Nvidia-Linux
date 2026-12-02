//! Premultiplied-RGBA8 software 2D rasterizer and HUD layout renderer.
//!
//! Renders `Full`, `Compact`, `Minimal`, and `Fps` performance overlays into a
//! fixed backing pixel buffer (`MAX_TEX_W x MAX_TEX_H`) that D3D12 uploads and
//! alpha-blends in a single quad draw call. Supports dirty-rect graph-only
//! re-rasterization so live sparkline updates avoid redrawing static text.

use super::font::{GLYPH_W, glyph_rows};
use super::metrics::{Bottleneck, OverlaySnapshot, short_cpu_name, short_gpu_name};
use super::{OverlayMode, OverlayPos, SCALE_MAX, SCALE_MIN, auto_scale_for_height};

/// Backing texture width (`512 * 4 = 2048 B/row`, 256-byte D3D12 pitch aligned).
pub(crate) const MAX_TEX_W: u32 = 512;
/// Backing texture height (fits `Full` mode with safety headroom).
pub(crate) const MAX_TEX_H: u32 = 608;

/// Logical panel dimensions per overlay mode.
pub(crate) const PANEL_W: u32 = 504;
pub(crate) const FULL_H: u32 = 584;
pub(crate) const COMPACT_H: u32 = 252;
pub(crate) const MINIMAL_H: u32 = 38;
pub(crate) const FPS_W: u32 = 248;
pub(crate) const FPS_H: u32 = 26;

/// Graph vertical band coordinates for dirty-rect graph-only redraws.
const FULL_GRAPH_Y: u32 = 138;
const FULL_GRAPH_PLOT_H: u32 = 52;
const FULL_GRAPH_BAND_H: u32 = 14 + FULL_GRAPH_PLOT_H;
const COMPACT_GRAPH_Y: u32 = 135;
const COMPACT_GRAPH_PLOT_H: u32 = 46;

/// Straight-alpha RGBA8 color before premultiplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Color {
    pub(crate) r: u8,
    pub(crate) g: u8,
    pub(crate) b: u8,
    pub(crate) a: u8,
}

impl Color {
    pub(crate) const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub(crate) const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    #[inline]
    const fn premul(self) -> [u8; 4] {
        if self.a == 255 {
            [self.r, self.g, self.b, 255]
        } else {
            let sa = self.a as u32;
            [
                ((self.r as u32 * sa + 127) / 255) as u8,
                ((self.g as u32 * sa + 127) / 255) as u8,
                ((self.b as u32 * sa + 127) / 255) as u8,
                self.a,
            ]
        }
    }
}

/// Axis-aligned pixel rectangle for bars and panels.
#[derive(Clone, Copy, Debug)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }
}

// Palette
const BG_PANEL: Color = Color::rgba(10, 13, 19, 214);
const BG_HEADER: Color = Color::rgba(18, 24, 36, 236);
const BG_INSET: Color = Color::rgba(6, 9, 15, 232);
const BG_TRACK: Color = Color::rgba(28, 36, 50, 220);
const BORDER_OUTER: Color = Color::rgba(74, 96, 128, 175);
const BORDER_SUBTLE: Color = Color::rgba(50, 65, 90, 150);
const DIVIDER: Color = Color::rgba(54, 70, 96, 145);

const TXT_PRIMARY: Color = Color::rgb(238, 244, 252);
const TXT_SECONDARY: Color = Color::rgb(162, 180, 204);
const TXT_MUTED: Color = Color::rgb(112, 130, 156);
const TXT_ACCENT: Color = Color::rgb(88, 208, 255);
const TXT_SHADOW: Color = Color::rgba(0, 0, 0, 190);

const COL_GREEN: Color = Color::rgb(64, 228, 132);
const COL_CYAN: Color = Color::rgb(58, 198, 250);
const COL_YELLOW: Color = Color::rgb(252, 206, 64);
const COL_ORANGE: Color = Color::rgb(255, 140, 58);
const COL_RED: Color = Color::rgb(255, 80, 90);
const COL_MAGENTA: Color = Color::rgb(220, 120, 255);
const COL_BLUE: Color = Color::rgb(96, 148, 255);

/// Computed screen placement and shader parameters for drawing the panel quad.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScreenRect {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) x: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) y: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) w: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) h: f32,
    /// `[x, y, w, -h]` in D3D12 NDC (`-1..1`, Y up).
    pub(crate) ndc: [f32; 4],
    /// Active UV bounds `[active_w / MAX_TEX_W, active_h / MAX_TEX_H]`.
    pub(crate) uv_scale: [f32; 2],
}

/// Computes pixel & NDC quad placement on a `(screen_w, screen_h)` backbuffer.
/// Returns `None` if the backbuffer is too small to display any HUD safely.
pub(crate) fn compute_screen_rect(
    screen_w: u32,
    screen_h: u32,
    panel_w: u32,
    panel_h: u32,
    pos: OverlayPos,
    scale_override: Option<f32>,
) -> Option<ScreenRect> {
    if screen_w < 64 || screen_h < 64 || panel_w == 0 || panel_h == 0 {
        return None;
    }
    let sw = screen_w as f32;
    let sh = screen_h as f32;
    let base_scale = match scale_override {
        Some(s) if s.is_finite() && s > 0.0 => s.clamp(SCALE_MIN, SCALE_MAX),
        _ => auto_scale_for_height(screen_h),
    };
    let margin = (14.0 * base_scale).min(sw * 0.05).min(sh * 0.05);
    let max_w = (sw - 2.0 * margin).max(32.0);
    let max_h = (sh - 2.0 * margin).max(32.0);
    let fit_scale = (max_w / panel_w as f32).min(max_h / panel_h as f32);
    let scale = base_scale.min(fit_scale);
    let w = (panel_w as f32 * scale).round().max(1.0);
    let h = (panel_h as f32 * scale).round().max(1.0);

    let (x, y) = match pos {
        OverlayPos::TopLeft => (margin, margin),
        OverlayPos::TopRight => ((sw - margin - w).max(0.0), margin),
        OverlayPos::BottomLeft => (margin, (sh - margin - h).max(0.0)),
        OverlayPos::BottomRight => ((sw - margin - w).max(0.0), (sh - margin - h).max(0.0)),
    };

    let ndc_x = (x / sw) * 2.0 - 1.0;
    let ndc_w = (w / sw) * 2.0;
    let ndc_y = 1.0 - (y / sh) * 2.0;
    let ndc_h = -(h / sh) * 2.0;

    Some(ScreenRect {
        x,
        y,
        w,
        h,
        ndc: [ndc_x, ndc_y, ndc_w, ndc_h],
        uv_scale: [
            panel_w as f32 / MAX_TEX_W as f32,
            panel_h as f32 / MAX_TEX_H as f32,
        ],
    })
}

/// Premultiplied RGBA8 pixel buffer (`MAX_TEX_W * MAX_TEX_H * 4` bytes).
pub(crate) struct Canvas {
    pixels: Vec<u8>,
    active_w: u32,
    active_h: u32,
    last_mode: OverlayMode,
    #[cfg(test)]
    placed_texts: Vec<(u32, u32, u32, u32, String)>,
}

impl Canvas {
    pub(crate) fn new() -> Self {
        Self {
            pixels: vec![0u8; (MAX_TEX_W * MAX_TEX_H * 4) as usize],
            active_w: PANEL_W,
            active_h: FULL_H,
            last_mode: OverlayMode::Off,
            #[cfg(test)]
            placed_texts: Vec::new(),
        }
    }

    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn active_size(&self) -> (u32, u32) {
        (self.active_w, self.active_h)
    }

    /// Raw premultiplied RGBA8 buffer with stride `MAX_TEX_W * 4`.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.pixels
    }

    /// Encodes the active `(active_w, active_h)` overlay panel as a straight-alpha
    /// 8-bit RGBA PNG (un-premultiplying alpha so transparent rounded corners and
    /// panel translucency are preserved losslessly).
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn encode_png(&self) -> Vec<u8> {
        let (w, h) = (self.active_w, self.active_h);
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let stride = (MAX_TEX_W * 4) as usize;
        let row_bytes = (w * 4) as usize;
        let mut raw = Vec::with_capacity((row_bytes + 1) * h as usize);
        for y in 0..h as usize {
            raw.push(0); // PNG filter type 0 (None)
            let row = &self.pixels[y * stride..y * stride + row_bytes];
            for px in row.as_chunks::<4>().0 {
                let a = px[3];
                if a == 0 {
                    raw.extend_from_slice(&[0, 0, 0, 0]);
                } else if a == 255 {
                    raw.extend_from_slice(px);
                } else {
                    let au = u32::from(a);
                    let half = au / 2;
                    let r = ((u32::from(px[0]) * 255 + half) / au).min(255) as u8;
                    let g = ((u32::from(px[1]) * 255 + half) / au).min(255) as u8;
                    let b = ((u32::from(px[2]) * 255 + half) / au).min(255) as u8;
                    raw.extend_from_slice(&[r, g, b, a]);
                }
            }
        }
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&w.to_be_bytes());
        ihdr[4..8].copy_from_slice(&h.to_be_bytes());
        ihdr[8..13].copy_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        png_chunk(&mut out, b"IHDR", &ihdr);
        let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (idat, rc) =
            zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
        if rc != zlib_rs::ReturnCode::Ok {
            return Vec::new();
        }
        png_chunk(&mut out, b"IDAT", idat);
        png_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Encodes the active `(active_w, active_h)` overlay panel as a binary `P6`
    /// RGB PPM composited over a dark neutral backdrop (`#080a0e`).
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn encode_ppm(&self) -> Vec<u8> {
        let (w, h) = (self.active_w, self.active_h);
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let header = format!("P6\n{w} {h}\n255\n");
        let mut out = Vec::with_capacity(header.len() + (w as usize) * (h as usize) * 3);
        out.extend_from_slice(header.as_bytes());
        let stride = (MAX_TEX_W * 4) as usize;
        let row_bytes = (w * 4) as usize;
        const BG: [u32; 3] = [8, 10, 14];
        for y in 0..h as usize {
            let row = &self.pixels[y * stride..y * stride + row_bytes];
            for px in row.as_chunks::<4>().0 {
                let inv = 255 - u32::from(px[3]);
                let r = (u32::from(px[0]) + (BG[0] * inv + 127) / 255).min(255) as u8;
                let g = (u32::from(px[1]) + (BG[1] * inv + 127) / 255).min(255) as u8;
                let b = (u32::from(px[2]) + (BG[2] * inv + 127) / 255).min(255) as u8;
                out.extend_from_slice(&[r, g, b]);
            }
        }
        out
    }

    /// Encodes the active overlay panel as PPM when `path` ends with `.ppm`
    /// (case-insensitive) or PNG otherwise.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn encode_for_path(&self, path: &std::path::Path) -> Vec<u8> {
        let is_ppm = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ppm"));
        if is_ppm {
            self.encode_ppm()
        } else {
            self.encode_png()
        }
    }

    /// Returns the dirty-rect vertical band `(y0, y1)` occupied by the
    /// frame-time graph in `mode`, if `mode` displays a graph.
    pub(crate) const fn graph_band(mode: OverlayMode) -> Option<(u32, u32)> {
        match mode {
            OverlayMode::Full => Some((FULL_GRAPH_Y, FULL_GRAPH_Y + FULL_GRAPH_BAND_H)),
            OverlayMode::Compact => Some((COMPACT_GRAPH_Y, COMPACT_GRAPH_Y + COMPACT_GRAPH_PLOT_H)),
            OverlayMode::Minimal | OverlayMode::Fps | OverlayMode::Hidden | OverlayMode::Off => {
                None
            }
        }
    }

    /// Renders `snap` in `mode` and returns the active `(width, height)` region.
    pub(crate) fn render(&mut self, snap: &OverlaySnapshot, mode: OverlayMode) -> (u32, u32) {
        let (w, h) = match mode {
            OverlayMode::Full => (PANEL_W, FULL_H),
            OverlayMode::Compact => (PANEL_W, COMPACT_H),
            OverlayMode::Minimal => (PANEL_W, MINIMAL_H),
            OverlayMode::Fps => (FPS_W, FPS_H),
            OverlayMode::Hidden | OverlayMode::Off => (0, 0),
        };
        self.active_w = w;
        self.active_h = h;
        self.last_mode = mode;
        #[cfg(test)]
        self.placed_texts.clear();

        if w == 0 || h == 0 {
            return (0, 0);
        }
        // Clear active rows plus a 1-row transparent border to prevent
        // bilinear bleed when shrinking from Full -> Compact -> Minimal -> Fps.
        let clear_h = (h + 1).min(MAX_TEX_H) as usize;
        let stride = (MAX_TEX_W * 4) as usize;
        self.pixels[..clear_h * stride].fill(0);

        match mode {
            OverlayMode::Full => self.draw_full(snap),
            OverlayMode::Compact => self.draw_compact(snap),
            OverlayMode::Minimal => self.draw_minimal(snap),
            OverlayMode::Fps => self.draw_fps(snap),
            OverlayMode::Hidden | OverlayMode::Off => {}
        }
        (w, h)
    }

    /// Fast partial redraw that updates ONLY the frame-time graph band in place
    /// without clearing or re-rasterizing the rest of the panel. Returns the
    /// dirty row range `(y0, y1)` if an incremental update succeeded, or `None`
    /// if a full render is required (e.g., mode has no graph or changed).
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn render_graph_only(
        &mut self,
        snap: &OverlaySnapshot,
        mode: OverlayMode,
    ) -> Option<(u32, u32)> {
        if self.last_mode != mode {
            return None;
        }
        let (y0, y1) = Self::graph_band(mode)?;
        let expected_h = match mode {
            OverlayMode::Full => FULL_H,
            OverlayMode::Compact => COMPACT_H,
            _ => return None,
        };
        if self.active_w != PANEL_W || self.active_h != expected_h {
            return None;
        }
        // Restore the clean flat panel background inside the graph rectangle
        // (well inside the 6px corners and 1px outer border), then re-draw only
        // the graph and (in Full mode) its 1-line axis header.
        self.fill_rect_overwrite(12, y0, PANEL_W - 24, y1 - y0, BG_PANEL);
        match mode {
            OverlayMode::Full => {
                self.draw_frametime_graph(snap, FULL_GRAPH_Y, FULL_GRAPH_PLOT_H, true);
            }
            OverlayMode::Compact => {
                self.draw_frametime_graph(snap, COMPACT_GRAPH_Y, COMPACT_GRAPH_PLOT_H, false);
            }
            _ => return None,
        }
        Some((y0, y1))
    }

    // -----------------------------------------------------------------------
    // Layout renderers
    // -----------------------------------------------------------------------

    fn draw_fps(&mut self, snap: &OverlaySnapshot) {
        let accent = bottleneck_color(snap.bottleneck);
        self.fill_rounded_rect_overwrite(0, 0, FPS_W, FPS_H, 5, BG_PANEL);
        self.stroke_rect(0, 0, FPS_W, FPS_H, BORDER_OUTER);
        self.fill_rect(1, 2, 4, FPS_H - 4, accent);

        let fps_col = fps_color(snap.fps, snap.target_interval_ms);
        let left = format!(
            "{} FPS {}ms",
            fmt_fps_short(snap.fps),
            fmt_ms_compact(snap.avg_ms)
        );
        self.draw_text(10, 7, &left, fps_col, 1, true);
        let tag = format!("[{}]", snap.bottleneck.short_tag());
        self.draw_text_right(FPS_W - 8, 7, &tag, accent, 1, true);
    }

    fn draw_minimal(&mut self, snap: &OverlaySnapshot) {
        let accent = bottleneck_color(snap.bottleneck);
        self.fill_rounded_rect_overwrite(0, 0, PANEL_W, MINIMAL_H, 5, BG_PANEL);
        self.stroke_rect(0, 0, PANEL_W, MINIMAL_H, BORDER_OUTER);
        self.fill_rect(1, 2, 4, MINIMAL_H - 4, accent);

        let fps_col = fps_color(snap.fps, snap.target_interval_ms);
        let row1_left = format!(
            "{} FPS  {}ms  1%L {}  H:{}",
            fmt_fps_short(snap.fps),
            fmt_ms_compact(snap.avg_ms),
            fmt_fps_short(snap.low_1pct_fps).trim(),
            snap.hitches_10s.min(999)
        );
        self.draw_text(10, 5, &row1_left, fps_col, 1, true);
        let tag = format!("[{}]", snap.bottleneck.short_tag());
        self.draw_text_right(PANEL_W - 10, 5, &tag, accent, 1, true);

        let gpu_pct = effective_gpu_pct(snap);
        let vram_s = fmt_gb(displayed_vram_used_mb(snap));
        let ram_s = fmt_gb(displayed_ram_used_mb(snap));
        let gpu_temp = if snap.sys.has_gpu_hw && snap.sys.gpu_temp_c > 0.0 {
            format!(" {:2.0}C", snap.sys.gpu_temp_c.min(99.0))
        } else {
            String::new()
        };
        let cpu_str = if snap.sys.has_cpu_hw {
            format!("{:2.0}%", snap.sys.cpu_busy_pct.min(100.0))
        } else {
            "--".to_owned()
        };
        let row2 = format!(
            "GPU {:3.0}%{} | CPU {:>3} | VRAM {} | RAM {}",
            gpu_pct, gpu_temp, cpu_str, vram_s, ram_s
        );
        self.draw_text(10, 20, &row2, TXT_SECONDARY, 1, true);
        let hud = format!("HUD {}", fmt_us_short(snap.hud_cost_us));
        self.draw_text_right(PANEL_W - 10, 20, &hud, TXT_MUTED, 1, false);
    }

    fn draw_compact(&mut self, snap: &OverlaySnapshot) {
        let accent = bottleneck_color(snap.bottleneck);
        self.fill_rounded_rect_overwrite(0, 0, PANEL_W, COMPACT_H, 6, BG_PANEL);
        self.stroke_rect(0, 0, PANEL_W, COMPACT_H, BORDER_OUTER);

        self.draw_header(snap, accent, false);
        self.draw_hw_identity(snap, 29);
        self.draw_hero_fps(snap, 44);
        self.draw_bottleneck_banner(snap, 89, accent);
        self.draw_frametime_graph(snap, COMPACT_GRAPH_Y, COMPACT_GRAPH_PLOT_H, false);
        self.draw_stacked_breakdown_bar(snap, 187, 9);

        // Compact hardware & memory lines
        let gpu_pct = effective_gpu_pct(snap);
        let gpu_extra = if snap.sys.has_gpu_hw {
            format!(
                " {}MHz {:2.0}C {:3.0}W",
                snap.sys.gpu_clock_mhz.min(9999),
                snap.sys.gpu_temp_c.min(99.0),
                snap.sys.gpu_power_w.min(999.0)
            )
        } else {
            format!(" Card {}ms", fmt_ms_compact(snap.gpu_busy_ms))
        };
        let cpu_part = if snap.sys.has_cpu_hw && snap.sys.has_proc_cpu {
            format!(
                "CPU {:2.0}%(Pk{:2.0}%) VIc {:2.0}%({:.1}c)",
                snap.sys.cpu_busy_pct.min(100.0),
                snap.sys.cpu_busiest_core_pct.min(100.0),
                snap.sys.proc_cpu_pct.min(100.0),
                snap.sys.proc_cpu_cores.min(99.9)
            )
        } else if snap.sys.has_cpu_hw {
            format!(
                "CPU {:2.0}% (Pk {:2.0}%)",
                snap.sys.cpu_busy_pct.min(100.0),
                snap.sys.cpu_busiest_core_pct.min(100.0)
            )
        } else {
            format!("Sub {}ms", fmt_ms_compact(snap.submit_busy_ms))
        };
        let line1 = format!("GPU {:3.0}%{}", gpu_pct, gpu_extra);
        self.draw_text(12, 202, &line1, TXT_PRIMARY, 1, true);
        self.draw_text_right(PANEL_W - 12, 202, &cpu_part, TXT_SECONDARY, 1, true);

        let vram_used = fmt_gb(displayed_vram_used_mb(snap));
        let vram_tot = fmt_gb(displayed_vram_budget_mb(snap));
        let ram_gb = fmt_gb(displayed_ram_used_mb(snap));
        let line2 = format!("VRAM {}/{} | RAM {}", vram_used, vram_tot, ram_gb);
        let line2_r = format!(
            "Draws {} | Up {}/f",
            fmt_count(snap.draws_per_frame),
            fmt_mb_short(snap.card_up_mb)
        );
        self.draw_text(12, 218, &line2, TXT_SECONDARY, 1, true);
        self.draw_text_right(PANEL_W - 12, 218, &line2_r, TXT_MUTED, 1, true);

        let m = &snap.memory;
        let line3 = format!(
            "RT {} T {} B {} BVH {}",
            fmt_gb(m.vram_rt_mb),
            fmt_gb(m.vram_tex_mb),
            fmt_gb(m.vram_buf_mb),
            fmt_gb(m.vram_bvh_mb)
        );
        let line3_r = format!(
            "MapW {}ms | HUD {}",
            fmt_ms_compact(snap.mapped_wait_ms),
            fmt_us_short(snap.hud_cost_us)
        );
        let stall_col = if snap.mapped_wait_ms >= 2.0 {
            COL_ORANGE
        } else {
            TXT_MUTED
        };
        self.draw_text(12, 234, &line3, TXT_MUTED, 1, true);
        self.draw_text_right(PANEL_W - 12, 234, &line3_r, stall_col, 1, true);
    }

    fn draw_full(&mut self, snap: &OverlaySnapshot) {
        let accent = bottleneck_color(snap.bottleneck);
        self.fill_rounded_rect_overwrite(0, 0, PANEL_W, FULL_H, 6, BG_PANEL);
        self.stroke_rect(0, 0, PANEL_W, FULL_H, BORDER_OUTER);

        // 1. Header bar (y = 0..26)
        self.draw_header(snap, accent, true);

        // 2. Hardware identity strip (y = 29..41)
        self.draw_hw_identity(snap, 29);

        // 3. Hero FPS, pacing & 10s hitch tracker (y = 46..87)
        self.draw_hero_fps(snap, 46);

        // 4. Bottleneck diagnosis banner (y = 92..132)
        self.draw_bottleneck_banner(snap, 92, accent);

        // 5. Scrolling frame-time sparkline (y = 138..204 — dirty-rect band)
        self.draw_frametime_graph(snap, FULL_GRAPH_Y, FULL_GRAPH_PLOT_H, true);

        // 6. Frame-time pipeline breakdown (y = 210..268)
        self.draw_stacked_breakdown_bar(snap, 210, 9);
        let row_p1_l = format!(
            "Card Busy: {}ms ({:2.0}%)",
            fmt_ms_compact(snap.gpu_busy_ms),
            snap.gpu_busy_pct
        );
        let row_p1_r = format!(
            "WaitGPU:{}ms  HeapB:{}ms",
            fmt_ms_compact(snap.waits_for_gpu_ms),
            fmt_ms_compact(snap.heap_buf_ms)
        );
        self.draw_text(12, 224, &row_p1_l, COL_GREEN, 1, true);
        self.draw_text_right(PANEL_W - 12, 224, &row_p1_r, TXT_SECONDARY, 1, true);

        let row_p2_l = format!("Submit:    {}ms", fmt_ms_compact(snap.submit_busy_ms));
        let row_p2_r = format!(
            "Idle(Us):{}  Paced:{}  Other:{}ms",
            fmt_ms_compact(snap.gpu_idle_behind_ms),
            fmt_ms_compact(snap.gpu_idle_paced_ms),
            fmt_ms_compact(snap.gpu_idle_other_ms)
        );
        self.draw_text(12, 239, &row_p2_l, COL_YELLOW, 1, true);
        self.draw_text_right(PANEL_W - 12, 239, &row_p2_r, TXT_SECONDARY, 1, true);

        let back_label = if snap.memory.relay_active {
            "RelayBack"
        } else {
            "CopyBack"
        };
        let row_p3 = format!(
            "Copy:{}ms  TexRef:{}ms  {}:{}ms",
            fmt_ms_compact(snap.title_copy_ms),
            fmt_ms_compact(snap.texture_refresh_ms),
            back_label,
            fmt_ms_compact(snap.copy_back_ms)
        );
        self.draw_text(12, 254, &row_p3, COL_ORANGE, 1, true);

        // 7. Hardware section (y = 270..324)
        self.hline(12, 270, PANEL_W - 24, DIVIDER);
        self.draw_text(12, 275, "HARDWARE", TXT_ACCENT, 1, true);
        if snap.sys.has_gpu_hw {
            self.draw_text_right(PANEL_W - 12, 275, "NVIDIA + LINUX LIVE", TXT_MUTED, 1, false);
        } else {
            self.draw_text_right(PANEL_W - 12, 275, "D3D12 + WIN32", TXT_MUTED, 1, false);
        }

        // GPU gauge row (y = 290)
        let gpu_pct = effective_gpu_pct(snap);
        let gpu_col = util_color(gpu_pct, 88.0, 96.0);
        self.draw_text(12, 290, "GPU", TXT_PRIMARY, 1, true);
        self.fill_bar(Rect::new(48, 292, 92, 9), (gpu_pct / 100.0) as f32, gpu_col);
        self.draw_text(146, 290, &format!("{:3.0}%", gpu_pct), gpu_col, 1, true);
        let gpu_right = if snap.sys.has_gpu_hw {
            let mc = if snap.sys.gpu_mem_util_pct > 0.0 {
                format!(" MC{:2.0}%", snap.sys.gpu_mem_util_pct.min(100.0))
            } else {
                String::new()
            };
            format!(
                "{}MHz {:2.0}C {:3.0}W{}",
                snap.sys.gpu_clock_mhz.min(9999),
                snap.sys.gpu_temp_c.min(99.0),
                snap.sys.gpu_power_w.min(999.0),
                mc
            )
        } else {
            format!("CardClock {:3.0}% busy", snap.gpu_busy_pct)
        };
        self.draw_text_right(PANEL_W - 12, 290, &gpu_right, TXT_SECONDARY, 1, true);

        // CPU gauge row (y = 308) with VIctory process `% (X.X cores)`
        let cpu_pct = f64::from(snap.sys.cpu_busy_pct.min(100.0));
        let cpu_peak = f64::from(snap.sys.cpu_busiest_core_pct.min(100.0));
        let cpu_col = util_color(cpu_peak.max(cpu_pct), 75.0, 90.0);
        self.draw_text(12, 308, "CPU", TXT_PRIMARY, 1, true);
        self.fill_bar(Rect::new(48, 310, 92, 9), (cpu_pct / 100.0) as f32, cpu_col);
        // Mark busiest single core as a bright vertical tick on the CPU bar.
        if snap.sys.has_cpu_hw && cpu_peak > 1.0 {
            let tick_x = 48 + ((cpu_peak.clamp(0.0, 100.0) / 100.0) * 91.0) as u32;
            self.fill_rect(tick_x.min(139), 309, 2, 11, TXT_PRIMARY);
        }
        let cpu_pct_str = if snap.sys.has_cpu_hw {
            format!("{:3.0}%", cpu_pct)
        } else {
            " --%".to_owned()
        };
        self.draw_text(146, 308, &cpu_pct_str, cpu_col, 1, true);
        let cpu_right = if snap.sys.has_cpu_hw {
            let proc_s = if snap.sys.has_proc_cpu {
                format!(
                    " VIc {:2.0}%({:.1}c)",
                    snap.sys.proc_cpu_pct.min(100.0),
                    snap.sys.proc_cpu_cores.min(99.9)
                )
            } else {
                String::new()
            };
            let temp_s = if snap.sys.cpu_temp_c > 0.0 {
                format!(" {:2.0}C", snap.sys.cpu_temp_c.min(99.0))
            } else {
                String::new()
            };
            format!("Pk{:3.0}%{}{}", cpu_peak, proc_s, temp_s)
        } else if snap.sys.has_proc_cpu {
            format!(
                "VIctory {:2.0}% ({:.1} cores)",
                snap.sys.proc_cpu_pct.min(100.0),
                snap.sys.proc_cpu_cores.min(99.9)
            )
        } else {
            format!("Sub {}ms/f", fmt_ms_compact(snap.submit_busy_ms))
        };
        self.draw_text_right(PANEL_W - 12, 308, &cpu_right, TXT_SECONDARY, 1, true);

        // 8. Memory, VRAM Breakdown & Stalls section (y = 326..492)
        self.hline(12, 326, PANEL_W - 24, DIVIDER);
        self.draw_text(12, 331, "MEMORY & BANDWIDTH", TXT_ACCENT, 1, true);
        let (res_label, res_col) = if snap.memory.residency_critical {
            ("RESIDENCY: CRITICAL", COL_RED)
        } else if snap.memory.residency_pressured {
            ("RESIDENCY: PRESSURE", COL_ORANGE)
        } else {
            ("RESIDENCY: OK", COL_GREEN)
        };
        self.draw_text_right(PANEL_W - 12, 331, res_label, res_col, 1, true);

        // VRAM gauge row (y = 346)
        let vram_used_mb = displayed_vram_used_mb(snap);
        let vram_budget_mb = displayed_vram_budget_mb(snap);
        let vram_pct = if vram_budget_mb > 1.0 {
            (100.0 * vram_used_mb / vram_budget_mb).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let nonlocal_pct = if snap.memory.vram_nonlocal_budget_mb > 1.0 {
            (100.0 * snap.memory.vram_nonlocal_used_mb / snap.memory.vram_nonlocal_budget_mb)
                .clamp(0.0, 100.0)
        } else {
            0.0
        };
        let vram_col = if vram_pct >= 92.0
            || nonlocal_pct >= 92.0
            || (vram_pct >= 88.0 && snap.memory.vram_nonlocal_used_mb >= 1024.0)
        {
            COL_RED
        } else if vram_pct >= 84.0 || nonlocal_pct >= 84.0 {
            COL_ORANGE
        } else {
            COL_CYAN
        };
        self.draw_text(12, 346, "VRAM", TXT_PRIMARY, 1, true);
        self.fill_bar(Rect::new(52, 348, 88, 9), (vram_pct / 100.0) as f32, vram_col);
        self.draw_text(144, 346, &format!("{:3.0}%", vram_pct), vram_col, 1, true);
        let vram_r = format!(
            "{}/{}  Shared {}",
            fmt_gb(vram_used_mb),
            fmt_gb(vram_budget_mb),
            fmt_gb(snap.memory.vram_nonlocal_used_mb)
        );
        self.draw_text_right(PANEL_W - 12, 346, &vram_r, TXT_SECONDARY, 1, true);

        // VRAM breakdown by resource kind + live texture handles (y = 363)
        let m = &snap.memory;
        let kind_s = format!(
            "Kind: RT {}  Tex {}  Buf {}  BVH {}",
            fmt_gb(m.vram_rt_mb),
            fmt_gb(m.vram_tex_mb),
            fmt_gb(m.vram_buf_mb),
            fmt_gb(m.vram_bvh_mb)
        );
        let texh_s = format!("TexH {}", fmt_count(m.tex_handles_alive as f64));
        self.draw_text(12, 363, &kind_s, TXT_SECONDARY, 1, true);
        self.draw_text_right(PANEL_W - 12, 363, &texh_s, TXT_MUTED, 1, true);

        // RAM gauge row (y = 379)
        let ram_proc_mb = displayed_ram_used_mb(snap);
        let ram_avail_mb = displayed_ram_avail_mb(snap);
        let ram_total_mb = m.ram_total_mb.max(ram_proc_mb + ram_avail_mb);
        let ram_used_pct = if ram_total_mb > 1.0 {
            (100.0 * (ram_total_mb - ram_avail_mb).max(0.0) / ram_total_mb).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let ram_col = if m.residency_critical || ram_used_pct >= 92.0 {
            COL_RED
        } else if m.residency_pressured || ram_used_pct >= 82.0 {
            COL_ORANGE
        } else {
            COL_BLUE
        };
        self.draw_text(12, 379, "RAM", TXT_PRIMARY, 1, true);
        self.fill_bar(Rect::new(52, 381, 88, 9), (ram_used_pct / 100.0) as f32, ram_col);
        self.draw_text(144, 379, &format!("{:3.0}%", ram_used_pct), ram_col, 1, true);
        let ram_r = format!("Proc {}  Free {}", fmt_gb(ram_proc_mb), fmt_gb(ram_avail_mb));
        self.draw_text_right(PANEL_W - 12, 379, &ram_r, TXT_SECONDARY, 1, true);

        // Commit & Swap row (y = 396)
        let commit_s = format!(
            "Commit Free:{}  Priv:{}",
            fmt_gb(m.commit_avail_mb),
            fmt_gb(m.proc_private_mb)
        );
        self.draw_text(12, 396, &commit_s, TXT_SECONDARY, 1, true);
        let swap_col = if snap.sys.linux_swap_mb >= 256.0 || snap.sys.sys_swap_mb >= 2048.0 {
            COL_RED
        } else if snap.sys.linux_swap_mb > 0.0 {
            COL_YELLOW
        } else {
            TXT_MUTED
        };
        let swap_s = if snap.sys.has_linux_mem {
            format!(
                "Swap:{} (Sys {})",
                fmt_mb_short(snap.sys.linux_swap_mb),
                fmt_mb_short(snap.sys.sys_swap_mb)
            )
        } else {
            "Swap: n/a".to_owned()
        };
        self.draw_text_right(PANEL_W - 12, 396, &swap_s, swap_col, 1, true);

        // VIctory Internal Memory Pools row (y = 412)
        let shad_mb = m.shadow_card_mb + m.shadow_window_mb;
        let pools_s = format!(
            "Pools: Shad {}  Tex {}(F {})  Stg {}  Scr {}",
            fmt_gb(shad_mb),
            fmt_gb(m.tex_pool_held_mb),
            fmt_mb_short(m.tex_pool_free_mb),
            fmt_mb_short(m.tex_staging_mb),
            fmt_mb_short(m.scratch_live_mb)
        );
        self.draw_text(12, 412, &pools_s, TXT_SECONDARY, 1, true);

        // XMem Physical Sections & Views row (y = 428)
        let xmem_s = format!(
            "XMem:  Phys {}  Views {}  Alias64K {}",
            fmt_gb(m.xmem_sections_mb),
            fmt_count(m.xmem_views as f64),
            fmt_count(m.xmem_aliased_pages as f64)
        );
        self.draw_text(12, 428, &xmem_s, TXT_SECONDARY, 1, true);

        // Bus / Transfer Bandwidth row (y = 444)
        let up_gb_s = ((snap.card_up_mb * snap.fps) / 1024.0).clamp(0.0, 99.9);
        let xfer_s = format!(
            "Xfer:  Up {}/f({:.1}G/s)  Back {}/f  Copy {}/f",
            fmt_mb_short(snap.card_up_mb),
            up_gb_s,
            fmt_mb_short(snap.copy_back_mb),
            fmt_mb_short(snap.title_copy_mb)
        );
        self.draw_text(12, 444, &xfer_s, COL_ORANGE, 1, true);

        // Live memory-management stall row 1: host::mapped() residency waits (y = 460)
        let map_col = if snap.mapped_wait_ms >= 5.0 || m.mapped_wait_max_ms >= 30.0 {
            COL_RED
        } else if snap.mapped_wait_ms >= 1.0 || m.mapped_wait_max_ms >= 10.0 {
            COL_ORANGE
        } else if snap.mapped_wait_ms > 0.0 || m.mapped_wait_total_count > 0 {
            COL_YELLOW
        } else {
            TXT_MUTED
        };
        let map_l = format!(
            "MapWait:{}ms/f ({}/s) Tot {} Max {}ms",
            fmt_ms_compact(snap.mapped_wait_ms),
            fmt_count(snap.mapped_stalls_per_s),
            fmt_duration_ms(m.mapped_wait_total_ms),
            fmt_ms_compact(m.mapped_wait_max_ms)
        );
        let map_r = format!("#{}", fmt_count(m.mapped_wait_total_count as f64));
        self.draw_text(12, 460, &map_l, map_col, 1, true);
        self.draw_text_right(PANEL_W - 12, 460, &map_r, map_col, 1, true);

        // Live memory-management stall row 2: resource::SWEPT_US sweep latency (y = 476)
        let sweep_avg_ms = if m.sweep_total_count > 0 {
            m.sweep_total_ms / m.sweep_total_count as f64
        } else {
            0.0
        };
        let sweep_col = if m.sweep_max_ms >= 30.0 || snap.sweep_ms >= 4.0 {
            COL_RED
        } else if m.sweep_max_ms >= 12.0 || snap.sweep_ms >= 1.0 {
            COL_ORANGE
        } else if snap.sweep_ms > 0.0 || m.sweep_total_count > 0 {
            TXT_SECONDARY
        } else {
            TXT_MUTED
        };
        let sweep_l = format!(
            "Sweep:  {}ms/f ({}x) Avg {}ms Max {}ms",
            fmt_ms_compact(snap.sweep_ms),
            fmt_count(m.sweep_total_count as f64),
            fmt_ms_compact(sweep_avg_ms),
            fmt_ms_compact(m.sweep_max_ms)
        );
        let sweep_r = format!("Tot {}", fmt_duration_ms(m.sweep_total_ms));
        self.draw_text(12, 476, &sweep_l, sweep_col, 1, true);
        self.draw_text_right(PANEL_W - 12, 476, &sweep_r, sweep_col, 1, true);

        // 9. Engine & Pipeline section (y = 494..582)
        self.hline(12, 494, PANEL_W - 24, DIVIDER);
        self.draw_text(12, 499, "ENGINE & PIPELINE", TXT_ACCENT, 1, true);
        let fq = format!(
            "Flt {}  Q {}  Lists {}",
            m.flights_in_air.min(999),
            m.queue_depth.min(999),
            fmt_count(m.host_lists_alive as f64)
        );
        self.draw_text_right(PANEL_W - 12, 499, &fq, TXT_MUTED, 1, true);

        // Row 1: Draws / Drops / Mesh (y = 515)
        let draws_s = format!(
            "Draws: {}/f  Drop: {}  IndDrop: {}  Mesh: {}",
            fmt_count(snap.draws_per_frame),
            fmt_count(snap.draws_dropped_per_frame),
            fmt_count(snap.indirect_dropped_per_frame),
            fmt_count(snap.mesh_groups_per_frame)
        );
        self.draw_text(12, 515, &draws_s, TXT_PRIMARY, 1, true);

        // Row 2: PSO / Bindless Tex Queue / Dynamic Descriptors (y = 531)
        let desc_pct = if m.dyn_desc_total > 0 {
            (100.0 * f64::from(m.dyn_desc_used) / f64::from(m.dyn_desc_total)).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let pso_s = format!(
            "PSO: {}q ({})  TexQ: {}/{}/{}  Desc: {:2.0}%",
            fmt_count(snap.pipelines_queued as f64),
            fmt_count(m.pipelines_total_made as f64),
            fmt_count(m.bindless_queued as f64),
            fmt_count(m.bindless_due as f64),
            fmt_count(m.bindless_waiting as f64),
            desc_pct
        );
        let pso_col = if snap.pipelines_queued > 0 || desc_pct >= 75.0 {
            COL_YELLOW
        } else {
            TXT_SECONDARY
        };
        self.draw_text(12, 531, &pso_s, pso_col, 1, true);

        // Row 3: Ray Tracing & Render mode (y = 547)
        let rt_s = if m.hwrt_active {
            format!(
                "RT: DXR 1.1  BLAS {}/f  TLAS {}/f  Prep {}ms",
                fmt_count(snap.hwrt_blas_per_frame),
                fmt_count(snap.hwrt_tlas_per_frame),
                fmt_ms_compact(snap.hwrt_prep_ms)
            )
        } else if m.bvh_sw {
            "RT: Software BVH Builder".to_owned()
        } else if m.ambient_active {
            "RT: Ambient Fallback (HW-RT off)".to_owned()
        } else {
            "RT: Off".to_owned()
        };
        self.draw_text(
            12,
            547,
            &rt_s,
            if m.hwrt_active { COL_GREEN } else { TXT_MUTED },
            1,
            true,
        );

        // Row 4: Self-measured HUD cost & scale controls (y = 563)
        let scale_tag = match snap.active_scale {
            Some(s) => format!("{:.2}x", s),
            None => "Auto".to_owned(),
        };
        let hud_l = format!("HUD: {}/f  Scale: {}", fmt_us_short(snap.hud_cost_us), scale_tag);
        self.draw_text(12, 563, &hud_l, TXT_MUTED, 1, false);
        self.draw_text_right(PANEL_W - 12, 563, "Ctrl+Shift+ +/-/0 resize", TXT_MUTED, 1, false);
    }

    fn draw_header(&mut self, snap: &OverlaySnapshot, accent: Color, show_hints: bool) {
        self.fill_rect(1, 1, PANEL_W - 2, 24, BG_HEADER);
        self.fill_rect(1, 1, PANEL_W - 2, 2, accent);
        self.hline(1, 25, PANEL_W - 2, BORDER_SUBTLE);

        let rt_tag = if snap.memory.hwrt_active {
            "HW-RT"
        } else if snap.memory.bvh_sw {
            "SW-RT"
        } else {
            "NO-RT"
        };
        let present_h = snap.resolution.1.min(9999);
        let mode_h = snap.display_mode.1.min(9999);
        let title = if mode_h > 0 && mode_h != present_h {
            format!("VICTORY {present_h}p (Mode {mode_h}p) {rt_tag}")
        } else {
            format!("VICTORY {present_h}p {rt_tag}")
        };
        self.draw_text(12, 8, &title, TXT_PRIMARY, 1, true);

        let hint = if show_hints {
            "S+F11:Mode F10:Pos F9:Sz"
        } else {
            "[S+F11] [S+F9]"
        };
        self.draw_text_right(PANEL_W - 10, 8, hint, TXT_MUTED, 1, false);
    }

    fn draw_hw_identity(&mut self, snap: &OverlaySnapshot, y: u32) {
        let cpu_raw = if snap.cpu_name.is_empty() {
            "Unknown CPU"
        } else {
            snap.cpu_name
        };
        let gpu_raw = if snap.gpu_name.is_empty() {
            "Host D3D12 GPU"
        } else {
            &snap.gpu_name
        };
        let cpu = short_cpu_name(cpu_raw);
        let gpu = short_gpu_name(gpu_raw);
        let ram_part = if snap.memory.ram_total_mb >= 1024.0 {
            format!(" | {} RAM", fmt_gb(snap.memory.ram_total_mb))
        } else {
            String::new()
        };
        // Max 60 chars across `PANEL_W - 24 = 480 px`: allocate room so both
        // CPU and GPU remain visible even for very long hardware strings.
        let max_total = 60usize;
        let sep = " | ";
        let budget = max_total.saturating_sub(ram_part.chars().count() + sep.len());
        let cpu_len = cpu.chars().count();
        let gpu_len = gpu.chars().count();
        let (cpu_fit, gpu_fit) = if cpu_len + gpu_len <= budget {
            (cpu, gpu)
        } else {
            let cpu_cap = budget.min(26).min(cpu_len);
            let gpu_cap = budget.saturating_sub(cpu_cap);
            (truncate_ascii(cpu, cpu_cap), truncate_ascii(gpu, gpu_cap))
        };
        let line = format!("{cpu_fit}{sep}{gpu_fit}{ram_part}");
        self.draw_text(12, y, truncate_ascii(&line, max_total), TXT_MUTED, 1, false);
    }

    fn draw_hero_fps(&mut self, snap: &OverlaySnapshot, y: u32) {
        let fps_col = fps_color(snap.fps, snap.target_interval_ms);
        let fps_str = fmt_fps_short(snap.fps);
        self.draw_text(12, y, &fps_str, fps_col, 2, true);
        let fps_label_x = 12 + (fps_str.len() as u32) * GLYPH_W * 2 + 4;
        self.draw_text(fps_label_x, y + 10, "FPS", TXT_MUTED, 1, true);

        // Right-side timing & low-percentile rows
        let col_x = 114;
        let timing_s = format!(
            "AVG {}ms  CUR {}ms",
            fmt_ms_compact(snap.avg_ms),
            fmt_ms_compact(snap.cur_ms)
        );
        self.draw_text(col_x, y + 1, &timing_s, TXT_PRIMARY, 1, true);
        let p_s = format!(
            "P99 {}  MAX {}ms",
            fmt_ms_compact(snap.p99_ms),
            fmt_ms_compact(snap.worst_ms)
        );
        self.draw_text_right(PANEL_W - 12, y + 1, &p_s, TXT_SECONDARY, 1, true);

        let low_s = format!(
            "1%L {}  0.1%L {}",
            fmt_fps_short(snap.low_1pct_fps).trim(),
            fmt_fps_short(snap.low_01pct_fps).trim()
        );
        self.draw_text(col_x, y + 15, &low_s, TXT_SECONDARY, 1, true);
        let cap_s = if snap.target_interval_ms >= 1.0 {
            let cap = (1000.0 / snap.target_interval_ms).min(1000.0);
            format!("P95 {}  CAP {:.0}", fmt_ms_compact(snap.p95_ms), cap)
        } else {
            format!("P95 {}ms", fmt_ms_compact(snap.p95_ms))
        };
        self.draw_text_right(PANEL_W - 12, y + 15, &cap_s, TXT_MUTED, 1, true);

        // Hitch (>80 ms in last 10 s) & stutter summary row
        let hitch_col = if snap.hitches_10s > 0 {
            COL_RED
        } else if snap.last_hitch_ago_s.is_some() {
            COL_YELLOW
        } else {
            COL_GREEN
        };
        let hitch_s = match snap.last_hitch_ago_s {
            Some(ago) => format!(
                "Hitch(10s):{}  Last:{}ms ({}s ago)",
                snap.hitches_10s.min(999),
                fmt_ms_compact(snap.last_hitch_ms),
                ago.min(9999)
            ),
            None => "Hitch(10s): 0  (>80ms)".to_owned(),
        };
        self.draw_text(12, y + 29, &hitch_s, hitch_col, 1, true);
        let stut_s = format!("Stut:{}", snap.stutters.min(999));
        let stut_col = if snap.stutters > 0 { COL_ORANGE } else { TXT_MUTED };
        self.draw_text_right(PANEL_W - 12, y + 29, &stut_s, stut_col, 1, true);
    }

    fn draw_bottleneck_banner(&mut self, snap: &OverlaySnapshot, y: u32, accent: Color) {
        let bx = 12;
        let bw = PANEL_W - 24;
        let bh = 40;
        let tint = Color::rgba(accent.r / 5, accent.g / 5, accent.b / 5, 224);
        self.fill_rounded_rect(bx, y, bw, bh, 4, tint);
        self.stroke_rect(bx, y, bw, bh, Color::rgba(accent.r, accent.g, accent.b, 170));
        self.fill_rect(bx + 1, y + 1, 4, bh - 2, accent);

        self.draw_text(bx + 10, y + 5, snap.bottleneck.badge(), accent, 1, true);
        if !snap.bottleneck_right_tag.is_empty() {
            let tag = truncate_ascii(&snap.bottleneck_right_tag, 16);
            self.draw_text_right(bx + bw - 8, y + 5, tag, TXT_PRIMARY, 1, true);
        }
        let detail = truncate_ascii(&snap.bottleneck_detail, 57);
        self.draw_text(bx + 10, y + 22, detail, TXT_PRIMARY, 1, true);
    }

    fn draw_frametime_graph(
        &mut self,
        snap: &OverlaySnapshot,
        y: u32,
        plot_h: u32,
        show_header: bool,
    ) {
        let gx = 12;
        let gw = PANEL_W - 24;
        let ceil_ms = graph_ceil_ms(&snap.frame_history);
        let (guides, axis_label) = graph_guides(ceil_ms);

        let plot_y = if show_header {
            let title = format!("FRAMETIME ({}F)", super::metrics::HISTORY_LEN);
            self.draw_text(gx, y, &title, TXT_ACCENT, 1, true);
            self.draw_text_right(gx + gw, y, axis_label, TXT_MUTED, 1, false);
            y + 14
        } else {
            y
        };

        self.fill_rect(gx, plot_y, gw, plot_h, BG_INSET);
        self.stroke_rect(gx, plot_y, gw, plot_h, BORDER_SUBTLE);

        // Dashed horizontal guide lines aligned using the exact same rounding as the curve.
        for &(ms_line, col) in guides {
            if ms_line < ceil_ms * 0.96 {
                let ly = frametime_y(ms_line, ceil_ms, plot_y, plot_h);
                self.hline_dashed(gx + 2, ly, gw - 4, col);
            }
        }

        // Plot newest frames right-aligned across the inner width.
        let inner_w = (gw - 4) as usize;
        let samples = &snap.frame_history;
        if samples.is_empty() || inner_w == 0 {
            return;
        }
        let cols = inner_w;
        let total = samples.len();
        let bottom_y = plot_y + plot_h.saturating_sub(2);
        let mut prev_y: Option<u32> = None;
        for px in 0..cols {
            let s_idx = (px * super::metrics::HISTORY_LEN) / cols;
            if s_idx + total < super::metrics::HISTORY_LEN {
                continue;
            }
            let idx = s_idx + total - super::metrics::HISTORY_LEN;
            let raw = samples[idx];
            let raw_ms = if raw.is_finite() && raw > 0.0 { raw } else { 0.0 };
            let x = gx + 2 + px as u32;
            let top_y = frametime_y(raw_ms, ceil_ms, plot_y, plot_h);

            let line_col = frametime_color(raw_ms);
            let fill_col = Color::rgba(line_col.r, line_col.g, line_col.b, 54);
            if bottom_y > top_y {
                self.fill_rect(x, top_y, 1, bottom_y - top_y, fill_col);
            }
            // Connect consecutive heights inclusively so rising & falling edges
            // both render as crisp continuous lines.
            if let Some(py) = prev_y {
                let y0 = py.min(top_y);
                let y1 = py.max(top_y);
                self.fill_rect(x, y0, 1, y1 - y0 + 1, line_col);
            } else {
                self.fill_rect(
                    x,
                    top_y,
                    1,
                    2.min(bottom_y.saturating_sub(top_y).max(1)),
                    line_col,
                );
            }
            // Mark spikes clipped above the Y-axis ceiling with a crisp 1px cap
            // inside the top padding row so outliers stay obvious without
            // crushing steady gameplay into the bottom of the graph.
            if raw_ms > ceil_ms && plot_y + 1 < top_y {
                self.fill_rect(x, plot_y + 1, 1, 1, TXT_PRIMARY);
            }
            prev_y = Some(top_y);
        }
    }

    fn draw_stacked_breakdown_bar(&mut self, snap: &OverlaySnapshot, y: u32, h: u32) {
        let rect = Rect::new(12, y, PANEL_W - 24, h);
        // Partition frame_ms into:
        // [GPU Busy | Mem Sync (part of idle behind us) | Other Submit Idle | Other Idle | Frame Paced]
        let frame = snap.avg_ms.max(1e-3);
        let gpu_frac = (snap.gpu_busy_ms / frame).clamp(0.0, 1.0) as f32;
        let idle_behind_frac = (snap.gpu_idle_behind_ms / frame).clamp(0.0, 1.0) as f32;
        let sync_share = if snap.submit_busy_ms > 1e-3 {
            (snap.mem_sync_ms / snap.submit_busy_ms).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let sync_stall = idle_behind_frac * sync_share;
        let sub_other_stall = idle_behind_frac * (1.0 - sync_share);
        let other_idle_frac = (snap.gpu_idle_other_ms / frame).clamp(0.0, 1.0) as f32;
        let paced_idle_frac = (snap.gpu_idle_paced_ms / frame).clamp(0.0, 1.0) as f32;

        self.fill_stacked_bar(
            rect,
            &[
                (gpu_frac, COL_GREEN),
                (sync_stall, COL_ORANGE),
                (sub_other_stall, COL_YELLOW),
                (other_idle_frac, COL_BLUE),
                (paced_idle_frac, COL_CYAN),
            ],
        );
    }

    // -----------------------------------------------------------------------
    // 2D Drawing Primitives (fast premultiplied RGBA8)
    // -----------------------------------------------------------------------

    #[inline]
    fn blend_premul_at(&mut self, idx: usize, pm: [u8; 4]) {
        let sa = u32::from(pm[3]);
        if sa == 255 {
            self.pixels[idx..idx + 4].copy_from_slice(&pm);
            return;
        }
        let inv = 255 - sa;
        let dr = u32::from(self.pixels[idx]);
        let dg = u32::from(self.pixels[idx + 1]);
        let db = u32::from(self.pixels[idx + 2]);
        let da = u32::from(self.pixels[idx + 3]);

        let out_a = (sa + (da * inv + 127) / 255).min(255);
        let out_r = (u32::from(pm[0]) + (dr * inv + 127) / 255).min(out_a);
        let out_g = (u32::from(pm[1]) + (dg * inv + 127) / 255).min(out_a);
        let out_b = (u32::from(pm[2]) + (db * inv + 127) / 255).min(out_a);

        self.pixels[idx] = out_r as u8;
        self.pixels[idx + 1] = out_g as u8;
        self.pixels[idx + 2] = out_b as u8;
        self.pixels[idx + 3] = out_a as u8;
    }

    /// Writes `c` (premultiplied) directly without alpha blending over dst.
    fn fill_rect_overwrite(&mut self, x: u32, y: u32, w: u32, h: u32, c: Color) {
        if w == 0 || h == 0 {
            return;
        }
        let x1 = x.saturating_add(w).min(self.active_w);
        let y1 = y.saturating_add(h).min(self.active_h);
        if x >= x1 || y >= y1 {
            return;
        }
        let pm = c.premul();
        let stride = (MAX_TEX_W * 4) as usize;
        let x0_b = (x * 4) as usize;
        let x1_b = (x1 * 4) as usize;
        for py in y..y1 {
            let row = (py as usize) * stride;
            self.pixels[row + x0_b..row + x1_b]
                .as_chunks_mut::<4>()
                .0
                .fill(pm);
        }
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, c: Color) {
        if w == 0 || h == 0 || c.a == 0 {
            return;
        }
        if c.a == 255 {
            self.fill_rect_overwrite(x, y, w, h, c);
            return;
        }
        let x1 = x.saturating_add(w).min(self.active_w);
        let y1 = y.saturating_add(h).min(self.active_h);
        if x >= x1 || y >= y1 {
            return;
        }
        let pm = c.premul();
        let sr = u32::from(pm[0]);
        let sg = u32::from(pm[1]);
        let sb = u32::from(pm[2]);
        let sa = u32::from(pm[3]);
        let inv = 255 - sa;
        let stride = (MAX_TEX_W * 4) as usize;
        let x0_b = (x * 4) as usize;
        let x1_b = (x1 * 4) as usize;
        for py in y..y1 {
            let row = (py as usize) * stride;
            for dst in self.pixels[row + x0_b..row + x1_b].as_chunks_mut::<4>().0 {
                let da = u32::from(dst[3]);
                let out_a = (sa + (da * inv + 127) / 255).min(255);
                let out_r = (sr + (u32::from(dst[0]) * inv + 127) / 255).min(out_a);
                let out_g = (sg + (u32::from(dst[1]) * inv + 127) / 255).min(out_a);
                let out_b = (sb + (u32::from(dst[2]) * inv + 127) / 255).min(out_a);
                dst[0] = out_r as u8;
                dst[1] = out_g as u8;
                dst[2] = out_b as u8;
                dst[3] = out_a as u8;
            }
        }
    }

    fn fill_rounded_rect_overwrite(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        radius: u32,
        c: Color,
    ) {
        if w == 0 || h == 0 || c.a == 0 {
            return;
        }
        let r = radius.min(w / 2).min(h / 2);
        let x1 = x.saturating_add(w).min(self.active_w);
        let y1 = y.saturating_add(h).min(self.active_h);
        for py in y..y1 {
            let inset = rounded_corner_inset(py - y, (y + h - 1).saturating_sub(py), r);
            let row_x0 = x.saturating_add(inset);
            let row_x1 = x1.saturating_sub(inset);
            if row_x0 < row_x1 {
                self.fill_rect_overwrite(row_x0, py, row_x1 - row_x0, 1, c);
            }
        }
    }

    fn fill_rounded_rect(&mut self, x: u32, y: u32, w: u32, h: u32, radius: u32, c: Color) {
        if w == 0 || h == 0 || c.a == 0 {
            return;
        }
        let r = radius.min(w / 2).min(h / 2);
        let x1 = x.saturating_add(w).min(self.active_w);
        let y1 = y.saturating_add(h).min(self.active_h);
        for py in y..y1 {
            let inset = rounded_corner_inset(py - y, (y + h - 1).saturating_sub(py), r);
            let row_x0 = x.saturating_add(inset);
            let row_x1 = x1.saturating_sub(inset);
            if row_x0 < row_x1 {
                self.fill_rect(row_x0, py, row_x1 - row_x0, 1, c);
            }
        }
    }

    fn stroke_rect(&mut self, x: u32, y: u32, w: u32, h: u32, c: Color) {
        if w < 2 || h < 2 {
            return;
        }
        self.hline(x, y, w, c);
        self.hline(x, y + h - 1, w, c);
        self.fill_rect(x, y + 1, 1, h - 2, c);
        self.fill_rect(x + w - 1, y + 1, 1, h - 2, c);
    }

    fn hline(&mut self, x: u32, y: u32, w: u32, c: Color) {
        self.fill_rect(x, y, w, 1, c);
    }

    fn hline_dashed(&mut self, x: u32, y: u32, w: u32, c: Color) {
        let mut cur = x;
        let end = x.saturating_add(w).min(self.active_w);
        while cur < end {
            let seg = 4.min(end - cur);
            self.fill_rect(cur, y, seg, 1, c);
            cur = cur.saturating_add(7);
        }
    }

    fn fill_bar(&mut self, r: Rect, frac: f32, fg: Color) {
        self.fill_rect(r.x, r.y, r.w, r.h, BG_TRACK);
        self.stroke_rect(r.x, r.y, r.w, r.h, BORDER_SUBTLE);
        let fill_w = ((r.w.saturating_sub(2) as f32) * frac.clamp(0.0, 1.0)).round() as u32;
        if fill_w > 0 && r.h > 2 {
            self.fill_rect(r.x + 1, r.y + 1, fill_w, r.h - 2, fg);
        }
    }

    fn fill_stacked_bar(&mut self, r: Rect, segments: &[(f32, Color)]) {
        self.fill_rect(r.x, r.y, r.w, r.h, BG_TRACK);
        self.stroke_rect(r.x, r.y, r.w, r.h, BORDER_SUBTLE);
        if r.w <= 2 || r.h <= 2 {
            return;
        }
        let inner_w = (r.w - 2) as f32;
        let mut cur = r.x + 1;
        let end = r.x + r.w - 1;
        for &(frac, col) in segments {
            if cur >= end {
                break;
            }
            let seg_w = (inner_w * frac.clamp(0.0, 1.0)).round() as u32;
            let draw_w = seg_w.min(end - cur);
            if draw_w > 0 {
                self.fill_rect(cur, r.y + 1, draw_w, r.h - 2, col);
                cur += draw_w;
            }
        }
    }

    fn draw_text(&mut self, x: u32, y: u32, text: &str, color: Color, scale: u32, shadow: bool) {
        let scale = scale.max(1);
        let adv = GLYPH_W * scale;
        #[cfg(test)]
        if !text.is_empty() {
            let w = (text.chars().count() as u32).saturating_mul(adv);
            let h = 12 * scale;
            self.placed_texts
                .push((x, y, x.saturating_add(w), y.saturating_add(h), text.to_owned()));
        }
        let fg_pm = color.premul();
        let sh_pm = TXT_SHADOW.premul();
        let mut cx = x;
        for ch in text.chars() {
            if cx >= self.active_w {
                break;
            }
            if ch != ' ' {
                let rows = glyph_rows(ch);
                if shadow {
                    self.draw_glyph_premul(cx + scale, y + scale, rows, TXT_SHADOW, sh_pm, scale);
                }
                self.draw_glyph_premul(cx, y, rows, color, fg_pm, scale);
            }
            cx = cx.saturating_add(adv);
        }
    }

    fn draw_text_right(
        &mut self,
        right_x: u32,
        y: u32,
        text: &str,
        color: Color,
        scale: u32,
        shadow: bool,
    ) {
        let scale = scale.max(1);
        let width = (text.chars().count() as u32).saturating_mul(GLYPH_W * scale);
        let x = right_x.saturating_sub(width);
        self.draw_text(x, y, text, color, scale, shadow);
    }

    fn draw_glyph_premul(
        &mut self,
        x: u32,
        y: u32,
        rows: &[u8; 12],
        color: Color,
        pm: [u8; 4],
        scale: u32,
    ) {
        if scale == 1 {
            let active_w = self.active_w;
            let active_h = self.active_h;
            for (ry, &bits) in rows.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let py = y + ry as u32;
                if py >= active_h {
                    break;
                }
                let row_off = (py * MAX_TEX_W) as usize;
                for col in 0..GLYPH_W {
                    if (bits >> (7 - col)) & 1 != 0 {
                        let px = x + col;
                        if px < active_w {
                            self.blend_premul_at((row_off + px as usize) * 4, pm);
                        }
                    }
                }
            }
            return;
        }
        for (ry, &bits) in rows.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let py = y + (ry as u32) * scale;
            if py >= self.active_h {
                break;
            }
            for col in 0..GLYPH_W {
                if (bits >> (7 - col)) & 1 != 0 {
                    self.fill_rect(x + col * scale, py, scale, scale, color);
                }
            }
        }
    }
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn png_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    let crc = png_crc32(&png[start..]);
    png.extend_from_slice(&crc.to_be_bytes());
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[inline]
fn rounded_corner_inset(dy_top: u32, dy_bot: u32, r: u32) -> u32 {
    let dy = dy_top.min(dy_bot);
    if dy < r {
        let d = (r - dy) as i32;
        let rr = r as i32;
        (rr - (((rr * rr - d * d).max(0) as f32).sqrt().ceil() as i32)).max(0) as u32
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Formatting & Semantic Color Helpers
// ---------------------------------------------------------------------------

fn bottleneck_color(b: Bottleneck) -> Color {
    match b {
        Bottleneck::WarmingUp => TXT_MUTED,
        Bottleneck::FramePaced => COL_CYAN,
        Bottleneck::GpuBound => COL_GREEN,
        Bottleneck::Balanced => COL_CYAN,
        Bottleneck::CpuSubmitBound | Bottleneck::CpuGameBound => COL_YELLOW,
        Bottleneck::MemSyncBound => COL_ORANGE,
        Bottleneck::MemVramBound | Bottleneck::MemRamBound => COL_RED,
        Bottleneck::ShaderCompile => COL_MAGENTA,
    }
}

/// Computes a quantized Y-axis ceiling (ms) for the frametime graph from a
/// robust high percentile (P95 over the newest `HISTORY_LEN` valid samples;
/// max when fewer than 10 samples exist) so isolated hitch spikes clip cleanly
/// at the top instead of flattening steady gameplay into the bottom pixels,
/// while scaling cleanly across 240 FPS (`4.17ms`) through <10 FPS (`>100ms`).
pub(crate) fn graph_ceil_ms(samples: &[f32]) -> f32 {
    let mut buf = [0.0f32; super::metrics::HISTORY_LEN];
    let tail = if samples.len() > super::metrics::HISTORY_LEN {
        &samples[samples.len() - super::metrics::HISTORY_LEN..]
    } else {
        samples
    };
    let mut n = 0usize;
    for &v in tail {
        if v.is_finite() && v > 0.0 {
            buf[n] = v;
            n += 1;
        }
    }
    if n == 0 {
        return 40.0;
    }
    let valid = &mut buf[..n];
    valid.sort_by(f32::total_cmp);
    let ref_ms = if n < 10 {
        valid[n - 1]
    } else {
        let idx = ((0.95 * (n - 1) as f64).ceil() as usize).min(n - 1);
        valid[idx]
    };

    if ref_ms <= 6.5 {
        10.0
    } else if ref_ms <= 14.5 {
        20.0
    } else if ref_ms <= 28.0 {
        40.0
    } else if ref_ms <= 38.0 {
        50.0
    } else if ref_ms <= 62.0 {
        75.0
    } else if ref_ms <= 100.0 {
        120.0
    } else {
        200.0
    }
}

/// Maps a frametime `ms` onto a pixel Y coordinate inside a plot box
/// `(plot_y, plot_h)` with 2px inner padding (`plot_y + 2` at `ceil_ms` down
/// to `plot_y + plot_h - 2` at `0 ms`). Shared by both guide lines and plotted
/// frame points so steady frametimes land pixel-exact on their reference lines.
pub(crate) fn frametime_y(ms: f32, ceil_ms: f32, plot_y: u32, plot_h: u32) -> u32 {
    let bottom_y = plot_y + plot_h.saturating_sub(2);
    let inner_h = plot_h.saturating_sub(4) as f32;
    if !ms.is_finite() || ms <= 0.0 || !ceil_ms.is_finite() || ceil_ms <= 0.0 || inner_h <= 0.0 {
        return bottom_y;
    }
    let frac = (ms / ceil_ms).clamp(0.0, 1.0);
    let h_px = (frac * inner_h).round() as u32;
    bottom_y.saturating_sub(h_px)
}

fn graph_guides(ceil_ms: f32) -> (&'static [(f32, Color)], &'static str) {
    const G_10: &[(f32, Color)] = &[
        (4.167, Color::rgba(58, 198, 250, 95)),
        (8.333, Color::rgba(64, 228, 132, 95)),
    ];
    const G_20: &[(f32, Color)] = &[
        (8.333, Color::rgba(58, 198, 250, 95)),
        (16.667, Color::rgba(64, 228, 132, 95)),
    ];
    const G_40_50: &[(f32, Color)] = &[
        (16.667, Color::rgba(64, 228, 132, 95)),
        (33.333, Color::rgba(252, 206, 64, 95)),
    ];
    const G_75: &[(f32, Color)] = &[
        (16.667, Color::rgba(64, 228, 132, 95)),
        (33.333, Color::rgba(252, 206, 64, 95)),
        (50.0, Color::rgba(255, 80, 90, 85)),
    ];
    const G_120: &[(f32, Color)] = &[
        (33.333, Color::rgba(252, 206, 64, 95)),
        (50.0, Color::rgba(255, 140, 58, 90)),
        (80.0, Color::rgba(255, 80, 90, 85)),
    ];
    const G_200: &[(f32, Color)] = &[
        (33.333, Color::rgba(252, 206, 64, 95)),
        (80.0, Color::rgba(255, 140, 58, 90)),
        (150.0, Color::rgba(255, 80, 90, 85)),
    ];

    if ceil_ms <= 10.5 {
        (G_10, "4.2 / 8.3ms  Y:10ms")
    } else if ceil_ms <= 20.5 {
        (G_20, "8.3 / 16.7ms  Y:20ms")
    } else if ceil_ms <= 40.5 {
        (G_40_50, "16.7 / 33.3ms  Y:40ms")
    } else if ceil_ms <= 50.5 {
        (G_40_50, "16.7 / 33.3ms  Y:50ms")
    } else if ceil_ms <= 75.5 {
        (G_75, "16.7/33.3/50  Y:75ms")
    } else if ceil_ms <= 120.5 {
        (G_120, "33.3/50/80  Y:120ms")
    } else {
        (G_200, "33.3/80/150  Y:200ms")
    }
}

fn fps_color(fps: f64, target_interval_ms: f64) -> Color {
    let target_fps = if target_interval_ms >= 1.0 {
        1000.0 / target_interval_ms
    } else {
        60.0
    };
    if fps >= (target_fps * 0.92).min(55.0) {
        COL_GREEN
    } else if fps >= 30.0 {
        COL_CYAN
    } else if fps >= 20.0 {
        COL_YELLOW
    } else if fps > 0.0 {
        COL_ORANGE
    } else {
        TXT_MUTED
    }
}

fn frametime_color(ms: f32) -> Color {
    if ms <= 17.5 {
        COL_GREEN
    } else if ms <= 34.5 {
        COL_YELLOW
    } else if ms <= 55.0 {
        COL_ORANGE
    } else {
        COL_RED
    }
}

fn util_color(pct: f64, warn: f64, crit: f64) -> Color {
    if pct >= crit {
        COL_RED
    } else if pct >= warn {
        COL_ORANGE
    } else {
        COL_GREEN
    }
}

fn effective_gpu_pct(snap: &OverlaySnapshot) -> f64 {
    if snap.sys.has_gpu_hw {
        f64::from(snap.sys.gpu_util_pct.min(100.0))
    } else {
        snap.gpu_busy_pct.clamp(0.0, 100.0)
    }
}

fn displayed_vram_used_mb(snap: &OverlaySnapshot) -> f64 {
    if snap.memory.vram_local_used_mb > 0.0 {
        snap.memory.vram_local_used_mb
    } else {
        snap.sys.nvidia_vram_used_mb
    }
}

fn displayed_vram_budget_mb(snap: &OverlaySnapshot) -> f64 {
    if snap.memory.vram_local_budget_mb > 0.0 {
        snap.memory.vram_local_budget_mb
    } else {
        snap.sys.nvidia_vram_total_mb
    }
}

fn displayed_ram_used_mb(snap: &OverlaySnapshot) -> f64 {
    if snap.sys.has_linux_mem && snap.sys.linux_rss_mb > 0.0 {
        snap.sys.linux_rss_mb
    } else if snap.memory.proc_working_set_mb > 0.0 {
        snap.memory.proc_working_set_mb
    } else {
        snap.memory.proc_private_mb
    }
}

fn displayed_ram_avail_mb(snap: &OverlaySnapshot) -> f64 {
    if snap.sys.has_linux_mem && snap.sys.linux_mem_avail_mb > 0.0 {
        snap.sys.linux_mem_avail_mb
    } else {
        snap.memory.ram_avail_mb
    }
}

fn fmt_count(v: f64) -> String {
    let v = if v.is_finite() && v > 0.0 { v } else { 0.0 };
    if v >= 1_000_000_000.0 {
        format!("{:.1}B", (v / 1_000_000_000.0).min(99.9))
    } else if v >= 1_000_000.0 {
        format!("{:.1}M", v / 1_000_000.0)
    } else if v >= 10_000.0 {
        format!("{:.0}k", v / 1_000.0)
    } else if v >= 1_000.0 {
        format!("{:.1}k", v / 1_000.0)
    } else {
        format!("{:.0}", v)
    }
}

fn fmt_fps_short(fps: f64) -> String {
    let fps = if fps.is_finite() && fps > 0.0 {
        fps.min(9999.0)
    } else {
        0.0
    };
    // Threshold at 99.95 (not 100.0) so 99.96 rounds to " 100" (4 chars)
    // instead of overflowing to "100.0" (5 chars) and colliding with labels.
    if fps >= 99.95 {
        format!("{:4.0}", fps)
    } else {
        format!("{:4.1}", fps)
    }
}

fn fmt_ms_compact(ms: f64) -> String {
    let ms = if ms.is_finite() && ms > 0.0 {
        ms.min(9999.0)
    } else {
        0.0
    };
    // Fixed 4-character width across 0..=9999 ms with 2 decimals below 10 ms
    // so 240/144/120 FPS frametimes show exact "4.17"/"6.94"/"8.33" instead of
    // rounded " 4.2"/" 6.9"/" 8.3", and 9.996/99.96 never overflow to 5 chars.
    if ms >= 99.95 {
        format!("{:4.0}", ms)
    } else if ms >= 9.995 {
        format!("{:4.1}", ms)
    } else {
        format!("{:4.2}", ms)
    }
}

fn fmt_gb(mb: f64) -> String {
    let gb = if mb.is_finite() && mb > 0.0 {
        (mb / 1024.0).min(999.0)
    } else {
        0.0
    };
    if gb >= 100.0 {
        format!("{:.0}G", gb)
    } else {
        format!("{:.1}G", gb)
    }
}

fn fmt_mb_short(mb: f64) -> String {
    let mb = if mb.is_finite() && mb > 0.0 {
        mb.min(999_999.0)
    } else {
        0.0
    };
    if mb >= 10_240.0 {
        format!("{:.0}G", mb / 1024.0)
    } else if mb >= 1024.0 {
        format!("{:.1}G", mb / 1024.0)
    } else {
        format!("{:.0}M", mb)
    }
}

fn fmt_us_short(us: f64) -> String {
    let us = if us.is_finite() && us > 0.0 {
        us.min(999_999.0)
    } else {
        0.0
    };
    if us >= 1000.0 {
        format!("{:.1}ms", us / 1000.0)
    } else {
        format!("{:.0}us", us)
    }
}

/// Formats cumulative durations (in milliseconds) cleanly with human units
/// (`208ms`, `1.1s`, `60s`, `1.0h`) instead of `"1.1kms"`.
fn fmt_duration_ms(ms: f64) -> String {
    let ms = if ms.is_finite() && ms > 0.0 { ms } else { 0.0 };
    if ms >= 3_599_500.0 {
        format!("{:.1}h", (ms / 3_600_000.0).min(99.9))
    } else if ms >= 59_950.0 {
        format!("{:.0}s", ms / 1000.0)
    } else if ms >= 999.5 {
        format!("{:.1}s", ms / 1000.0)
    } else {
        format!("{:.0}ms", ms)
    }
}

fn truncate_ascii(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::metrics::{
        FrameSample, HISTORY_LEN, MemorySnapshot, MetricsTracker, SystemTelemetry,
    };

    fn sample_snapshot() -> OverlaySnapshot {
        let mut tracker = MetricsTracker::new();
        for i in 0..90 {
            let spike = if i % 25 == 0 { 92.0 } else { 48.0 };
            tracker.push(FrameSample {
                frame_ms: spike,
                target_interval_ms: 16.67,
                submit_busy_ms: 38.0,
                gpu_idle_ms: 9.0,
                gpu_idle_behind_us_ms: 7.5,
                waits_for_gpu_ms: 1.2,
                title_copy_ms: 16.5,
                title_copy_mb: 155.0,
                texture_refresh_ms: 0.4,
                texture_mb: 22.0,
                copy_back_ms: 19.2,
                copy_back_mb: 41.0,
                card_up_mb: 98.0,
                heap_buf_ms: 0.3,
                draws: 9420,
                draws_dropped: 0,
                indirect_dropped: 0,
                mesh_groups: 42100,
                pipelines_queued: 0,
                pipelines_made: 0,
                hwrt_blas_ops: 48,
                hwrt_tlas_ops: 2,
                hwrt_prep_ms: 0.8,
                mapped_wait_count: 1,
                mapped_wait_ms: 0.4,
                sweep_ms: 0.1,
            });
        }
        let mem = MemorySnapshot {
            vram_local_used_mb: 11800.0,
            vram_local_budget_mb: 15200.0,
            vram_nonlocal_used_mb: 210.0,
            vram_rt_mb: 1720.0,
            vram_tex_mb: 6340.0,
            vram_buf_mb: 1450.0,
            vram_bvh_mb: 420.0,
            tex_handles_alive: 55128,
            host_lists_alive: 2961,
            ram_total_mb: 128000.0,
            ram_avail_mb: 94000.0,
            commit_avail_mb: 78000.0,
            proc_working_set_mb: 32200.0,
            proc_private_mb: 31500.0,
            shadow_card_mb: 1400.0,
            tex_pool_held_mb: 4800.0,
            tex_pool_free_mb: 190.0,
            tex_staging_mb: 128.0,
            scratch_live_mb: 64.0,
            xmem_sections_mb: 12400.0,
            xmem_views: 18420,
            xmem_aliased_pages: 312,
            dyn_desc_used: 48000,
            dyn_desc_total: 262144,
            flights_in_air: 2,
            queue_depth: 1,
            hwrt_active: true,
            pipelines_total_made: 1842,
            mapped_wait_total_count: 1420,
            mapped_wait_total_ms: 420.5,
            mapped_wait_max_ms: 18.2,
            sweep_total_count: 42,
            sweep_total_ms: 58.4,
            sweep_max_ms: 12.6,
            ..Default::default()
        };
        let sys = SystemTelemetry {
            has_gpu_hw: true,
            gpu_util_pct: 93.0,
            gpu_mem_util_pct: 68.0,
            gpu_clock_mhz: 2820,
            gpu_temp_c: 45.0,
            gpu_power_w: 240.0,
            has_cpu_hw: true,
            cpu_busy_pct: 21.0,
            cpu_busiest_core_pct: 55.0,
            cpu_temp_c: 62.0,
            has_proc_cpu: true,
            proc_cpu_pct: 28.0,
            proc_cpu_cores: 4.5,
            has_linux_mem: true,
            linux_rss_mb: 32200.0,
            linux_swap_mb: 0.0,
            sys_swap_mb: 7.0,
            linux_mem_avail_mb: 94100.0,
            ..Default::default()
        };
        let mut snap = tracker.snapshot((2560, 1440), mem, sys);
        snap.gpu_name = "NVIDIA GeForce RTX 5080".to_owned();
        snap.hud_cost_us = 48.0;
        snap
    }

    fn extreme_snapshot() -> OverlaySnapshot {
        OverlaySnapshot {
            resolution: (3840, 2160),
            display_mode: (2560, 1440),
            cpu_name: "AMD Ryzen 9 7950X3D 16-Core Ultra Long Brand String",
            gpu_name: "AMD Radeon RX 7900 XTX (RADV NAVI31 Super Long Adapter Name)".to_owned(),
            total_frames: 9_999_999,
            fps: 9999.9,
            cur_ms: 9999.9,
            avg_ms: 9999.9,
            p95_ms: 9999.9,
            p99_ms: 9999.9,
            worst_ms: 9999.9,
            low_1pct_fps: 9999.9,
            low_01pct_fps: 9999.9,
            stutters: 999,
            hitches_10s: 999,
            last_hitch_ms: 9999.9,
            last_hitch_ago_s: Some(9999),
            target_interval_ms: 16.67,
            gpu_busy_ms: 9999.9,
            gpu_busy_pct: 100.0,
            submit_busy_ms: 9999.9,
            gpu_idle_ms: 9999.9,
            gpu_idle_behind_ms: 9999.9,
            gpu_idle_paced_ms: 9999.9,
            gpu_idle_other_ms: 9999.9,
            waits_for_gpu_ms: 9999.9,
            title_copy_ms: 9999.9,
            title_copy_mb: 99999.0,
            texture_refresh_ms: 9999.9,
            texture_mb: 99999.0,
            copy_back_ms: 9999.9,
            copy_back_mb: 99999.0,
            card_up_mb: 99999.0,
            heap_buf_ms: 9999.9,
            mapped_wait_ms: 9999.9,
            mapped_stalls_per_s: 999_999.0,
            sweep_ms: 9999.9,
            mem_sync_ms: 9999.9,
            draws_per_frame: 99_999_999.0,
            draws_dropped_per_frame: 999_999.0,
            indirect_dropped_per_frame: 999_999.0,
            mesh_groups_per_frame: 99_999_999.0,
            pipelines_queued: 999_999,
            pipelines_made_per_s: 9999.0,
            hwrt_blas_per_frame: 999_999.0,
            hwrt_tlas_per_frame: 999_999.0,
            hwrt_prep_ms: 9999.9,
            hud_cost_us: 999_999.0,
            active_scale: Some(2.75),
            bottleneck: Bottleneck::MemRamBound,
            bottleneck_detail: "A".repeat(120),
            bottleneck_right_tag: "B".repeat(40),
            memory: MemorySnapshot {
                vram_local_used_mb: 999_999.0,
                vram_local_budget_mb: 999_999.0,
                vram_nonlocal_budget_mb: 999_999.0,
                vram_nonlocal_used_mb: 999_999.0,
                vram_rt_mb: 999_999.0,
                vram_tex_mb: 999_999.0,
                vram_buf_mb: 999_999.0,
                vram_bvh_mb: 999_999.0,
                tex_handles_alive: 99_999_999,
                host_lists_alive: 99_999_999,
                ram_total_mb: 999_999.0,
                ram_avail_mb: 999_999.0,
                commit_avail_mb: 999_999.0,
                proc_working_set_mb: 999_999.0,
                proc_private_mb: 999_999.0,
                residency_pressured: true,
                residency_critical: true,
                shadow_card_mb: 999_999.0,
                shadow_window_mb: 999_999.0,
                tex_pool_held_mb: 999_999.0,
                tex_pool_free_mb: 999_999.0,
                tex_staging_mb: 999_999.0,
                scratch_live_mb: 999_999.0,
                xmem_sections_mb: 999_999.0,
                xmem_views: 99_999_999,
                xmem_aliased_pages: 99_999_999,
                bindless_queued: 99_999_999,
                bindless_due: 99_999_999,
                bindless_waiting: 99_999_999,
                dyn_desc_used: 262_144,
                dyn_desc_total: 262_144,
                flights_in_air: 999,
                queue_depth: 999,
                hwrt_active: true,
                bvh_sw: false,
                ambient_active: false,
                relay_active: true,
                pipelines_total_made: 99_999_999,
                mapped_wait_total_count: 99_999_999,
                mapped_wait_total_ms: 99_999_999.0,
                mapped_wait_max_ms: 9999.9,
                sweep_total_count: 99_999_999,
                sweep_total_ms: 99_999_999.0,
                sweep_max_ms: 9999.9,
            },
            sys: SystemTelemetry {
                has_gpu_hw: true,
                gpu_util_pct: 100.0,
                gpu_mem_util_pct: 100.0,
                gpu_clock_mhz: 9999,
                gpu_temp_c: 99.0,
                gpu_power_w: 999.0,
                nvidia_vram_used_mb: 999_999.0,
                nvidia_vram_total_mb: 999_999.0,
                has_cpu_hw: true,
                cpu_busy_pct: 100.0,
                cpu_busiest_core_pct: 100.0,
                cpu_temp_c: 99.0,
                has_proc_cpu: true,
                proc_cpu_pct: 100.0,
                proc_cpu_cores: 99.9,
                has_linux_mem: true,
                linux_rss_mb: 999_999.0,
                linux_swap_mb: 999_999.0,
                sys_swap_mb: 999_999.0,
                linux_mem_avail_mb: 999_999.0,
                ts_ms: 1,
            },
            frame_history: vec![0.0, 5000.0, 16.6, 999.0],
        }
    }

    fn assert_no_clip_or_overlap(canvas: &Canvas, label: &str) {
        let (aw, ah) = canvas.active_size();
        for (i, a) in canvas.placed_texts.iter().enumerate() {
            assert!(
                a.2 <= aw && a.3 <= ah,
                "[{label}] text {:?} clipped: box=({}..{}, {}..{}) active=({aw},{ah})",
                a.4,
                a.0,
                a.2,
                a.1,
                a.3
            );
            for b in &canvas.placed_texts[i + 1..] {
                let x_overlap = a.0 < b.2 && b.0 < a.2;
                let y_overlap = a.1 < b.3 && b.1 < a.3;
                assert!(
                    !(x_overlap && y_overlap),
                    "[{label}] text overlap between {:?} ({}..{}, {}..{}) and {:?} ({}..{}, {}..{})",
                    a.4,
                    a.0,
                    a.2,
                    a.1,
                    a.3,
                    b.4,
                    b.0,
                    b.2,
                    b.1,
                    b.3
                );
            }
        }
    }

    #[test]
    fn renders_all_modes_with_valid_premultiplied_rgba_invariant() {
        let snap = sample_snapshot();
        let mut canvas = Canvas::new();

        for mode in [
            OverlayMode::Full,
            OverlayMode::Compact,
            OverlayMode::Minimal,
            OverlayMode::Fps,
        ] {
            let (w, h) = canvas.render(&snap, mode);
            assert!(w > 0 && w <= MAX_TEX_W);
            assert!(h > 0 && h <= MAX_TEX_H);

            let mut non_zero = 0usize;
            let bytes = canvas.bytes();
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * MAX_TEX_W + x) * 4) as usize;
                    let (r, g, b, a) = (bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]);
                    assert!(
                        r <= a && g <= a && b <= a,
                        "premultiplied alpha invariant violated at ({x},{y}) in {mode:?}: ({r},{g},{b},{a})"
                    );
                    if a > 0 {
                        non_zero += 1;
                    }
                }
            }
            assert!(
                non_zero > (w * h / 2) as usize,
                "{mode:?} rendered too few pixels"
            );
        }
    }

    #[test]
    fn zero_text_clipping_or_overlap_across_all_modes_and_worst_case_values() {
        let mut win32_only = sample_snapshot();
        win32_only.sys.has_gpu_hw = false;
        win32_only.sys.has_cpu_hw = false;
        win32_only.sys.has_linux_mem = false;
        win32_only.sys.has_proc_cpu = true;

        let cases = [
            ("default", OverlaySnapshot::default()),
            ("realistic", sample_snapshot()),
            ("win32_only", win32_only),
            ("extreme", extreme_snapshot()),
        ];
        let mut canvas = Canvas::new();
        for (name, snap) in &cases {
            for mode in [
                OverlayMode::Full,
                OverlayMode::Compact,
                OverlayMode::Minimal,
                OverlayMode::Fps,
            ] {
                canvas.render(snap, mode);
                assert_no_clip_or_overlap(&canvas, &format!("{name}/{mode:?}"));
            }
        }
        // Check every Bottleneck badge and short_tag at extreme values in Full and Fps modes.
        let mut bn_snap = extreme_snapshot();
        for bn in [
            Bottleneck::WarmingUp,
            Bottleneck::FramePaced,
            Bottleneck::GpuBound,
            Bottleneck::CpuSubmitBound,
            Bottleneck::CpuGameBound,
            Bottleneck::MemSyncBound,
            Bottleneck::MemVramBound,
            Bottleneck::MemRamBound,
            Bottleneck::ShaderCompile,
            Bottleneck::Balanced,
        ] {
            bn_snap.bottleneck = bn;
            for mode in [OverlayMode::Full, OverlayMode::Fps, OverlayMode::Minimal] {
                canvas.render(&bn_snap, mode);
                assert_no_clip_or_overlap(&canvas, &format!("extreme/{bn:?}/{mode:?}"));
            }
        }
    }

    #[test]
    fn dirty_rect_graph_only_update_matches_full_render_bit_for_bit() {
        let snap1 = sample_snapshot();
        let mut snap2 = snap1.clone();
        snap2.frame_history = (0..HISTORY_LEN)
            .map(|i| if i % 19 == 0 { 145.0 } else { 28.0 + (i % 7) as f32 })
            .collect();

        for mode in [OverlayMode::Full, OverlayMode::Compact] {
            let mut full_canvas = Canvas::new();
            full_canvas.render(&snap2, mode);

            let mut inc_canvas = Canvas::new();
            inc_canvas.render(&snap1, mode);
            let band = inc_canvas
                .render_graph_only(&snap2, mode)
                .expect("dirty-rect graph update must succeed");
            assert_eq!(Some(band), Canvas::graph_band(mode));
            assert_eq!(
                inc_canvas.bytes(),
                full_canvas.bytes(),
                "dirty-rect graph update diverged from full render in {mode:?}"
            );
        }

        // Minimal and Fps modes have no graph and must return None.
        let mut c = Canvas::new();
        c.render(&snap1, OverlayMode::Minimal);
        assert_eq!(c.render_graph_only(&snap2, OverlayMode::Minimal), None);
        c.render(&snap1, OverlayMode::Fps);
        assert_eq!(c.render_graph_only(&snap2, OverlayMode::Fps), None);
    }

    #[test]
    fn screen_rect_stays_in_ndc_bounds_across_resolutions_and_corners() {
        for (sw, sh) in [
            (1280, 720),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (320, 240),
        ] {
            for pos in [
                OverlayPos::TopLeft,
                OverlayPos::TopRight,
                OverlayPos::BottomLeft,
                OverlayPos::BottomRight,
            ] {
                let r = compute_screen_rect(sw, sh, PANEL_W, FULL_H, pos, None).unwrap();
                assert!(r.x >= 0.0 && r.y >= 0.0);
                assert!(r.x + r.w <= sw as f32 + 1.0);
                assert!(r.y + r.h <= sh as f32 + 1.0);
                let [nx, ny, nw, nh] = r.ndc;
                assert!(nx >= -1.01 && nx + nw <= 1.01, "ndc x out of range: {r:?}");
                assert!(ny <= 1.01 && ny + nh >= -1.01, "ndc y out of range: {r:?}");
                assert!(r.uv_scale[0] > 0.0 && r.uv_scale[0] <= 1.0);
                assert!(r.uv_scale[1] > 0.0 && r.uv_scale[1] <= 1.0);
            }
        }
        assert!(
            compute_screen_rect(32, 32, PANEL_W, FULL_H, OverlayPos::TopLeft, None).is_none()
        );
    }

    #[test]
    fn handles_default_and_extreme_snapshots_without_panicking() {
        let mut canvas = Canvas::new();
        let (w, h) = canvas.render(&OverlaySnapshot::default(), OverlayMode::Full);
        assert_eq!((w, h), (PANEL_W, FULL_H));

        let extreme = extreme_snapshot();
        let (w2, h2) = canvas.render(&extreme, OverlayMode::Full);
        assert_eq!((w2, h2), (PANEL_W, FULL_H));
    }

    #[test]
    fn frametime_and_fps_formatting_covers_4_17_to_9999_ms_without_width_overflow() {
        let ms_cases = [
            (0.0, "0.00"),
            (1000.0 / 240.0, "4.17"),
            (1000.0 / 144.0, "6.94"),
            (1000.0 / 120.0, "8.33"),
            (9.994, "9.99"),
            (9.996, "10.0"),
            (10.0, "10.0"),
            (1000.0 / 60.0, "16.7"),
            (1000.0 / 30.0, "33.3"),
            (99.94, "99.9"),
            (99.96, " 100"),
            (100.0, " 100"),
            (620.3, " 620"),
            (9999.0, "9999"),
            (50_000.0, "9999"),
            (-5.0, "0.00"),
            (f64::NAN, "0.00"),
            (f64::INFINITY, "0.00"),
        ];
        for (input, expected) in ms_cases {
            let s = fmt_ms_compact(input);
            assert_eq!(s, expected, "fmt_ms_compact({input})");
            assert_eq!(s.len(), 4, "fmt_ms_compact({input}) width != 4: {s:?}");
        }

        let fps_cases = [
            (0.0, " 0.0"),
            (13.8, "13.8"),
            (30.0, "30.0"),
            (60.0, "60.0"),
            (99.94, "99.9"),
            (99.96, " 100"),
            (100.0, " 100"),
            (144.0, " 144"),
            (240.0, " 240"),
            (9999.0, "9999"),
            (f64::NAN, " 0.0"),
        ];
        for (input, expected) in fps_cases {
            let s = fmt_fps_short(input);
            assert_eq!(s, expected, "fmt_fps_short({input})");
            assert_eq!(s.len(), 4, "fmt_fps_short({input}) width != 4: {s:?}");
        }

        // Verify the 99.96 FPS boundary never overflows into the AVG column.
        let mut snap = sample_snapshot();
        snap.fps = 99.96;
        snap.avg_ms = 10.004;
        snap.cur_ms = 9.996;
        let mut canvas = Canvas::new();
        canvas.render(&snap, OverlayMode::Full);
        assert_no_clip_or_overlap(&canvas, "boundary-99.96fps");
    }

    #[test]
    fn graph_y_scaling_guides_and_spike_clipping_across_30_to_240_fps() {
        // Empty / invalid samples default to 40 ms.
        assert_eq!(graph_ceil_ms(&[]), 40.0);
        assert_eq!(graph_ceil_ms(&[f32::NAN, -1.0, 0.0]), 40.0);

        // Steady frametimes across 30/60/100/144/240 FPS plus low-FPS tiers.
        let cases: &[(f32, f32, &str)] = &[
            (1000.0 / 240.0, 10.0, "Y:10ms"),
            (1000.0 / 144.0, 20.0, "Y:20ms"),
            (10.0, 20.0, "Y:20ms"),
            (1000.0 / 60.0, 40.0, "Y:40ms"),
            (33.8, 50.0, "Y:50ms"), // 30 FPS with normal +0.5ms jitter stays at 50ms, not 75ms
            (50.0, 75.0, "Y:75ms"),
            (83.3, 120.0, "Y:120ms"),
            (120.0, 200.0, "Y:200ms"),
        ];
        for &(ms, expected_ceil, expected_axis) in cases {
            let hist = vec![ms; HISTORY_LEN];
            assert_eq!(graph_ceil_ms(&hist), expected_ceil, "steady {ms}ms");
            let (_, axis) = graph_guides(expected_ceil);
            assert!(
                axis.contains(expected_axis),
                "axis {axis:?} missing {expected_axis}"
            );
        }

        // Isolated huge hitches must NOT collapse steady 30 FPS or 240 FPS scaling to 200 ms.
        let mut steady_30_with_hitches = vec![33.33f32; HISTORY_LEN];
        steady_30_with_hitches[50] = 620.0;
        steady_30_with_hitches[200] = 549.0;
        assert_eq!(graph_ceil_ms(&steady_30_with_hitches), 50.0);

        let mut steady_240_with_hitches = vec![4.167f32; HISTORY_LEN];
        steady_240_with_hitches[80] = 90.0;
        steady_240_with_hitches[160] = 120.0;
        assert_eq!(graph_ceil_ms(&steady_240_with_hitches), 10.0);

        // frametime_y must be monotonic (higher ms -> smaller Y), bounded, and NaN-safe.
        let plot_y = FULL_GRAPH_Y + 14;
        let plot_h = FULL_GRAPH_PLOT_H;
        let y_zero = frametime_y(0.0, 40.0, plot_y, plot_h);
        let y_16 = frametime_y(16.67, 40.0, plot_y, plot_h);
        let y_33 = frametime_y(33.33, 40.0, plot_y, plot_h);
        let y_ceil = frametime_y(40.0, 40.0, plot_y, plot_h);
        let y_over = frametime_y(500.0, 40.0, plot_y, plot_h);
        assert_eq!(y_zero, plot_y + plot_h - 2);
        assert_eq!(y_ceil, plot_y + 2);
        assert_eq!(y_over, plot_y + 2);
        assert!(y_zero > y_16 && y_16 > y_33 && y_33 > y_ceil);
        assert_eq!(frametime_y(f32::NAN, 40.0, plot_y, plot_h), y_zero);

        // Render full overlay at 30/60/100/144/240 FPS and verify CAP, CUR/AVG, axis label,
        // zero text collisions, and clipped spike top-cap pixel rendering.
        let mut canvas = Canvas::new();
        for (fps, expected_ms, expected_cap, expected_axis) in [
            (30.0, "33.3ms", "CAP 30", "Y:50ms"),
            (60.0, "16.7ms", "CAP 60", "Y:40ms"),
            (100.0, "10.0ms", "CAP 100", "Y:20ms"),
            (144.0, "6.94ms", "CAP 144", "Y:20ms"),
            (240.0, "4.17ms", "CAP 240", "Y:10ms"),
        ] {
            let interval = 1000.0 / fps;
            let mut tracker = MetricsTracker::new();
            for i in 0..HISTORY_LEN {
                // One clipped spike in the middle to verify spike marker + robust Y scale.
                let frame_ms = if i == 120 { 150.0 } else { interval };
                tracker.push(FrameSample {
                    frame_ms,
                    target_interval_ms: interval,
                    ..Default::default()
                });
            }
            let snap = tracker.snapshot(
                (2560, 1440),
                MemorySnapshot::default(),
                SystemTelemetry::default(),
            );
            canvas.render(&snap, OverlayMode::Full);
            assert_no_clip_or_overlap(&canvas, &format!("full-{fps}fps"));

            let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
            assert!(
                texts.iter().any(|t| t.contains(expected_cap)),
                "{fps} FPS missing {expected_cap} in {texts:?}"
            );
            assert!(
                texts
                    .iter()
                    .any(|t| t.contains(&format!("CUR {expected_ms}"))),
                "{fps} FPS missing CUR {expected_ms} in {texts:?}"
            );
            assert!(
                texts.iter().any(|t| t.contains(expected_axis)),
                "{fps} FPS missing {expected_axis} in {texts:?}"
            );
            assert!(
                !texts.iter().any(|t| t.contains("MAX 200ms")),
                "{fps} FPS must not render contradictory MAX 200ms header"
            );

            // Clipped spike at i=120 must render a bright white cap tick at plot_y + 1.
            let cap_row = ((plot_y + 1) * MAX_TEX_W) as usize;
            let bytes = canvas.bytes();
            let white_caps = (14..PANEL_W - 14)
                .filter(|&x| {
                    let off = (cap_row + x as usize) * 4;
                    bytes[off] > 200 && bytes[off + 1] > 200 && bytes[off + 2] > 200
                })
                .count();
            assert!(
                white_caps >= 1,
                "{fps} FPS clipped 150ms spike did not render top cap marker"
            );
        }
    }

    #[test]
    fn encodes_valid_png_and_ppm_canvas_dumps_and_shows_paced_vs_other_idle() {
        let mut tracker = MetricsTracker::new();
        for _ in 0..30 {
            tracker.push(FrameSample {
                frame_ms: 33.33,
                target_interval_ms: 33.33,
                submit_busy_ms: 0.6,
                gpu_idle_ms: 31.5,
                gpu_idle_behind_us_ms: 0.5,
                draws: 12,
                ..Default::default()
            });
        }
        let snap =
            tracker.snapshot((2560, 1440), MemorySnapshot::default(), SystemTelemetry::default());
        let mut canvas = Canvas::new();
        let (w, h) = canvas.render(&snap, OverlayMode::Full);
        assert_no_clip_or_overlap(&canvas, "paced-30-idle-split");

        let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
        assert!(
            texts
                .iter()
                .any(|t| t.contains("Idle(Us):0.50  Paced:31.0  Other:0.00ms")),
            "expected separated Idle(Us)/Paced/Other row in {texts:?}"
        );
        assert!(
            !texts.iter().any(|t| t.contains("Game:")),
            "legacy Game: label must not appear in {texts:?}"
        );

        // PNG encoding: signature, IHDR (8-bit RGBA), CRC-verified chunks, and zlib round-trip.
        let png = canvas.encode_for_path(std::path::Path::new("overlay.png"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), w);
        assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), h);
        assert_eq!(&png[24..29], &[8, 6, 0, 0, 0]);
        assert_eq!(
            u32::from_be_bytes(png[29..33].try_into().unwrap()),
            png_crc32(&png[12..29])
        );
        // Locate IDAT and decompress back to exact RGBA scanlines.
        let idat_len = u32::from_be_bytes(png[33..37].try_into().unwrap()) as usize;
        assert_eq!(&png[37..41], b"IDAT");
        let idat = &png[41..41 + idat_len];
        assert_eq!(
            u32::from_be_bytes(png[41 + idat_len..45 + idat_len].try_into().unwrap()),
            png_crc32(&png[37..41 + idat_len])
        );
        let expected_raw_len = (w as usize * 4 + 1) * h as usize;
        let mut decompressed = vec![0u8; expected_raw_len];
        let (raw, rc) = zlib_rs::decompress_slice(
            &mut decompressed,
            idat,
            zlib_rs::InflateConfig::default(),
        );
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        assert_eq!(raw.len(), expected_raw_len);
        // Top-left border pixel (0,0) must un-premultiply cleanly back to straight BORDER_OUTER.
        assert_eq!(raw[0], 0); // filter byte
        assert_eq!(
            &raw[1..5],
            &[
                BORDER_OUTER.r,
                BORDER_OUTER.g,
                BORDER_OUTER.b,
                BORDER_OUTER.a
            ]
        );
        // Interior panel pixel must have non-zero un-premultiplied RGBA.
        let mid_row = (h as usize / 2) * (w as usize * 4 + 1);
        let mid_px = &raw[mid_row + 1 + (w as usize / 2) * 4..mid_row + 1 + (w as usize / 2) * 4 + 4];
        assert!(mid_px[3] >= 200, "interior alpha={}", mid_px[3]);

        // PPM encoding: P6 header + exact RGB byte count.
        let ppm = canvas.encode_for_path(std::path::Path::new("overlay.PPM"));
        let header = format!("P6\n{w} {h}\n255\n");
        assert!(ppm.starts_with(header.as_bytes()));
        assert_eq!(ppm.len(), header.len() + (w as usize) * (h as usize) * 3);

        // Hidden mode produces empty dumps safely.
        canvas.render(&snap, OverlayMode::Hidden);
        assert!(canvas.encode_png().is_empty());
        assert!(canvas.encode_ppm().is_empty());
    }

    #[test]
    fn header_displays_present_and_dxgi_mode_resolutions_cleanly() {
        let mut canvas = Canvas::new();

        // 1. Matching present & DXGI display mode: compact single resolution tag.
        let mut matching = sample_snapshot();
        matching.resolution = (2560, 1440);
        matching.display_mode = (2560, 1440);
        for mode in [OverlayMode::Full, OverlayMode::Compact] {
            canvas.render(&matching, mode);
            assert_no_clip_or_overlap(&canvas, &format!("hdr-match-{mode:?}"));
            let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
            assert!(
                texts.contains(&"VICTORY 1440p HW-RT"),
                "matching mode expected single resolution header in {texts:?}"
            );
            assert!(
                !texts.iter().any(|t| t.contains("(Mode ")),
                "matching mode must not duplicate resolution in {texts:?}"
            );
        }

        // 2. GTA 6 Series X case: 2160p swapchain presented onto 1440p DXGI mode,
        //    with normal 7.0 GiB DXGI NonLocal host-RAM staging at healthy 78% local VRAM.
        let mut mismatch = sample_snapshot();
        mismatch.resolution = (3840, 2160);
        mismatch.display_mode = (2560, 1440);
        mismatch.memory.vram_local_used_mb = 11_674.0;
        mismatch.memory.vram_local_budget_mb = 14_950.0;
        mismatch.memory.vram_nonlocal_budget_mb = 65_536.0;
        mismatch.memory.vram_nonlocal_used_mb = 7_168.0;
        for mode in [OverlayMode::Full, OverlayMode::Compact] {
            canvas.render(&mismatch, mode);
            assert_no_clip_or_overlap(&canvas, &format!("hdr-mismatch-{mode:?}"));
            let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
            assert!(
                texts.contains(&"VICTORY 2160p (Mode 1440p) HW-RT"),
                "mismatch expected honest present + DXGI mode header in {texts:?}"
            );
            if mode == OverlayMode::Full {
                assert!(
                    texts.iter().any(|t| t.contains("Shared 7.0G")),
                    "expected Shared 7.0G label on VRAM row in {texts:?}"
                );
                assert!(
                    !texts.iter().any(|t| t.contains("Spill")),
                    "legacy Spill label must not appear in {texts:?}"
                );
                // VRAM bar fill pixel at (60, 352) must be healthy cyan, not red.
                let off = ((352 * MAX_TEX_W + 60) * 4) as usize;
                let px = &canvas.bytes()[off..off + 4];
                assert!(
                    px[2] > px[0] && px[1] > px[0],
                    "78% local VRAM + 7G shared must render cyan bar, got rgba={px:?}"
                );
            }
        }

        // 3. Worst-case 4-digit heights still leave clean separation before hotkey hints.
        let mut worst = extreme_snapshot();
        worst.resolution = (9999, 9999);
        worst.display_mode = (7680, 4320);
        for mode in [OverlayMode::Full, OverlayMode::Compact] {
            canvas.render(&worst, mode);
            assert_no_clip_or_overlap(&canvas, &format!("hdr-worst-{mode:?}"));
            let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
            assert!(
                texts.contains(&"VICTORY 9999p (Mode 4320p) HW-RT"),
                "worst-case header missing in {texts:?}"
            );
        }
    }

    #[test]
    fn high_fps_60_to_300_frametimes_percentiles_and_modes_scale_cleanly() {
        let mut canvas = Canvas::new();
        let cases = [
            // (fps, target_interval_ms, expected_fps_txt, expected_base_ms, expected_p95_ms,
            //  expected_p99_ms, expected_max_ms, expected_axis, expected_guide_ms,
            //  exact_guide_match, expected_cap)
            (
                60.0,
                16.667,
                "60.0",
                "16.7ms",
                "17.5",
                "20.0",
                "45.0ms",
                "Y:40ms",
                16.667f32,
                true,
                Some("CAP 60"),
            ),
            (
                90.0,
                0.0,
                "90.0",
                "11.1ms",
                "11.7",
                "13.3",
                "35.0ms",
                "Y:20ms",
                8.333f32,
                false,
                None,
            ),
            (
                100.0,
                10.0,
                " 100",
                "10.0ms",
                "10.5",
                "12.0",
                "32.0ms",
                "Y:20ms",
                8.333f32,
                false,
                Some("CAP 100"),
            ),
            (
                120.0,
                8.333,
                " 120",
                "8.33ms",
                "8.75",
                "10.0",
                "28.0ms",
                "Y:20ms",
                8.333f32,
                true,
                Some("CAP 120"),
            ),
            (
                144.0,
                6.944,
                " 144",
                "6.94ms",
                "7.29",
                "8.33",
                "24.0ms",
                "Y:20ms",
                8.333f32,
                false,
                Some("CAP 144"),
            ),
            (
                180.0,
                0.0,
                " 180",
                "5.56ms",
                "5.83",
                "6.67",
                "20.0ms",
                "Y:10ms",
                4.167f32,
                false,
                None,
            ),
            (
                240.0,
                4.167,
                " 240",
                "4.17ms",
                "4.38",
                "5.00",
                "18.0ms",
                "Y:10ms",
                4.167f32,
                true,
                Some("CAP 240"),
            ),
            (
                300.0,
                0.0,
                " 300",
                "3.33ms",
                "3.50",
                "4.00",
                "16.0ms",
                "Y:10ms",
                4.167f32,
                false,
                None,
            ),
        ];

        for (
            fps,
            target_interval_ms,
            expected_fps,
            expected_base_ms,
            expected_p95,
            expected_p99,
            expected_max_ms,
            expected_axis,
            expected_guide_ms,
            exact_guide_match,
            expected_cap,
        ) in cases
        {
            let base_ms = 1000.0 / fps;
            let p95_val = base_ms * 1.05;
            let p99_val = base_ms * 1.20;
            let max_val = match fps as u32 {
                60 => 45.0,
                90 => 35.0,
                100 => 32.0,
                120 => 28.0,
                144 => 24.0,
                180 => 20.0,
                240 => 18.0,
                _ => 16.0,
            };

            // 1. Steady-state check: exact FPS and frametime formatting at every target rate.
            let mut steady = MetricsTracker::new();
            for _ in 0..HISTORY_LEN {
                steady.push(FrameSample {
                    frame_ms: base_ms,
                    target_interval_ms,
                    submit_busy_ms: base_ms * 0.25,
                    gpu_idle_ms: if target_interval_ms >= 1.0 {
                        base_ms * 0.50
                    } else {
                        base_ms * 0.05
                    },
                    gpu_idle_behind_us_ms: base_ms * 0.02,
                    ..Default::default()
                });
            }
            let steady_snap = steady.snapshot(
                (3840, 2160),
                MemorySnapshot {
                    hwrt_active: true,
                    ..Default::default()
                },
                SystemTelemetry::default(),
            );
            assert_eq!(fmt_fps_short(steady_snap.fps), expected_fps);
            assert_eq!(
                format!("{}ms", fmt_ms_compact(steady_snap.avg_ms)),
                expected_base_ms
            );

            // 2. Tail-distribution check: realistic P95/P99/MAX + 1%L/0.1%L + clipped spike.
            let mut tracker = MetricsTracker::new();
            for i in 0..HISTORY_LEN {
                let frame_ms = if i == 0 {
                    max_val
                } else if i == 1 || i == 2 {
                    p99_val
                } else if (3..13).contains(&i) {
                    p95_val
                } else {
                    base_ms
                };
                tracker.push(FrameSample {
                    frame_ms,
                    target_interval_ms,
                    submit_busy_ms: frame_ms * 0.25,
                    gpu_idle_ms: if target_interval_ms >= 1.0 {
                        frame_ms * 0.50
                    } else {
                        frame_ms * 0.05
                    },
                    gpu_idle_behind_us_ms: frame_ms * 0.02,
                    ..Default::default()
                });
            }
            let mut snap = tracker.snapshot(
                (3840, 2160),
                MemorySnapshot {
                    hwrt_active: true,
                    ..Default::default()
                },
                SystemTelemetry::default(),
            );
            snap.display_mode = (2560, 1440);

            // Verify graph ceiling does not collapse to 200ms on a single outlier
            // and guide lines align pixel-exact with plotted frametime coordinates.
            let ceil = graph_ceil_ms(&snap.frame_history);
            let (guides, axis_label) = graph_guides(ceil);
            assert!(
                axis_label.contains(expected_axis),
                "{fps} FPS: expected {expected_axis}, got {axis_label}"
            );
            assert!(
                guides
                    .iter()
                    .any(|&(g, _)| (g - expected_guide_ms).abs() < 0.01),
                "{fps} FPS: missing guide {expected_guide_ms}ms in {guides:?}"
            );
            let plot_y = FULL_GRAPH_Y + 14;
            let guide_y = frametime_y(expected_guide_ms, ceil, plot_y, FULL_GRAPH_PLOT_H);
            let base_y = frametime_y(base_ms as f32, ceil, plot_y, FULL_GRAPH_PLOT_H);
            assert!(
                guide_y > plot_y + 2 && guide_y < plot_y + FULL_GRAPH_PLOT_H - 2,
                "{fps} FPS: guide_y={guide_y} outside plot interior"
            );
            if exact_guide_match {
                assert_eq!(
                    base_y, guide_y,
                    "{fps} FPS: steady frametime {base_ms:.3}ms must land pixel-exact on {expected_guide_ms}ms guide"
                );
            }
            assert_eq!(fps_color(snap.fps, snap.target_interval_ms), COL_GREEN);

            let rendered_fps = fmt_fps_short(snap.fps);
            let rendered_avg = format!("{}ms", fmt_ms_compact(snap.avg_ms));
            let rendered_low = format!(
                "1%L {}  0.1%L {}",
                fmt_fps_short(snap.low_1pct_fps).trim(),
                fmt_fps_short(snap.low_01pct_fps).trim()
            );

            // Render all 4 visible modes and assert zero overlap/clipping + exact formatting.
            for mode in [
                OverlayMode::Full,
                OverlayMode::Compact,
                OverlayMode::Minimal,
                OverlayMode::Fps,
            ] {
                canvas.render(&snap, mode);
                assert_no_clip_or_overlap(&canvas, &format!("{fps}fps-{mode:?}"));
                let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
                match mode {
                    OverlayMode::Full | OverlayMode::Compact => {
                        assert!(
                            texts.contains(&rendered_fps.as_str()),
                            "{fps} FPS ({mode:?}): missing hero {rendered_fps:?} in {texts:?}"
                        );
                        assert!(
                            texts.iter().any(|t| {
                                t.contains(&format!("AVG {rendered_avg}  CUR {expected_base_ms}"))
                            }),
                            "{fps} FPS ({mode:?}): missing AVG/CUR in {texts:?}"
                        );
                        assert!(
                            texts.contains(&rendered_low.as_str()),
                            "{fps} FPS ({mode:?}): missing {rendered_low:?} in {texts:?}"
                        );
                        assert!(
                            texts.iter().any(|t| {
                                t.contains(&format!("P99 {expected_p99}  MAX {expected_max_ms}"))
                            }),
                            "{fps} FPS ({mode:?}): missing P99/MAX in {texts:?}"
                        );
                        let p95_expected = match expected_cap {
                            Some(cap) => format!("P95 {expected_p95}  {cap}"),
                            None => format!("P95 {expected_p95}ms"),
                        };
                        assert!(
                            texts.contains(&p95_expected.as_str()),
                            "{fps} FPS ({mode:?}): missing {p95_expected:?} in {texts:?}"
                        );
                        if mode == OverlayMode::Full {
                            assert!(
                                texts.iter().any(|t| t.contains(expected_axis)),
                                "{fps} FPS (Full): missing {expected_axis} in {texts:?}"
                            );
                        }
                    }
                    OverlayMode::Minimal => {
                        assert!(
                            texts
                                .iter()
                                .any(|t| t.starts_with(&format!("{rendered_fps} FPS  {rendered_avg}"))),
                            "{fps} FPS (Minimal): missing FPS/ms prefix in {texts:?}"
                        );
                    }
                    OverlayMode::Fps => {
                        assert!(
                            texts
                                .iter()
                                .any(|t| t.starts_with(&format!("{rendered_fps} FPS {rendered_avg}"))),
                            "{fps} FPS (Fps): missing FPS pill in {texts:?}"
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn relay_back_label_stacked_bar_share_and_human_duration_formatting() {
        assert_eq!(fmt_duration_ms(0.0), "0ms");
        assert_eq!(fmt_duration_ms(-5.0), "0ms");
        assert_eq!(fmt_duration_ms(f64::NAN), "0ms");
        assert_eq!(fmt_duration_ms(208.0), "208ms");
        assert_eq!(fmt_duration_ms(999.4), "999ms");
        assert_eq!(fmt_duration_ms(999.5), "1.0s");
        assert_eq!(fmt_duration_ms(1100.0), "1.1s");
        assert_eq!(fmt_duration_ms(59_949.0), "59.9s");
        assert_eq!(fmt_duration_ms(59_950.0), "60s");
        assert_eq!(fmt_duration_ms(3_599_499.0), "3599s");
        assert_eq!(fmt_duration_ms(3_599_500.0), "1.0h");
        assert_eq!(fmt_duration_ms(1e9), "99.9h");

        let mut tracker = MetricsTracker::new();
        for _ in 0..23 {
            tracker.push(FrameSample {
                frame_ms: 44.70,
                submit_busy_ms: 29.11,
                gpu_idle_ms: 8.58,
                gpu_idle_behind_us_ms: 5.17,
                title_copy_ms: 11.38,
                texture_refresh_ms: 0.15,
                copy_back_ms: 14.96,
                mapped_wait_ms: 0.28,
                ..Default::default()
            });
        }
        let relay_mem = MemorySnapshot {
            hwrt_active: true,
            relay_active: true,
            mapped_wait_total_count: 3800,
            mapped_wait_total_ms: 1100.0,
            mapped_wait_max_ms: 24.2,
            sweep_total_count: 93,
            sweep_total_ms: 208.0,
            sweep_max_ms: 12.9,
            ..Default::default()
        };
        let snap = tracker.snapshot((3840, 2160), relay_mem, SystemTelemetry::default());
        let mut canvas = Canvas::new();
        canvas.render(&snap, OverlayMode::Full);
        assert_no_clip_or_overlap(&canvas, "wave4-relay-full");

        let texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
        assert!(
            texts.iter().any(|t| t.contains("RelayBack:15.0ms")),
            "expected RelayBack label when relay_active=true in {texts:?}"
        );
        assert!(
            !texts.iter().any(|t| t.contains("CopyBack:")),
            "CopyBack label must not appear when relay_active=true in {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t.contains("Tot 1.1s")),
            "expected human Tot 1.1s (not 1.1kms) in {texts:?}"
        );
        assert!(
            !texts.iter().any(|t| t.contains("kms")),
            "must never render 'kms' unit in {texts:?}"
        );
        assert!(
            texts.contains(&"Tot 208ms"),
            "expected Tot 208ms on Sweep row in {texts:?}"
        );

        // Verify the stacked breakdown bar (y = 214, x = 13..491) splits Idle(Us)
        // cleanly into BOTH orange (sync_stall ~41%) and yellow (sub_other_stall ~59%)
        // rather than painting ~92% orange from double-counted Copy + RelayBack.
        let mut orange_px = 0u32;
        let mut yellow_px = 0u32;
        let row = (214 * MAX_TEX_W) as usize;
        let bytes = canvas.bytes();
        for x in 13..PANEL_W - 13 {
            let off = (row + x as usize) * 4;
            let px = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            if px == COL_ORANGE.premul() {
                orange_px += 1;
            } else if px == COL_YELLOW.premul() {
                yellow_px += 1;
            }
        }
        assert!(
            orange_px >= 15 && yellow_px >= 25 && yellow_px > orange_px,
            "expected ~41% orange / ~59% yellow split of Idle(Us), got orange={orange_px} yellow={yellow_px}"
        );

        // Synchronous mode (`relay_active = false`) retains `CopyBack:`.
        let sync_mem = MemorySnapshot {
            relay_active: false,
            ..relay_mem
        };
        let sync_snap = tracker.snapshot((3840, 2160), sync_mem, SystemTelemetry::default());
        canvas.render(&sync_snap, OverlayMode::Full);
        assert_no_clip_or_overlap(&canvas, "wave4-sync-full");
        let sync_texts: Vec<&str> = canvas.placed_texts.iter().map(|t| t.4.as_str()).collect();
        assert!(
            sync_texts.iter().any(|t| t.contains("CopyBack:15.0ms")),
            "expected CopyBack label when relay_active=false in {sync_texts:?}"
        );
    }
}
