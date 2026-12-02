//! D3D12 overlay renderer, live engine/OS telemetry sampler, and hotkey controller.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::Host;

use super::canvas::{Canvas, MAX_TEX_H, MAX_TEX_W, ScreenRect, compute_screen_rect};
use super::metrics::{
    FrameSample, MAX_SYS_TELEMETRY_AGE_MS, MemorySnapshot, MetricsTracker, OverlaySnapshot,
    SystemTelemetry, is_sys_telemetry_fresh, parse_sys_telemetry,
};
use super::{OverlayConfig, OverlayMode, OverlayPos, cycle_scale_preset, step_scale};

const _: () = assert!(MAX_TEX_W == 512 && MAX_TEX_H == 608);

/// Premultiplied-alpha textured quad shader for the HUD panel.
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0, visibility=SHADER_VISIBILITY_ALL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float4 rect_ndc;
    float2 uv_scale;
    float opacity;
    float is_hdr;
};
Texture2D<float4> hud : register(t0);
SamplerState samp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    static const float2 CORNERS[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
        float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)
    };
    V v;
    float2 c = CORNERS[id];
    v.uv = c * uv_scale;
    v.pos = float4(rect_ndc.xy + c * rect_ndc.zw, 0.0, 1.0);
    return v;
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float2 half_texel = float2(0.5 / 512.0, 0.5 / 608.0);
    float2 uv = clamp(v.uv, half_texel, max(half_texel, uv_scale - half_texel));
    float4 c = hud.SampleLevel(samp, uv, 0);
    c *= opacity;
    if (is_hdr > 0.5) {
        float a = max(c.a, 1e-5);
        float3 srgb = saturate(c.rgb / a);
        float3 lin = pow(srgb, 2.2) * 1.4;
        c.rgb = lin * c.a;
    }
    return c;
}
"#;

/// Interval between full numeric text re-renders (5 Hz = readable without flicker).
const TEXT_REFRESH_INTERVAL: Duration = Duration::from_millis(200);
/// Minimum interval between dirty-rect graph-only updates (20 Hz cap).
const GRAPH_REFRESH_INTERVAL: Duration = Duration::from_millis(50);
/// Interval between DXGI VRAM queries (4 Hz).
const VRAM_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Debounce window for runtime overlay hotkeys.
const HOTKEY_DEBOUNCE: Duration = Duration::from_millis(180);

fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<Vec<u8>> {
    crate::host::compile(SOURCE, entry, target)
}

/// Per-in-flight-slot GPU resources so async presents (`late_free_present`)
/// never race on texture upload or SRV reads.
struct SlotResources {
    texture: ID3D12Resource,
    upload: ID3D12Resource,
    mapped: *mut u8,
    heap: ID3D12DescriptorHeap,
    uploaded_gen: u64,
    uploaded_full_gen: u64,
}

// SAFETY: D3D12 COM objects are free-threaded; each slot is only written when
// its previous command list flight has completed on the GPU.
unsafe impl Send for SlotResources {}
// SAFETY: as above.
unsafe impl Sync for SlotResources {}

impl Drop for SlotResources {
    fn drop(&mut self) {
        // SAFETY: `upload` was persistently mapped at creation.
        unsafe { self.upload.Unmap(0, None) };
        // Keep D3D12 resources alive until any in-flight present command lists
        // have finished executing on the GPU.
        crate::host::retire_resource(self.texture.clone());
        crate::host::retire_resource(self.upload.clone());
    }
}

/// Parameters for a single overlay draw call on a backbuffer slot.
pub(crate) struct DrawFrame<'a> {
    pub(crate) slot: usize,
    pub(crate) screen: (u32, u32),
    pub(crate) canvas: &'a Canvas,
    pub(crate) generation: u64,
    pub(crate) full_gen: u64,
    pub(crate) dirty_band: Option<(u32, u32)>,
    pub(crate) rect: ScreenRect,
    pub(crate) opacity: f32,
}

/// D3D12 pipeline and per-slot GPU textures for blending the HUD onto the
/// swap chain backbuffer. Tied to the swap chain's `DXGI_FORMAT`.
pub(crate) struct OverlayGpu {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    format: DXGI_FORMAT,
    slots: Vec<SlotResources>,
}

// SAFETY: D3D12 objects are free-threaded; accessed under `Host::presenter` lock.
unsafe impl Send for OverlayGpu {}
// SAFETY: as above.
unsafe impl Sync for OverlayGpu {}

impl OverlayGpu {
    pub(crate) fn new(host: &Host, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let (vs, ps) = (
            compile(s!("vs"), s!("vs_5_1"))?,
            compile(s!("ps"), s!("ps_5_1"))?,
        );
        // SAFETY: compiled shaders stay alive through root/PSO creation.
        unsafe {
            let device = &host.device;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs)?;
            let code = |b: &Vec<u8>| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.as_ptr().cast(),
                BytecodeLength: b.len(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            // Premultiplied alpha: src * 1 + dst * (1 - src.a)
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let pso = device.CreateGraphicsPipelineState(&desc)?;
            Ok(Self {
                root,
                pso,
                format,
                slots: Vec::new(),
            })
        }
    }

    fn ensure_slot(&mut self, host: &Host, slot: usize) -> windows::core::Result<()> {
        while self.slots.len() <= slot {
            let made = Self::make_slot(host)?;
            self.slots.push(made);
        }
        Ok(())
    }

    fn make_slot(host: &Host) -> windows::core::Result<SlotResources> {
        let row_pitch = MAX_TEX_W * 4;
        debug_assert_eq!(row_pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 0);
        let upload_bytes = u64::from(row_pitch) * u64::from(MAX_TEX_H);

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(MAX_TEX_W),
            Height: MAX_TEX_H,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain committed Texture2D + upload buffer + 1-descriptor SRV heap.
        unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                crate::host::not_resident(),
                &tex_desc,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
                &mut texture,
            )?;
            let texture = texture.ok_or_else(windows::core::Error::empty)?;
            crate::host::resident(&host.device, &texture)?;
            crate::host::mapped(&host.device)?;
            crate::host::name(&texture, || "victory performance overlay texture".into());

            let (upload, mapped) = host
                .upload_buffer(upload_bytes)
                .ok_or_else(windows::core::Error::empty)?;
            crate::host::name(&upload, || "victory performance overlay upload".into());

            let heap: ID3D12DescriptorHeap =
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })?;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            host.device.CreateShaderResourceView(
                Some(&texture),
                Some(&srv),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            Ok(SlotResources {
                texture,
                upload,
                mapped,
                heap,
                uploaded_gen: 0,
                uploaded_full_gen: 0,
            })
        }
    }

    /// Uploads dirty canvas rows (partial dirty band when only the graph
    /// changed and this slot already holds `full_gen`, else full active height)
    /// and records the premultiplied alpha-blended quad onto `back`, which MUST
    /// already be in `D3D12_RESOURCE_STATE_RENDER_TARGET`.
    pub(crate) fn record(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        frame: DrawFrame<'_>,
    ) -> windows::core::Result<()> {
        self.ensure_slot(host, frame.slot)?;
        let slot_res = &mut self.slots[frame.slot];
        let (_, active_h) = frame.canvas.active_size();
        if active_h == 0 {
            return Ok(());
        }
        let (screen_w, screen_h) = frame.screen;

        // SAFETY: `list` is open; `slot` is idle on the GPU; `back` is in RENDER_TARGET.
        unsafe {
            if slot_res.uploaded_gen != frame.generation {
                let (y0, y1) = if slot_res.uploaded_full_gen == frame.full_gen
                    && let Some((by0, by1)) = frame.dirty_band
                    && by0 < by1
                    && by1 <= MAX_TEX_H
                {
                    (by0, by1)
                } else {
                    (0, (active_h + 1).min(MAX_TEX_H))
                };
                let row_pitch = MAX_TEX_W * 4;
                let byte_off = (y0 * row_pitch) as usize;
                let copy_bytes = ((y1 - y0) * row_pitch) as usize;
                let src_bytes = frame.canvas.bytes();
                if byte_off + copy_bytes <= src_bytes.len() {
                    std::ptr::copy_nonoverlapping(
                        src_bytes.as_ptr().add(byte_off),
                        slot_res.mapped.add(byte_off),
                        copy_bytes,
                    );
                }

                list.ResourceBarrier(&[crate::host::transition(
                    &slot_res.texture,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);

                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&slot_res.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&slot_res.upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: MAX_TEX_W,
                                Height: MAX_TEX_H,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let src_box = D3D12_BOX {
                    left: 0,
                    top: y0,
                    front: 0,
                    right: MAX_TEX_W,
                    bottom: y1,
                    back: 1,
                };
                list.CopyTextureRegion(&dst_loc, 0, y0, 0, &src_loc, Some(&src_box));

                list.ResourceBarrier(&[crate::host::transition(
                    &slot_res.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                slot_res.uploaded_gen = frame.generation;
                slot_res.uploaded_full_gen = frame.full_gen;
            }

            let rtv = host.rtv(Some(back), None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetDescriptorHeaps(&[Some(slot_res.heap.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pso);

            let is_hdr = if self.format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                1.0f32
            } else {
                0.0f32
            };
            let params: [f32; 8] = [
                frame.rect.ndc[0],
                frame.rect.ndc[1],
                frame.rect.ndc[2],
                frame.rect.ndc[3],
                frame.rect.uv_scale[0],
                frame.rect.uv_scale[1],
                frame.opacity.clamp(0.15, 1.0),
                is_hdr,
            ];
            list.SetGraphicsRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(
                1,
                slot_res.heap.GetGPUDescriptorHandleForHeapStart(),
            );
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: screen_w as f32,
                Height: screen_h as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: screen_w as i32,
                bottom: screen_h as i32,
            }]);
            list.DrawInstanced(6, 1, 0, 0);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Background OS + Linux Sidecar Telemetry Collector
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct OsSample {
    ram_total_mb: f64,
    ram_avail_mb: f64,
    commit_avail_mb: f64,
    proc_working_set_mb: f64,
    proc_private_mb: f64,
    sys: SystemTelemetry,
}

fn spawn_os_sampler() -> Arc<Mutex<OsSample>> {
    let shared = Arc::new(Mutex::new(OsSample::default()));
    let out = shared.clone();
    let telemetry_path = std::env::var_os("VICTORY_SYS_TELEMETRY").filter(|p| !p.is_empty());
    let _ = std::thread::Builder::new()
        .name("victory-overlay-sys".into())
        .spawn(move || {
            let mut prev_sys: Option<(u64, u64, u64)> = None;
            let mut prev_proc: Option<(Instant, u64)> = None;
            let mut last_seen_ts: Option<(u64, Instant)> = None;
            let logical_cpus = std::thread::available_parallelism()
                .map_or(1.0f64, |n| n.get() as f64);

            loop {
                let now = Instant::now();
                let mut sample = OsSample::default();
                fill_win32_memory(&mut sample);
                let (win_cpu, win_proc) =
                    sample_win32_cpu(now, &mut prev_sys, &mut prev_proc, logical_cpus);

                if let Some(ref path) = telemetry_path
                    && let Ok(text) = std::fs::read_to_string(path)
                {
                    let parsed = parse_sys_telemetry(&text);
                    let now_epoch_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0u64, |d| d.as_millis() as u64);
                    if parsed.ts_ms != 0 {
                        match last_seen_ts {
                            Some((prev_ts, _)) if prev_ts == parsed.ts_ms => {}
                            _ => last_seen_ts = Some((parsed.ts_ms, now)),
                        }
                    }
                    let unchanged_fresh = last_seen_ts.is_some_and(|(ts, at)| {
                        ts == parsed.ts_ms
                            && now.duration_since(at)
                                <= Duration::from_millis(MAX_SYS_TELEMETRY_AGE_MS)
                    });
                    if is_sys_telemetry_fresh(parsed.ts_ms, now_epoch_ms, MAX_SYS_TELEMETRY_AGE_MS)
                        && unchanged_fresh
                    {
                        sample.sys = parsed;
                    }
                }
                if !sample.sys.has_cpu_hw
                    && let Some(c) = win_cpu
                {
                    sample.sys.has_cpu_hw = true;
                    sample.sys.cpu_busy_pct = c as f32;
                    sample.sys.cpu_busiest_core_pct = c as f32;
                }
                if let Some((pct, cores)) = win_proc {
                    sample.sys.has_proc_cpu = true;
                    sample.sys.proc_cpu_pct = pct as f32;
                    sample.sys.proc_cpu_cores = cores as f32;
                }

                if let Ok(mut guard) = out.lock() {
                    *guard = sample;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });
    shared
}

fn fill_win32_memory(sample: &mut OsSample) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    // SAFETY: plain sized structs filled by Win32 memory queries.
    unsafe {
        let mut mem: MEMORYSTATUSEX = std::mem::zeroed();
        mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut mem) != 0 {
            const MIB: f64 = 1048576.0;
            sample.ram_total_mb = mem.ullTotalPhys as f64 / MIB;
            sample.ram_avail_mb = mem.ullAvailPhys as f64 / MIB;
            sample.commit_avail_mb = mem.ullAvailPageFile as f64 / MIB;
        }
        let mut pmc = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            const MIB: f64 = 1048576.0;
            sample.proc_working_set_mb = pmc.WorkingSetSize as f64 / MIB;
            sample.proc_private_mb = pmc.PagefileUsage as f64 / MIB;
        }
    }
}

fn filetime_u64(ft: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)
}

/// Returns `(system_cpu_pct, Some((proc_cpu_pct, proc_cpu_cores)))`.
fn sample_win32_cpu(
    now: Instant,
    prev_sys: &mut Option<(u64, u64, u64)>,
    prev_proc: &mut Option<(Instant, u64)>,
    logical_cpus: f64,
) -> (Option<f64>, Option<(f64, f64)>) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, GetSystemTimes,
    };

    let mut idle = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: valid out pointers to stack FILETIMEs.
    let sys_ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } != 0;

    let mut creation = FILETIME::default();
    let mut exit = FILETIME::default();
    let mut p_kernel = FILETIME::default();
    let mut p_user = FILETIME::default();
    // SAFETY: valid process handle and stack FILETIMEs.
    let proc_ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut p_kernel,
            &mut p_user,
        )
    } != 0;

    let mut sys_pct = None;
    if sys_ok {
        let cur = (filetime_u64(idle), filetime_u64(kernel), filetime_u64(user));
        if let Some((pi, pk, pu)) = *prev_sys {
            let di = cur.0.saturating_sub(pi);
            let dk = cur.1.saturating_sub(pk);
            let du = cur.2.saturating_sub(pu);
            // In Win32 GetSystemTimes, kernel time includes idle time.
            let total = dk.saturating_add(du);
            if total > 0 {
                let busy = total.saturating_sub(di);
                sys_pct = Some((100.0 * busy as f64 / total as f64).clamp(0.0, 100.0));
            }
        }
        *prev_sys = Some(cur);
    }

    let mut proc_out = None;
    if proc_ok {
        let proc_ticks = filetime_u64(p_kernel).saturating_add(filetime_u64(p_user));
        if let Some((prev_wall, prev_ticks)) = *prev_proc {
            let wall_ticks = now.duration_since(prev_wall).as_secs_f64() * 1e7;
            if wall_ticks > 1.0 {
                let dp = proc_ticks.saturating_sub(prev_ticks) as f64;
                let cores = (dp / wall_ticks).clamp(0.0, logical_cpus);
                let pct = (cores / logical_cpus * 100.0).clamp(0.0, 100.0);
                proc_out = Some((pct, cores));
            }
        }
        *prev_proc = Some((now, proc_ticks));
    }

    (sys_pct, proc_out)
}

// ---------------------------------------------------------------------------
// High-Level Overlay Controller (lives in Host::Presenter)
// ---------------------------------------------------------------------------

const MONO_COUNT: usize = 9;
const RESET_COUNT: usize = 14;
const TOTAL_COUNTERS: usize = MONO_COUNT + RESET_COUNT;

const KEY_MODE: u8 = 1 << 0;
const KEY_POS: u8 = 1 << 1;
const KEY_SCALE_CYCLE: u8 = 1 << 2;
const KEY_SCALE_UP: u8 = 1 << 3;
const KEY_SCALE_DOWN: u8 = 1 << 4;
const KEY_SCALE_RESET: u8 = 1 << 5;

/// Draws/frame threshold signaling in-world 3D gameplay for auto-triggered overlay dumps.
const DUMP_WORLD_DRAWS: f64 = 1_000.0;
/// Seconds to wait after entering in-world gameplay before auto-dumping so initial
/// world-load hitches have cleared from the 1 s rolling window.
const DUMP_WORLD_SETTLE: Duration = Duration::from_secs(5);
/// Fallback delay (seconds) for auto-dumping when an app never reaches `DUMP_WORLD_DRAWS`.
const DUMP_AUTO_FALLBACK: Duration = Duration::from_secs(60);

/// Opt-in single-frame PNG/PPM dump of the rendered overlay canvas
/// (`VICTORY_OVERLAY_DUMP=<path>`, optional `VICTORY_OVERLAY_DUMP_AT=<secs>`).
/// Zero runtime overhead when `OverlayController::dump` is `None`.
struct OverlayDump {
    path: std::path::PathBuf,
    at_secs: Option<u64>,
    world_seen_at: Option<Instant>,
}

impl OverlayDump {
    fn from_env() -> Option<Self> {
        let path = std::env::var_os("VICTORY_OVERLAY_DUMP").filter(|p| !p.is_empty())?;
        let at_secs = std::env::var("VICTORY_OVERLAY_DUMP_AT")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        Some(Self {
            path: std::path::PathBuf::from(path),
            at_secs,
            world_seen_at: None,
        })
    }

    fn should_dump(&mut self, now: Instant, started_at: Instant, snap: &OverlaySnapshot) -> bool {
        let elapsed = now.duration_since(started_at);
        if let Some(at_s) = self.at_secs {
            if at_s == 0 {
                return snap.fps > 0.0 || elapsed >= Duration::from_secs(2);
            }
            return elapsed >= Duration::from_secs(at_s);
        }
        if snap.draws_per_frame >= DUMP_WORLD_DRAWS {
            self.world_seen_at.get_or_insert(now);
        }
        self.world_seen_at
            .is_some_and(|w| now.duration_since(w) >= DUMP_WORLD_SETTLE)
            || elapsed >= DUMP_AUTO_FALLBACK
    }
}

/// Atomically writes `bytes` to `path` via a sibling `.tmp` file + rename
/// (with direct-write fallback).
fn write_dump_file(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp_os);
    std::fs::write(&tmp, bytes)?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, bytes)?;
    }
    Ok(())
}

/// Stateful controller owning rolling metrics, CPU canvas, hotkeys, and
/// lazily-created `OverlayGpu` pipeline.
pub(crate) struct OverlayController {
    cfg: OverlayConfig,
    mode: OverlayMode,
    pos: OverlayPos,
    scale: Option<f32>,
    last_height: u32,
    tracker: MetricsTracker,
    canvas: Canvas,
    snapshot: OverlaySnapshot,
    adapter_name: Option<String>,
    generation: u64,
    full_gen: u64,
    dirty_band: Option<(u32, u32)>,
    started_at: Instant,
    last_present: Option<Instant>,
    last_text_render: Instant,
    last_graph_render: Instant,
    last_vram_query: Instant,
    last_vram: [u64; 4],
    last_pool_stats: (u64, u64),
    prev_counters: [u64; TOTAL_COUNTERS],
    os_sample: Option<Arc<Mutex<OsSample>>>,
    gpu: Option<OverlayGpu>,
    gpu_failed: bool,
    prev_keys: u8,
    last_hotkey_at: Instant,
    dirty_text: bool,
    dirty_graph: bool,
    force_render: bool,
    dump: Option<OverlayDump>,
    cost_ns: u64,
    cost_frames: u32,
    hud_cost_us: f64,
}

impl OverlayController {
    pub(crate) fn new(cfg: OverlayConfig) -> Self {
        let now = Instant::now();
        let os_sample = if cfg.enabled() {
            Some(spawn_os_sampler())
        } else {
            None
        };
        let display_mode = crate::config::get().display_mode;
        let mut ctrl = Self {
            mode: cfg.mode,
            pos: cfg.pos,
            scale: cfg.scale,
            last_height: display_mode.1.max(1),
            cfg,
            tracker: MetricsTracker::new(),
            canvas: Canvas::new(),
            snapshot: OverlaySnapshot {
                resolution: display_mode,
                display_mode,
                active_scale: cfg.scale,
                ..Default::default()
            },
            adapter_name: None,
            generation: 0,
            full_gen: 0,
            dirty_band: None,
            started_at: now,
            last_present: None,
            last_text_render: now.checked_sub(TEXT_REFRESH_INTERVAL).unwrap_or(now),
            last_graph_render: now.checked_sub(GRAPH_REFRESH_INTERVAL).unwrap_or(now),
            last_vram_query: now.checked_sub(VRAM_SAMPLE_INTERVAL).unwrap_or(now),
            last_vram: [0; 4],
            last_pool_stats: (0, 0),
            prev_counters: read_counters(),
            os_sample,
            gpu: None,
            gpu_failed: false,
            prev_keys: 0,
            last_hotkey_at: now.checked_sub(HOTKEY_DEBOUNCE).unwrap_or(now),
            dirty_text: true,
            dirty_graph: true,
            force_render: true,
            dump: if cfg.enabled() {
                OverlayDump::from_env()
            } else {
                None
            },
            cost_ns: 0,
            cost_frames: 0,
            hud_cost_us: 0.0,
        };
        if ctrl.mode.is_visible() {
            ctrl.canvas.render(&ctrl.snapshot, ctrl.mode);
            ctrl.generation = 1;
            ctrl.full_gen = 1;
        }
        ctrl
    }

    pub(crate) fn enabled(&self) -> bool {
        self.cfg.enabled() && !self.gpu_failed
    }

    pub(crate) fn visible(&self) -> bool {
        self.enabled() && self.mode.is_visible()
    }

    /// Drops the D3D12 PSO/textures when the swap chain format changes
    /// (preserves frame history, bottleneck state, and hotkey selections).
    pub(crate) fn on_format_change(&mut self) {
        self.gpu = None;
    }

    /// Polls runtime hotkeys once per frame while our window has focus:
    /// - `Shift+F11`: cycle mode (`Full -> Compact -> Minimal -> Fps -> Hidden`)
    /// - `Shift+F10`: cycle screen corner
    /// - `Shift+F9`: cycle scale preset (`Auto -> 0.85x .. 2.0x`)
    /// - `Ctrl+Shift+` `+`/`-`/`0` (main or keypad): fine scale up / down / reset
    pub(crate) fn poll_hotkeys(&mut self) {
        if !self.enabled() {
            return;
        }
        let began = Instant::now();
        use windows_sys::Win32::System::Threading::GetCurrentProcessId;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            GetAsyncKeyState, VK_ADD, VK_CONTROL, VK_F9, VK_F10, VK_F11, VK_NUMPAD0, VK_OEM_MINUS,
            VK_OEM_PLUS, VK_SHIFT, VK_SUBTRACT,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GetForegroundWindow, GetWindowThreadProcessId,
        };

        // SAFETY: plain Win32 foreground/key queries.
        let held = unsafe {
            let fg = GetForegroundWindow();
            if !fg.is_null() {
                let mut pid = 0u32;
                GetWindowThreadProcessId(fg, &mut pid);
                if pid != 0 && pid != GetCurrentProcessId() {
                    self.prev_keys = 0;
                    return;
                }
            }
            let down = |vk: u16| GetAsyncKeyState(i32::from(vk)) < 0;
            let shift = down(VK_SHIFT);
            let ctrl_shift = shift && down(VK_CONTROL);
            let mut bits = 0u8;
            if shift && down(VK_F11) {
                bits |= KEY_MODE;
            }
            if shift && down(VK_F10) {
                bits |= KEY_POS;
            }
            if shift && down(VK_F9) {
                bits |= KEY_SCALE_CYCLE;
            }
            if ctrl_shift && (down(VK_OEM_PLUS) || down(VK_ADD)) {
                bits |= KEY_SCALE_UP;
            }
            if ctrl_shift && (down(VK_OEM_MINUS) || down(VK_SUBTRACT)) {
                bits |= KEY_SCALE_DOWN;
            }
            if ctrl_shift && (down(u16::from(b'0')) || down(VK_NUMPAD0)) {
                bits |= KEY_SCALE_RESET;
            }
            bits
        };

        let pressed = held & !self.prev_keys;
        self.prev_keys = held;
        let now = Instant::now();
        if pressed != 0 && now.duration_since(self.last_hotkey_at) >= HOTKEY_DEBOUNCE {
            if pressed & KEY_MODE != 0 {
                self.mode = self.mode.cycle_next();
                self.last_hotkey_at = now;
                self.dirty_text = true;
                self.force_render = true;
                tracing::info!(mode = ?self.mode, "performance overlay mode changed (Shift+F11)");
            } else if pressed & KEY_POS != 0 {
                self.pos = self.pos.cycle_next();
                self.last_hotkey_at = now;
                tracing::info!(pos = ?self.pos, "performance overlay position changed (Shift+F10)");
            } else if pressed & KEY_SCALE_CYCLE != 0 {
                self.scale = cycle_scale_preset(self.scale);
                self.last_hotkey_at = now;
                self.dirty_text = true;
                self.force_render = true;
                tracing::info!(scale = ?self.scale, "performance overlay scale cycled (Shift+F9)");
            } else if pressed & KEY_SCALE_UP != 0 {
                self.scale = Some(step_scale(self.scale, self.last_height, 1));
                self.last_hotkey_at = now;
                self.dirty_text = true;
                self.force_render = true;
                tracing::info!(scale = ?self.scale, "performance overlay scale increased");
            } else if pressed & KEY_SCALE_DOWN != 0 {
                self.scale = Some(step_scale(self.scale, self.last_height, -1));
                self.last_hotkey_at = now;
                self.dirty_text = true;
                self.force_render = true;
                tracing::info!(scale = ?self.scale, "performance overlay scale decreased");
            } else if pressed & KEY_SCALE_RESET != 0 {
                self.scale = self.cfg.scale;
                self.last_hotkey_at = now;
                self.dirty_text = true;
                self.force_render = true;
                tracing::info!(scale = ?self.scale, "performance overlay scale reset");
            }
        }
        self.cost_ns = self
            .cost_ns
            .saturating_add(began.elapsed().as_nanos() as u64);
    }

    /// Re-rasterizes the canvas (full at 5 Hz, dirty-rect graph-only up to
    /// 20 Hz) and records the D3D12 overlay draw onto `back` (which MUST
    /// already be in `D3D12_RESOURCE_STATE_RENDER_TARGET`).
    pub(crate) fn record(
        &mut self,
        host: &Host,
        format: DXGI_FORMAT,
        slot: usize,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
    ) {
        if !self.visible() {
            return;
        }
        let began = Instant::now();
        self.last_height = height;
        let now = began;
        let first_sample_ready = self.snapshot.fps <= 0.0 && self.tracker.has_samples();
        let should_render_text = first_sample_ready
            || (self.dirty_text
                && now.duration_since(self.last_text_render) >= TEXT_REFRESH_INTERVAL);
        let should_render_graph = self.dirty_graph
            && Canvas::graph_band(self.mode).is_some()
            && now.duration_since(self.last_graph_render) >= GRAPH_REFRESH_INTERVAL;

        if self.generation == 0 || self.force_render || should_render_text {
            if self.cost_frames > 0 {
                self.hud_cost_us = (self.cost_ns as f64 / 1e3) / f64::from(self.cost_frames);
                self.cost_ns = 0;
                self.cost_frames = 0;
            }
            let (mem, sys) = self.collect_memory_and_sys(host, now);
            let now_ms = now.duration_since(self.started_at).as_millis() as u64;
            let mut snap = self.tracker.snapshot_at((width, height), mem, sys, now_ms);
            snap.display_mode = crate::config::get().display_mode;
            snap.gpu_name = self
                .adapter_name
                .get_or_insert_with(|| host.adapter_name())
                .clone();
            snap.hud_cost_us = self.hud_cost_us;
            snap.active_scale = self.scale;
            self.snapshot = snap;
            self.last_text_render = now;
            self.last_graph_render = now;
            self.dirty_text = false;
            self.dirty_graph = false;
            self.force_render = false;

            self.canvas.render(&self.snapshot, self.mode);
            self.full_gen = self.full_gen.wrapping_add(1).max(1);
            self.generation = self.generation.wrapping_add(1).max(1);
            self.dirty_band = None;
            if self.dump.is_some() {
                self.maybe_dump_canvas(now);
            }
        } else if should_render_graph {
            // Fast dirty-rect graph-only update: avoid clearing/redrawing static text
            // and upload only the sparkline rows to slots already on `full_gen`.
            self.last_graph_render = now;
            self.dirty_graph = false;
            if let Some(band) = self.canvas.render_graph_only(&self.snapshot, self.mode) {
                self.dirty_band = Some(band);
                self.generation = self.generation.wrapping_add(1).max(1);
            } else {
                self.canvas.render(&self.snapshot, self.mode);
                self.full_gen = self.full_gen.wrapping_add(1).max(1);
                self.generation = self.generation.wrapping_add(1).max(1);
                self.dirty_band = None;
            }
        }

        let (panel_w, panel_h) = self.canvas.active_size();
        let Some(rect) =
            compute_screen_rect(width, height, panel_w, panel_h, self.pos, self.scale)
        else {
            self.cost_ns = self
                .cost_ns
                .saturating_add(began.elapsed().as_nanos() as u64);
            return;
        };

        if self.gpu.as_ref().is_some_and(|g| g.format != format) {
            self.gpu = None;
        }
        if self.gpu.is_none() {
            match OverlayGpu::new(host, format) {
                Ok(gpu) => {
                    tracing::info!(
                        mode = ?self.mode,
                        pos = ?self.pos,
                        format = format.0,
                        "in-game performance overlay ready (Shift+F11 mode, Shift+F10 pos, Shift+F9 / Ctrl+Shift+ +/-/0 size)"
                    );
                    self.gpu = Some(gpu);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "performance overlay could not initialize; disabling");
                    self.gpu_failed = true;
                    return;
                }
            }
        }
        if let Some(gpu) = self.gpu.as_mut()
            && let Err(e) = gpu.record(
                host,
                list,
                back,
                DrawFrame {
                    slot,
                    screen: (width, height),
                    canvas: &self.canvas,
                    generation: self.generation,
                    full_gen: self.full_gen,
                    dirty_band: self.dirty_band,
                    rect,
                    opacity: self.cfg.opacity,
                },
            )
        {
            tracing::warn!(error = %e, "performance overlay draw failed; disabling");
            self.gpu = None;
            self.gpu_failed = true;
        }
        self.cost_ns = self
            .cost_ns
            .saturating_add(began.elapsed().as_nanos() as u64);
    }

    /// Captures per-frame counters right after `Present` (BEFORE `Meter::frame`
    /// resets the 1-second counters).
    pub(crate) fn on_present_end(&mut self) {
        if !self.enabled() {
            return;
        }
        let began = Instant::now();
        let now = began;
        let cur = read_counters();
        let mut delta = [0u64; TOTAL_COUNTERS];
        for i in 0..TOTAL_COUNTERS {
            delta[i] = if cur[i] >= self.prev_counters[i] {
                cur[i] - self.prev_counters[i]
            } else {
                cur[i]
            };
        }
        self.prev_counters = cur;

        let frame_ms = match self.last_present {
            Some(prev) => now.duration_since(prev).as_secs_f64() * 1e3,
            None => 0.0,
        };
        self.last_present = Some(now);

        let us_to_ms = |us: u64| us as f64 / 1e3;
        let bytes_to_mb = |b: u64| b as f64 / 1e6;

        let sample = FrameSample {
            frame_ms,
            target_interval_ms: crate::frame::target_interval_us() as f64 / 1e3,
            submit_busy_ms: us_to_ms(delta[0]),
            gpu_idle_ms: us_to_ms(delta[9]),
            gpu_idle_behind_us_ms: us_to_ms(delta[10]),
            waits_for_gpu_ms: us_to_ms(delta[11]),
            title_copy_ms: us_to_ms(delta[12]),
            title_copy_mb: bytes_to_mb(delta[13]),
            texture_refresh_ms: us_to_ms(delta[14]),
            texture_mb: bytes_to_mb(delta[15]),
            copy_back_ms: us_to_ms(delta[16]),
            copy_back_mb: bytes_to_mb(delta[17]),
            card_up_mb: bytes_to_mb(delta[18]),
            heap_buf_ms: us_to_ms(delta[22]),
            draws: delta[1],
            draws_dropped: delta[19],
            indirect_dropped: delta[20],
            mesh_groups: delta[21],
            pipelines_queued: crate::pipeline::making(),
            pipelines_made: delta[2],
            hwrt_blas_ops: delta[3],
            hwrt_tlas_ops: delta[4],
            hwrt_prep_ms: us_to_ms(delta[5]),
            mapped_wait_count: delta[6],
            mapped_wait_ms: us_to_ms(delta[7]),
            sweep_ms: us_to_ms(delta[8]),
        };
        let now_ms = now.duration_since(self.started_at).as_millis() as u64;
        self.tracker.push_at(sample, now_ms);
        if frame_ms.is_finite() && frame_ms > 0.0 {
            self.snapshot.cur_ms = frame_ms;
            if self.snapshot.frame_history.len() >= super::metrics::HISTORY_LEN {
                let excess = self.snapshot.frame_history.len() + 1 - super::metrics::HISTORY_LEN;
                self.snapshot.frame_history.drain(..excess);
            }
            self.snapshot.frame_history.push(frame_ms as f32);
        }
        self.dirty_text = true;
        self.dirty_graph = true;
        self.cost_frames = self.cost_frames.saturating_add(1);
        self.cost_ns = self
            .cost_ns
            .saturating_add(began.elapsed().as_nanos() as u64);
    }

    /// Called immediately after `Meter::frame` completes its 1-second counter
    /// `swap(0)` reset so the next frame's deltas remain 100% exact.
    pub(crate) fn on_meter_reset(&mut self) {
        if !self.enabled() {
            return;
        }
        for slot in &mut self.prev_counters[MONO_COUNT..] {
            *slot = 0;
        }
    }

    fn collect_memory_and_sys(
        &mut self,
        host: &Host,
        now: Instant,
    ) -> (MemorySnapshot, SystemTelemetry) {
        if now.duration_since(self.last_vram_query) >= VRAM_SAMPLE_INTERVAL {
            self.last_vram_query = now;
            if let Some(vm) = host.video_memory() {
                self.last_vram = vm;
            }
            if let Some(pool) = crate::pool::texture_pool_stats() {
                self.last_pool_stats = pool;
            }
        }
        let os = self
            .os_sample
            .as_ref()
            .and_then(|m| m.try_lock().ok().map(|g| *g))
            .unwrap_or_default();

        const MIB: f64 = 1048576.0;
        let [card_b, card_before_b, win_card_b, win_map_b] = crate::shadow::overlay_memory();
        let (xmem_sec_b, xmem_views, xmem_alias) = crate::views::overlay_stats();
        let (dyn_used, dyn_total) = crate::descriptor::dynamic_usage().unwrap_or((0, 0));
        let (hwrt_active, _, _, _) = crate::hwrt::overlay_stats();
        let bvh_bytes = crate::hwrt::vram_bytes();
        let bvh_sw = crate::switch::on("VICTORY_BVH_BUILDER");
        let ambient_active = !matches!(
            crate::config::get().ambient,
            crate::config::AmbientMode::Off
        );

        let tex_handles_alive = crate::resource::HOST_TEXTURES[0].load(Ordering::Relaxed);
        let all_tex_b = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let gpu_tex_b = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let vram_rt_b = all_tex_b.saturating_sub(gpu_tex_b);
        let vram_tex_b = gpu_tex_b.max(self.last_pool_stats.0);
        let vram_buf_b = card_b + card_before_b + win_card_b + win_map_b;

        let [map_cnt, map_us, map_max_us] = crate::host::mapped_wait_stats();
        let sweep_cnt = crate::resource::SWEPT_US[0].load(Ordering::Relaxed);
        let sweep_us = crate::resource::SWEPT_US[1].load(Ordering::Relaxed);
        let sweep_max_us = crate::resource::SWEPT_US[2].load(Ordering::Relaxed);

        let mem = MemorySnapshot {
            vram_local_used_mb: self.last_vram[1] as f64 / MIB,
            vram_local_budget_mb: self.last_vram[0] as f64 / MIB,
            vram_nonlocal_budget_mb: self.last_vram[2] as f64 / MIB,
            vram_nonlocal_used_mb: self.last_vram[3] as f64 / MIB,
            vram_rt_mb: vram_rt_b as f64 / MIB,
            vram_tex_mb: vram_tex_b as f64 / MIB,
            vram_buf_mb: vram_buf_b as f64 / MIB,
            vram_bvh_mb: bvh_bytes as f64 / MIB,
            tex_handles_alive,
            host_lists_alive: crate::host::ALIVE[0].load(Ordering::Relaxed),
            ram_total_mb: os.ram_total_mb,
            ram_avail_mb: os.ram_avail_mb,
            commit_avail_mb: os.commit_avail_mb,
            proc_working_set_mb: os.proc_working_set_mb,
            proc_private_mb: os.proc_private_mb,
            residency_pressured: crate::residency::pressured(),
            residency_critical: crate::residency::critical_commit(),
            shadow_card_mb: (card_b + card_before_b) as f64 / MIB,
            shadow_window_mb: (win_card_b + win_map_b) as f64 / MIB,
            tex_pool_held_mb: vram_tex_b as f64 / MIB,
            tex_pool_free_mb: self.last_pool_stats.1 as f64 / MIB,
            tex_staging_mb: crate::texture::live_staging_bytes() as f64 / MIB,
            scratch_live_mb: crate::host::ALIVE[2].load(Ordering::Relaxed) as f64 / MIB,
            xmem_sections_mb: xmem_sec_b as f64 / MIB,
            xmem_views,
            xmem_aliased_pages: xmem_alias,
            bindless_queued: crate::draw::HEAP_TEXTURES_QUEUE[0].load(Ordering::Relaxed),
            bindless_due: crate::draw::HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed),
            bindless_waiting: crate::draw::HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed),
            dyn_desc_used: dyn_used,
            dyn_desc_total: dyn_total,
            flights_in_air: crate::host::in_flight_count(),
            queue_depth: crate::queue::queued(),
            hwrt_active,
            bvh_sw,
            ambient_active,
            relay_active: crate::host::relay(),
            pipelines_total_made: crate::pipeline::made(),
            mapped_wait_total_count: map_cnt,
            mapped_wait_total_ms: map_us as f64 / 1e3,
            mapped_wait_max_ms: map_max_us as f64 / 1e3,
            sweep_total_count: sweep_cnt,
            sweep_total_ms: sweep_us as f64 / 1e3,
            sweep_max_ms: sweep_max_us as f64 / 1e3,
        };
        (mem, os.sys)
    }

    fn maybe_dump_canvas(&mut self, now: Instant) {
        let should = self
            .dump
            .as_mut()
            .is_some_and(|d| d.should_dump(now, self.started_at, &self.snapshot));
        if !should {
            return;
        }
        let Some(dump) = self.dump.take() else {
            return;
        };
        let bytes = self.canvas.encode_for_path(&dump.path);
        if bytes.is_empty() {
            return;
        }
        let (w, h) = self.canvas.active_size();
        match write_dump_file(&dump.path, &bytes) {
            Ok(()) => tracing::info!(
                path = %dump.path.display(),
                width = w,
                height = h,
                bytes = bytes.len(),
                fps = format_args!("{:.1}", self.snapshot.fps),
                avg_ms = format_args!("{:.2}", self.snapshot.avg_ms),
                cur_ms = format_args!("{:.2}", self.snapshot.cur_ms),
                "dumped performance overlay canvas"
            ),
            Err(e) => tracing::warn!(
                path = %dump.path.display(),
                error = %e,
                "could not write performance overlay canvas dump"
            ),
        }
    }

    /// Unused helper kept strictly for HWND-aware future extensions without warnings.
    #[allow(dead_code)]
    pub(crate) fn _hwnd_check(&self, _hwnd: HWND) {}
}

fn read_counters() -> [u64; TOTAL_COUNTERS] {
    let raw = crate::host::overlay_raw_counters();
    let (_, blas, tlas, rt_prep) = crate::hwrt::overlay_stats();
    let mapped = crate::host::mapped_wait_stats();
    let sweep_us = crate::resource::SWEPT_US[1].load(Ordering::Relaxed);
    [
        // Monotonic (0..9)
        crate::host::worked(),
        crate::draw::drawn(),
        crate::pipeline::made(),
        blas,
        tlas,
        rt_prep,
        mapped[0],
        mapped[1],
        sweep_us,
        // Reset every 1 s by Meter::frame (9..23)
        raw[0],
        raw[1],
        raw[2],
        crate::host::PREPARING[0].load(Ordering::Relaxed),
        crate::host::PREPARING[1].load(Ordering::Relaxed),
        crate::host::PREPARING[2].load(Ordering::Relaxed),
        crate::host::PREPARING[3].load(Ordering::Relaxed),
        raw[3],
        raw[4],
        crate::shadow::CARD_STATS[0].load(Ordering::Relaxed),
        crate::draw::dropped_now(),
        crate::list::indirect_dropped_now(),
        raw[5],
        crate::draw::HEAP_BUFFER_MICROS.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
#[allow(clippy::undocumented_unsafe_blocks)]
mod tests {
    use super::*;
    use crate::overlay::canvas::{COMPACT_H, FPS_H, FPS_W, FULL_H, MINIMAL_H, PANEL_W};
    use crate::overlay::metrics::{FrameSample, MemorySnapshot, MetricsTracker, SystemTelemetry};

    fn make_test_rt(host: &Host, width: u32, height: u32, format: DXGI_FORMAT) -> ID3D12Resource {
        let mut res = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut res,
                )
                .unwrap();
        }
        res.unwrap()
    }

    fn readback_rgba8(
        host: &Host,
        list: &crate::host::HostList,
        rt: &ID3D12Resource,
        width: u32,
        height: u32,
    ) -> (Vec<u8>, usize) {
        let row_pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let bytes = u64::from(row_pitch) * u64::from(height);
        let rb = host.read_back_buffer(bytes).unwrap();
        let cmds = &list.list;
        unsafe {
            cmds.ResourceBarrier(&[crate::host::transition(
                rt,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: width,
                            Height: height,
                            Depth: 1,
                            RowPitch: row_pitch,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(rt),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            cmds.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.close();
            host.execute(&[list]);
            host.device.GetDeviceRemovedReason().unwrap();

            let mut mapped = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut mapped)).unwrap();
            let slice = std::slice::from_raw_parts(mapped.cast::<u8>(), bytes as usize).to_vec();
            rb.Unmap(0, None);
            (slice, row_pitch as usize)
        }
    }

    #[test]
    fn renders_and_alpha_blends_overlay_on_real_d3d12_gpu() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping overlay D3D12 readback: no D3D12 device");
            return;
        };
        let (w, h) = (1280u32, 720u32);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut gpu = OverlayGpu::new(host, format).unwrap();

        let mut tracker = MetricsTracker::new();
        for _ in 0..20 {
            tracker.push(FrameSample {
                frame_ms: 48.0,
                submit_busy_ms: 38.0,
                gpu_idle_ms: 9.0,
                gpu_idle_behind_us_ms: 8.0,
                title_copy_ms: 17.0,
                title_copy_mb: 160.0,
                copy_back_ms: 19.0,
                copy_back_mb: 40.0,
                card_up_mb: 95.0,
                draws: 8500,
                mapped_wait_count: 1,
                mapped_wait_ms: 0.5,
                ..Default::default()
            });
        }
        let mut snap = tracker.snapshot(
            (w, h),
            MemorySnapshot {
                vram_local_used_mb: 11200.0,
                vram_local_budget_mb: 15200.0,
                vram_rt_mb: 1600.0,
                vram_tex_mb: 6200.0,
                vram_buf_mb: 1400.0,
                vram_bvh_mb: 350.0,
                tex_handles_alive: 42_000,
                host_lists_alive: 2100,
                hwrt_active: true,
                mapped_wait_total_count: 500,
                mapped_wait_total_ms: 120.0,
                mapped_wait_max_ms: 8.5,
                ..Default::default()
            },
            SystemTelemetry {
                has_gpu_hw: true,
                gpu_util_pct: 92.0,
                gpu_clock_mhz: 2820,
                gpu_temp_c: 44.0,
                has_proc_cpu: true,
                proc_cpu_pct: 25.0,
                proc_cpu_cores: 4.0,
                ..Default::default()
            },
        );
        snap.gpu_name = host.adapter_name();
        snap.hud_cost_us = 45.0;

        let mut canvas = Canvas::new();
        let (pw, ph) = canvas.render(&snap, OverlayMode::Full);
        assert_eq!((pw, ph), (PANEL_W, FULL_H));
        let rect = compute_screen_rect(w, h, pw, ph, OverlayPos::TopLeft, Some(1.0)).unwrap();

        let rt = make_test_rt(host, w, h, format);
        let list = host.new_list().unwrap();
        // Clear to pure medium blue (51, 77, 204, 255).
        unsafe {
            list.list.ClearRenderTargetView(
                host.rtv(Some(&rt), None),
                &[0.2, 0.3, 0.8, 1.0],
                None,
            );
        }
        gpu.record(
            host,
            &list.list,
            &rt,
            DrawFrame {
                slot: 0,
                screen: (w, h),
                canvas: &canvas,
                generation: 1,
                full_gen: 1,
                dirty_band: None,
                rect,
                opacity: 1.0,
            },
        )
        .unwrap();
        let (pixels, pitch) = readback_rgba8(host, &list, &rt, w, h);

        let pixel_at = |x: u32, y: u32| -> [u8; 4] {
            let i = y as usize * pitch + x as usize * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        // Far bottom-right corner (outside HUD) MUST remain exact clear blue.
        let outside = pixel_at(w - 10, h - 10);
        assert!(
            outside[0].abs_diff(51) <= 2
                && outside[1].abs_diff(77) <= 2
                && outside[2].abs_diff(204) <= 2,
            "outside pixel corrupted: {outside:?}"
        );

        // Inside the HUD panel must be noticeably blended (dark translucent card
        // reduces the bright blue channel, plus bright text pixels exist).
        let cx = (rect.x + rect.w * 0.5) as u32;
        let cy = (rect.y + rect.h * 0.5) as u32;
        let inside = pixel_at(cx, cy);
        assert!(
            inside[2] < 140,
            "inside HUD pixel did not alpha-blend dark panel over blue background: {inside:?}"
        );

        // Scan the rendered HUD region to verify bright text/accent pixels rendered.
        let mut bright_pixels = 0usize;
        for y in (rect.y as u32 + 4)..((rect.y + rect.h) as u32).saturating_sub(4) {
            for x in (rect.x as u32 + 4)..((rect.x + rect.w) as u32).saturating_sub(4) {
                let p = pixel_at(x, y);
                if p[0] > 180 || p[1] > 180 {
                    bright_pixels += 1;
                }
            }
        }
        assert!(
            bright_pixels > 500,
            "expected >500 bright text/accent pixels inside HUD, got {bright_pixels}"
        );

        // Exercise dirty-rect partial graph-only GPU upload on slot 0 (same full_gen=1).
        snap.frame_history = vec![120.0; crate::overlay::metrics::HISTORY_LEN];
        let band = canvas
            .render_graph_only(&snap, OverlayMode::Full)
            .expect("dirty band for Full mode");
        let rt_dirty = make_test_rt(host, w, h, format);
        let l_dirty = host.new_list().unwrap();
        unsafe {
            l_dirty.list.ClearRenderTargetView(
                host.rtv(Some(&rt_dirty), None),
                &[0.2, 0.3, 0.8, 1.0],
                None,
            );
        }
        gpu.record(
            host,
            &l_dirty.list,
            &rt_dirty,
            DrawFrame {
                slot: 0,
                screen: (w, h),
                canvas: &canvas,
                generation: 2,
                full_gen: 1,
                dirty_band: Some(band),
                rect,
                opacity: 1.0,
            },
        )
        .unwrap();
        let (dirty_pixels, dirty_pitch) = readback_rgba8(host, &l_dirty, &rt_dirty, w, h);
        // Verify the full-red 120ms spike graph updated on the GPU via partial CopyTextureRegion!
        let mut red_graph_pixels = 0usize;
        let gy0 = (rect.y + band.0 as f32 * (rect.h / FULL_H as f32)) as u32;
        let gy1 = (rect.y + band.1 as f32 * (rect.h / FULL_H as f32)) as u32;
        for y in gy0..gy1.min(h) {
            for x in (rect.x as u32 + 16)..((rect.x + rect.w) as u32).saturating_sub(16) {
                let i = y as usize * dirty_pitch + x as usize * 4;
                if dirty_pixels[i] > 150 && dirty_pixels[i + 1] < 100 {
                    red_graph_pixels += 1;
                }
            }
        }
        assert!(
            red_graph_pixels > 100,
            "dirty-rect graph upload did not produce red spike pixels on GPU: got {red_graph_pixels}"
        );

        // Test multi-slot async reuse (slots 1, 2, 3) and Compact / Minimal / Fps switches.
        for (slot, mode, expected) in [
            (1usize, OverlayMode::Compact, (PANEL_W, COMPACT_H)),
            (2usize, OverlayMode::Minimal, (PANEL_W, MINIMAL_H)),
            (3usize, OverlayMode::Fps, (FPS_W, FPS_H)),
        ] {
            let (mw, mh) = canvas.render(&snap, mode);
            assert_eq!((mw, mh), expected);
            let r2 = compute_screen_rect(w, h, mw, mh, OverlayPos::TopRight, Some(1.0)).unwrap();
            let rt2 = make_test_rt(host, w, h, format);
            let l2 = host.new_list().unwrap();
            gpu.record(
                host,
                &l2.list,
                &rt2,
                DrawFrame {
                    slot,
                    screen: (w, h),
                    canvas: &canvas,
                    generation: (slot + 2) as u64,
                    full_gen: (slot + 2) as u64,
                    dirty_band: None,
                    rect: r2,
                    opacity: 0.9,
                },
            )
            .unwrap();
            l2.close();
            host.execute(&[&l2]);
            unsafe { host.device.GetDeviceRemovedReason().unwrap() };
        }

        // Verify HDR and 10-bit swap chain PSO compilation and draw execution.
        for alt_fmt in [DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
            let mut alt_gpu = OverlayGpu::new(host, alt_fmt).unwrap();
            let rt_alt = make_test_rt(host, 640, 360, alt_fmt);
            let l_alt = host.new_list().unwrap();
            let (mw, mh) = canvas.render(&snap, OverlayMode::Minimal);
            let r_alt =
                compute_screen_rect(640, 360, mw, mh, OverlayPos::BottomLeft, None).unwrap();
            alt_gpu
                .record(
                    host,
                    &l_alt.list,
                    &rt_alt,
                    DrawFrame {
                        slot: 0,
                        screen: (640, 360),
                        canvas: &canvas,
                        generation: 1,
                        full_gen: 1,
                        dirty_band: None,
                        rect: r_alt,
                        opacity: 1.0,
                    },
                )
                .unwrap();
            l_alt.close();
            host.execute(&[&l_alt]);
            unsafe { host.device.GetDeviceRemovedReason().unwrap() };
        }

        eprintln!(
            "D3D12 overlay GPU test passed: adapter={:?}, outside={outside:?}, inside={inside:?}, bright_pixels={bright_pixels}, red_graph_pixels={red_graph_pixels}",
            snap.gpu_name
        );
    }

    #[test]
    fn overlay_dump_triggers_and_writes_atomically() {
        let start = Instant::now();
        let mut snap = OverlaySnapshot::default();

        // Explicit `at_secs = Some(0)` waits for first real FPS sample.
        let mut d0 = OverlayDump {
            path: std::path::PathBuf::from("a.png"),
            at_secs: Some(0),
            world_seen_at: None,
        };
        assert!(!d0.should_dump(start, start, &snap));
        snap.fps = 60.0;
        assert!(d0.should_dump(start, start, &snap));

        // Explicit `at_secs = Some(10)` triggers once elapsed >= 10 s.
        let mut d10 = OverlayDump {
            path: std::path::PathBuf::from("b.png"),
            at_secs: Some(10),
            world_seen_at: None,
        };
        assert!(!d10.should_dump(start + Duration::from_secs(9), start, &snap));
        assert!(d10.should_dump(start + Duration::from_secs(10), start, &snap));

        // Auto mode waits 5 s after first in-world frame (`draws_per_frame >= 1000`),
        // or falls back at 60 s.
        let mut auto = OverlayDump {
            path: std::path::PathBuf::from("c.png"),
            at_secs: None,
            world_seen_at: None,
        };
        snap.draws_per_frame = 20.0;
        assert!(!auto.should_dump(start + Duration::from_secs(30), start, &snap));
        snap.draws_per_frame = 2_500.0;
        let t_world = start + Duration::from_secs(35);
        assert!(!auto.should_dump(t_world, start, &snap));
        assert!(!auto.should_dump(t_world + Duration::from_secs(4), start, &snap));
        assert!(auto.should_dump(t_world + Duration::from_secs(5), start, &snap));

        let mut auto_fb = OverlayDump {
            path: std::path::PathBuf::from("d.png"),
            at_secs: None,
            world_seen_at: None,
        };
        snap.draws_per_frame = 5.0;
        assert!(auto_fb.should_dump(start + Duration::from_secs(60), start, &snap));

        // Atomic write & overwrite round-trip into a temp directory.
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("nested").join("overlay.png");
        let mut canvas = Canvas::new();
        canvas.render(&snap, OverlayMode::Fps);
        let bytes = canvas.encode_for_path(&out);
        write_dump_file(&out, &bytes).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), bytes);
        // Overwriting an existing dump file succeeds cleanly too.
        write_dump_file(&out, &bytes).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), bytes);
    }
}
