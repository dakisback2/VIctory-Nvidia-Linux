use super::*;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
/// `2 × 32 KiB = 64 KiB` matches `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`
/// (`0%` padding waste in `pool::BUFFERS` and unified 64 KiB `SPARE_LOCAL_UAVS`
/// bucket): batches `0..3` keep zero pre-barriers (`slot == 0`), while `4..7`
/// halve buffer count behind `RING = 4` + Enhanced `D3D12_BUFFER_BARRIER`.
pub(super) const BATCHES: u32 = 2;

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    pub(super) allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    pub(super) deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    pub(super) scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    pub(super) states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    pub(super) twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Host-written target/UAV textures with placed format-alias views that
    /// this list writes, by title resource address ([`AliasWrite`]).
    pub(super) alias_writes: Mutex<std::collections::HashMap<usize, AliasWrite>>,
    /// Fast flag: whether any entry in `alias_writes` currently has `writing == true`.
    pub(super) has_writing_aliases: std::sync::atomic::AtomicBool,
    /// Fast flag: whether any entry in `alias_writes` currently has `dirty == true`.
    pub(super) has_dirty_aliases: std::sync::atomic::AtomicBool,
    /// Set when [`HostList::pass_plane`] ran mid-list and overwrote the host
    /// list's descriptor heaps, graphics root signature, pipeline, targets,
    /// viewports, scissors and topology; cleared by [`draw::State::replay`].
    pub(super) plane_clobbered: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    pub(super) prelude: OnceLock<Option<Prelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pub(super) pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    pub(super) budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    pub(super) card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    pub(super) indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    pub(super) batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Reusable device-local intermediate buffer for same-buffer copies in
    /// [`HostList::place_copy`], avoiding per-copy committed VRAM churn.
    pub(super) place_between: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Reusable device-local bump buffer for 256-byte-aligned CBV copies of
    /// unaligned [`Step::Placed`] destinations (`(buffer, gpu_va, capacity, next_offset)`).
    pub(super) place_cbv: Mutex<Option<(ID3D12Resource, u64, u64, u64)>>,
    /// Lock-free fast-path indicator that this recording contains at least one
    /// [`Step::Placed`] buffer copy.
    pub(super) has_placed: std::sync::atomic::AtomicBool,
    /// Whether shaders or GPU writes may have run since the last global UAV
    /// barrier on this list (initialized to `true` on reset so cross-list
    /// writes without a barrier stay synchronized).
    pub(super) uav_dirty: std::sync::atomic::AtomicBool,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    pub(super) coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    pub(super) epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    pub(super) _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    pub(super) notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    pub(super) stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// With `VICTORY_GPU_BREADCRUMBS`: GPU-side `WriteBufferImmediate` markers
    /// and compact per-step log so a hung fence identifies the exact draw or
    /// dispatch even when DRED is unavailable (e.g. vkd3d-proton on Linux).
    #[cfg(feature = "diagnostics")]
    pub(super) breadcrumbs: Mutex<Breadcrumbs>,
}

/// Whether lightweight GPU `WriteBufferImmediate` breadcrumbs are active
/// (`VICTORY_GPU_BREADCRUMBS=1`, diagnostics builds only).
#[cfg(feature = "diagnostics")]
pub(crate) fn gpu_breadcrumbs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_BREADCRUMBS"))
}

/// Global persistently-mapped `READBACK` buffer holding per-list `(in, out)`
/// 32-bit breadcrumb counters, one 64-byte cache line per live list.
#[cfg(feature = "diagnostics")]
pub(super) struct BreadPool {
    pub(super) _buffer: ID3D12Resource,
    pub(super) gpu_va: u64,
    pub(super) cpu: usize,
    pub(super) next: AtomicU32,
    pub(super) free: Mutex<Vec<u32>>,
}

#[cfg(feature = "diagnostics")]
pub(super) const BREAD_SLOTS: u32 = 4096;
#[cfg(feature = "diagnostics")]
pub(super) const BREAD_STRIDE: u64 = 64;

#[cfg(feature = "diagnostics")]
pub(super) static BREAD_POOL: OnceLock<Option<BreadPool>> = OnceLock::new();

#[cfg(feature = "diagnostics")]
pub(super) fn bread_pool() -> Option<&'static BreadPool> {
    BREAD_POOL
        .get_or_init(|| {
            let device = &host()?.device;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(BREAD_SLOTS) * BREAD_STRIDE,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain readback buffer creation, permanent COPY_DEST state,
            // persistently mapped for process lifetime.
            let ok = unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .and_then(|()| {
                        let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                        b.Map(0, None, Some(&mut data))
                    })
            };
            if let Err(e) = ok {
                tracing::warn!(error = %e, "could not allocate GPU breadcrumb readback buffer");
                return None;
            }
            let buffer = buffer?;
            // SAFETY: buffer is live and mapped across BREAD_SLOTS * BREAD_STRIDE bytes.
            let gpu_va = unsafe {
                std::ptr::write_bytes(data.cast::<u8>(), 0, (u64::from(BREAD_SLOTS) * BREAD_STRIDE) as usize);
                buffer.GetGPUVirtualAddress()
            };
            tracing::info!(slots = BREAD_SLOTS, "GPU WriteBufferImmediate breadcrumbs enabled");
            Some(BreadPool {
                _buffer: buffer,
                gpu_va,
                cpu: data as usize,
                next: AtomicU32::new(0),
                free: Mutex::new(Vec::new()),
            })
        })
        .as_ref()
}

#[cfg(feature = "diagnostics")]
pub(super) struct BreadSlot {
    pub(super) slot: u32,
    pub(super) gpu_va: u64,
    pub(super) cpu: *mut u32,
}

// SAFETY: each slot is uniquely owned by one `HostList` behind its `Mutex`
// and points into the `'static` mapped `BREAD_POOL` buffer.
#[cfg(feature = "diagnostics")]
unsafe impl Send for BreadSlot {}

#[cfg(feature = "diagnostics")]
impl BreadSlot {
    pub(super) fn alloc() -> Option<Self> {
        let pool = bread_pool()?;
        let slot = pool
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .or_else(|| {
                let s = pool.next.fetch_add(1, Ordering::Relaxed);
                (s < BREAD_SLOTS).then_some(s)
            })?;
        let offset = u64::from(slot) * BREAD_STRIDE;
        let cpu = (pool.cpu + offset as usize) as *mut u32;
        // SAFETY: slot is uniquely owned and 64-byte aligned inside mapped buffer.
        unsafe {
            std::ptr::write_volatile(cpu, 0);
            std::ptr::write_volatile(cpu.add(1), 0);
        }
        Some(Self {
            slot,
            gpu_va: pool.gpu_va + offset,
            cpu,
        })
    }

    pub(super) fn zero(&self) {
        // SAFETY: uniquely owned 2-dword slot in mapped buffer.
        unsafe {
            std::ptr::write_volatile(self.cpu, 0);
            std::ptr::write_volatile(self.cpu.add(1), 0);
        }
    }

    pub(super) fn read(&self) -> (u32, u32) {
        // SAFETY: uniquely owned 2-dword slot in mapped buffer.
        unsafe { (std::ptr::read_volatile(self.cpu), std::ptr::read_volatile(self.cpu.add(1))) }
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for BreadSlot {
    fn drop(&mut self) {
        if let Some(pool) = BREAD_POOL.get().and_then(Option::as_ref) {
            pool.free.lock().unwrap_or_else(|e| e.into_inner()).push(self.slot);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) struct BreadStep {
    pub(super) kind: &'static str,
    pub(super) pipe: u16,
    pub(super) args: [u32; 3],
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(super) struct Breadcrumbs {
    pub(super) slot: Option<BreadSlot>,
    pub(super) names: Vec<String>,
    pub(super) steps: Vec<BreadStep>,
}

/// A list's prelude: an allocator and a closed list.
pub(super) type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
pub(super) fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(super) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) type Note = (String, Option<(u64, u64)>);

pub(super) type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
pub(super) struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    pub(super) depth: std::sync::Arc<crate::resource::HostTexture>,
    pub(super) twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    pub(super) needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    pub(super) behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    pub(super) writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    pub(super) late: bool,
}

/// Tracking for a host-written target/UAV texture that has placed format-alias
/// views (`crate::resource::ALIASES_OF`), so bindless `ResourceDescriptorHeap[]`
/// consumers see fresh texels after barriers and across command lists.
pub(super) struct AliasWrite {
    /// Held by `Arc` so flushing at list close never dereferences a released
    /// title `Resource` pointer.
    pub(super) source: std::sync::Arc<crate::resource::HostTexture>,
    /// The draw or dispatch currently being prepared writes this texture via UAV.
    pub(super) writing: bool,
    /// Written in this list since its placed format-alias views were last synced.
    pub(super) dirty: bool,
    /// Synced in this list via `alias_sync` (or single-alias `alias`) with no
    /// subsequent write.
    pub(super) synced: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(super) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(super) const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(super) const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
pub(super) const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
pub(super) struct PlanePass {
    pub(super) views: ID3D12DescriptorHeap,
    pub(super) cpu: usize,
    pub(super) gpu: u64,
    pub(super) step: u32,
    pub(super) next: AtomicU32,
    pub(super) made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
pub(super) type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

pub(super) fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target`: every shader of ours
/// is compiled here, as the indirect-argument clamp is (`crate::indirect`).
///
/// The system's compiler (`d3dcompiler_47`) is used where it can be trusted.
/// Wine's cannot: it rejects `InterlockedAdd`/`InterlockedOr` and `Load4` on a
/// `RWByteAddressBuffer` (E5005), and it compiles the rest without error but
/// leaves out the `[RootSignature]` (no `RTS0` part), so the root signature
/// made from those bytes fails. Where the system's compiler drops root
/// signatures ([`system_keeps_root_signatures`]), every shader goes to DXC
/// (`dxcompiler.dll` beside the executable, shader model 6.0), which also
/// keeps a pipeline's stages in one format. Elsewhere DXC is the fallback for
/// a shader the system's compiler refuses.
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    // SAFETY: both names are NUL-terminated literals of the caller's.
    let names = unsafe { (entry.to_string(), target.to_string()) };
    if !system_keeps_root_signatures()
        && let (Ok(entry), Ok(target)) = &names
    {
        match dxc_compile(source, entry, target) {
            Ok(bytes) => return Ok(bytes),
            Err(e) => tracing::warn!(
                error = %e, %entry, %target,
                "the system compiler drops root signatures and DXC failed (is dxcompiler.dll beside victory.exe?)"
            ),
        }
    }
    let e = match system_compile(source, entry, target) {
        Ok(bytes) => return Ok(bytes),
        Err(e) => e,
    };
    let (Ok(entry), Ok(target)) = names else {
        return Err(e);
    };
    match dxc_compile(source, &entry, &target) {
        Ok(bytes) => {
            tracing::info!(%entry, %target, "the system compiler refused a shader of ours; DXC compiled it");
            Ok(bytes)
        }
        Err(dxc) => {
            tracing::warn!(error = %dxc, "DXC could not compile it either (is dxcompiler.dll beside victory.exe?)");
            Err(e)
        }
    }
}

/// Whether the system's compiler keeps a shader's `[RootSignature]`: asked
/// once, by compiling a shader that names one and looking for its `RTS0`
/// part. Wine's `d3dcompiler_47` compiles it but leaves the part out.
pub(super) fn system_keeps_root_signatures() -> bool {
    static KEEPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEPS.get_or_init(|| {
        const PROBE: &str = "#define RS \"RootConstants(num32BitConstants = 1, b0)\"\n\
            cbuffer C : register(b0) { uint n; };\n\
            RWByteAddressBuffer o : register(u0);\n\
            [RootSignature(RS)] [numthreads(1, 1, 1)] void main() {}\n";
        let keeps = system_compile(PROBE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .is_ok_and(|bytes| dxbc_has_part(&bytes, b"RTS0"));
        if keeps {
            tracing::debug!("the system's shader compiler keeps root signatures");
        } else {
            tracing::info!("the system's shader compiler drops root signatures (Wine): our shaders are compiled with DXC");
        }
        keeps
    })
}

/// Whether the DXBC container `bytes` has a part of kind `fourcc`.
pub(super) fn dxbc_has_part(bytes: &[u8], fourcc: &[u8; 4]) -> bool {
    let word = |at: usize| bytes.get(at..at + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize);
    if !bytes.starts_with(b"DXBC") {
        return false;
    }
    // "DXBC", a 16-byte digest, a version, the size, then the part count and
    // each part's offset; a part starts with its kind.
    let Some(parts) = word(28) else { return false };
    (0..parts.min(64)).any(|i| {
        word(32 + 4 * i).is_some_and(|at| bytes.get(at..at + 4) == Some(&fourcc[..]))
    })
}

/// Compiles with the system's `d3dcompiler_47`; its messages go to the log.
pub(super) fn system_compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text).trim());
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

/// Compiles function `entry` of `source` with DXC from `dxcompiler.dll`, for
/// `target`'s stage at shader model 6.0 (`cs_5_1` becomes `cs_6_0`). The
/// root signature stays inside the shader as with the system's compiler.
/// Loaded once; `dxil.dll` beside it signs the result when present.
pub(super) fn dxc_compile(source: &str, entry: &str, target: &str) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Dxc::{
        CLSID_DxcCompiler, DXC_CP_UTF8, DxcBuffer, IDxcCompiler3, IDxcResult,
    };
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{GUID, HRESULT, Interface, PCWSTR};
    type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut std::ffi::c_void) -> HRESULT;
    static CREATE: std::sync::OnceLock<Option<Create>> = std::sync::OnceLock::new();
    let create = CREATE.get_or_init(|| {
        // SAFETY: a NUL-terminated literal; the module is never freed, so
        // the entry point stays valid for the process.
        unsafe {
            let module = LoadLibraryW(windows::core::w!("dxcompiler.dll")).ok()?;
            let entry = GetProcAddress(module, windows::core::s!("DxcCreateInstance"))?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(entry))
        }
    });
    let create = create.ok_or_else(|| windows::core::Error::new(windows::core::HRESULT(0x8007_007E_u32 as i32), "dxcompiler.dll not found"))?;
    let stage = target.split('_').next().unwrap_or(target);
    let profile = format!("{stage}_6_0");
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let owned = [wide("-T"), wide(&profile), wide("-E"), wide(entry), wide("-O3")];
    let arguments: Vec<PCWSTR> = owned.iter().map(|a| PCWSTR(a.as_ptr())).collect();
    // SAFETY: DXC's documented entry point with out pointers of ours; the
    // source and the arguments outlive the calls.
    unsafe {
        let mut raw = std::ptr::null_mut();
        create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw).ok()?;
        let compiler = IDxcCompiler3::from_raw(raw);
        let buffer = DxcBuffer { Ptr: source.as_ptr().cast(), Size: source.len(), Encoding: DXC_CP_UTF8.0 };
        let result: IDxcResult = compiler.Compile(&buffer, Some(&arguments), None)?;
        let status = result.GetStatus()?;
        if status.is_err() {
            if let Ok(errors) = result.GetErrorBuffer() {
                let text = std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize());
                tracing::warn!("DXC: {}", String::from_utf8_lossy(text).trim());
            }
            return Err(status.into());
        }
        let blob = result.GetResult()?;
        Ok(std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
    }
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    pub(super) fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    pub(super) fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
pub(super) fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    if of.DepthOrArraySize == 0 || of.MipLevels == 0 {
        return;
    }
    // Hoist invariant state out of the slice/mip loop.
    // SAFETY: an open list; pass objects live for process lifetime.
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
pub(super) fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies
    // (implicitly promotes `COMMON -> COPY_DEST` on first copy).
    unsafe {
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
pub(super) static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
pub(super) fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
pub(super) static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
pub(super) static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
pub(super) fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
pub(super) fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
pub(super) struct Counted {
    /// Not reset since it was made.
    pub(super) fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    pub(super) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    pub(super) fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping.
pub(super) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) chunks: Vec<(Chunk, u64)>,
    pub(super) current: usize,
    pub(super) used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

pub(super) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
pub(super) const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`]: 1 GiB covers 250+ thin lists in flight across
/// `landed_lag` without churning 4 MiB upload chunks on >32 GiB hosts.
pub(super) const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
pub(super) fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
pub(super) struct Spare<T> {
    pub(super) kept: Vec<(T, u64)>,
    pub(super) bytes: u64,
}

impl<T> Spare<T> {
    pub(super) const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    pub(super) fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    pub(super) fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
pub(super) static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
pub(super) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
pub(super) fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Drops spare scratch chunks kept idle when host memory is pressured.
pub(super) fn trim_spare_chunks() {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            Vec::new()
        } else {
            spare.bytes = 0;
            std::mem::take(&mut spare.kept)
        }
    };
    if !freed.is_empty() {
        let count = freed.len() as u64;
        let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
        ALIVE[1].fetch_sub(count, Ordering::Relaxed);
        ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
        ALIVE[3].fetch_sub(count, Ordering::Relaxed);
        ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
        drop(freed);
    }
    trim_shared_uploads();
    trim_spare_local_uavs_to(0);
    send::trim_spare();
}

/// Reusable GPU-completed `COMMON`-state device-local UAV scratch buffers
/// returned by `HostList::reset()` and `Deferred::drop()`, preventing idle
/// `HostList`s in `IDLE`/`BACKS` from pinning `pool::BUFFERS` VRAM while
/// avoiding `pool::BUFFERS`'s 500 ms `REST` cooldown on steady-state reuse.
const LOCAL_UAV_POOL_MOST: u64 = 128 << 20;
const LOCAL_UAV_POOL_PRESSURED: u64 = 32 << 20;
const LOCAL_UAV_MAX_BUCKET: u64 = 2 << 20;
static SPARE_LOCAL_UAVS: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());

/// Takes a pooled GPU-idle `COMMON`-state device-local UAV buffer of exact
/// `alloc = size.max(64 KiB).next_multiple_of(64 KiB)` bytes, or allocates
/// one via [`Host::uav_buffer_local`].
pub(super) fn take_local_uav(host: &Host, size: u64) -> Option<(ID3D12Resource, u64)> {
    let alloc = size.max(64 << 10).next_multiple_of(64 << 10);
    if alloc <= LOCAL_UAV_MAX_BUCKET
        && let Some(buf) = SPARE_LOCAL_UAVS.lock().unwrap_or_else(|e| e.into_inner()).take(alloc)
    {
        return Some((buf, alloc));
    }
    let buf = host.uav_buffer_local(alloc)?;
    Some((buf, alloc))
}

/// Returns a GPU-idle `COMMON`-state device-local UAV buffer to
/// [`SPARE_LOCAL_UAVS`] for immediate reuse by the next active `HostList`,
/// dropping overflow back to `pool::BUFFERS` outside the lock.
pub(super) fn give_local_uav(buf: ID3D12Resource, size: u64) {
    let alloc = size.max(64 << 10).next_multiple_of(64 << 10);
    if alloc > LOCAL_UAV_MAX_BUCKET || crate::residency::pressured() {
        drop(buf);
        return;
    }
    let limit = if keep_freed() {
        LOCAL_UAV_POOL_MOST
    } else {
        LOCAL_UAV_POOL_PRESSURED
    };
    let overflow = SPARE_LOCAL_UAVS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .give(buf, alloc, limit);
    drop(overflow);
}

/// Batch version of [`give_local_uav`] for `HostList::batch_args`, acquiring
/// the pool lock once and dropping overflow COM resources outside the lock.
pub(super) fn give_local_uavs(bufs: Vec<ID3D12Resource>, each_size: u64) {
    if bufs.is_empty() {
        return;
    }
    let alloc = each_size.max(64 << 10).next_multiple_of(64 << 10);
    if alloc > LOCAL_UAV_MAX_BUCKET || crate::residency::pressured() {
        drop(bufs);
        return;
    }
    let limit = if keep_freed() {
        LOCAL_UAV_POOL_MOST
    } else {
        LOCAL_UAV_POOL_PRESSURED
    };
    let mut overflow = Vec::new();
    {
        let mut pool = SPARE_LOCAL_UAVS.lock().unwrap_or_else(|e| e.into_inner());
        for buf in bufs {
            if let Some(back) = pool.give(buf, alloc, limit) {
                overflow.push(back);
            }
        }
    }
    drop(overflow);
}

/// Trims [`SPARE_LOCAL_UAVS`] down to at most `max_bytes`, releasing dropped
/// buffers back to `pool::BUFFERS` outside the lock so empty 16 MiB heaps
/// reclaim to D3D12/Vulkan under VRAM pressure.
pub(crate) fn trim_spare_local_uavs_to(max_bytes: u64) {
    let mut freed = Vec::new();
    {
        let mut pool = SPARE_LOCAL_UAVS.lock().unwrap_or_else(|e| e.into_inner());
        if max_bytes == 0 {
            if !pool.kept.is_empty() {
                pool.bytes = 0;
                freed = std::mem::take(&mut pool.kept);
            }
        } else {
            while pool.bytes > max_bytes {
                let Some(entry) = pool.kept.pop() else {
                    pool.bytes = 0;
                    break;
                };
                pool.bytes = pool.bytes.saturating_sub(entry.1);
                freed.push(entry);
            }
        }
    }
    drop(freed);
}

/// Power-of-two bucketed pool of reusable L0 shared upload buffers for
/// `HostList::upload` when `card_steps::stage() > 1`.
const SHARED_UPLOAD_MIN: u64 = 64 << 10;
const SHARED_UPLOAD_MAX: u64 = 16 << 20;
const SHARED_UPLOAD_POOL_LIMITED: u64 = 128 << 20;
const SHARED_UPLOAD_POOL_MOST: u64 = 256 << 20;
static SHARED_UPLOADS: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

pub(super) fn shared_upload_bucket(size: u64) -> Option<u64> {
    if size == 0 || size > SHARED_UPLOAD_MAX {
        return None;
    }
    Some(size.max(SHARED_UPLOAD_MIN).next_power_of_two())
}

pub(super) fn take_shared_upload(host: &Host, size: u64) -> Option<(Chunk, u64, bool)> {
    if let Some(bucket) = shared_upload_bucket(size) {
        if let Some(chunk) = SHARED_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((chunk, bucket, true));
        }
        let (buffer, data) = host.shared_buffer_local(bucket)?;
        name(&buffer, || format!("list upload pool {bucket:#x}"));
        return Some((Chunk { buffer, data: data as usize }, bucket, true));
    }
    let (buffer, data) = host.shared_buffer_local(size)?;
    name(&buffer, || format!("list upload {size:#x}"));
    Some((Chunk { buffer, data: data as usize }, size, false))
}

pub(super) fn give_shared_uploads(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let pressured = crate::residency::pressured();
    let limit = if crate::residency::limited_host_ram() {
        SHARED_UPLOAD_POOL_LIMITED
    } else {
        SHARED_UPLOAD_POOL_MOST
    };
    let mut freed = Vec::new();
    {
        let mut pool = SHARED_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            if pressured {
                freed.push(chunk);
            } else if let Some(back) = pool.give(chunk, size, limit) {
                freed.push(back);
            }
        }
    }
    drop(freed);
}

fn trim_shared_uploads() {
    let freed = {
        let mut pool = SHARED_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        if pool.kept.is_empty() {
            return;
        }
        pool.bytes = 0;
        std::mem::take(&mut pool.kept)
    };
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
pub(super) struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    pub(super) sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    pub(super) check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    pub(super) fetch: Prelude,
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    pub(super) differs: (ID3D12Resource, usize, u64),
    /// Device-local VRAM staging buffer written by `CARD_COMPARE` and copied
    /// to `differs` in one coalesced DMA transfer (eliminating scattered 4-byte
    /// PCIe writes from GPU workgroups).
    pub(super) differs_vram: ID3D12Resource,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    pub(super) fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    pub(super) taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    pub(super) out: u32,
    /// Pooled upload buffers holding indirect piece lists (`uint` or `uint2`)
    /// for batched `CARD_COMPARE` dispatches (`(buffer, mapping, byte_len)`).
    pub(super) piece_lists: Vec<(ID3D12Resource, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

pub(super) static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// 256 threads walk a 64 KiB piece side by side with two independent hash
/// accumulators (16 x uint4 per thread, coalesced across 8 warps), then combine
/// their partial hashes using SM 6.0 wave intrinsics (1 barrier on wave32 GPUs,
/// with an algebraically identical fallback for non-wave32 devices).
///
/// Mode bit 2 (`compare & 4`) selects indirect piece-list dispatch via `t1`:
/// when `(compare & 3) == 0`, `piece_list` holds `uint piece` at `first + id.x * 4`;
/// when `(compare & 3) != 0`, `piece_list` holds `uint2(piece, out_off_bytes)` at
/// `first + id.x * 8`, allowing all disjoint dirty/declared pieces of a buffer to
/// run in one GPU dispatch.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1), SRV(t1)"
cbuffer Span : register(b0) {
    uint first;    // contiguous: first piece; indirect (compare & 4): byte offset into piece_list
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // contiguous: first piece's byte offset in `differs`
    uint compare;  // bits 0..1: 0=store, 1=compare, 2=compare+store; bit 2 (4): indirect piece_list
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
ByteAddressBuffer piece_list : register(t1);
groupshared uint4 parts[256];
static const uint4 MUL = uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint mode = compare & 3u;
    uint piece;
    uint out_off;
    if ((compare & 4u) != 0u) {
        if (mode == 0u) {
            piece = piece_list.Load(first + id.x * 4u);
            out_off = 0u;
        } else {
            uint2 entry = piece_list.Load2(first + id.x * 8u);
            piece = entry.x;
            out_off = entry.y;
        }
    } else {
        piece = first + id.x;
        out_off = out_at + id.x * 4u;
    }
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h0 = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint4 h1 = uint4(0x27D4EB2Fu, 0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u) + thread;
    uint at = lo + thread * 16u;
    // Eight coalesced loads per iteration (32 KiB/iter across 256 threads)
    // feeding two independent accumulators to hide multiply/memory latency.
    [loop]
    for (; hi > 28672u && at < hi - 28672u; at += 32768u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 4096u);
        uint4 v2 = now.Load4(at + 8192u);
        uint4 v3 = now.Load4(at + 12288u);
        uint4 v4 = now.Load4(at + 16384u);
        uint4 v5 = now.Load4(at + 20480u);
        uint4 v6 = now.Load4(at + 24576u);
        uint4 v7 = now.Load4(at + 28672u);
        h0 = (h0 ^ v0) * MUL;
        h1 = (h1 ^ v1) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v2) * MUL;
        h1 = (h1 ^ v3) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v4) * MUL;
        h1 = (h1 ^ v5) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v6) * MUL;
        h1 = (h1 ^ v7) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
    }
    [loop]
    for (; at < hi; at += 4096u) {
        h0 = (h0 ^ now.Load4(at)) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
    }
    uint4 h = (h0 ^ h1) * MUL;
    h = h.yzwx ^ (h >> 15);
    if (WaveGetLaneCount() == 32u) {
        uint lane = WaveGetLaneIndex();
        uint warp = thread >> 5u;
        [unroll]
        for (uint s = 16u; s >= 1u; s >>= 1u) {
            uint4 other = WaveReadLaneAt(h, lane ^ s);
            if (lane < s) {
                h = (h ^ other) * MUL;
                h = h.yzwx ^ (h >> 15);
            }
        }
        if (lane == 0u) {
            parts[warp] = h;
        }
        GroupMemoryBarrierWithGroupSync();
        if (thread < 32u) {
            h = thread < 8u ? parts[thread] : uint4(0u, 0u, 0u, 0u);
            [unroll]
            for (uint s = 4u; s >= 1u; s >>= 1u) {
                uint4 other = WaveReadLaneAt(h, thread ^ s);
                if (thread < s) {
                    h = (h ^ other) * MUL;
                    h = h.yzwx ^ (h >> 15);
                }
            }
        }
    } else {
        parts[thread] = h;
        GroupMemoryBarrierWithGroupSync();
        uint base = thread & ~31u;
        uint lane = thread & 31u;
        [unroll]
        for (uint s = 16u; s >= 1u; s >>= 1u) {
            if (lane < s) {
                h = (h ^ parts[base + lane + s]) * MUL;
                h = h.yzwx ^ (h >> 15);
                parts[base + lane] = h;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (thread < 8u) {
            h = parts[thread * 32u];
            parts[thread] = h;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint s = 4u; s >= 1u; s >>= 1u) {
            if (thread < s) {
                h = (h ^ parts[thread + s]) * MUL;
                h = h.yzwx ^ (h >> 15);
                parts[thread] = h;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (thread != 0u) return;
    if (mode != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        bool changed = any(h != hashes.Load4(piece * 16u));
        differs.Store(out_off, (folded << 1u) | (changed ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on; skip writing back unchanged
        // hashes (>95% of pieces) to cut VRAM write traffic.
        if (mode == 2u && changed) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// Wave32-specialized [`CARD_COMPARE`] for fixed-32-lane GPUs (e.g. NVIDIA):
/// allocates only 128 B LDS (`parts[8]`) instead of 4 KiB (`parts[256]`) and
/// omits the non-wave32 fallback branch for higher CTA occupancy.
pub(super) const CARD_COMPARE_WAVE32: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1), SRV(t1)"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
ByteAddressBuffer now : register(t0);
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
ByteAddressBuffer piece_list : register(t1);
groupshared uint4 parts[8];
static const uint4 MUL = uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint mode = compare & 3u;
    uint piece;
    uint out_off;
    if ((compare & 4u) != 0u) {
        if (mode == 0u) {
            piece = piece_list.Load(first + id.x * 4u);
            out_off = 0u;
        } else {
            uint2 entry = piece_list.Load2(first + id.x * 8u);
            piece = entry.x;
            out_off = entry.y;
        }
    } else {
        piece = first + id.x;
        out_off = out_at + id.x * 4u;
    }
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h0 = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint4 h1 = uint4(0x27D4EB2Fu, 0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u) + thread;
    uint at = lo + thread * 16u;
    [loop]
    for (; hi > 28672u && at < hi - 28672u; at += 32768u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 4096u);
        uint4 v2 = now.Load4(at + 8192u);
        uint4 v3 = now.Load4(at + 12288u);
        uint4 v4 = now.Load4(at + 16384u);
        uint4 v5 = now.Load4(at + 20480u);
        uint4 v6 = now.Load4(at + 24576u);
        uint4 v7 = now.Load4(at + 28672u);
        h0 = (h0 ^ v0) * MUL;
        h1 = (h1 ^ v1) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v2) * MUL;
        h1 = (h1 ^ v3) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v4) * MUL;
        h1 = (h1 ^ v5) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
        h0 = (h0 ^ v6) * MUL;
        h1 = (h1 ^ v7) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
        h1 = h1.yzwx ^ (h1 >> 15);
    }
    [loop]
    for (; at < hi; at += 4096u) {
        h0 = (h0 ^ now.Load4(at)) * MUL;
        h0 = h0.yzwx ^ (h0 >> 15);
    }
    uint4 h = (h0 ^ h1) * MUL;
    h = h.yzwx ^ (h >> 15);
    uint lane = WaveGetLaneIndex();
    uint warp = thread >> 5u;
    [unroll]
    for (uint s = 16u; s >= 1u; s >>= 1u) {
        uint4 other = WaveReadLaneAt(h, lane ^ s);
        if (lane < s) {
            h = (h ^ other) * MUL;
            h = h.yzwx ^ (h >> 15);
        }
    }
    if (lane == 0u) {
        parts[warp] = h;
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread < 32u) {
        h = thread < 8u ? parts[thread] : uint4(0u, 0u, 0u, 0u);
        [unroll]
        for (uint s = 4u; s >= 1u; s >>= 1u) {
            uint4 other = WaveReadLaneAt(h, thread ^ s);
            if (thread < s) {
                h = (h ^ other) * MUL;
                h = h.yzwx ^ (h >> 15);
            }
        }
    }
    if (thread != 0u) return;
    if (mode != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        bool changed = any(h != hashes.Load4(piece * 16u));
        differs.Store(out_off, (folded << 1u) | (changed ? 1u : 0u));
        if (mode == 2u && changed) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    pub(super) const MUL: [u32; 4] = [0x0100_0193, 0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D];
    pub(super) const SEED0: [u32; 4] = [0x9E37_79B9, 0x85EB_CA6B, 0xC2B2_AE35, 0x27D4_EB2F];
    pub(super) const SEED1: [u32; 4] = [0x27D4_EB2F, 0x9E37_79B9, 0x85EB_CA6B, 0xC2B2_AE35];
    let step = |h: [u32; 4], v: [u32; 4]| -> [u32; 4] {
        let m: [u32; 4] = std::array::from_fn(|i| (h[i] ^ v[i]).wrapping_mul(MUL[i]));
        [m[1] ^ (m[0] >> 15), m[2] ^ (m[1] >> 15), m[3] ^ (m[2] >> 15), m[0] ^ (m[3] >> 15)]
    };
    let load4 = |off: usize| -> [u32; 4] {
        let mut v = [0u32; 4];
        for (i, w) in v.iter_mut().enumerate() {
            let p = off + i * 4;
            if p + 4 <= bytes.len() {
                *w = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            }
        }
        v
    };
    let hi = (bytes.len() + 15) & !15;
    let mut parts = [[0u32; 4]; 256];
    for (thread, part) in parts.iter_mut().enumerate() {
        let mut h0 = SEED0.map(|s| s.wrapping_add(thread as u32));
        let mut h1 = SEED1.map(|s| s.wrapping_add(thread as u32));
        let mut at = thread * 16;
        while hi > 28672 && at < hi - 28672 {
            h0 = step(h0, load4(at));
            h1 = step(h1, load4(at + 4096));
            h0 = step(h0, load4(at + 8192));
            h1 = step(h1, load4(at + 12288));
            h0 = step(h0, load4(at + 16384));
            h1 = step(h1, load4(at + 20480));
            h0 = step(h0, load4(at + 24576));
            h1 = step(h1, load4(at + 28672));
            at += 32768;
        }
        while at < hi {
            h0 = step(h0, load4(at));
            at += 4096;
        }
        *part = step(h0, h1);
    }
    let mut warps = [[0u32; 4]; 8];
    for (w, warp_out) in warps.iter_mut().enumerate() {
        let base = w * 32;
        let mut s = 16usize;
        while s >= 1 {
            for i in 0..s {
                parts[base + i] = step(parts[base + i], parts[base + i + s]);
            }
            s >>= 1;
        }
        *warp_out = parts[base];
    }
    let mut s = 4usize;
    while s >= 1 {
        for i in 0..s {
            warps[i] = step(warps[i], warps[i + s]);
        }
        s >>= 1;
    }
    let h = warps[0];
    let folded = h[0] ^ h[1].wrapping_mul(3) ^ h[2].wrapping_mul(5) ^ h[3].wrapping_mul(7);
    folded & 0x7FFF_FFFF
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
pub(super) unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    pub(super) const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Batched indirect pass of [`CARD_COMPARE`] over `pieces` entries stored in
/// `piece_list` (`t1`) starting at byte offset `list_off`: `4` bytes per entry
/// for `mode == 0` (re-hash) or `8` bytes per entry for `mode` in `1..=2`
/// (compare).
///
/// # Safety
/// The list is open with the compare's root signature, pipeline, buffers, and
/// `t1` (`piece_list`) bound, and all `pieces` entries lie inside `piece_list`.
pub(super) unsafe fn card_pass_list(
    list: &ID3D12GraphicsCommandList,
    list_off: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    mode: u32,
) {
    pub(super) const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let stride = if mode & 3 == 0 { 4u32 } else { 8u32 };
    let mut done = 0;
    while done < pieces {
        let n = (pieces - done).min(MOST);
        let constants = [list_off + done * stride, skew, size, n, 0, mode | 4];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS`; on by default, `0` to disable), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
pub(super) fn rehash_runs() -> bool {
    crate::config::get().card_rehash_runs
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
pub(super) static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
pub(super) fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
pub(super) struct CardRange {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    pub(super) at: u32,
    /// Whether the card compares it; else every piece is fetched.
    pub(super) compared: bool,
}

/// What a submission does for copies in the card's memory.
pub(super) struct CardPlan {
    pub(super) ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    pub(super) check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    pub(super) _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    pub(super) lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    pub(super) sent_as: u64,
    /// With [`send`]: the memory its sends come from.
    pub(super) sends: Option<send::Memory>,
    /// Upload buffers holding indirect piece lists for batched `CARD_COMPARE`
    /// dispatches (`sync` and/or `check`), returned to `CardWork::piece_lists` on `card_done`.
    pub(super) piece_lists: Vec<(ID3D12Resource, usize, u64)>,
}

/// One piece of submission-time work, in recorded order.
pub(super) enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
pub(super) struct Deferred {
    /// Destination, source, bytes.
    pub(super) copies: Vec<Step>,
    pub(super) uploads: Vec<ID3D12Resource>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    pub(super) plane_uploads: Vec<(Chunk, u64)>,
    /// Pooled L0 shared upload buffers returned to [`SHARED_UPLOADS`] on reset.
    pub(super) shared_uploads: Vec<(Chunk, u64)>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    pub(super) upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    pub(super) kept: Vec<windows::core::IUnknown>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    pub(super) bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    pub(super) refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    pub(super) gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    pub(super) filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    pub(super) textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    pub(super) backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    pub(super) back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    pub(super) texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    pub(super) budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    pub(super) indirect_readable: usize,
    /// Per-recording device-local indirect budget buffer (`(buf, alloc)`)
    /// returned to [`SPARE_LOCAL_UAVS`] when [`Deferred`] drops on reset/drop.
    pub(super) card_budget_buf: Option<(ID3D12Resource, u64)>,
    /// Per-recording `(uav_gen, synced_source_ptrs)` tracking sources already
    /// synchronized for indirect clamp at the current `uav_gen`.
    pub(super) uav_synced: (u64, Vec<usize>),
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    pub(super) fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    pub(super) fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_shared_uploads(std::mem::take(&mut self.shared_uploads));
        if let Some((buf, alloc)) = self.card_budget_buf.take() {
            give_local_uav(buf, alloc);
        }
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spare_local_uav_recycles_64k_buckets_and_trims() {
        let Some(host) = host() else { return };
        let Some((b1, alloc1)) = take_local_uav(host, 32 << 10) else { return };
        assert_eq!(alloc1, 64 << 10);
        let Some((b2, alloc2)) = take_local_uav(host, 64 << 10) else { return };
        assert_eq!(alloc2, 64 << 10);
        give_local_uav(b1, 32 << 10);
        give_local_uavs(vec![b2], 64 << 10);
        if let Some((reused, alloc3)) = take_local_uav(host, 256) {
            assert_eq!(alloc3, 64 << 10);
            give_local_uav(reused, alloc3);
        }
        trim_spare_local_uavs_to(0);
        // SAFETY: plain device-removed query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
