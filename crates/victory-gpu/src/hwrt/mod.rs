//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, VIctory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

mod api;
mod build;
#[cfg(test)]
#[allow(clippy::undocumented_unsafe_blocks)]
mod tests;
mod types;

pub use api::{build_batched2, build_single, copy_as, prebuild_info, rehydrate_batched2};
pub(crate) use api::{execute_op, let_go_idle, title_memory_freed, tlas_for_descriptor, tlas_gpu_va};
pub use types::{
    XboxBatchedBuildDesc2, XboxBuildDesc, XboxBuildInputs, XboxGeometryDesc, XboxPostbuildDesc,
    XboxPrebuildInfo,
};
pub(crate) use types::{HwRtOp, OwnedBuild, OwnedGeometry};
use types::*;

/// Whether hardware RT-core raytracing is requested (`VICTORY_HW_RT`, on by default; `0` disables).
pub fn requested() -> bool {
    victory_shader::emit::hw_rt()
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default; set `VICTORY_HW_RT_REFIT=0` to force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    crate::config::get().hw_rt_refit
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

/// Lock-free hardware RT snapshot `(active, blas_ops, tlas_ops, prep_us)` for
/// the performance overlay (monotonic cumulative counts/microseconds).
pub(crate) fn overlay_stats() -> (bool, u64, u64, u64) {
    let blas = STATS[0].load(Ordering::Relaxed) + STATS[1].load(Ordering::Relaxed);
    let tlas = STATS[2].load(Ordering::Relaxed);
    let prep_us = STATS[12].load(Ordering::Relaxed) + STATS[13].load(Ordering::Relaxed);
    (active(), blas, tlas, prep_us)
}

/// Live + idle-pooled DXR 1.1 acceleration-structure (BLAS + TLAS) VRAM bytes currently held.
pub(crate) fn vram_bytes() -> u64 {
    BVH_BYTES.load(Ordering::Relaxed) + BVH_POOL_BYTES.load(Ordering::Relaxed)
}

/// Idle pooled BLAS VRAM bytes currently ready for reuse.
pub(crate) fn bvh_pool_bytes() -> u64 {
    BVH_POOL_BYTES.load(Ordering::Relaxed)
}

/// Shared DXR scratch + TLAS instance + postbuild + stats VRAM bytes currently held.
pub(crate) fn scratch_bytes() -> u64 {
    SCRATCH_BYTES.load(Ordering::Relaxed)
}

/// Live cached decoded meshlet UPLOAD index-buffer bytes currently held.
pub(crate) fn decoded_ib_bytes() -> u64 {
    DECODED_IB_BYTES.load(Ordering::Relaxed)
}


// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// Require identical host IB VA so index topology cannot change under
        /// a DXR 1.1 `PERFORM_UPDATE` refit.
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> Vec<GeomKey> {
    geoms
        .iter()
        .map(|g| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer: tri.IndexBuffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

/// Zero-allocation parity check between a cached BLAS's [`GeomKey`] slice and
/// incoming DXR geometry descriptors (hot path for every per-frame BLAS refit).
fn geom_keys_match(keys: &[GeomKey], geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> bool {
    if keys.len() != geoms.len() {
        return false;
    }
    keys.iter().zip(geoms).all(|(k, g)| {
        if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            // SAFETY: `Type == TRIANGLES`.
            let tri = unsafe { &g.Anonymous.Triangles };
            matches!(
                *k,
                GeomKey::Triangles {
                    flags,
                    has_transform,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    index_buffer,
                } if flags == g.Flags.0
                    && has_transform == (tri.Transform3x4 != 0)
                    && index_format == tri.IndexFormat.0
                    && vertex_format == tri.VertexFormat.0
                    && index_count == tri.IndexCount
                    && vertex_count == tri.VertexCount
                    && index_buffer == tri.IndexBuffer
            )
        } else {
            // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
            let aabb = unsafe { &g.Anonymous.AABBs };
            matches!(
                *k,
                GeomKey::Aabbs { flags, count }
                    if flags == g.Flags.0 && count == aabb.AABBCount
            )
        }
    })
}

/// Monotonic instance-count bucket for caching TLAS `PrebuildInfo` sizing.
#[inline]
fn tlas_prebuild_bucket(n: u32) -> u32 {
    if n == 0 {
        0
    } else if n <= 256 {
        n.checked_next_multiple_of(64).unwrap_or(n)
    } else {
        n.checked_next_multiple_of(256).unwrap_or(n)
    }
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    #[cfg(feature = "diagnostics")]
    is_rehydrate: bool,
    was_update_req: bool,
    exact_console_size: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    #[cfg(feature = "diagnostics")]
    dest_va: u64,
    #[cfg(feature = "diagnostics")]
    is_rehydrate: bool,
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    /// Conservative console-memory footprint in bytes (`>= 256`). Equals the
    /// exact `ResultDataMaxSizeInBytes` returned by `prebuild_info` for fresh
    /// non-rehydrate builds (enabling safe overlap eviction on console BVH pool
    /// reuse), or `256` for rehydrated/copied BLASes whose console size may be
    /// smaller than NVIDIA's prebuild size.
    console_size: u64,
    /// Last millisecond (`crate::host::coarse_ms()`) this AS was built, refit,
    /// copied, or observed in a GPU TLAS remap pass.
    last_used_ms: AtomicU64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

/// Largest BLAS buffer pooled for reuse; larger BLASes remain dedicated.
const BLAS_POOL_MAX_ITEM: u64 = 16 << 20;
/// Minimum BLAS pool bucket size (matches D3D12 64 KiB default-heap alignment).
const BLAS_POOL_MIN_ITEM: u64 = 64 << 10;
/// Maximum idle VRAM retained in [`BLAS_POOL`] when VRAM is not pressured.
const BLAS_POOL_MAX_BYTES: u64 = 128 << 20;
/// Minimum submission lag before a dropped BLAS buffer may be overwritten or
/// released from [`BLAS_POOL`]. Titles like GTA 6 submit ~40 flights/frame and
/// live TLASes embed raw host BLAS GPU VAs without holding `Arc<HostAs>`, so
/// waiting at least ~3 frames of submissions prevents overwriting or freeing a
/// BLAS still referenced by a live TLAS before its next rebuild.
const BLAS_POOL_REUSE_LAG: u64 = 128;

fn blas_alloc_size(need: u64) -> u64 {
    if need <= BLAS_POOL_MAX_ITEM {
        need.max(BLAS_POOL_MIN_ITEM).next_power_of_two()
    } else {
        need
    }
}

fn blas_poolable(size: u64) -> bool {
    (BLAS_POOL_MIN_ITEM..=BLAS_POOL_MAX_ITEM).contains(&size) && size.is_power_of_two()
}

struct PooledBlas {
    ready_sub: u64,
    size: u64,
    buffer: ID3D12Resource,
    gpu_va: u64,
}

// SAFETY: D3D12 resources are free-threaded; accessed under `BLAS_POOL` mutex.
unsafe impl Send for PooledBlas {}

struct BlasPool {
    buckets: BTreeMap<u64, VecDeque<PooledBlas>>,
    bytes: u64,
    last_ready_sub: u64,
}

impl BlasPool {
    const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            bytes: 0,
            last_ready_sub: 0,
        }
    }

    fn take(&mut self, size: u64, finished: u64) -> Option<(ID3D12Resource, u64)> {
        let q = self.buckets.get_mut(&size)?;
        if q.front().is_some_and(|e| e.ready_sub <= finished) {
            let entry = q.pop_front()?;
            self.bytes = self.bytes.saturating_sub(entry.size);
            BVH_POOL_BYTES.fetch_sub(entry.size, Ordering::Relaxed);
            return Some((entry.buffer, entry.gpu_va));
        }
        None
    }

    fn give(&mut self, mut entry: PooledBlas, cap: u64) -> Vec<ID3D12Resource> {
        let mut evicted = Vec::new();
        // Clamp `ready_sub` monotonically so shrinking `queue::queued()` never
        // orders a newer entry ahead of an older one in any bucket queue.
        entry.ready_sub = entry.ready_sub.max(self.last_ready_sub);
        self.last_ready_sub = entry.ready_sub;
        let sz = entry.size;
        self.bytes = self.bytes.saturating_add(sz);
        BVH_POOL_BYTES.fetch_add(sz, Ordering::Relaxed);
        self.buckets.entry(sz).or_default().push_back(entry);
        while self.bytes > cap {
            let oldest_bucket = self
                .buckets
                .iter()
                .filter_map(|(&bsize, q)| q.front().map(|e| (e.ready_sub, bsize)))
                .min_by_key(|&(sub, _)| sub)
                .map(|(_, bsize)| bsize);
            let Some(bsize) = oldest_bucket else {
                break;
            };
            if let Some(q) = self.buckets.get_mut(&bsize)
                && let Some(old) = q.pop_front()
            {
                self.bytes = self.bytes.saturating_sub(old.size);
                BVH_POOL_BYTES.fetch_sub(old.size, Ordering::Relaxed);
                evicted.push(old.buffer);
            }
        }
        evicted
    }

    fn trim_ready(&mut self, finished: u64, target_bytes: u64) -> Vec<ID3D12Resource> {
        let mut dropped = Vec::new();
        if self.bytes <= target_bytes {
            return dropped;
        }
        for q in self.buckets.values_mut() {
            while self.bytes > target_bytes && q.front().is_some_and(|e| e.ready_sub <= finished) {
                if let Some(old) = q.pop_front() {
                    self.bytes = self.bytes.saturating_sub(old.size);
                    BVH_POOL_BYTES.fetch_sub(old.size, Ordering::Relaxed);
                    dropped.push(old.buffer);
                }
            }
        }
        dropped
    }
}

static BLAS_POOL: Mutex<BlasPool> = Mutex::new(BlasPool::new());

impl Drop for HostAs {
    fn drop(&mut self) {
        BVH_BYTES.fetch_sub(self.size, Ordering::Relaxed);
        if self.kind == AsKind::Blas && blas_poolable(self.size) {
            let (started, _) = crate::host::submissions();
            let lag = crate::host::bury_lag().max(BLAS_POOL_REUSE_LAG);
            let ready_sub = started
                .saturating_add(crate::queue::queued())
                .saturating_add(lag);
            let entry = PooledBlas {
                ready_sub,
                size: self.size,
                buffer: self.buffer.clone(),
                gpu_va: self.gpu_va,
            };
            let evicted = BLAS_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(entry, BLAS_POOL_MAX_BYTES);
            if !evicted.is_empty() {
                crate::host::retire_resources(evicted);
            }
            return;
        }
        // Defer GPU resource release past in-flight submissions.
        retire_resource(self.buffer.clone());
    }
}

/// Byte offset of the 16 KiB BLAS liveness bitset inside `pool.stats` / `pool.stats_rb`.
const USED_BITSET_OFFSET: u64 = 16;
/// 16 KiB = 131,072 table-slot bits (matches `REMAP_HLSL` `hit_slot < 131072u`).
const USED_BITSET_BYTES: u64 = 16 << 10;
const STATS_TOTAL_BYTES: u64 = (USED_BITSET_OFFSET + USED_BITSET_BYTES).next_multiple_of(256);

/// Number of versioned BLAS remap hash-table slots inside one persistent
/// `TableRing` upload buffer (`64` comfortably exceeds max in-flight relay
/// submissions so concurrent GPU flights never alias table memory).
const TABLE_RING_SLOTS: usize = 64;
/// Minimum entries per ring slot (`16,384 × 16 B = 256 KiB/slot`, `16 MiB` total
/// in host RAM, covering up to 12,288 live BLASes with zero ring resizes).
const TABLE_RING_MIN_CAP: u32 = 16_384;

struct RingState {
    last_version: u64,
    last_cap: u32,
    last_slot: usize,
    slot_done_sub: [u64; TABLE_RING_SLOTS],
}

impl Default for RingState {
    fn default() -> Self {
        Self {
            last_version: 0,
            last_cap: 0,
            last_slot: TABLE_RING_SLOTS - 1,
            slot_done_sub: [0; TABLE_RING_SLOTS],
        }
    }
}

/// Persistent versioned GPU upload ring holding up to [`TABLE_RING_SLOTS`]
/// `console_va -> host_va` BLAS remap hash tables. Unchanged `as_map_version`
/// TLAS builds reuse the already-resident ring slot with zero `plane_upload`
/// allocation and zero 128–256 KiB WC `memcpy`.
pub(super) struct TableRing {
    pub(super) buffer: ID3D12Resource,
    pub(super) gpu_va: u64,
    ptr: *mut [u64; 2],
    pub(super) slot_cap: u32,
    state: Mutex<RingState>,
}

// SAFETY: `ID3D12Resource` is free-threaded, `ptr` is persistently mapped for
// the lifetime of `buffer`, and CPU writes to ring slots are serialized under
// `HwRtManager::blas_table` -> `TableRing::state` and gated on GPU completion.
unsafe impl Send for TableRing {}
// SAFETY: as above.
unsafe impl Sync for TableRing {}

struct UsedSample {
    /// Set by the TLAS submit-time closure to `STARTED` once the command list
    /// is actually prepared for GPU execution (`0` while still unsubmitted).
    ready_at_sub: Arc<AtomicU64>,
    /// Exact `slot -> console_va` table active during that TLAS remap pass.
    vas: Arc<Mutex<Vec<u64>>>,
    words: usize,
    recorded_at_ms: u64,
}

struct ScratchPool {
    scratch: Option<(ID3D12Resource, u64)>,
    instances: Option<(ID3D12Resource, u64)>,
    table_ring: Option<Arc<TableRing>>,
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
    zero_buf: Option<ID3D12Resource>,
    pending_sample: Option<UsedSample>,
    /// Rolling window of recent GPU liveness active-BLAS counts so a 1-instance
    /// secondary TLAS doesn't hide the main scene's active BLAS count in logs.
    active_blas_recent: [usize; 8],
    active_blas_idx: usize,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Updated incrementally in O(1) on BLAS inserts/replacements and rebuilt in
/// full only on evictions or capacity changes, then published once per version
/// into [`TableRing`].
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    inserted: usize,
    entries: Vec<[u64; 2]>,
}

impl CachedBlasTable {
    fn rebuild_full(&mut self, map: &BTreeMap<u64, Arc<HostAs>>, cap: u32) {
        self.rebuild_from_pairs(
            map.iter()
                .filter(|&(&c_va, e)| e.kind == AsKind::Blas && c_va != 0)
                .map(|(&c_va, e)| (c_va, e.gpu_va)),
            cap,
        );
    }

    fn rebuild_from_pairs(&mut self, pairs: impl IntoIterator<Item = (u64, u64)>, cap: u32) {
        self.entries.resize(cap as usize, [0, 0]);
        self.entries.fill([0, 0]);
        self.inserted = 0;
        let mask = (cap - 1) as usize;
        let limit = (cap as usize * 3) / 4;
        for (c_va, gpu_va) in pairs {
            if c_va == 0 {
                continue;
            }
            if self.inserted >= limit {
                break;
            }
            let mut slot = (hash_u64(c_va) as usize) & mask;
            for _ in 0..64 {
                let k = self.entries[slot][0];
                if k == 0 {
                    self.entries[slot] = [c_va, gpu_va];
                    self.inserted += 1;
                    break;
                }
                if k == c_va {
                    self.entries[slot][1] = gpu_va;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        self.cap = cap;
    }

    /// Incrementally inserts or updates `(console_va, host_gpu_va)` entries
    /// without clearing or walking `as_map`. Returns `false` if load factor or
    /// the 64-probe limit would be exceeded (caller falls back to full rebuild).
    fn apply_incremental(&mut self, pending: &[(u64, u64)]) -> bool {
        if self.cap == 0 || self.entries.len() != self.cap as usize {
            return false;
        }
        let mask = (self.cap - 1) as usize;
        let limit = (self.cap as usize * 3) / 4;
        for &(c_va, gpu_va) in pending {
            if c_va == 0 {
                continue;
            }
            let mut slot = (hash_u64(c_va) as usize) & mask;
            let mut placed = false;
            for _ in 0..64 {
                let k = self.entries[slot][0];
                if k == c_va {
                    self.entries[slot][1] = gpu_va;
                    placed = true;
                    break;
                }
                if k == 0 {
                    if self.inserted >= limit {
                        return false;
                    }
                    self.entries[slot] = [c_va, gpu_va];
                    self.inserted += 1;
                    placed = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if !placed {
                return false;
            }
        }
        true
    }
}

/// Pending incremental mutations to [`CachedBlasTable`], updated strictly as a
/// leaf lock under `as_map` so `(as_map, table_delta, as_map_version)` stays
/// linearizable without reversing `blas_table -> ring.state -> as_map`.
#[derive(Default)]
pub(super) struct TableDelta {
    needs_full: bool,
    pending: Vec<(u64, u64)>,
}

impl TableDelta {
    #[inline]
    pub(super) fn note_insert(&mut self, console_va: u64, gpu_va: u64) {
        if self.needs_full || console_va == 0 {
            return;
        }
        if self.pending.len() >= 1024 {
            self.needs_full = true;
            self.pending.clear();
            return;
        }
        self.pending.push((console_va, gpu_va));
    }

    #[inline]
    pub(super) fn note_evict(&mut self) {
        self.needs_full = true;
        self.pending.clear();
    }

    #[inline]
    fn take(&mut self) -> (bool, Vec<(u64, u64)>) {
        let full = std::mem::replace(&mut self.needs_full, false);
        let pending = std::mem::take(&mut self.pending);
        (full, pending)
    }
}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
    bytes: u64,
    last_used_ms: AtomicU64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        DECODED_IB_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
        retire_resource(self.buffer.clone());
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    /// Whether Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`) are
    /// supported on `device`. When `true`, internal HWRT scratch/instance/stats
    /// buffers start in `COMMON` and never mix legacy state transitions with
    /// Enhanced `D3D12_BUFFER_BARRIER`s (`postbuild` stays legacy `UAV`).
    enhanced_barriers: bool,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<BTreeMap<u64, Arc<HostAs>>>,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    table_delta: Mutex<TableDelta>,
    /// Cached `(flags, bucket_num_descs) -> (ResultDataMaxSizeInBytes, ScratchDataSizeInBytes)`
    /// for TLAS builds, eliminating ~99.8% of per-TLAS `PrebuildInfo` COM calls.
    tlas_prebuild: Mutex<HashMap<(i32, u32), (u64, u64)>>,
    /// Cache of decoded Rockstar meshlet index buffers (`(ib_va, icount, vcount, flip)` -> UPLOAD buffer).
    /// Only used for dynamic/updatable (`ALLOW_UPDATE`) BLASes and swept when idle.
    decoded_ibs: RwLock<HashMap<(u64, u32, u32, bool), Arc<DecodedIb>>>,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static BVH_BYTES: AtomicU64 = AtomicU64::new(0);
static BVH_POOL_BYTES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_BYTES: AtomicU64 = AtomicU64::new(0);
static DECODED_IB_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVENESS_SAMPLES: AtomicU64 = AtomicU64::new(0);
/// Eviction breakdown: `[0: console_overlap, 1: unmapped_sweep, 2: idle_lru]`.
static EVICT_KINDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us, 14: table_ring_hits, 15: table_ring_uploads

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_6_0"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };

        let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: plain CheckFeatureSupport query for OPTIONS12.
        let enhanced_barriers = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut opts12).cast(),
                size_of_val(&opts12) as u32,
            )
        }
        .is_ok()
            && opts12.EnhancedBarriersSupported.as_bool();
        let buf_init_state = if enhanced_barriers {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        // Keep `postbuild` in legacy `UNORDERED_ACCESS` (never mixed with
        // Enhanced Barriers): `vkd3d-proton` lowers `EmitPostbuildInfo`
        // (`CURRENT_SIZE`) via internal header read + query-pool copy.
        let postbuild = create_default_buffer(
            device,
            65536,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            STATS_TOTAL_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            buf_init_state,
        )?;
        SCRATCH_BYTES.fetch_add(65536 + STATS_TOTAL_BYTES, Ordering::Relaxed);
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: STATS_TOTAL_BYTES,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };
        let zero_buf = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain zeroed UPLOAD buffer for clearing the 16 KiB BLAS liveness bitset.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: USED_BITSET_BYTES,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(buf) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid upload buffer mapping of `USED_BITSET_BYTES`.
                if unsafe { buf.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    // SAFETY: `ptr` is mapped for `USED_BITSET_BYTES` writable bytes.
                    unsafe {
                        std::ptr::write_bytes(ptr.cast::<u8>(), 0, USED_BITSET_BYTES as usize);
                        buf.Unmap(0, None);
                    }
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            enhanced_barriers,
            remap_root,
            remap_pso,
            empty_tlas,
            as_map: RwLock::new(BTreeMap::new()),
            as_map_version: AtomicU64::new(1),
            blas_table: Mutex::new(CachedBlasTable::default()),
            table_delta: Mutex::new(TableDelta {
                needs_full: true,
                pending: Vec::new(),
            }),
            tlas_prebuild: Mutex::new(HashMap::new()),
            decoded_ibs: RwLock::new(HashMap::new()),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                scratch: None,
                instances: None,
                table_ring: None,
                postbuild,
                stats,
                stats_rb,
                zero_buf,
                pending_sample: None,
                active_blas_recent: [0; 8],
                active_blas_idx: 0,
            }),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        BVH_BYTES.fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            console_size: 256,
            last_used_ms: AtomicU64::new(crate::host::coarse_ms()),
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
        }))
    }

    #[inline]
    fn scratch_init_state(&self) -> D3D12_RESOURCE_STATES {
        if self.enhanced_barriers {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        }
    }

    #[inline]
    pub(super) fn enhanced_list7(&self, list: &HostList) -> Option<ID3D12GraphicsCommandList7> {
        if self.enhanced_barriers {
            list.enhanced_list7()
        } else {
            None
        }
    }

    fn ensure_scratch(&self, list: &HostList, bytes: u64) -> Option<ID3D12Resource> {
        let need = bytes.max(256).next_multiple_of(65536);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ref buf, cap)) = pool.scratch
            && cap >= need
        {
            list.keep(buf);
            return Some(buf.clone());
        }
        let alloc = need.next_power_of_two().max(4 << 20);
        let buf = create_default_buffer(
            &self.device,
            alloc,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            self.scratch_init_state(),
        )
        .ok()?;
        SCRATCH_BYTES.fetch_add(alloc, Ordering::Relaxed);
        if let Some((old, old_cap)) = pool.scratch.replace((buf.clone(), alloc)) {
            SCRATCH_BYTES.fetch_sub(old_cap, Ordering::Relaxed);
            retire_resource(old);
        }
        list.keep(&buf);
        Some(buf)
    }

    fn ensure_instances(&self, list: &HostList, bytes: u64) -> Option<ID3D12Resource> {
        let need = bytes.max(256).next_multiple_of(4096);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ref buf, cap)) = pool.instances
            && cap >= need
        {
            list.keep(buf);
            return Some(buf.clone());
        }
        let alloc = need.next_power_of_two().max(256 << 10);
        let buf = create_default_buffer(
            &self.device,
            alloc,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            self.scratch_init_state(),
        )
        .ok()?;
        SCRATCH_BYTES.fetch_add(alloc, Ordering::Relaxed);
        if let Some((old, old_cap)) = pool.instances.replace((buf.clone(), alloc)) {
            SCRATCH_BYTES.fetch_sub(old_cap, Ordering::Relaxed);
            retire_resource(old);
        }
        list.keep(&buf);
        Some(buf)
    }

    /// Ensures the persistent [`TableRing`] upload buffer has at least
    /// `need_cap` entries per slot (`>= TABLE_RING_MIN_CAP`) and keeps it alive
    /// on `list`.
    fn ensure_table_ring(&self, list: &HostList, need_cap: u32) -> Option<Arc<TableRing>> {
        let want_cap = need_cap.max(TABLE_RING_MIN_CAP).next_power_of_two().min(1 << 20);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref ring) = pool.table_ring
            && ring.slot_cap >= want_cap
        {
            list.keep(&ring.buffer);
            return Some(ring.clone());
        }
        let total_bytes = u64::from(want_cap) * 16 * (TABLE_RING_SLOTS as u64);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + persistent map for
        // the versioned BLAS remap table ring (lives in system RAM under
        // `no_upload_hvv` with zero local VRAM cost).
        let made = unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total_bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut res,
            )
        };
        let buffer = made.ok().and(res)?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistent CPU mapping of `total_bytes` write-combined upload memory.
        let gpu_va = unsafe {
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            if ptr.is_null() {
                return None;
            }
            buffer.GetGPUVirtualAddress()
        };
        let ring = Arc::new(TableRing {
            buffer,
            gpu_va,
            ptr: ptr.cast::<[u64; 2]>(),
            slot_cap: want_cap,
            state: Mutex::new(RingState::default()),
        });
        if let Some(old) = pool.table_ring.replace(ring.clone()) {
            crate::host::retire(old);
        }
        list.keep(&ring.buffer);
        Some(ring)
    }

    /// Allocates or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy
    /// (`Arc::strong_count > 1`).
    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        console_size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        let console_size = console_size.max(256).next_multiple_of(256);
        let now_ms = crate::host::coarse_ms();
        if !force_new {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Arc::strong_count(existing) == 1
            {
                existing.last_used_ms.store(now_ms, Ordering::Relaxed);
                return Some(existing.clone());
            }
        }
        // Round TLAS and poolable BLAS capacities up to power-of-two buckets so
        // fluctuations and reclaimed BLAS slots reuse existing VRAM buffers
        // instead of churning thousands of committed D3D12 DEFAULT allocations.
        let alloc_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4096)
        } else {
            blas_alloc_size(need)
        };
        let pooled = if kind == AsKind::Blas && blas_poolable(alloc_size) {
            let finished = crate::host::submissions().1;
            BLAS_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(alloc_size, finished)
        } else {
            None
        };
        let (buffer, gpu_va) = match pooled {
            Some(reused) => reused,
            None => {
                let buffer = create_default_buffer(
                    &self.device,
                    alloc_size,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                )
                .ok()?;
                // SAFETY: live resource.
                let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, gpu_va)
            }
        };
        BVH_BYTES.fetch_add(alloc_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            console_size,
            last_used_ms: AtomicU64::new(now_ms),
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
        });
        // Replace only exact `console_va` matches: console BLAS footprints can be
        // smaller than NVIDIA's `ResultDataMaxSizeInBytes`, so range-overlap
        // eviction would falsely evict live neighboring BLASes referenced by
        // active TLASes (causing `remap_missed` and GPU page-fault / Xid 109 hangs).
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let old = map.insert(console_va, entry.clone());
            if kind == AsKind::Blas {
                self.table_delta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .note_insert(console_va, entry.gpu_va);
                self.as_map_version.fetch_add(1, Ordering::Release);
            } else if old.as_ref().is_some_and(|o| o.kind == AsKind::Blas) {
                self.table_delta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .note_evict();
                self.as_map_version.fetch_add(1, Ordering::Release);
            }
            old
        };
        drop(replaced);
        if kind == AsKind::Tlas {
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    /// Cached monotonic TLAS prebuild sizing (`(result_bytes, scratch_bytes)`).
    /// Queries D3D12 only on bucket miss instead of every per-frame TLAS build.
    pub(super) fn tlas_prebuild_info(
        &self,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
        num_descs: u32,
    ) -> (u64, u64) {
        let bucket = tlas_prebuild_bucket(num_descs);
        let key = (flags.0, bucket);
        {
            let cache = self.tlas_prebuild.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&sizes) = cache.get(&key) {
                return sizes;
            }
        }
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: bucket,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer (`InstanceDescs` is ignored by prebuild query).
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        }
        let sizes = (info.ResultDataMaxSizeInBytes, info.ScratchDataSizeInBytes);
        let mut cache = self.tlas_prebuild.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 1024 {
            cache.clear();
        }
        cache.insert(key, sizes);
        sizes
    }

    /// Chooses a power-of-two TLAS BLAS-remap hash table capacity with
    /// hysteresis so steady-state `approx_blas` fluctuations around a power-of-2
    /// boundary don't trigger redundant table rebuilds or double upload sizes.
    pub(super) fn tlas_table_cap(&self, approx_blas: usize) -> u32 {
        let cached_cap = self.blas_table.lock().unwrap_or_else(|e| e.into_inner()).cap;
        tlas_table_cap_for(approx_blas, cached_cap)
    }

    /// Publishes the current `console_blas_va -> host_blas_va` linear-probing
    /// hash table into `ring` at submit time and returns `(slot_byte_offset, table_mask)`.
    ///
    /// Fast path (~85–95% of TLAS builds): when `as_map_version` is unchanged
    /// since the last publication into `ring`, pins the active ring slot until
    /// this submission completes and returns immediately with zero hash rebuild
    /// and zero 128–256 KiB WC `memcpy`.
    ///
    /// Slow path: applies incremental O(k) BLAS inserts/updates via `table_delta`
    /// without clearing or walking `as_map`, falling back to a full rebuild only
    /// on evictions, capacity changes, or probe/load-factor overflow.
    ///
    /// When `capture_vas` is `Some`, also records the exact `slot -> console_va`
    /// snapshot for the GPU liveness bitset reader.
    fn publish_blas_table(
        &self,
        ring: &TableRing,
        capture_vas: Option<&Mutex<Vec<u64>>>,
    ) -> (u32, u32) {
        let ver_fast = self.as_map_version.load(Ordering::Acquire);
        let (started, finished) = crate::host::submissions();
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        let mut rstate = ring.state.lock().unwrap_or_else(|e| e.into_inner());

        if rstate.last_version == ver_fast
            && rstate.last_cap > 0
            && cached.version == ver_fast
            && cached.cap == rstate.last_cap
            && cached.entries.len() == rstate.last_cap as usize
        {
            let slot = rstate.last_slot;
            rstate.slot_done_sub[slot] = rstate.slot_done_sub[slot].max(started);
            STATS[14].fetch_add(1, Ordering::Relaxed);
            if let Some(out) = capture_vas {
                let limit = (rstate.last_cap as usize).min((USED_BITSET_BYTES as usize) * 8);
                let vas: Vec<u64> = cached.entries[..limit].iter().map(|e| e[0]).collect();
                *out.lock().unwrap_or_else(|e| e.into_inner()) = vas;
            }
            let byte_off = (slot as u32) * ring.slot_cap * 16;
            return (byte_off, rstate.last_cap - 1);
        }

        // Hold `as_map.read()` while sampling `(ver, table_delta)` so the
        // incremental patch or full rebuild is strictly linearized with writers.
        let (ver, cap) = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let ver = self.as_map_version.load(Ordering::Acquire);
            let cap = tlas_table_cap_for(map.len(), cached.cap).min(ring.slot_cap);
            if cached.version != ver || cached.cap != cap || cached.entries.len() != cap as usize {
                let (needs_full, pending) = self
                    .table_delta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                let incremental_ok = !needs_full
                    && cached.version != 0
                    && cached.cap == cap
                    && cached.entries.len() == cap as usize
                    && cached.apply_incremental(&pending);
                if !incremental_ok {
                    cached.rebuild_full(&map, cap);
                }
                cached.version = ver;
            }
            (ver, cap)
        };

        // Select the next GPU-completed ring slot (strictly disjoint from any
        // in-flight submission still reading an older version from `ring`).
        let mut chosen = None;
        for step in 1..=TABLE_RING_SLOTS {
            let s = (rstate.last_slot + step) % TABLE_RING_SLOTS;
            if rstate.slot_done_sub[s] <= finished {
                chosen = Some(s);
                break;
            }
        }
        let slot = chosen.unwrap_or_else(|| {
            static RING_FULL_WARN: AtomicU64 = AtomicU64::new(0);
            if RING_FULL_WARN.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    started,
                    finished,
                    "hwrt: all {TABLE_RING_SLOTS} BLAS table ring slots still in flight; reusing oldest"
                );
            }
            (0..TABLE_RING_SLOTS)
                .min_by_key(|&s| rstate.slot_done_sub[s])
                .unwrap_or(0)
        });

        let dst_elem = slot * (ring.slot_cap as usize);
        // SAFETY: `ring.ptr` is persistently mapped for `TABLE_RING_SLOTS * ring.slot_cap`
        // `[u64; 2]` entries, `cap <= ring.slot_cap`, and `rstate` serializes writes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                cached.entries.as_ptr(),
                ring.ptr.add(dst_elem),
                cap as usize,
            );
        }
        rstate.last_slot = slot;
        rstate.last_version = ver;
        rstate.last_cap = cap;
        rstate.slot_done_sub[slot] = started;
        STATS[15].fetch_add(1, Ordering::Relaxed);

        if let Some(out) = capture_vas {
            let limit = (cap as usize).min((USED_BITSET_BYTES as usize) * 8);
            let vas: Vec<u64> = cached.entries[..limit].iter().map(|e| e[0]).collect();
            *out.lock().unwrap_or_else(|e| e.into_inner()) = vas;
        }
        let byte_off = (slot as u32) * ring.slot_cap * 16;
        (byte_off, cap - 1)
    }

    /// Harvests a completed GPU BLAS-liveness bitset readback (if ready) and
    /// stamps `last_used_ms` on every BLAS observed in that TLAS remap pass.
    fn harvest_used_sample(&self) {
        let finished = crate::host::submissions().1;
        let now_ms = crate::host::coarse_ms();
        let ready: Option<(Vec<u64>, Vec<u32>)> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let Some(sample) = pool.pending_sample.as_ref() else {
                return;
            };
            let ready_sub = sample.ready_at_sub.load(Ordering::Acquire);
            if ready_sub == 0 {
                // Discard abandoned unsubmitted command lists after 5 seconds.
                if now_ms.saturating_sub(sample.recorded_at_ms) >= 5_000 {
                    pool.pending_sample = None;
                }
                return;
            }
            if finished < ready_sub {
                return;
            }
            let sample = pool.pending_sample.take().unwrap();
            let Some((_, ptr)) = pool.stats_rb else {
                return;
            };
            let words = sample.words.min((USED_BITSET_BYTES as usize) / 4);
            // SAFETY: `stats_rb` is persistently mapped for `STATS_TOTAL_BYTES`
            // and the GPU submission copying `[16..16+words*4]` has finished.
            let bits = unsafe { std::slice::from_raw_parts(ptr.add(4), words) }.to_vec();
            let vas = std::mem::take(&mut *sample.vas.lock().unwrap_or_else(|e| e.into_inner()));
            Some((vas, bits))
        };
        let Some((vas, bits)) = ready else {
            return;
        };
        if vas.is_empty() {
            return;
        }
        let mut active = 0usize;
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            for (w_idx, &word) in bits.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let slot = (w_idx << 5) | b;
                    if let Some(&va) = vas.get(slot)
                        && va != 0
                        && let Some(entry) = map.get(&va)
                    {
                        entry.last_used_ms.store(now_ms, Ordering::Relaxed);
                        active += 1;
                    }
                }
            }
        }
        LIVENESS_SAMPLES.fetch_add(1, Ordering::Relaxed);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let idx = pool.active_blas_idx;
        pool.active_blas_recent[idx] = active;
        pool.active_blas_idx = (idx + 1) % pool.active_blas_recent.len();
    }

    /// Once-per-second idle sweep called from `victory-sweep`:
    /// 1. Harvests any completed GPU BLAS liveness sample.
    /// 2. Evicts idle/excess dynamic `decoded_ibs` UPLOAD buffers and caps `validated_ibs`.
    /// 3. Evicts BLASes whose console memory is no longer mapped (`shown_bytes == None` & `!title_readable`).
    /// 4. Under heavy VRAM pressure (>= 85%) or past 1.5 GiB BVH, LRU-evicts BLASes not observed in any TLAS for >= 5 min (when all live TLASes are actively rebuilt).
    pub(super) fn let_go_idle(&self) {
        self.harvest_used_sample();
        let now_ms = crate::host::coarse_ms();

        // 1. Bound & sweep cached dynamic meshlet UPLOAD IBs.
        const IB_IDLE_MS: u64 = 60_000;
        const IB_MAX_ENTRIES: usize = 4096;
        const IB_MAX_BYTES: u64 = 32 << 20;
        let dropped_ibs: Vec<Arc<DecodedIb>> = {
            let mut dropped = Vec::new();
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            let mut live_bytes = 0u64;
            let mut survivors: Vec<((u64, u32, u32, bool), u64, u64)> = Vec::new();
            let keys: Vec<_> = cache.keys().copied().collect();
            for k in keys {
                let Some(entry) = cache.get(&k) else { continue };
                let last = entry.last_used_ms.load(Ordering::Relaxed);
                if Arc::strong_count(entry) == 1 && now_ms.saturating_sub(last) >= IB_IDLE_MS {
                    if let Some(old) = cache.remove(&k) {
                        dropped.push(old);
                    }
                } else {
                    live_bytes = live_bytes.saturating_add(entry.bytes);
                    if Arc::strong_count(entry) == 1 {
                        survivors.push((k, last, entry.bytes));
                    }
                }
            }
            if cache.len() > IB_MAX_ENTRIES || live_bytes > IB_MAX_BYTES {
                survivors.sort_unstable_by_key(|&(_, last, _)| last);
                for (k, _, bytes) in survivors {
                    if cache.len() <= IB_MAX_ENTRIES && live_bytes <= IB_MAX_BYTES {
                        break;
                    }
                    if let Some(old) = cache.remove(&k) {
                        live_bytes = live_bytes.saturating_sub(bytes);
                        dropped.push(old);
                    }
                }
            }
            dropped
        };
        drop(dropped_ibs);

        // 2. Cap `validated_ibs` HashMap so it never grows unbounded over hours.
        const MAX_VALIDATED_IBS: usize = 8192;
        {
            let needs_clear = self
                .validated_ibs
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .len()
                > MAX_VALIDATED_IBS;
            if needs_clear {
                self.validated_ibs
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
        }

        // 3. Sweep BLASes whose console memory is unmapped (outside `as_map` lock).
        const UNMAPPED_CHECK_LIMIT: usize = 512;
        const UNMAPPED_IDLE_MS: u64 = 5_000;
        static UNMAPPED_CURSOR: AtomicU64 = AtomicU64::new(0);
        let mut candidates: Vec<u64> = Vec::new();
        let mut next_cursor = 0u64;
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let from = UNMAPPED_CURSOR.load(Ordering::Relaxed);
            let mut last_va = 0u64;
            for (&va, entry) in map.range(from..) {
                if candidates.len() >= UNMAPPED_CHECK_LIMIT {
                    break;
                }
                last_va = va;
                if entry.kind == AsKind::Blas
                    && Arc::strong_count(entry) == 1
                    && now_ms.saturating_sub(entry.last_used_ms.load(Ordering::Relaxed)) >= UNMAPPED_IDLE_MS
                {
                    candidates.push(va);
                }
            }
            if candidates.len() >= UNMAPPED_CHECK_LIMIT {
                next_cursor = last_va.saturating_add(1);
            }
        }
        UNMAPPED_CURSOR.store(next_cursor, Ordering::Relaxed);
        let mut unmapped_vas: Vec<u64> = Vec::new();
        for va in candidates {
            if crate::views::shown_bytes(va as usize, 256).is_some_and(|b| b > 0) {
                continue;
            }
            if !title_readable(va, 256) {
                unmapped_vas.push(va);
            }
        }
        let mut evicted: Vec<Arc<HostAs>> = Vec::new();
        if !unmapped_vas.is_empty() {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            for va in unmapped_vas {
                let ok = map.get(&va).is_some_and(|e| {
                    e.kind == AsKind::Blas
                        && Arc::strong_count(e) == 1
                        && now_ms.saturating_sub(e.last_used_ms.load(Ordering::Relaxed)) >= UNMAPPED_IDLE_MS
                });
                if ok && let Some(old) = map.remove(&va) {
                    evicted.push(old);
                }
            }
            if !evicted.is_empty() {
                self.table_delta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .note_evict();
                self.as_map_version.fetch_add(1, Ordering::Release);
            }
        }
        let unmapped_n = evicted.len() as u64;
        drop(evicted);
        if unmapped_n > 0 {
            STATS[5].fetch_add(unmapped_n, Ordering::Relaxed);
            EVICT_KINDS[1].fetch_add(unmapped_n, Ordering::Relaxed);
        }

        // 4. Trim idle pooled BLAS buffers under heavy VRAM pressure (>= 85%),
        //    and only LRU-evict mapped BLASes that exceed generous headroom
        //    (1 GiB pressured / 1.5 GiB normal) AND have not been observed in
        //    any TLAS for >= 5 minutes while every live TLAS is actively
        //    rebuilt within that window (preventing dangling BLAS GPU VAs
        //    inside long-lived TLASes and `remap_missed` RT dropouts).
        let pressured = crate::host::host()
            .and_then(|h| h.video_memory())
            .is_some_and(|[budget, used, ..]| {
                budget > 0 && u128::from(used) * 100 >= u128::from(budget) * 85
            });
        if pressured {
            let finished = crate::host::submissions().1;
            let trimmed = BLAS_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .trim_ready(finished, 32 << 20);
            if !trimmed.is_empty() {
                crate::host::retire_resources(trimmed);
            }
        }
        if LIVENESS_SAMPLES.load(Ordering::Relaxed) < 16 {
            return;
        }
        let target_bvh: u64 = if pressured { 1024 << 20 } else { 1536 << 20 };
        let cur_bvh = BVH_BYTES.load(Ordering::Relaxed);
        if cur_bvh <= target_bvh {
            return;
        }
        const BLAS_IDLE_MS: u64 = 300_000;
        let mut to_reclaim = cur_bvh - target_bvh;
        let mut lru_evicted: Vec<Arc<HostAs>> = Vec::new();
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let oldest_tlas_age = map
                .values()
                .filter(|e| e.kind == AsKind::Tlas)
                .map(|e| now_ms.saturating_sub(e.last_used_ms.load(Ordering::Relaxed)))
                .max()
                .unwrap_or(0);
            if oldest_tlas_age >= BLAS_IDLE_MS {
                return;
            }
            let mut cold: Vec<(u64, u64, u64)> = map
                .iter()
                .filter_map(|(&va, e)| {
                    if e.kind != AsKind::Blas || Arc::strong_count(e) != 1 {
                        return None;
                    }
                    let last = e.last_used_ms.load(Ordering::Relaxed);
                    (now_ms.saturating_sub(last) >= BLAS_IDLE_MS).then_some((last, va, e.size))
                })
                .collect();
            cold.sort_unstable_by_key(|&(last, ..)| last);
            for (_, va, sz) in cold {
                if to_reclaim == 0 {
                    break;
                }
                if let Some(old) = map.remove(&va) {
                    to_reclaim = to_reclaim.saturating_sub(sz);
                    lru_evicted.push(old);
                }
            }
            if !lru_evicted.is_empty() {
                self.table_delta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .note_evict();
                self.as_map_version.fetch_add(1, Ordering::Release);
            }
        }
        let idle_n = lru_evicted.len() as u64;
        drop(lru_evicted);
        if idle_n > 0 {
            STATS[5].fetch_add(idle_n, Ordering::Relaxed);
            EVICT_KINDS[2].fetch_add(idle_n, Ordering::Relaxed);
        }
    }
}

static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();

fn existing_manager() -> Option<&'static HwRtManager> {
    MGR.get().and_then(Option::as_ref)
}

fn manager() -> Option<&'static HwRtManager> {
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

