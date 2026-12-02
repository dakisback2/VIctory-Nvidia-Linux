//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    fp: Arc<StagingFootprints>,
    layout: Arc<victory_formats::texture::Layout>,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Whether the staging buffer has ever been populated by [`Staging::detile`].
    /// False when a table-sampled [`Staging`] is seeded from `copy.holds` (the
    /// GPU texture already holds those bytes, so `upload_from` skips recording
    /// a duplicate copy). Any path that records a copy from `self.buffer` calls
    /// [`Staging::require_fill`] first so an unfilled buffer is never copied.
    buffer_filled: std::sync::atomic::AtomicBool,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// The last frame in which the full texture hash was verified (`u64::MAX`:
    /// never yet). Deduplicates blind-write hash checks across multiple
    /// submissions within the same frame without delaying frame-level detection.
    hashed_frame: u64,
}

impl Default for Last {
    fn default() -> Self {
        Self {
            hash: None,
            asked: 0,
            partial: None,
            hot_until: 0,
            hashed_frame: u64::MAX,
        }
    }
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

const STAGING_SHARDS: usize = 64;
static STAGING: [RwLock<Option<HashMap<usize, Arc<Staging>>>>; STAGING_SHARDS] =
    [const { RwLock::new(None) }; STAGING_SHARDS];

type StagingFootprintKey = (i32, u64, u32, u16, u16, i32, i32, u32, u32, u32);

struct StagingFootprints {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    total: u64,
}

/// Caches `GetCopyableFootprints` results across identical texture shapes so
/// staging creation and `zeros` avoid ~150k+ D3D12 COM calls and ~300k `Vec`
/// allocations per run.
static STAGING_FOOTPRINTS: RwLock<Option<HashMap<StagingFootprintKey, Arc<StagingFootprints>>>> =
    RwLock::new(None);

fn cached_footprints(
    host: &crate::host::Host,
    d: &D3D12_RESOURCE_DESC,
    first_subresource: u32,
    count: u32,
) -> Option<Arc<StagingFootprints>> {
    if count == 0 {
        return None;
    }
    let key: StagingFootprintKey = (
        d.Dimension.0,
        d.Width,
        d.Height,
        d.DepthOrArraySize,
        d.MipLevels,
        d.Format.0,
        d.Layout.0,
        d.SampleDesc.Count,
        first_subresource,
        count,
    );
    {
        let map = STAGING_FOOTPRINTS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(fp) = map.as_ref().and_then(|m| m.get(&key)) {
            return Some(fp.clone());
        }
    }
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0u64;
    // SAFETY: outputs for `count` subresources on a valid resource description.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            first_subresource,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    if total == 0 || total == u64::MAX {
        return None;
    }
    let entry = Arc::new(StagingFootprints { footprints, rows, total });
    let mut map = STAGING_FOOTPRINTS.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    Some(map.entry(key).or_insert(entry).clone())
}

/// Key of every initialized `ResourceDesc` field read by
/// `crate::resource::texture_layout`:
/// `(dimension, width, height, depth_and_mips, format, sample_count, layout, flags & 3)`.
type LayoutKey = (u32, u64, u32, u32, u32, u32, u32, u32);

struct CachedLayout {
    plane0: Arc<victory_formats::texture::Layout>,
    single_plane: bool,
    size: u64,
}

/// Caches plane-0 console texture layouts (and single-plane size for `texback`)
/// across repeated `unchanged`, `title_span`, `staging`, and `texback::Target::new`
/// lookups (~900k+ calls per 120 s run, only ~300–600 distinct texture shapes).
static LAYOUT_CACHE: RwLock<Option<HashMap<LayoutKey, CachedLayout>>> = RwLock::new(None);

fn layout_key(desc: &crate::resource::ResourceDesc) -> LayoutKey {
    const _: () = assert!(size_of::<crate::resource::ResourceDesc>() == 56);
    const _: () = assert!(align_of::<crate::resource::ResourceDesc>() == 8);
    let base = std::ptr::from_ref(desc).cast::<u8>();
    // SAFETY: `ResourceDesc` is `#[repr(C)]` with exact D3D12_RESOURCE_DESC ABI:
    // dimension@0 (u32), alignment@8 (u64), width@16 (u64), height@24 (u32),
    // depth_or_array_size@28 (u16) + mip_levels@30 (u16), format@32 (u32),
    // sample_count@36 (u32), sample_quality@40 (u32), layout@44 (u32), flags@48 (u32).
    // Only initialized fields are read (struct padding at 4..8 and 52..56 is skipped).
    unsafe {
        let dimension = base.cast::<u32>().read();
        let width = base.byte_add(16).cast::<u64>().read();
        let height = base.byte_add(24).cast::<u32>().read();
        let depth_or_array = base.byte_add(28).cast::<u16>().read();
        let mip_levels = base.byte_add(30).cast::<u16>().read();
        let depth_and_mips = u32::from(depth_or_array) | (u32::from(mip_levels) << 16);
        let format = base.byte_add(32).cast::<u32>().read();
        let sample_count = base.byte_add(36).cast::<u32>().read();
        let layout = base.byte_add(44).cast::<u32>().read();
        let flags = base.byte_add(48).cast::<u32>().read() & 0x3;
        (dimension, width, height, depth_and_mips, format, sample_count, layout, flags)
    }
}

fn cached_layout(desc: &crate::resource::ResourceDesc) -> Option<Arc<victory_formats::texture::Layout>> {
    let key = layout_key(desc);
    {
        let map = LAYOUT_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.as_ref().and_then(|m| m.get(&key)) {
            return Some(entry.plane0.clone());
        }
    }
    let texture = crate::resource::texture_layout(desc)?;
    let single_plane = texture.planes.len() == 1;
    let size = texture.size;
    let plane0 = Arc::new(texture.planes.into_iter().next()?.layout);
    let mut map = LAYOUT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if map.len() >= 8192 {
        return Some(plane0);
    }
    let entry = map.entry(key).or_insert(CachedLayout { plane0, single_plane, size });
    Some(entry.plane0.clone())
}

/// Returns a cached single-plane console layout and total texture byte size
/// without recomputing `texture_layout` (used by `texback::Target::new`).
pub(crate) fn cached_single_plane_layout(
    desc: &crate::resource::ResourceDesc,
) -> Option<(Arc<victory_formats::texture::Layout>, u64)> {
    let key = layout_key(desc);
    let map = LAYOUT_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let entry = map.as_ref()?.get(&key)?;
    entry.single_plane.then(|| (entry.plane0.clone(), entry.size))
}

/// Inserts a single-plane layout already computed by `resource::title_texture`
/// into `LAYOUT_CACHE` and returns its shared `Arc`.
pub(crate) fn remember_single_plane_layout(
    desc: &crate::resource::ResourceDesc,
    layout: victory_formats::texture::Layout,
    size: u64,
) -> Arc<victory_formats::texture::Layout> {
    let key = layout_key(desc);
    let plane0 = Arc::new(layout);
    let mut map = LAYOUT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if map.len() >= 8192 {
        return plane0;
    }
    map.entry(key)
        .or_insert(CachedLayout { plane0, single_plane: true, size })
        .plane0
        .clone()
}

#[inline]
fn staging_shard(resource: usize) -> &'static RwLock<Option<HashMap<usize, Arc<Staging>>>> {
    let idx = (resource.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) & (STAGING_SHARDS - 1);
    &STAGING[idx]
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`] and [`alias_sync`], by `(placed, source)`.
static THROUGH: RwLock<Option<HashMap<(usize, usize), Arc<Through>>>> = RwLock::new(None);
static THROUGH_LEN: AtomicUsize = AtomicUsize::new(0);

/// Removes any cached format-alias bounce buffers referencing `resource`
/// (either as placed view or source target) when that resource is dropped.
pub(crate) fn forget_through(resource: usize) {
    if THROUGH_LEN.load(AtomicOrdering::Relaxed) == 0 {
        return;
    }
    let removed: Vec<Arc<Through>> = {
        let mut map = THROUGH.write().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return;
        };
        let keys: Vec<(usize, usize)> = map
            .keys()
            .copied()
            .filter(|&(placed, source)| placed == resource || source == resource)
            .collect();
        let removed: Vec<Arc<Through>> = keys.into_iter().filter_map(|k| map.remove(&k)).collect();
        THROUGH_LEN.store(map.len(), AtomicOrdering::Relaxed);
        removed
    };
    if !removed.is_empty() {
        crate::host::retire(removed);
    }
}

/// Returns (or builds and caches) the intermediate staging buffer and subresource
/// footprints used to copy every level and layer of `from` (`source`) into `to`
/// (`placed`) across formats of identical texel width.
fn alias_through(
    host: &crate::host::Host,
    placed: This,
    source: usize,
    from: &ID3D12Resource,
    to: &ID3D12Resource,
) -> Option<Arc<Through>> {
    let key = (placed as usize, source);
    if THROUGH_LEN.load(AtomicOrdering::Relaxed) != 0 {
        let map = THROUGH.read().unwrap_or_else(|e| e.into_inner());
        if let Some(through) = map.as_ref().and_then(|m| m.get(&key)) {
            return Some(through.clone());
        }
    }
    // SAFETY: live textures.
    let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
    // Levels times layers (a volume's slices are one part).
    let count = |d: &D3D12_RESOURCE_DESC| {
        let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(d.DepthOrArraySize)
        };
        u32::from(d.MipLevels) * layers
    };
    let parts = count(&of_from);
    if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
        return None;
    }
    let mut rows =
        [(); 2].map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
    let mut bytes = [0u64; 2];
    // SAFETY: plain queries; the out pointers are ours and hold `parts` layouts each.
    unsafe {
        host.device.GetCopyableFootprints(
            &of_from,
            0,
            parts,
            0,
            Some(rows[0].as_mut_ptr()),
            None,
            None,
            Some(&mut bytes[0]),
        );
        host.device.GetCopyableFootprints(
            &of_to,
            0,
            parts,
            0,
            Some(rows[1].as_mut_ptr()),
            None,
            None,
            Some(&mut bytes[1]),
        );
    }
    let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
        let (fa, fb) = (a.Footprint, b.Footprint);
        a.Offset == b.Offset
            && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
    });
    if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
        return None;
    }
    let buffer = host.uav_buffer_local(bytes[0])?;
    crate::host::name(&buffer, || {
        format!(
            "alias copy {}x{} f{} to f{}",
            of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
        )
    });
    let [of_written, of_read] = rows;
    let candidate = Arc::new(Through {
        buffer,
        parts: of_written.into_iter().zip(of_read).collect(),
    });
    let (winner, loser) = {
        let mut map = THROUGH.write().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        if let Some(existing) = map.get(&key) {
            (existing.clone(), Some(candidate))
        } else {
            map.insert(key, candidate.clone());
            THROUGH_LEN.store(map.len(), AtomicOrdering::Relaxed);
            (candidate, None)
        }
    };
    if let Some(loser) = loser {
        crate::host::retire(loser);
    } else {
        tracing::info!(
            view = ?placed,
            texture = format_args!("{source:#x}"),
            width = of_from.Width,
            height = of_from.Height,
            parts,
            written_as = of_from.Format.0,
            read_as = of_to.Format.0,
            "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
        );
    }
    Some(winner)
}

/// Records the raw GPU buffer-bounce copy of every subresource of `from` into `to`
/// through `through`. Caller must place `from` in `COPY_SOURCE` and `to` in `COPY_DEST`.
fn record_alias_copy(
    list: &HostList,
    through: &Arc<Through>,
    from: &ID3D12Resource,
    to: &ID3D12Resource,
    source: usize,
    placed: This,
) {
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:#x} into {placed:?}"));
    #[cfg(not(feature = "diagnostics"))]
    let _ = (source, placed);
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies
    // (implicitly promotes `COMMON -> COPY_DEST` on first copy).
    unsafe {
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(placed_copy), Some(source_copy)) = (
        crate::resource::host_copy(placed),
        crate::resource::host_copy(source),
    ) else {
        return false;
    };
    // Zero-copy relaxed format casting: `placed` shares `source`'s castable
    // host resource directly, so no staging-buffer copy is needed.
    if Arc::ptr_eq(&placed_copy, &source_copy) {
        list.alias_synced_table(source as usize, placed);
        return true;
    }
    let (to, from) = (&placed_copy.texture, &source_copy.texture);
    let Some(host) = host() else { return false };
    let Some(through) = alias_through(host, placed, source as usize, from, to) else {
        return false;
    };
    let first = list.first_use(placed as usize);
    // If an earlier `alias_sync` in this same list already copied `source`
    // into `placed` and nothing wrote `source` since, skip the redundant copy
    // (and avoid disturbing `source`'s state if the current draw also writes it).
    if !first && list.alias_is_fresh(source as usize) {
        return true;
    }
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    crate::list::ensure_state(list, placed, COPY_DEST);
    record_alias_copy(list, &through, from, to, source as usize, placed);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    list.alias_synced_table(source as usize, placed);
    true
}

/// Unconditionally synchronizes a placed format-alias texture `placed` from
/// `source_copy` (whose title resource address was `source`), leaving `placed`
/// in `SHADER_RESOURCE` (`PIXEL | NON_PIXEL`) so bindless `ResourceDescriptorHeap[]`
/// consumers read up-to-date texels in this list or any subsequent list.
pub(crate) fn alias_sync(
    list: &HostList,
    placed: This,
    source: usize,
    source_copy: &Arc<crate::resource::HostTexture>,
) -> bool {
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    crate::resource::want_level(placed, 0);
    let Some(placed_copy) = crate::resource::host_copy(placed) else {
        return false;
    };
    // Zero-copy relaxed format casting: `placed` IS `source_copy`; just ensure
    // it is readable as a shader resource without any GPU copy.
    if Arc::ptr_eq(&placed_copy, source_copy) {
        list.settle(source_copy, SHADER_RESOURCE);
        return true;
    }
    let Some(host) = host() else { return false };
    let Some(through) = alias_through(
        host,
        placed,
        source,
        &source_copy.texture,
        &placed_copy.texture,
    ) else {
        return false;
    };
    let _ = list.first_use(placed as usize);
    list.settle(source_copy, COPY_SOURCE);
    list.settle(&placed_copy, COPY_DEST);
    record_alias_copy(
        list,
        &through,
        &source_copy.texture,
        &placed_copy.texture,
        source,
        placed,
    );
    list.settle(&placed_copy, SHADER_RESOURCE);
    true
}

/// Syncs `placed` from `source` when `source` already has a host copy (for
/// first-time bindless heap-texture discovery), or simply puts `placed` into
/// `SHADER_RESOURCE` if `source` has not been created on the host yet.
pub(crate) fn alias_sync_if_made(list: &HostList, placed: This, source: This) -> bool {
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    if let Some(source_copy) = crate::resource::made_copy(source) {
        alias_sync(list, placed, source as usize, &source_copy)
    } else {
        crate::resource::want_level(placed, 0);
        crate::list::ensure_state(list, placed, SHADER_RESOURCE);
        true
    }
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT`; on by default,
/// `0` to disable).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    crate::config::get().texture_no_wait
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    const KEEP_MAX: usize = 16 << 20;
    const SHRINK_TO: usize = 4 << 20;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let out = f(&mut read[..size]);
        if read.capacity() > KEEP_MAX {
            *read = Vec::with_capacity(SHRINK_TO);
        }
        out
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running. Retire removed entries outside the lock so background sweeps
    // never drop buffers while flights are in the air.
    let mut gone = Vec::new();
    let mut bytes = 0u64;
    for shard in &STAGING {
        // Scan under a shared read lock first so idle sweeps never block
        // concurrent `victory-thin` readers on shards with no evictable entries.
        let has_idle = {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            map.as_ref().is_some_and(|map| {
                map.values().any(|s| {
                    Arc::strong_count(s) == 1
                        && crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                })
            })
        };
        if !has_idle {
            continue;
        }
        let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = map.as_mut()
            && !map.is_empty()
        {
            let keys: Vec<usize> = map
                .iter()
                .filter(|(_, s)| {
                    Arc::strong_count(s) == 1
                        && crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                })
                .map(|(&k, _)| k)
                .collect();
            for k in keys {
                if let Some(s) = map.remove(&k) {
                    bytes += s.bytes;
                    gone.push(s);
                }
            }
        }
    }
    if !gone.is_empty() {
        let went = gone.len();
        crate::host::retire(gone);
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
    // Bound `THROUGH` bounce-buffer cache so transient format aliases do not
    // accumulate VRAM indefinitely.
    const THROUGH_SOFT_CAP: usize = 64;
    if THROUGH_LEN.load(Relaxed) > THROUGH_SOFT_CAP {
        let dropped_through: Vec<Arc<Through>> = {
            let mut map = THROUGH.write().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = map.as_mut()
                && map.len() > THROUGH_SOFT_CAP
            {
                let keys: Vec<(usize, usize)> = map
                    .iter()
                    .filter(|(_, t)| Arc::strong_count(t) == 1 && crate::host::references(&t.buffer) == 1)
                    .map(|(&k, _)| k)
                    .collect();
                let dropped: Vec<Arc<Through>> = keys.into_iter().filter_map(|k| map.remove(&k)).collect();
                THROUGH_LEN.store(map.len(), Relaxed);
                dropped
            } else {
                Vec::new()
            }
        };
        if !dropped_through.is_empty() {
            crate::host::retire(dropped_through);
        }
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: RwLock<Option<std::collections::HashSet<usize>>> = RwLock::new(None);
static HOST_WRITTEN_LEN: AtomicUsize = AtomicUsize::new(0);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let key = resource as usize;
    if HOST_WRITTEN_LEN.load(AtomicOrdering::Relaxed) != 0 {
        let set = HOST_WRITTEN.read().unwrap_or_else(|e| e.into_inner());
        if set.as_ref().is_some_and(|set| set.contains(&key)) {
            return;
        }
    }
    let new = {
        let mut set = HOST_WRITTEN.write().unwrap_or_else(|e| e.into_inner());
        let set = set.get_or_insert_with(Default::default);
        let inserted = set.insert(key);
        if inserted {
            HOST_WRITTEN_LEN.store(set.len(), AtomicOrdering::Relaxed);
        }
        inserted
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            let mut map = HOST_WRITTEN_AT.write().unwrap_or_else(|e| e.into_inner());
            map.insert(at as u64, (bytes, words[4], words[6], words[7], words[8], key));
            HOST_WRITTEN_AT_LEN.store(map.len(), AtomicOrdering::Relaxed);
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: RwLock<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    RwLock::new(std::collections::BTreeMap::new());
static HOST_WRITTEN_AT_LEN: AtomicUsize = AtomicUsize::new(0);

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    if HOST_WRITTEN_AT_LEN.load(AtomicOrdering::Relaxed) == 0 {
        return;
    }
    let hit = {
        let map = HOST_WRITTEN_AT.read().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
#[inline]
pub(crate) fn host_wrote(resource: usize) -> bool {
    if HOST_WRITTEN_LEN.load(AtomicOrdering::Relaxed) == 0 {
        return false;
    }
    HOST_WRITTEN
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let removed_staging = {
        let mut map = staging_shard(resource).write().unwrap_or_else(|e| e.into_inner());
        map.as_mut().and_then(|map| map.remove(&resource))
    };
    drop(removed_staging);
    let was_written = if HOST_WRITTEN_LEN.load(AtomicOrdering::Relaxed) != 0 {
        let mut set = HOST_WRITTEN.write().unwrap_or_else(|e| e.into_inner());
        if let Some(set) = set.as_mut()
            && set.remove(&resource)
        {
            HOST_WRITTEN_LEN.store(set.len(), AtomicOrdering::Relaxed);
            true
        } else {
            false
        }
    } else {
        false
    };
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    if was_written && HOST_WRITTEN_AT_LEN.load(AtomicOrdering::Relaxed) != 0 {
        let mut map = HOST_WRITTEN_AT.write().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, d| d.5 != resource);
        HOST_WRITTEN_AT_LEN.store(map.len(), AtomicOrdering::Relaxed);
    }
    forget_through(resource);
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// 512-bit VAES lanes over 256 bytes at a time (AVX-512F+VAES), eight 128-bit
/// AES-NI lanes over 128 bytes at a time, or four folded-multiplication scalar
/// lanes over 64 bytes at a time. (Not a cryptographic digest, which took
/// 0.27 ms/MB; nobody crafts colliding textures.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    #[cfg(target_arch = "x86_64")]
    {
        // 0: uninitialised, 1: scalar, 2: AES-NI, 3: AVX-512F+VAES.
        static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let mut mode = MODE.load(AtomicOrdering::Relaxed);
        if mode == 0 {
            mode = if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("vaes")
                && std::is_x86_feature_detected!("aes")
            {
                3
            } else if std::is_x86_feature_detected!("aes") {
                2
            } else {
                1
            };
            MODE.store(mode, AtomicOrdering::Relaxed);
        }
        if mode == 3 {
            // SAFETY: CPU support for `avx512f`, `vaes`, and `aes` was checked above.
            return unsafe { digest_vaes512(bytes) };
        }
        if mode == 2 {
            // SAFETY: CPU support for `aes` was checked via `is_x86_feature_detected!`.
            return unsafe { digest_aes(bytes) };
        }
    }
    digest_scalar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes,aes")]
#[allow(clippy::incompatible_msrv)]
unsafe fn digest_vaes512(bytes: &[u8]) -> Digest {
    use std::arch::x86_64::*;
    let mut s0 = _mm512_set_epi64(
        0xa076_1d64_78bd_642f_u64 as i64,
        0xe703_7ed1_a0b4_28db_u64 as i64,
        0x8ebc_6af0_9c88_c6e3_u64 as i64,
        0x5899_65cc_7537_4cc3_u64 as i64,
        0x1d8e_4e27_c47d_124f_u64 as i64,
        0xeb44_acca_b455_d165_u64 as i64,
        0x9e37_79b9_7f4a_7c15_u64 as i64,
        0xc2b2_ae3d_27d4_eb4f_u64 as i64,
    );
    let mut s1 = _mm512_set_epi64(
        0x517c_c1b7_2722_0a95_u64 as i64,
        0x2545_f491_4f6c_dd1d_u64 as i64,
        0x94d0_49bb_1331_11eb_u64 as i64,
        0xbf58_476d_1ce4_e5b9_u64 as i64,
        0xd1b5_4a32_d192_ed03_u64 as i64,
        0x76b3_9e57_3a2b_c4d5_u64 as i64,
        0x369d_ea0f_31a5_3f85_u64 as i64,
        0xdb4f_0b91_75ae_2165_u64 as i64,
    );
    let mut s2 = _mm512_set_epi64(
        0x243f_6a88_85a3_08d3_u64 as i64,
        0x1319_8a2e_0370_7344_u64 as i64,
        0xa409_3822_299f_31d0_u64 as i64,
        0x082e_fa98_ec4e_6c89_u64 as i64,
        0x4528_21e6_38d0_1377_u64 as i64,
        0xbe54_66cf_34e9_0c6c_u64 as i64,
        0xc0ac_29b7_c97c_50dd_u64 as i64,
        0x3f84_d5b5_b547_0917_u64 as i64,
    );
    let mut s3 = _mm512_set_epi64(
        0x9216_d5d9_8979_fb1b_u64 as i64,
        0xd131_0ba6_98df_b5ac_u64 as i64,
        0x2ffd_72db_d01a_dfb7_u64 as i64,
        0xb8e1_afed_6a26_7e96_u64 as i64,
        0xba7c_9045_f12c_7f99_u64 as i64,
        0x24a1_9947_b391_6cf7_u64 as i64,
        0x0801_f2e2_858e_fc16_u64 as i64,
        0x6369_20d8_7157_4e69_u64 as i64,
    );
    let (blocks, rest) = bytes.as_chunks::<256>();
    for block in blocks {
        let p = block.as_ptr();
        // SAFETY: `block` has 256 readable bytes; unaligned 512-bit loads are valid for any address.
        unsafe {
            s0 = _mm512_aesenc_epi128(s0, _mm512_loadu_si512(p.cast()));
            s1 = _mm512_aesenc_epi128(s1, _mm512_loadu_si512(p.add(64).cast()));
            s2 = _mm512_aesenc_epi128(s2, _mm512_loadu_si512(p.add(128).cast()));
            s3 = _mm512_aesenc_epi128(s3, _mm512_loadu_si512(p.add(192).cast()));
        }
    }
    if !rest.is_empty() {
        let mut last = [0u8; 256];
        last[..rest.len()].copy_from_slice(rest);
        let p = last.as_ptr();
        // SAFETY: `last` is a 256-byte stack array.
        unsafe {
            s0 = _mm512_aesenc_epi128(s0, _mm512_loadu_si512(p.cast()));
            s1 = _mm512_aesenc_epi128(s1, _mm512_loadu_si512(p.add(64).cast()));
            s2 = _mm512_aesenc_epi128(s2, _mm512_loadu_si512(p.add(128).cast()));
            s3 = _mm512_aesenc_epi128(s3, _mm512_loadu_si512(p.add(192).cast()));
        }
    }
    let len = bytes.len() as u64;
    let len_v512 = _mm512_set_epi64(
        len as i64,
        len.wrapping_mul(0x9e37_79b9_7f4a_7c15) as i64,
        len.wrapping_mul(0x517c_c1b7_2722_0a95) as i64,
        len.wrapping_mul(0x94d0_49bb_1331_11eb) as i64,
        len.wrapping_mul(0xbf58_476d_1ce4_e5b9) as i64,
        len.wrapping_mul(0xd1b5_4a32_d192_ed03) as i64,
        len.wrapping_mul(0x369d_ea0f_31a5_3f85) as i64,
        len.wrapping_mul(0xdb4f_0b91_75ae_2165) as i64,
    );
    let m0 = _mm512_aesenc_epi128(s0, _mm512_aesenc_epi128(s2, len_v512));
    let m1 = _mm512_aesenc_epi128(s1, _mm512_aesenc_epi128(s3, len_v512));
    let folded = _mm512_aesenc_epi128(m0, m1);
    let mut lanes = [0u8; 64];
    // SAFETY: `lanes` is a 64-byte stack array.
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), folded) };
    let lp = lanes.as_ptr().cast::<__m128i>();
    // SAFETY: `lanes` holds four contiguous 16-byte lanes.
    let (l0, l1, l2, l3) = unsafe {
        (
            _mm_loadu_si128(lp),
            _mm_loadu_si128(lp.add(1)),
            _mm_loadu_si128(lp.add(2)),
            _mm_loadu_si128(lp.add(3)),
        )
    };
    let len_v = _mm_set_epi64x(
        len as i64,
        len.wrapping_mul(0x9e37_79b9_7f4a_7c15) as i64,
    );
    let a = _mm_aesenc_si128(l0, _mm_aesenc_si128(l1, len_v));
    let b = _mm_aesenc_si128(l2, _mm_aesenc_si128(l3, len_v));
    let mut out = _mm_aesenc_si128(a, b);
    out = _mm_aesenc_si128(out, _mm_xor_si128(a, len_v));
    out = _mm_aesenc_si128(
        out,
        _mm_xor_si128(b, _mm_set1_epi64x(0x517c_c1b7_2722_0a95_u64 as i64)),
    );
    let mut raw = [0u8; 16];
    // SAFETY: `raw` is a 16-byte stack array.
    unsafe { _mm_storeu_si128(raw.as_mut_ptr().cast::<__m128i>(), out) };
    Digest(u128::from_le_bytes(raw))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn digest_aes(bytes: &[u8]) -> Digest {
    use std::arch::x86_64::*;
    let mut s0 = _mm_set_epi64x(
        0xa076_1d64_78bd_642f_u64 as i64,
        0xe703_7ed1_a0b4_28db_u64 as i64,
    );
    let mut s1 = _mm_set_epi64x(
        0x8ebc_6af0_9c88_c6e3_u64 as i64,
        0x5899_65cc_7537_4cc3_u64 as i64,
    );
    let mut s2 = _mm_set_epi64x(
        0x1d8e_4e27_c47d_124f_u64 as i64,
        0xeb44_acca_b455_d165_u64 as i64,
    );
    let mut s3 = _mm_set_epi64x(
        0x9e37_79b9_7f4a_7c15_u64 as i64,
        0xc2b2_ae3d_27d4_eb4f_u64 as i64,
    );
    let mut s4 = _mm_set_epi64x(
        0x517c_c1b7_2722_0a95_u64 as i64,
        0x2545_f491_4f6c_dd1d_u64 as i64,
    );
    let mut s5 = _mm_set_epi64x(
        0x94d0_49bb_1331_11eb_u64 as i64,
        0xbf58_476d_1ce4_e5b9_u64 as i64,
    );
    let mut s6 = _mm_set_epi64x(
        0xd1b5_4a32_d192_ed03_u64 as i64,
        0x76b3_9e57_3a2b_c4d5_u64 as i64,
    );
    let mut s7 = _mm_set_epi64x(
        0x369d_ea0f_31a5_3f85_u64 as i64,
        0xdb4f_0b91_75ae_2165_u64 as i64,
    );
    let (blocks, rest) = bytes.as_chunks::<128>();
    for block in blocks {
        let p = block.as_ptr().cast::<__m128i>();
        // SAFETY: `block` has 128 readable bytes; unaligned loads are valid for any address.
        unsafe {
            s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(p));
            s1 = _mm_aesenc_si128(s1, _mm_loadu_si128(p.add(1)));
            s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(p.add(2)));
            s3 = _mm_aesenc_si128(s3, _mm_loadu_si128(p.add(3)));
            s4 = _mm_aesenc_si128(s4, _mm_loadu_si128(p.add(4)));
            s5 = _mm_aesenc_si128(s5, _mm_loadu_si128(p.add(5)));
            s6 = _mm_aesenc_si128(s6, _mm_loadu_si128(p.add(6)));
            s7 = _mm_aesenc_si128(s7, _mm_loadu_si128(p.add(7)));
        }
    }
    if !rest.is_empty() {
        let mut last = [0u8; 128];
        last[..rest.len()].copy_from_slice(rest);
        let p = last.as_ptr().cast::<__m128i>();
        // SAFETY: `last` is a 128-byte stack array.
        unsafe {
            s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(p));
            s1 = _mm_aesenc_si128(s1, _mm_loadu_si128(p.add(1)));
            s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(p.add(2)));
            s3 = _mm_aesenc_si128(s3, _mm_loadu_si128(p.add(3)));
            s4 = _mm_aesenc_si128(s4, _mm_loadu_si128(p.add(4)));
            s5 = _mm_aesenc_si128(s5, _mm_loadu_si128(p.add(5)));
            s6 = _mm_aesenc_si128(s6, _mm_loadu_si128(p.add(6)));
            s7 = _mm_aesenc_si128(s7, _mm_loadu_si128(p.add(7)));
        }
    }
    let len = bytes.len() as u64;
    let len_v = _mm_set_epi64x(
        len as i64,
        len.wrapping_mul(0x9e37_79b9_7f4a_7c15) as i64,
    );
    let m0 = _mm_aesenc_si128(s0, _mm_aesenc_si128(s4, len_v));
    let m1 = _mm_aesenc_si128(s1, _mm_aesenc_si128(s5, len_v));
    let m2 = _mm_aesenc_si128(s2, _mm_aesenc_si128(s6, len_v));
    let m3 = _mm_aesenc_si128(s3, _mm_aesenc_si128(s7, len_v));
    let a = _mm_aesenc_si128(m0, _mm_aesenc_si128(m1, len_v));
    let b = _mm_aesenc_si128(m2, _mm_aesenc_si128(m3, len_v));
    let mut out = _mm_aesenc_si128(a, b);
    out = _mm_aesenc_si128(out, _mm_xor_si128(a, len_v));
    out = _mm_aesenc_si128(
        out,
        _mm_xor_si128(b, _mm_set1_epi64x(0x517c_c1b7_2722_0a95_u64 as i64)),
    );
    let mut raw = [0u8; 16];
    // SAFETY: `raw` is a 16-byte stack array.
    unsafe { _mm_storeu_si128(raw.as_mut_ptr().cast::<__m128i>(), out) };
    Digest(u128::from_le_bytes(raw))
}

fn digest_scalar(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = u64::from_le_bytes(block[16 * i..16 * i + 8].try_into().unwrap());
            let b = u64::from_le_bytes(block[16 * i + 8..16 * i + 16].try_into().unwrap());
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let (blocks, rest) = bytes.as_chunks::<64>();
    for block in blocks {
        step(block);
    }
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() { first } else { 0 };
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_wrote(resource as usize) {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.fp.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.fp.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        staging.uploaded.store(true, Relaxed);
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        list.defer_texture(staging);
        return;
    }
    // Guarantee `staging.buffer` is detiled at submission before the GPU copy
    // runs if this `Staging` was seeded from `copy.holds` without filling yet.
    staging.require_fill();
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    record_upload(list, resource, texture, &staging, &staging.buffer, staging.base);
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Once per submission however many of its lists sample the texture.
    list.defer_texture(staging);
    // Then what the list's copy puts in the host copy is known.
    list.defer_host(move || noted.note_held());
}

fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    if crate::pool::on() && !staging.uploaded.load(Relaxed) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging/plane upload buffer lives until the list is reset.
    for (i, footprint) in staging.fp.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.fp.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.fp.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    let _pin = crate::watch::title_memory_reading();
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
        && crate::host::read_into(at as *const _, out)
    {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let Some(fp) = cached_footprints(host, &d, 0, count) else {
        return;
    };
    let bytes = fp.total;
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in fp.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

impl Staging {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// Ensures `self.buffer` will be detiled on the next [`Staging::refresh`]
    /// before a newly recorded `CopyTextureRegion` executes on the GPU.
    /// No-op once `self.buffer` has been populated at least once.
    fn require_fill(&self) {
        if self.buffer_filled.load(AtomicOrdering::Acquire) {
            return;
        }
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if !self.buffer_filled.load(AtomicOrdering::Acquire) {
            last.hash = None;
            last.asked = 0;
            last.partial = None;
        }
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.fp.footprints.len() == 1
            && self.fp.footprints[0].Offset == 0
            && self.fp.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_guard = *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"));
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && let Some((now, written_after, via_guard)) =
                waited(1, || crate::watch::any_written_since(start, start + size, last.asked, use_guard))
        {
            if !via_guard {
                if !exact && !written_after {
                    return 0;
                }
                last.asked = now;
                if size > 0 && crate::watch::has_demand_in(start, size) {
                    crate::watch::pull_demand_range(start, size);
                }
                if !through_copy()
                    && !by_query()
                    && crate::safecopy::on()
                    && !crate::watch::has_demand_in(start, size)
                    && let Some(_mapped) = crate::watch::title_memory_reading_now()
                    && committed(self.memory, size)
                {
                    // SAFETY: committed memory of `size` bytes, pinned while `_mapped` is held.
                    let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
                    self.detile(tiled);
                    return size;
                }
                // Read through the copy, which stands unmapped pages: memory of
                // big pools is too slow to ask page by page.
                with_read(size, |read| {
                    crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                    self.detile(read);
                });
                return size;
            }
            const HASH_EVERY: u64 = 8;
            let unwritten = !written_after;
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            // Deduplicate periodic blind-write hash probes across multiple
            // submissions within the same frame (`!hot` and `frame > 0`) while
            // keeping hot textures and boot-time (`frame == 0`) submissions
            // checked on every pass.
            if !exact && unwritten && !hot && (!turn || (frame > 0 && last.hashed_frame == frame)) {
                return 0;
            }
            blind = unwritten;
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        // Materialize any Stage C (`VICTORY_LAZY_LAND=1`) demand-readback
        // blocks outside `MAPPING.read()` so neither `views::beside` (which
        // bypasses `PAGE_NOACCESS`) reads stale pre-GPU bytes nor direct reads
        // fault while holding `MAPPING.read()`.
        if size > 0 && crate::watch::has_demand_in(start, size) {
            crate::watch::pull_demand_range(start, size);
        }
        let mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size, blind);
            };
            mapped
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        // Fast path for contiguous physical-page views: grab an `Arc<WholeView>`
        // under `MAPPING.read()` (~50 ns), then release `MAPPING.read()`
        // immediately so multi-ms VAES512 hashing and detiling never stall
        // concurrent `title_memory_remapping()` (`MAPPING.write()`) calls.
        if size > 0
            && !through_copy()
            && by_views()
            && !crate::watch::has_demand_in(start, size)
            && let Some((beside_addr, _whole)) = crate::views::beside(start, size)
        {
            drop(mapped);
            let frame = crate::frame::current();
            last.hashed_frame = frame;
            // SAFETY: `[beside_addr, beside_addr + size)` is a committed run in
            // `_whole`'s section kept mapped until `_whole` drops.
            let tiled = unsafe { std::slice::from_raw_parts(beside_addr as *const u8, size) };
            let hash = digest(tiled);
            if last.hash == Some(hash) {
                return size;
            }
            last.hash = Some(hash);
            found_blind(last);
            self.detile(tiled);
            return size;
        }
        let _mapped = mapped;
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            last.hashed_frame = frame;
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) && self.buffer_filled.load(AtomicOrdering::Acquire) {
                    return false;
                }
                self.detile(read);
                true
            });
            if changed {
                found_blind(last);
            }
            return size;
        }
        let frame = crate::frame::current();
        last.hashed_frame = frame;
        if through_copy() || (size > 0 && crate::watch::has_demand_in(start, size)) {
            drop(_mapped);
            if size > 0 && crate::watch::has_demand_in(start, size) {
                crate::watch::pull_demand_range(start, size);
            }
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile(tiled);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize, blind: bool) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            let frame = crate::frame::current();
            last.hashed_frame = frame;
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                if blind && hot_textures() {
                    last.hot_until = frame + HOT_FRAMES;
                }
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile(read);
            }
            got
        });
        let frame = crate::frame::current();
        last.partial = Some(frame);
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            if got != 0 {
                last.hashed_frame = frame;
            }
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        let max_threads = detile_threads();
        for (i, (footprint, &rows)) in self.fp.footprints.iter().zip(&self.fp.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) = self.layout.detile_parallel(
                tiled,
                mip,
                slice,
                linear,
                pitch,
                pitch * rows as usize,
                max_threads,
            ) {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
        self.buffer_filled.store(true, AtomicOrdering::Release);
    }
}

/// Worker cap for parallel macro-tile detiling of large (>= 12 MiB) 2D
/// subresources; smaller textures always run inline inside `victory-formats`.
fn detile_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        if crate::residency::limited_host_ram() {
            return 1;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        if cores >= 16 {
            4
        } else if cores >= 8 {
            2
        } else {
            1
        }
    })
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let key = resource as usize;
    let removed = {
        let mut map = staging_shard(key).write().unwrap_or_else(|e| e.into_inner());
        map.as_mut().and_then(|map| map.remove(&key))
    };
    drop(removed);
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let key = resource as usize;
    let map = staging_shard(key).read().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&key)?.memory();
    Some((at as u64, len as u64))
}

const FINGERPRINT_WINDOW: usize = 16 << 10;

/// Folds a full-buffer `Digest` into the exact `u64` fingerprint returned by
/// [`fingerprint`] when `len <= 3 * FINGERPRINT_WINDOW`.
#[inline]
fn digest_to_fingerprint(d: Digest) -> u64 {
    (d.0 as u64 ^ (d.0 >> 64) as u64) | 1
}

/// Computes the exact 3-window (or full-buffer for `<= 48 KiB`) fingerprint of
/// an already-readable byte slice.
#[inline]
fn fingerprint_slice(slice: &[u8]) -> u64 {
    const WINDOW: usize = FINGERPRINT_WINDOW;
    let len = slice.len();
    let mut print = 0u128;
    let mut take = |from: usize, bytes: usize| {
        print = print.rotate_left(37) ^ digest(&slice[from..from + bytes]).0;
    };
    if len <= 3 * WINDOW {
        take(0, len);
    } else {
        take(0, WINDOW);
        take((len / 2) & !0xfff, WINDOW);
        take(len - WINDOW, WINDOW);
    }
    digest_to_fingerprint(Digest(print))
}

#[derive(Clone, Copy)]
enum UnchangedPrint {
    Empty,
    Pending { at: u64, len: u64, frame: u64, print: u64 },
    Armed { at: u64, len: u64, frame: u64, print: u64 },
}

thread_local! {
    /// Two-state `(at, len, frame, print)` handoff across the exact
    /// `unchanged -> title_span -> fingerprint` sequence in
    /// `draw::textures::heap_textures`:
    /// - [`unchanged`] stores `Pending` on `same && !BAKING.get()`.
    /// - [`title_span`] (called strictly before the follow-up `fingerprint`)
    ///   promotes a matching `Pending` entry to `Armed` (else clears to `Empty`).
    /// - [`fingerprint`] consumes `LAST_UNCHANGED_PRINT` (`Empty`) and reuses
    ///   `print` only when `Armed` matches `(at, len, current_frame)`.
    /// Callers that invoke `unchanged` without `title_span` (e.g.
    /// `rescue_pending_list_flips`, partially-mapped slots, or `!heap_recheck`)
    /// never arm the entry, eliminating any stale-fingerprint window.
    static LAST_UNCHANGED_PRINT: std::cell::Cell<UnchangedPrint> =
        const { std::cell::Cell::new(UnchangedPrint::Empty) };
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read in
/// place when fully covered by physical views, else through the safe/kernel
/// copy so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = FINGERPRINT_WINDOW;
    if let UnchangedPrint::Armed { at: cat, len: clen, frame: cframe, print } =
        LAST_UNCHANGED_PRINT.replace(UnchangedPrint::Empty)
        && cat == at
        && clen == len
        && cframe == crate::frame::current()
    {
        return print;
    }
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len_usize = len as usize;
    if len_usize > 0 && crate::watch::has_demand_in(at as usize, len_usize) {
        crate::watch::pull_demand_range(at as usize, len_usize);
    }
    if len_usize > 0
        && !through_copy()
        && by_views()
        && let Some(mapped) = crate::watch::title_memory_reading_now()
        && !crate::watch::has_demand_in(at as usize, len_usize)
    {
        if let Some((beside_addr, _whole)) = crate::views::beside(at as usize, len_usize) {
            drop(mapped);
            // SAFETY: `[beside_addr, beside_addr + len_usize)` is a committed
            // run in `_whole`'s section kept mapped until `_whole` drops.
            let slice = unsafe { std::slice::from_raw_parts(beside_addr as *const u8, len_usize) };
            return fingerprint_slice(slice);
        }
        if crate::views::shown_bytes(at as usize, len_usize) == Some(len) {
            // SAFETY: all `len_usize` bytes are active physical-page views, pinned while `mapped` is held.
            let slice = unsafe { std::slice::from_raw_parts(at as *const u8, len_usize) };
            return fingerprint_slice(slice);
        }
    }
    let mut print = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < 3 * WINDOW {
            read.resize(3 * WINDOW, 0);
        }
        let mut take = |from: usize, bytes: usize| {
            let src = (at as usize + from) as *const u8;
            if bytes > 0 && !crate::host::read_into(src, &mut read[..bytes]) {
                read[..bytes].fill(0);
                crate::host::copy_mapped(read.as_mut_ptr(), src, bytes, false);
            }
            print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len_usize <= 3 * WINDOW {
            take(0, len_usize);
        } else {
            take(0, WINDOW);
            take((len_usize / 2) & !0xfff, WINDOW);
            take(len_usize - WINDOW, WINDOW);
        }
    });
    digest_to_fingerprint(Digest(print))
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let key = resource as usize;
    let map = staging_shard(key).read().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&key)?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let key = resource as usize;
    let map = staging_shard(key).read().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&key))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    LAST_UNCHANGED_PRINT.set(UnchangedPrint::Empty);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = cached_layout(&desc) else {
        return false;
    };
    if from > crate::resource::read_from(&layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    let handoff = !BAKING.get();
    let frame = if handoff { crate::frame::current() } else { 0 };
    if size > 0 && crate::watch::has_demand_in(memory as usize, size) {
        crate::watch::pull_demand_range(memory as usize, size);
    }
    if size > 0
        && !through_copy()
        && by_views()
        && let Some(mapped) = crate::watch::title_memory_reading_now()
        && !crate::watch::has_demand_in(memory as usize, size)
    {
        let check = |slice: &[u8]| {
            let same = digest(slice) == held;
            if same && handoff {
                let print = if size <= 3 * FINGERPRINT_WINDOW {
                    digest_to_fingerprint(held)
                } else {
                    fingerprint_slice(slice)
                };
                LAST_UNCHANGED_PRINT.set(UnchangedPrint::Pending {
                    at: memory as u64,
                    len: size as u64,
                    frame,
                    print,
                });
            }
            same
        };
        if let Some((beside_addr, _whole)) = crate::views::beside(memory as usize, size) {
            drop(mapped);
            // SAFETY: `[beside_addr, beside_addr + size)` is a committed run in
            // `_whole`'s section kept mapped until `_whole` drops.
            let slice = unsafe { std::slice::from_raw_parts(beside_addr as *const u8, size) };
            return check(slice);
        }
        if crate::views::shown_bytes(memory as usize, size) == Some(size as u64) {
            // SAFETY: all `size` bytes are active physical-page views, pinned while `mapped` is held.
            let slice = unsafe { std::slice::from_raw_parts(memory, size) };
            return check(slice);
        }
    }
    with_read(size, |read| {
        if size > 0 && !crate::host::read_into(memory, read) && crate::host::read_there(memory, read) == 0 {
            return false;
        }
        let same = digest(read) == held;
        if same && handoff {
            let print = if size <= 3 * FINGERPRINT_WINDOW {
                digest_to_fingerprint(held)
            } else {
                fingerprint_slice(read)
            };
            LAST_UNCHANGED_PRINT.set(UnchangedPrint::Pending {
                at: memory as u64,
                len: size as u64,
                frame,
                print,
            });
        }
        same
    })
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let pending = LAST_UNCHANGED_PRINT.replace(UnchangedPrint::Empty);
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = cached_layout(&desc)?;
    let at = memory as u64;
    let len = layout.bytes_from(crate::resource::read_from(&layout, first));
    if let UnchangedPrint::Pending { at: pat, len: plen, frame, print } = pending
        && pat == at
        && plen == len
        && frame == crate::frame::current()
    {
        LAST_UNCHANGED_PRINT.set(UnchangedPrint::Armed { at, len, frame, print });
    }
    Some((at, len))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let key = resource as usize;
    let map = staging_shard(key).read().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&key))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let key = resource as usize;
    let s = {
        let map = staging_shard(key).read().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&key)?.clone()
    };
    Some((s.read as u64, !ask || committed(s.memory, s.read)))
}

/// Whether `mapped_bytes` and `committed` consult the runtime's view table
/// (`crate::views::shown_bytes`) before probing the OS.
fn by_views() -> bool {
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let start = at as usize;
    if by_views()
        && let Some(there) = crate::views::shown_bytes(start, len)
    {
        if there == len as u64 {
            return true;
        }
        return uncovered_committed(start, len);
    }
    let (there, of) = readable(start, len, true);
    there == of
}

/// Checks only the sub-ranges of `[start, start + len)` not covered by
/// physical-page views; fails on the first unmapped gap byte.
fn uncovered_committed(start: usize, len: usize) -> bool {
    let end = start.saturating_add(len);
    let mut cursor = start;
    for (run_start, run_len) in crate::views::shown_runs(start, len) {
        if cursor < run_start {
            let gap = run_start - cursor;
            let (there, of) = readable(cursor, gap, true);
            if there != of {
                return false;
            }
        }
        cursor = cursor.max(run_start.saturating_add(run_len));
    }
    if cursor < end {
        let (there, of) = readable(cursor, end - cursor, true);
        return there == of;
    }
    true
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. When `safecopy` is enabled, probes 1 byte per page directly
/// in user space without acquiring Wine's global `virtual_mutex` via
/// `K32QueryWorkingSetEx` (which fell back to `read_into` on any non-resident
/// or unmapped page anyway). Otherwise batches up to 256 pages per
/// `K32QueryWorkingSetEx` call.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    if crate::safecopy::on() {
        let mut byte = [0u8];
        for page in first..=last {
            // SAFETY: `safecopy::copy` catches unmapped/inaccessible page faults via VEH.
            if unsafe { crate::safecopy::copy(byte.as_mut_ptr(), (page * KERNEL_PAGE) as *const u8, 1) } {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        return (there, of);
    }
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// Probes `blocks` (each `(addr, byte_count)`) in batches of 256 when
/// `safecopy` is disabled so large non-view allocations do not issue one
/// `K32QueryWorkingSetEx` syscall per 64 KiB block.
fn readable_blocks(start: usize, end: usize) -> u64 {
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    if crate::safecopy::on() {
        let mut there = 0u64;
        let mut byte = [0u8];
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            // SAFETY: `safecopy::copy` catches unmapped/inaccessible page faults via VEH.
            if unsafe { crate::safecopy::copy(byte.as_mut_ptr(), lo as *const u8, 1) } {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut spans: [(usize, u64); 256] = [(0, 0); 256];
    let mut there = 0u64;
    let mut block = start & !(BLOCK - 1);
    while block < end {
        let mut n = 0;
        while block < end && n < info.len() {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            info[n].VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
            spans[n] = (lo, (hi - lo) as u64);
            n += 1;
            block = block.saturating_add(BLOCK);
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for i in 0..n {
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { info[i].VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(spans[i].0 as *const u8, &mut byte) {
                there += spans[i].1;
            }
        }
    }
    there
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    if by_views()
        && let Some(there) = crate::views::shown_bytes(start, len)
    {
        return there;
    }
    let probe = |addr: usize| -> bool {
        if by_query() {
            committed_by_query(addr as *const u8, 1)
        } else {
            readable(addr, 1, true).0 == 1
        }
    };
    if !probe(start) && !probe(end - 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel).
        return readable_blocks(start, end);
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let key = resource as usize;
    let shard = staging_shard(key);
    let wanted_first = first.max(copy.base);
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = map.as_ref().and_then(|m| m.get(&key))
            && s.first <= wanted_first
            && s.serial == copy.serial
        {
            return Some(s.clone());
        }
    }
    // Build footprints and allocate staging upload memory completely outside
    // the shard lock so concurrent workers never stall behind D3D12 allocation
    // or upload-pool growth.
    let texture = &copy.texture;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = cached_layout(&desc)
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let fp = cached_footprints(host, &d, first - level0, count)?;
    let total = fp.total;
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(total)?;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, buffer, 0, data)
        }
    };
    // When a table-sampled draw (`!PICKING && !BAKING`) creates staging for a
    // host copy that `ahead` or an earlier upload already filled for the exact
    // same mip span `first`, seed `last.hash` + `uploaded = true, dirty = false`
    // so `upload_from` skips recording a duplicate GPU copy and `refresh()`
    // skips re-detiling unchanged bytes. `buffer_filled = false` guarantees
    // `require_fill()` forces a detile before any future `CopyTextureRegion`.
    let seeded_held = if read > 0
        && PICKING.get().is_none()
        && !BAKING.get()
        && !copy.grown.load(AtomicOrdering::Relaxed)
    {
        match *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) {
            Some((held_from, held_digest)) if held_from == first => Some(held_digest),
            _ => None,
        }
    } else {
        None
    };
    // Always increment `STAGED` 1-to-1 with `Staging` construction so `Drop`
    // balances even if a concurrent staging race discards `candidate`.
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let candidate = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        fp,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && PICKING.get().is_some()),
        bytes: total,
        memory,
        last: Mutex::new(Last { hash: seeded_held, ..Last::default() }),
        dirty: std::sync::atomic::AtomicBool::new(seeded_held.is_none()),
        uploaded: std::sync::atomic::AtomicBool::new(seeded_held.is_some()),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        buffer_filled: std::sync::atomic::AtomicBool::new(false),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
    });
    let (winner, dropped, won) = {
        let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        if let Some(existing) = map.get(&key)
            && existing.first <= wanted_first
            && existing.serial == copy.serial
        {
            (existing.clone(), Some(candidate), false)
        } else {
            let old = map.insert(key, candidate.clone());
            (candidate, old, true)
        }
    };
    if won {
        tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    }
    drop(dropped);
    Some(winner)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::views::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them, across AVX-512F+VAES, 8-lane AES-NI, and scalar backends.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 600];
        let mut seen: Vec<super::Digest> = (0..600).map(|n| digest(&zeros[..n])).collect();
        for at in 0..600 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..600u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..599 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
        // Verify 8-lane AES-NI backend directly when supported.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            // SAFETY: CPU support for `aes` checked above.
            let mut aes_seen: Vec<super::Digest> = (0..300)
                .map(|n| unsafe { super::digest_aes(&zeros[..n]) })
                .collect();
            for at in 0..300 {
                let mut bytes = zeros;
                bytes[at] = 1;
                // SAFETY: CPU support for `aes` checked above.
                aes_seen.push(unsafe { super::digest_aes(&bytes[..300]) });
            }
            let an = aes_seen.len();
            aes_seen.sort_unstable_by_key(|d| d.0);
            aes_seen.dedup();
            assert_eq!(aes_seen.len(), an);
        }
        // Also verify scalar fallback independently distinguishes lengths and flips.
        let mut scalar_seen: Vec<super::Digest> = (0..128).map(|n| super::digest_scalar(&zeros[..n])).collect();
        for at in 0..128 {
            let mut bytes = zeros;
            bytes[at] = 1;
            scalar_seen.push(super::digest_scalar(&bytes[..128]));
        }
        let sn = scalar_seen.len();
        scalar_seen.sort_unstable_by_key(|d| d.0);
        scalar_seen.dedup();
        assert_eq!(scalar_seen.len(), sn);
        // Verify `digest_to_fingerprint` and `fingerprint_slice` match `fingerprint()`
        // bit-for-bit across both `<= 48 KiB` and `> 48 KiB` spans, and that the
        // 2-state `LAST_UNCHANGED_PRINT` handshake ignores `Pending` and stale-frame
        // entries while consuming a matching `Armed` entry strictly once.
        let (at, len, frame) = (text.as_ptr() as u64, text.len() as u64, crate::frame::current());
        let small_print = super::fingerprint(at, len);
        assert_eq!(super::digest_to_fingerprint(digest(&text)), small_print);
        assert_eq!(super::fingerprint_slice(&text), small_print);
        let big: Vec<u8> = (0..(64 << 10)).map(|i| ((i * 29 + (i >> 9)) & 0xff) as u8).collect();
        assert_eq!(
            super::fingerprint_slice(&big),
            super::fingerprint(big.as_ptr() as u64, big.len() as u64)
        );
        // `Pending` (not armed via `title_span`) must never be returned by `fingerprint`.
        super::LAST_UNCHANGED_PRINT.set(super::UnchangedPrint::Pending {
            at,
            len,
            frame,
            print: 0xdead_beef_cafe_0001,
        });
        assert_eq!(super::fingerprint(at, len), small_print);
        // `Armed` with mismatched frame must be ignored.
        super::LAST_UNCHANGED_PRINT.set(super::UnchangedPrint::Armed {
            at,
            len,
            frame: frame.wrapping_add(1),
            print: 0xdead_beef_cafe_0001,
        });
        assert_eq!(super::fingerprint(at, len), small_print);
        // Matching `Armed` entry is consumed strictly once.
        super::LAST_UNCHANGED_PRINT.set(super::UnchangedPrint::Armed {
            at,
            len,
            frame,
            print: 0xdead_beef_cafe_0001,
        });
        assert_eq!(super::fingerprint(at, len), 0xdead_beef_cafe_0001);
        assert_eq!(super::fingerprint(at, len), small_print);
    }

    /// `committed` uses `views::shown_bytes` fast path when fully covered by
    /// views and still detects partially-mapped gaps accurately.
    #[test]
    fn committed_respects_views_and_gaps() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const BLOCK: usize = 64 << 10;
        // SAFETY: private test allocation, released before return.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), base.cast());
            assert_eq!(VirtualAlloc(base.add(2 * BLOCK).cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), base.add(2 * BLOCK).cast());
            let at = base as usize;
            crate::title_memory_view(at, BLOCK, 17, 0);
            crate::title_memory_view(at + 2 * BLOCK, BLOCK, 17, (2 * BLOCK) as u64);
            assert!(super::committed(base, BLOCK));
            assert!(super::committed(base.add(2 * BLOCK), BLOCK));
            assert!(!super::committed(base, 3 * BLOCK), "middle block is uncommitted");
            crate::views::views_gone(at, 3 * BLOCK);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn detile_parallel_matches_single_threaded_on_4k_bc7_and_footprints_cache_reuses_arc() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        // 4096x4096 BC7 = 16 MiB (>= 12 MiB parallel detile threshold).
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4096,
            height: 4096,
            depth: 1,
            mips: 1,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D,
        })
        .expect("valid 4K BC7 layout");
        let size = layout.size as usize;
        let tiled: Vec<u8> = (0..size).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8).collect();
        let pitch = (4096 / 4) * 16;
        let rows = 4096 / 4;
        let mut single = vec![0u8; pitch * rows];
        let mut parallel = vec![0u8; pitch * rows];
        layout.detile(&tiled, 0, 0, &mut single, pitch, pitch * rows).unwrap();
        layout.detile_parallel(&tiled, 0, 0, &mut parallel, pitch, pitch * rows, 4).unwrap();
        assert_eq!(single, parallel);
        if let Some(host) = crate::host::host() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4096,
                Height: 4096,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let a = super::cached_footprints(host, &desc, 0, 1).unwrap();
            let b = super::cached_footprints(host, &desc, 0, 1).unwrap();
            assert!(std::sync::Arc::ptr_eq(&a, &b));
        }
    }

    #[test]
    fn cached_layout_reuses_arc_and_distinguishes_desc_fields() {
        let mut raw_a = [0u32; 14];
        raw_a[0] = 3; // TEXTURE_2D
        raw_a[4] = 512; // width low
        raw_a[6] = 512; // height
        raw_a[7] = 1 | (1 << 16); // depth_or_array=1, mips=1
        raw_a[8] = 98; // DXGI_FORMAT_BC7_UNORM
        raw_a[9] = 1; // sample_count
        raw_a[11] = 0x100 | 10; // SW_64KB_D
        // Fill struct padding slots (words 1 and 13) with different garbage to
        // prove `layout_key` ignores padding bytes cleanly.
        let mut raw_a_pad = raw_a;
        raw_a[1] = 0x1111_2222;
        raw_a[13] = 0x3333_4444;
        raw_a_pad[1] = 0xaaaa_bbbb;
        raw_a_pad[13] = 0xcccc_dddd;
        let mut raw_b = raw_a;
        raw_b[8] = 87; // DXGI_FORMAT_B8G8R8A8_UNORM
        // SAFETY: `ResourceDesc` is `#[repr(C)]` 56 bytes matching `[u32; 14]`.
        let (desc_a, desc_a_pad, desc_b): (
            crate::resource::ResourceDesc,
            crate::resource::ResourceDesc,
            crate::resource::ResourceDesc,
        ) = unsafe {
            (
                std::ptr::from_ref(&raw_a).cast::<crate::resource::ResourceDesc>().read_unaligned(),
                std::ptr::from_ref(&raw_a_pad).cast::<crate::resource::ResourceDesc>().read_unaligned(),
                std::ptr::from_ref(&raw_b).cast::<crate::resource::ResourceDesc>().read_unaligned(),
            )
        };
        let la1 = super::cached_layout(&desc_a).expect("BC7 layout");
        let la2 = super::cached_layout(&desc_a_pad).expect("BC7 layout ignoring padding");
        let lb = super::cached_layout(&desc_b).expect("BGRA8 layout");
        assert!(std::sync::Arc::ptr_eq(&la1, &la2));
        assert!(!std::sync::Arc::ptr_eq(&la1, &lb));
        assert_ne!(la1.size, lb.size);
        let (sp_a, sp_size) = super::cached_single_plane_layout(&desc_a).expect("single-plane BC7 hit");
        assert!(std::sync::Arc::ptr_eq(&la1, &sp_a));
        assert_eq!(sp_size, la1.size);
        let remembered = super::remember_single_plane_layout(&desc_a, (*la1).clone(), la1.size);
        assert!(std::sync::Arc::ptr_eq(&la1, &remembered));
        // Multi-plane depth+stencil format (`DXGI_FORMAT_D24_UNORM_S8_UINT` = 45)
        // must populate `cached_layout` (plane 0) yet return `None` from `cached_single_plane_layout`.
        let mut raw_ds = raw_a;
        raw_ds[8] = 45;
        // SAFETY: `ResourceDesc` is `#[repr(C)]` 56 bytes matching `[u32; 14]`.
        let desc_ds: crate::resource::ResourceDesc =
            unsafe { std::ptr::from_ref(&raw_ds).cast::<crate::resource::ResourceDesc>().read_unaligned() };
        if super::cached_layout(&desc_ds).is_some() {
            assert!(super::cached_single_plane_layout(&desc_ds).is_none());
        }
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}
