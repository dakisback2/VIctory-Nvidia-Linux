//! Host texture copies, VRAM headroom accounting, aliasing, and idle sweeping.

use super::*;

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0"))
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
pub(super) fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
pub(super) static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    let new_base = base_level(&r.desc, first);
    if host.base == 0 || host.base <= new_base {
        return;
    }
    if crate::pool::reuse_only()
        && footprint(&r.desc.starting_at_level(new_base)).is_none_or(|f| f.size > crate::pool::max_reuse_bytes())
    {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
    drop(made);
    hosted_filled().remove(&(this as usize));
}

/// Number of replaced `HostTexture` wrappers waiting in `REPLACED` for the 1 s sweep.
#[cfg(windows)]
pub(crate) fn replaced_len() -> usize {
    REPLACED.try_lock().map_or(0, |r| r.len())
}

/// Exact live COM-lifetime VRAM bytes across all non-pooled committed host
/// textures (render targets, depth buffers, depth twins, and unpooled filled
/// textures), tracked until D3D12 releases the final COM reference.
#[cfg(windows)]
static COMMITTED_TEX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
pub(crate) fn committed_tex_bytes() -> u64 {
    COMMITTED_TEX_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
pub(super) fn track_committed_texture(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) {
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows::core::{GUID, HRESULT as WinHr, IUnknown, Interface};

    #[repr(C)]
    struct Guard {
        methods: &'static [*const (); 3],
        references: AtomicU32,
        bytes: u64,
    }
    struct Methods([*const (); 3]);
    // SAFETY: static function pointers only.
    unsafe impl Sync for Methods {}

    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> WinHr {
        const E_NOINTERFACE: WinHr = WinHr(0x8000_4002_u32 as i32);
        // SAFETY: COM contract arguments.
        unsafe {
            if out.is_null() {
                return WinHr(0x8000_4003_u32 as i32);
            }
            if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
                add_ref(this);
                *out = this;
                return WinHr(0);
            }
            *out = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: live `Guard` allocation while refcount > 0.
        unsafe { (*this.cast::<Guard>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: frees `Guard` on final COM release.
        unsafe {
            let left = (*this.cast::<Guard>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
            if left == 0 {
                let gone = Box::from_raw(this.cast::<Guard>());
                COMMITTED_TEX_BYTES.fetch_sub(gone.bytes, Ordering::Relaxed);
            }
            left
        }
    }

    static GUARD_VTABLE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);
    const KEY: GUID = GUID::from_u128(0x9c4a_1e72_8b31_4d59_a207_3f8c_6d1b_4e9a);
    let bytes = host_bytes(texture);
    if bytes == 0 {
        return;
    }
    COMMITTED_TEX_BYTES.fetch_add(bytes, Ordering::Relaxed);
    let raw = Box::into_raw(Box::new(Guard {
        methods: &GUARD_VTABLE.0,
        references: AtomicU32::new(1),
        bytes,
    }));
    // SAFETY: valid COM object with 1 initial ref consumed by `IUnknown::from_raw`;
    // `SetPrivateDataInterface` adds its own ref while `texture` lives (on error,
    // `object` drops here and subtracts `bytes` once).
    unsafe {
        let object = IUnknown::from_raw(raw.cast());
        let _ = texture.SetPrivateDataInterface(&KEY, &object);
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for diagnostics and
/// resource tracking. A texture leaves the table before it is freed.
#[cfg(windows)]
pub(super) static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Subset of [`TEXTURES`] containing only title-filled textures (`fills(&desc)`)
/// that currently hold a live `HostTexture` (`r.host.made.is_some()`).
/// Scanning this instead of the 150k+ entry `TEXTURES` table cuts `let_go_idle()`
/// from 15–38 ms down to sub-millisecond and removes `TEXTURES` lock contention.
/// Lock order: `TEXTURES` -> `HOSTED_FILLED` -> `r.host.made`.
#[cfg(windows)]
pub(super) static HOSTED_FILLED: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
pub(super) fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(windows)]
pub(super) fn hosted_filled() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    HOSTED_FILLED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
pub(super) static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Reverse map of [`alias_of`]: for each host-written target/UAV texture
/// (`source as usize`), the placed format-alias textures (`placed as usize`)
/// that lie in its memory and must receive GPU-side copies whenever `source`
/// is written, including for bindless `ResourceDescriptorHeap[]` readers.
/// Lock order: `PLACED_TEXTURES` -> `TEXTURES` -> `TARGETS_AT` -> `ALIASES_OF`.
#[cfg(windows)]
pub(super) static ALIASES_OF: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(windows)]
pub(super) fn alias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
pub(super) fn alias_whole() -> bool {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"))
}

/// Whether `R32_UINT`/`R32_TYPELESS` UAV textures are created with D3D12 relaxed
/// format casting (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP`) so placed `R9G9B9E5` aliases
/// share the source resource zero-copy instead of bouncing through a staging buffer
/// (`VICTORY_CASTABLE_ALIAS=0` disables).
#[cfg(windows)]
pub(super) fn castable_alias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CASTABLE_ALIAS").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
pub(super) fn castable_alias_format(source_format: u32, placed_format: u32) -> bool {
    const R32_TYPELESS: u32 = 39;
    const R32_UINT: u32 = 42;
    const R9G9B9E5_SHAREDEXP: u32 = 67;
    matches!(pc_format(source_format), R32_TYPELESS | R32_UINT)
        && pc_format(placed_format) == R9G9B9E5_SHAREDEXP
}

/// Clears `made` on placed textures that were zero-copy sharing a source
/// texture which has just been replaced or released. Caller must NOT hold
/// `TEXTURES`, `TARGETS_AT`, or `ALIASES_OF`.
#[cfg(windows)]
pub(super) fn detach_shared_aliases(placed: &[usize]) {
    use std::sync::atomic::Ordering::AcqRel;
    if placed.is_empty() {
        return;
    }
    let live = textures();
    for &p in placed {
        if !live.contains(&p) {
            continue;
        }
        let r = resource(p as This);
        if r.host.shared_alias.swap(false, AcqRel) {
            *r.host.made.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

/// Whether a texture description has a shape eligible for format-alias copies.
/// A level count of 0 asks for a full chain: not counted here.
#[cfg(any(windows, test))]
pub(super) fn alias_shape_ok(d: &ResourceDesc, whole: bool) -> bool {
    d.dimension != BUFFER
        && d.mip_levels >= 1
        && d.depth_or_array_size >= 1
        && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
        && d.sample_count <= 1
}

/// Whether `placed` (a read-only placed view texture) and `source` (a
/// host-written target/UAV texture at the same address) are compatible for a
/// GPU-side format-alias copy through a staging buffer.
#[cfg(any(windows, test))]
pub(super) fn alias_compatible(placed: &ResourceDesc, source: &ResourceDesc, whole: bool) -> bool {
    const DEPTH: u32 = 0x2;
    alias_shape_ok(placed, whole)
        && alias_shape_ok(source, whole)
        && source.dimension == placed.dimension
        && source.width == placed.width
        && source.height == placed.height
        && source.mip_levels == placed.mip_levels
        && source.depth_or_array_size == placed.depth_or_array_size
        && source.flags & DEPTH == 0
        && target_format(source.format) == source.format
        && element(source.format).is_some_and(|e| e.1 == 1 && Some(e) == element(placed.format))
}

/// Registers a newly created placed texture `placed` in [`ALIASES_OF`] if a
/// compatible host-written texture currently owns its address in [`TARGETS_AT`].
/// Caller must NOT hold `PLACED_TEXTURES`, `TARGETS_AT`, or `ALIASES_OF`.
#[cfg(windows)]
pub(super) fn register_placed_alias(placed: This) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if placed.is_null() || !alias_enabled() {
        return;
    }
    let whole = alias_whole();
    let r = resource(placed);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !alias_shape_ok(&r.desc, whole) {
        return;
    }
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&source) = targets.get(&(r.data() as u64)) else {
        return;
    };
    let o = resource(source as This);
    if !alias_compatible(&r.desc, &o.desc, whole) {
        return;
    }
    let mut aliases = ALIASES_OF.lock().unwrap_or_else(|e| e.into_inner());
    let list = aliases.entry(source).or_default();
    let p = placed as usize;
    if !list.contains(&p) {
        list.push(p);
    }
    o.host.has_aliases.store(true, Release);
    // Format-alias copies transfer all mips from `source`, so keep level 0.
    r.host.wanted.store(0, Relaxed);
}

/// Registers any already-known placed textures at `data` as format aliases of
/// the newly created host-written texture `source`.
/// Caller must NOT hold `PLACED_TEXTURES`, `TARGETS_AT`, or `ALIASES_OF`.
#[cfg(windows)]
pub(super) fn register_source_aliases(source: This, data: u64) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    const DEPTH: u32 = 0x2;
    if source.is_null() || !alias_enabled() {
        return;
    }
    let whole = alias_whole();
    let s = resource(source);
    if !alias_shape_ok(&s.desc, whole)
        || s.desc.flags & DEPTH != 0
        || target_format(s.desc.format) != s.desc.format
    {
        return;
    }
    let candidates: Vec<usize> = {
        let placed = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        placed
            .range((data, [0; 14])..=(data, [u32::MAX; 14]))
            .filter_map(|(_, &p)| {
                let pr = resource(p as This);
                (pr.host.placed.load(Relaxed)
                    && fills(&pr.desc)
                    && alias_compatible(&pr.desc, &s.desc, whole))
                .then_some(p)
            })
            .collect()
    };
    if candidates.is_empty() {
        return;
    }
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    if targets.get(&data) != Some(&(source as usize)) {
        return;
    }
    let mut aliases = ALIASES_OF.lock().unwrap_or_else(|e| e.into_inner());
    let list = aliases.entry(source as usize).or_default();
    for p in candidates {
        if !list.contains(&p) {
            list.push(p);
        }
        resource(p as This).host.wanted.store(0, Relaxed);
    }
    s.host.has_aliases.store(true, Release);
}

/// Fast lock-free check for whether `source` currently has any placed
/// format-alias views that need syncing after writes.
#[cfg(windows)]
pub(crate) fn has_aliases(source: This) -> bool {
    !source.is_null() && resource(source).host.has_aliases.load(std::sync::atomic::Ordering::Acquire)
}

/// Returns all live placed format-alias textures currently registered for
/// `source` (identified by address so callers need not dereference `source`).
#[cfg(windows)]
pub(crate) fn aliases_of_addr(source: usize) -> Vec<This> {
    let aliases = ALIASES_OF.lock().unwrap_or_else(|e| e.into_inner());
    aliases
        .get(&source)
        .map(|v| v.iter().map(|&p| p as This).collect())
        .unwrap_or_default()
}

/// Whether any live host-written target/UAV texture currently owns `address`.
#[cfg(windows)]
pub(crate) fn has_target_at(address: u64) -> bool {
    TARGETS_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !alias_enabled() {
        return None;
    }
    let whole = alias_whole();
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !alias_shape_ok(&r.desc, whole) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    let same = alias_compatible(&r.desc, &o.desc, whole);
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
pub(super) fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
pub(super) fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
pub(super) fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    {
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.is_some() {
            let now = crate::host::moment();
            if r.host.used.load(Relaxed) != now {
                r.host.used.store(now, Relaxed);
            }
            return made.clone();
        }
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
    }
    // Zero-copy relaxed format casting: if `this` is a placed `R9G9B9E5` alias
    // over a castable `R32_UINT`/`R32_TYPELESS` UAV target, share `source`'s
    // `HostTexture` directly instead of allocating a duplicate texture and
    // copying every subresource through a staging buffer.
    if r.host.placed.load(Relaxed)
        && castable_alias_enabled()
        && let Some(source) = alias_of(this)
        && castable_alias_format(resource(source).desc.format, r.desc.format)
        && let Some((src_copy, _)) = hosted(source, true)
        && src_copy.castable_r9g9b9e5
    {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.is_none() {
            *made = Some((src_copy, None));
            r.host.shared_alias.store(true, Release);
            crate::descriptor::texture_made(this as usize);
        }
        let now = crate::host::moment();
        if r.host.used.load(Relaxed) != now {
            r.host.used.store(now, Relaxed);
        }
        return made.clone();
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        const TEXTURE_2D: u32 = 3;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        if shape_fits && r.host.placed.load(Relaxed) && held_only() && alias_of(this).is_none() {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
        }
        let Some((texture, castable_r9g9b9e5, state)) =
            host_texture(&r.desc.starting_at_level(base), r.host.state, clear)
        else {
            if !crate::pool::is_reuse_deferred() {
                r.host.refused.store(true, Relaxed);
            }
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let mut host = HostTexture::new(texture, state);
        host.castable_r9g9b9e5 = castable_r9g9b9e5;
        host.base = base;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        let register_filled = host.filled;
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
        let now = crate::host::moment();
        if r.host.used.load(Relaxed) != now {
            r.host.used.store(now, Relaxed);
        }
        let out = made.clone();
        // Drop `r.host.made` before locking `HOSTED_FILLED` to maintain strict
        // lock order `HOSTED_FILLED` -> `r.host.made`.
        drop(made);
        if register_filled {
            hosted_filled().insert(this as usize);
        }
        return out;
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
pub(super) fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    let filled = KINDS[1].load(Relaxed);
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            // Do not subtract `pool::texture_room()`: match `let_go_idle()`'s
            // exact committed-VRAM measurement so `room()` pauses new uploads
            // before `vram_keep()` starts evicting.
            used + crate::shadow::card_room_kept() + targets_room_kept()
                < budget / 100 * room_percent()
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// Whether speculative bindless texture uploads may still reuse already-committed
/// free holes inside existing partially-filled pool blocks while committed VRAM
/// is at or above [`room`]'s ceiling. Placing into an existing block commits
/// zero new VRAM and lets live scene textures keep uploading instead of
/// starving behind fragmented pool heaps.
#[cfg(windows)]
pub(crate) fn pool_reuse_room(_memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    if let Some(limit) = limit {
        let filled = KINDS[1].load(Relaxed);
        if filled >= limit {
            return false;
        }
    }
    crate::pool::texture_reusable_bytes() >= 64 << 10
}

/// Like [`room`], for a one-shot decoration/ped texture bake whose inputs
/// cannot be retried later: allows creating required host textures up to an
/// emergency VRAM ceiling (`88%` of budget, ignoring speculative reserves)
/// so a bake never permanently bakes a stale or missing skin texture when
/// normal prefetching has paused at [`room_percent`].
#[cfg(windows)]
pub(crate) fn room_for_bake(memory: Option<[u64; 4]>) -> bool {
    if room(memory) {
        return true;
    }
    match memory {
        Some([budget, used, ..]) if budget > 0 => used < budget / 100 * room_percent().max(88),
        _ => true,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(2048 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    most.saturating_sub(targets)
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 78 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). Staying below
/// [`crate::host::vram_keep`]'s 80% eviction trigger keeps a hysteresis band
/// so uploads pause before eviction starts thrashing live textures and leaves
/// physical VRAM headroom for driver overhead, pipelines, and HWRT BVHs.
#[cfg(windows)]
pub(super) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(78, |percent| percent.clamp(50, 97))
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`, diagnostics builds
/// only; `draw/textures.rs` `card_accounting` says when, and hands over the
/// queue's side: `room` as the pass found it, `due` its counts, `never` and
/// `gone` the memory of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    let mut copies: Vec<(usize, ResourceDesc, u64)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push((r.data() as usize, r.desc, host.bytes)),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        for &(memory, desc, bytes) in &copies {
            c[0] += 1;
            c[1] += bytes;
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = match memory {
        Some([budget, used, ..]) if keep => {
            // Once the world has created its render targets (`>= 1 GiB`), do
            // not keep adding phantom `targets_room_kept()` inflation on top
            // of DXGI `CurrentUsage` when triggering eviction.
            let targets_alive = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
            let target_reserve = if targets_alive >= (1024 << 20) { 0 } else { targets_room_kept() };
            let used = used + crate::shadow::card_room_kept() + target_reserve;
            crate::host::vram_keep(budget, used)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let began = std::time::Instant::now();
    // Phase 1: scan ONLY `HOSTED_FILLED` (live filled HostTextures, ~4k-12k)
    // instead of the 150k+ `TEXTURES` set, and never hold any global lock
    // across `VirtualQuery` or `HostHeap` calls.
    const UNMAPPED_CHECK_LIMIT: usize = 2048;
    const UNMAPPED_IDLE_MS: u64 = 3_000;
    static UNMAPPED_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut unmapped_candidates: Vec<(usize, u64, usize)> = Vec::new();
    let mut next_unmapped_from = 0usize;
    {
        let mut all = hosted_filled();
        let mut stale_empty: Vec<usize> = Vec::new();
        let mut by_age: Vec<(u64, usize)> = Vec::new();
        if most != u64::MAX {
            for &at in all.iter() {
                // SAFETY: non-placed textures leave `HOSTED_FILLED` in `Drop for Resource`
                // under the same lock held here; placed textures live in `PLACED_TEXTURES`.
                let r = unsafe { &*(at as *const Resource) };
                let used = r.host.used.load(Relaxed);
                if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                    by_age.push((used & 0xffff_ffff, at));
                }
            }
            by_age.sort_unstable();
        }
        const PART: usize = 8192;
        static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
        let part = if most != u64::MAX {
            0
        } else if whole || idle_ms < 60_000 {
            usize::MAX
        } else {
            PART
        };
        let from = if part == PART { FROM.load(Relaxed) } else { 0 };
        let mut looked = 0;
        let scan: Vec<usize> = if most != u64::MAX {
            by_age.into_iter().map(|(_, at)| at).collect()
        } else {
            all.range(from..).take(part).copied().collect()
        };
        for at in scan {
            if bytes >= most {
                break;
            }
            looked += 1;
            if part == PART {
                FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
            }
            // SAFETY: as above.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) || crate::texture::host_wrote(at) {
                continue;
            }
            let (gone, is_empty) = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                match made.as_ref() {
                    None => (None, true),
                    Some((host, _)) => {
                        let idle = crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                            && std::sync::Arc::strong_count(host) == 1
                            && crate::host::references(&host.texture) == 1;
                        if idle && alias_of(at as This).is_none() {
                            // Under the lock: the next use must not find the staging
                            // state of the texture let go (it says "uploaded").
                            crate::texture::unstage(at as This);
                            r.host.wanted.store(u32::MAX, Relaxed);
                            (made.take(), true)
                        } else {
                            (None, false)
                        }
                    }
                }
            };
            if is_empty {
                stale_empty.push(at);
            }
            if let Some((host, _)) = gone {
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                went += 1;
                bytes += host.bytes;
                if first.is_none() {
                    first = Some(at);
                }
                crate::host::retire(host);
            }
        }
        for at in stale_empty {
            all.remove(&at);
        }
        // Collect a bounded batch of placed filled textures to probe for
        // unmapped backing memory (`mapped_bytes == 0`) completely outside
        // `HOSTED_FILLED` and `TEXTURES` locks, including textures still
        // pinned by static bindless slots in `HostHeap::kept`.
        let unmapped_from = UNMAPPED_FROM.load(Relaxed);
        let mut last_at = 0usize;
        for &at in all.range(unmapped_from..) {
            if unmapped_candidates.len() >= UNMAPPED_CHECK_LIMIT {
                break;
            }
            last_at = at;
            // SAFETY: placed textures live in `PLACED_TEXTURES` for the run.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used == 0
                || !r.host.placed.load(Relaxed)
                || !fills(&r.desc)
                || !crate::host::long_ago(used, UNMAPPED_IDLE_MS, IDLE_FRAMES)
                || crate::texture::host_wrote(at)
            {
                continue;
            }
            let len = footprint(&r.desc).map_or(1, |f| f.size as usize).max(1);
            unmapped_candidates.push((at, r.data() as u64, len));
        }
        if unmapped_candidates.len() >= UNMAPPED_CHECK_LIMIT {
            next_unmapped_from = last_at.saturating_add(1);
        }
    }
    UNMAPPED_FROM.store(next_unmapped_from, Relaxed);
    // Phase 2: outside ALL global locks, probe `VirtualQuery` (`mapped_bytes`)
    // and safely detach static bindless slots pinning unmapped textures before
    // verifying final COM refcount and retiring.
    let mut evicted_unmapped: Vec<usize> = Vec::new();
    for (at, addr, len) in unmapped_candidates {
        if alias_of(at as This).is_some() {
            continue;
        }
        // Fast path: check our in-memory physical-view map before issuing a
        // Win32/Wine `VirtualQuery` syscall (`mapped_bytes`).
        if crate::views::shown_bytes(addr as usize, len).is_some_and(|b| b > 0) {
            continue;
        }
        if crate::texture::mapped_bytes(addr as *const u8, len) > 0 {
            continue;
        }
        // SAFETY: placed texture lives in `PLACED_TEXTURES` for the run.
        let r = unsafe { &*(at as *const Resource) };
        let probe = {
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            made.as_ref().and_then(|(host, _)| {
                use windows::core::Interface;
                (crate::host::long_ago(r.host.used.load(Relaxed), UNMAPPED_IDLE_MS, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1)
                    .then(|| (host.texture.as_raw(), crate::host::references(&host.texture)))
            })
        };
        let Some((raw, refs)) = probe else {
            continue;
        };
        // Detach matching static bindless descriptor slots outside `r.host.made`
        // (maintaining strict lock order: `HostHeap::made` -> `r.host.made`).
        let detached = if refs > 1 {
            crate::descriptor::detach_placed_texture(addr, raw)
        } else {
            Vec::new()
        };
        let expected_refs = 1u32.saturating_add(detached.len() as u32);
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), UNMAPPED_IDLE_MS, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == expected_refs
            });
            if idle {
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                made.take()
            } else {
                None
            }
        };
        if !detached.is_empty() {
            crate::host::retire_resources(detached);
        }
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            evicted_unmapped.push(at);
            crate::host::retire(host);
        }
    }
    if !evicted_unmapped.is_empty() {
        let mut all = hosted_filled();
        for at in evicted_unmapped {
            all.remove(&at);
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
pub(super) fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(super) fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            castable_r9g9b9e5: false,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. Returns `(resource, castable_r9g9b9e5, initial_state)`.
#[cfg(windows)]
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, bool, u32)> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        let init = crate::host::legal_state(&t, crate::host::texture_state(state));
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some((t, false, init));
    }
    if crate::pool::reuse_only() && fills(desc) {
        crate::pool::note_reuse_deferred();
        return None;
    }
    // Relaxed format casting for `R32_UINT` / `R32_TYPELESS` UAV textures:
    // GTA 6 writes packed `R9G9B9E5` radiance into `R32_UINT` UAVs and samples
    // them via placed `R9G9B9E5_SHAREDEXP` SRVs. Creating the source resource
    // with `pCastableFormats` eliminates 100+ GPU staging-buffer copies/frame.
    const R32_TYPELESS: u32 = 39;
    const R32_UINT: u32 = 42;
    if host.relaxed_format_casting
        && castable_alias_enabled()
        && d.sample_count <= 1
        && d.flags & DEPTH == 0
        && d.flags & UNORDERED != 0
        && d.flags & DENY_SHADER_RESOURCE == 0
        && matches!(d.format, R32_TYPELESS | R32_UINT)
        && let Ok(device10) = host.device.cast::<ID3D12Device10>()
    {
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
            Alignment: d.alignment,
            Width: d.width,
            Height: d.height,
            DepthOrArraySize: d.depth_or_array_size,
            MipLevels: d.mip_levels,
            Format: DXGI_FORMAT(d.format as i32),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: d.sample_count,
                Quality: d.sample_quality,
            },
            Layout: D3D12_TEXTURE_LAYOUT(d.layout as i32),
            Flags: D3D12_RESOURCE_FLAGS(d.flags as i32),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        };
        let formats: &[DXGI_FORMAT] = if d.format == R32_TYPELESS {
            &[
                DXGI_FORMAT_R32_UINT,
                DXGI_FORMAT_R32_FLOAT,
                DXGI_FORMAT_R32_SINT,
                DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            ]
        } else {
            &[DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP]
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: valid `D3D12_RESOURCE_DESC1`, heap properties, castable formats, and output pointer.
        let made = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                crate::host::not_resident(),
                &desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                Some(formats),
                &mut texture,
            )
        };
        match made {
            Ok(()) => {
                if let Some(t) = texture {
                    if let Err(e) = crate::host::resident(&host.device, &t)
                        .and_then(|()| crate::host::mapped(&host.device))
                    {
                        tracing::warn!(error = %e, desc = ?d, "castable host texture is not resident");
                        return None;
                    }
                    crate::host::name(&t, || {
                        format!("texture {}x{} f{} flags {:#x} (castable)", d.width, d.height, d.format, d.flags)
                    });
                    track_committed_texture(&t);
                    return Some((t, true, 0));
                }
            }
            Err(e) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(error = %e, desc = ?d, "CreateCommittedResource3 castable texture failed; falling back to alias copy");
                });
            }
        }
    }
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout (checked size, same
    // fields); the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(
                crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
            ),
            // The same layout: format, then color or depth and stencil.
            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
            &mut texture,
        )
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, desc = ?d, "no host texture");
    }
    if made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    let t = texture?;
    let init = crate::host::legal_state(&t, crate::host::texture_state(state));
    crate::host::name(&t, || {
        format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
    });
    track_committed_texture(&t);
    Some((t, false, init))
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A texture's PC DXGI format; `None` for buffers.
pub(crate) fn texture_format(this: This) -> Option<u32> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| pc_format(r.desc.format))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

