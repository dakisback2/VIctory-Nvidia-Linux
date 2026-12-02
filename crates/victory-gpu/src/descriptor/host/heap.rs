use std::sync::Mutex;

use super::super::{VIEW_TAG, View, view_at};
use super::*;
use crate::host::host;

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Integer format flags (`VIEW_INTEGER` / `VIEW_SIGNED`) for a host DXGI format.
pub(super) fn integer_format_kind(format: u32) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// Host DXGI format of a non-buffer texture view, if known (lock-free).
pub(super) fn texture_view_format(view: &View) -> Option<u32> {
    pub(super) const BUFFER: u32 = 1;
    let (resource, explicit, unordered) = match view {
        View::Shader(r, desc) if desc.is_none_or(|d| d[1] != BUFFER) => {
            (*r, desc.map_or(0, |d| d[0]), false)
        }
        View::Unordered(r, _, desc) if desc.is_none_or(|d| d[1] != BUFFER) => {
            (*r, desc.map_or(0, |d| d[0]), true)
        }
        View::Placed(_, resource, desc) if resource[0] != BUFFER => {
            let fmt = if desc[0] != 0 { desc[0] } else { resource[8] };
            return (fmt != 0).then(|| crate::resource::pc_format(fmt));
        }
        _ => return None,
    };
    if explicit != 0 {
        return Some(crate::resource::pc_format(explicit));
    }
    let fmt = crate::resource::texture_format(resource as crate::object::This)?;
    let fmt = if unordered && fmt == 67 {
        crate::resource::target_format(fmt)
    } else {
        fmt
    };
    (fmt != 0).then_some(fmt)
}

/// Bytes per element (buffers only) and typed integer format bits (buffers and
/// textures) of a view, decoded in a single pass; `(None, 0)` if neither applies.
pub(super) fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    let Some((stride, raw, format)) = view_elements(view) else {
        let kind = texture_view_format(view).map_or(0, integer_format_kind);
        return (None, kind);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        integer_format_kind(format)
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
pub(super) fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
pub(super) fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
pub(super) fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
pub(super) fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    pub(super) const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
pub(super) fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
pub(super) fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
pub(super) fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// If the buffer view of `[start, start + len)` lies off `shadow`'s element
/// alignment ([`off_elements`]), returns an exact shadow copy of the view's own
/// bytes; returns `None` when `shadow` itself should be used (avoiding atomic
/// `Arc::clone` on the 99.99% common path).
pub(super) fn view_home_exact(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let offset = shadow.offset_in(start).map(|_| shadow.offset(start))?;
    if !view_bytes() {
        return None;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return None;
    }
    crate::shadow::exact(start, len)
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
pub(super) static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
pub(super) const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
pub(super) const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
pub(super) const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
pub(super) fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). 2^18 ran out in the title's bigger places (session
/// play-1125-0127: 27,000 to 35,000 tables a frame, up to 3,285 of them
/// refused, with 2,639 indirect draws and dispatches).
pub(super) fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DYNAMIC << 2)
    });
    if null < PORTABLE_VIEWS {
        // A host heap capped at 1,000,000 views (NVIDIA; the title asks for
        // 1,245,184) ran these out with the fast settings: 1,100-4,800 of
        // 12,000-16,600 tables a frame refused, each a dropped draw
        // (trustno1's NVIDIA fork). `VICTORY_DYNAMIC_SLOTS` takes more of
        // them from the title's slots kept in place (tables past those are
        // made afresh here anyway), at most half the heap; there 524,288
        // left 0-33 refused a frame.
        static CAPPED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *CAPPED.get_or_init(|| {
            let asked = std::env::var("VICTORY_DYNAMIC_SLOTS").ok().and_then(|v| v.trim().parse::<u32>().ok());
            let slots = capped_dynamic_slots(asked, null);
            if slots != DYNAMIC {
                tracing::info!(slots, title_in_place = null - slots, "dynamic descriptor slots on a capped view heap (VICTORY_DYNAMIC_SLOTS)");
            }
            slots
        });
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

/// [`dynamic_slots`] on a capped view heap ending at `null`, for a value
/// of `VICTORY_DYNAMIC_SLOTS`: `393,216` (`3 << 17`) on 1M-view heaps unless
/// explicitly overridden (leaving `~606k` title in-place slots while giving
/// +50% dynamic headroom for world-entry frames under `VICTORY_THIN=1`), and
/// clamped to `[DYNAMIC, max(null / 2, DYNAMIC)]`.
pub(super) fn capped_dynamic_slots(asked: Option<u32>, null: u32) -> u32 {
    const CAPPED_DEFAULT: u32 = 3 << 17;
    let default = if null >= 900_000 { CAPPED_DEFAULT } else { DYNAMIC };
    asked.unwrap_or(default).clamp(DYNAMIC, (null / 2).max(DYNAMIC))
}

/// Number of title slots mirrored in-place by a host heap created with
/// `(sampler, count)` given the already-probed `view_heap_limit()` (returns
/// `count` before probing or for sampler heaps). Used by `descriptor::create_heap`
/// so write-watch/page-guards are never installed over unmirrored per-draw table
/// slots past the 1M heap cap.
pub(crate) fn fitted_count(sampler: bool, count: u32) -> u32 {
    if sampler {
        return count;
    }
    let null = victory_shader::emit::view_heap_limit();
    if null == 0 {
        return count;
    }
    let extra = dynamic_slots(count, null);
    if count.saturating_add(extra) <= null {
        count
    } else {
        null.saturating_sub(extra)
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let h = HostHeap {
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            waiting_placed: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count + extra).map(|_| Mutex::new(None)).collect(),
            kept_present: Slots::new((count + extra) as usize),
            next: Mutex::new((0, DynamicBits::new(extra as usize))),
            released: std::sync::Condvar::new(),
            waiters: std::sync::atomic::AtomicU32::new(0),
            wait_gate: DynamicWaitGate::default(),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            stride_shadow: if sampler {
                Box::new([])
            } else {
                let len = ((count + extra) as usize).min(victory_shader::emit::SLOT_STRIDES_COUNT as usize);
                (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()
            },
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            in_textures: Slots::new(if sampler { 0 } else { count as usize }),
            in_placed: Slots::new(if sampler { 0 } else { count as usize }),
            in_tabled_placed: Slots::new(if sampler { 0 } else { count as usize }),
            in_tlas: Slots::new(if sampler { 0 } else { count as usize }),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            tabled_placed: Mutex::default(),
            has_tlas_slots: std::sync::atomic::AtomicBool::new(false),
            tlas_slots: Mutex::default(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    pub(super) fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    pub(super) fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
pub(super) fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// Tries once to allocate `n` consecutive free dynamic slots (view heaps
    /// only), without waiting or logging on refusal.
    pub(crate) fn try_dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n_usize = n as usize;
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let found = if enough {
            taken.find_run(cursor, n_usize)
        } else {
            None
        };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            return None;
        };
        taken.mark_range(first, n_usize);
        self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n_usize) % end) as u32;
        Some(self.count + first as u32)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let found = self.try_dynamic(n);
        if found.is_none() && !self.sampler && n > 0 && n <= self.dynamic {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
        }
        found
    }

    /// Like [`HostHeap::dynamic`], but when the pool is temporarily full
    /// (for example while `VICTORY_THIN=1` workers translate frames ahead of
    /// the GPU and `VICTORY_ASYNC_SUBMIT=1` queues earlier lists), wakes the
    /// submit queue, settles flights, and waits up to a short bound for
    /// [`HostHeap::release`] to return slots instead of dropping draws.
    ///
    /// Guards against circular self-starvation: if no GPU flights or
    /// submit-lane work are active to release slots (because `victory-submit`
    /// is waiting on the currently blocked list(s) to finish translating),
    /// breaks out quickly and marks the current release epoch exhausted so
    /// remaining draws on the blocked list fail fast instead of stalling
    /// 400 ms per draw and tripping the title's 30-second hang watchdog.
    pub(crate) fn dynamic_or_wait(&self, n: u32) -> Option<u32> {
        if let Some(first) = self.try_dynamic(n) {
            return Some(first);
        }
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        // Reclaim any already-completed flights or ready held queues before
        // consulting the fast-fail gate or stalling.
        crate::queue::release_held(false);
        if crate::host::drain_landed() > 0
            && let Some(first) = self.try_dynamic(n)
        {
            return Some(first);
        }
        let mut epoch = self.wait_gate.epoch();
        if self.wait_gate.should_fast_fail(epoch, crate::host::flying()) {
            self.note_dynamic_refused(n, 0, true);
            return None;
        }
        let started = std::time::Instant::now();
        let deadline = std::time::Duration::from_millis(200);
        let idle_limit = std::time::Duration::from_millis(15);
        crate::queue::line_moved();
        if crate::host::flying() {
            crate::host::settle_for_fence();
        }
        let mut idle_since: Option<std::time::Instant> = None;
        loop {
            if let Some(first) = self.try_dynamic(n) {
                static RESCUED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let rescued = RESCUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if rescued < 4 || (rescued + 1).is_power_of_two() {
                    tracing::info!(
                        n,
                        rescued = rescued + 1,
                        waited_ms = started.elapsed().as_millis() as u64,
                        free = self.free.load(std::sync::atomic::Ordering::Relaxed),
                        "waited for dynamic descriptor slots to be released"
                    );
                }
                return Some(first);
            }
            let now_epoch = self.wait_gate.epoch();
            if now_epoch != epoch {
                epoch = now_epoch;
                idle_since = None;
            }
            let elapsed = started.elapsed();
            if elapsed >= deadline {
                break;
            }
            let flying = crate::host::flying();
            if !flying {
                crate::queue::release_held(false);
                if crate::host::drain_landed() > 0 {
                    continue;
                }
            }
            let line_active = crate::queue::line_active();
            if !flying && !line_active {
                let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                if since.elapsed() >= idle_limit {
                    break;
                }
            } else {
                idle_since = None;
            }
            crate::queue::line_moved();
            let slice = (deadline - elapsed).min(std::time::Duration::from_millis(5));
            let guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let still_blocked = self.free.load(std::sync::atomic::Ordering::Relaxed) < n
                || n >= self.too_long.load(std::sync::atomic::Ordering::Relaxed);
            if still_blocked {
                self.waiters.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _ = self.released.wait_timeout(guard, slice);
                self.waiters.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                drop(guard);
            }
            if !crate::host::relay() && crate::host::flying() {
                crate::host::settle_for_fence();
            }
        }
        if !crate::host::flying() {
            self.wait_gate.mark_exhausted(epoch);
        }
        self.note_dynamic_refused(n, started.elapsed().as_millis() as u64, false);
        None
    }

    pub(super) fn note_dynamic_refused(&self, n: u32, waited_ms: u64, fast_fail: bool) {
        static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if count <= 4 || count.is_power_of_two() {
            tracing::warn!(
                n,
                refused_total = count,
                free = self.free.load(std::sync::atomic::Ordering::Relaxed),
                waited_ms,
                fast_fail,
                flying = crate::host::flying(),
                "no free dynamic descriptor slots: a table is not made"
            );
        }
    }

    /// Whether dynamic slots are below 1/3 free: pause speculative translation
    /// of unsubmitted `VICTORY_THIN=1` lists so submitted lists keep headroom.
    pub(crate) fn dynamic_tight(&self) -> bool {
        if self.sampler || self.dynamic == 0 {
            return false;
        }
        self.free.load(std::sync::atomic::Ordering::Relaxed) < self.dynamic / 3
    }

    /// Whether dynamic slots are below 1/4 free or fragmented enough that
    /// medium tables fail (`too_long <= 64`): pace new title submissions until
    /// earlier GPU flights release their dynamic slots.
    pub(crate) fn dynamic_low(&self) -> bool {
        if self.sampler || self.dynamic == 0 {
            return false;
        }
        self.free.load(std::sync::atomic::Ordering::Relaxed) < self.dynamic / 4
            || self.too_long.load(std::sync::atomic::Ordering::Relaxed) <= 64
    }

    /// Lock-free `(used, total)` dynamic descriptor slots for the performance overlay.
    pub(crate) fn dynamic_usage(&self) -> (u32, u32) {
        if self.sampler || self.dynamic == 0 {
            return (0, 0);
        }
        let free = self.free.load(std::sync::atomic::Ordering::Relaxed).min(self.dynamic);
        (self.dynamic - free, self.dynamic)
    }

    /// Waits up to `timeout` for [`HostHeap::release`] to return dynamic slots.
    /// Returns `true` if any slots were released or headroom recovered.
    pub(crate) fn wait_dynamic_release(&self, timeout: std::time::Duration) -> bool {
        if self.sampler || self.dynamic == 0 {
            return false;
        }
        let before = self.wait_gate.epoch();
        let guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if self.wait_gate.epoch() != before || !self.dynamic_low() {
            return true;
        }
        self.waiters.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.released.wait_timeout(guard, timeout);
        self.waiters.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        self.wait_gate.epoch() != before || !self.dynamic_low()
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let (again, fresh, census) = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            textures.due_parts_and_census(frame, max > 0)
        };
        (if max == 0 { Vec::new() } else { finish_due(again, fresh, max) }, census)
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.lock().unwrap_or_else(|e| e.into_inner()).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => {
                if textures.done(index, write) {
                    self.in_textures.remove(index);
                }
            }
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        if !self.in_textures.contains(index) {
            return None;
        }
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// See [`TextureQueue::is_due`].
    pub(crate) fn texture_slot_is_due(&self, index: u32, frame: u64) -> bool {
        if !self.in_textures.contains(index) {
            return false;
        }
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).is_due(index, frame)
    }

    /// See [`TextureQueue::bake_rechecks`].
    pub(crate) fn texture_slots_bake_rechecks(&self, frame: u64, max_age: u64) -> Vec<(u32, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).bake_rechecks(frame, max_age)
    }

    /// See [`TextureQueue::has_recent_rechecks`].
    pub(crate) fn has_recent_rechecks(&self, frame: u64, max_age: u64) -> bool {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).has_recent_rechecks(frame, max_age)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// If a held slot still pins a different placed texture whose backing title
    /// memory has already been unmapped, releases that dead host copy and shows
    /// the neutral/null stand-in so `let_go_idle` can reclaim its VRAM and the
    /// slot does not display an unrelated texture indefinitely while waiting.
    pub(crate) fn release_unmapped_kept(&self, index: u32, handle: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        if key == 0 {
            return;
        }
        let _made = self.made.lock(index);
        let Some(shown) = self.made.get(index).filter(|&s| s != 0 && s != key) else {
            return;
        };
        let (Some(old), Some(new)) = (
            view_at(shown as u32, (shown >> 32) as u32),
            view_at(key as u32, (key >> 32) as u32),
        ) else {
            return;
        };
        if same_placed_texture(&old, &new) {
            return;
        }
        let View::Placed(false, old_res, old_desc) = old else {
            return;
        };
        if old_res[0] == 1 {
            return;
        }
        let addr = u64::from(old_desc[10]) | u64::from(old_desc[11]) << 32;
        let first = crate::resource::first_mip(&old_desc);
        let len = crate::resource::placed_bytes_from(&old_res, first).unwrap_or(1);
        if crate::texture::mapped_bytes(addr as *const u8, len as usize) > 0 {
            return;
        }
        self.quick_is(index, 0);
        self.made.set(index, 0);
        let kept = if show_after() {
            let kept = self.write_neutral_for(index, &new);
            LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
            kept
        } else {
            self.write_null_for(index, &new);
            None
        };
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, kept);
        STALE[4].fetch_add(1, Relaxed);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        if !self.in_textures.contains(index) {
            return 0;
        }
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
            self.in_textures.put_locked(slot);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
            self.in_textures.put_locked(slot);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    pub(super) fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes placed-texture slots (both already uploaded and backed-off
    /// first-upload slots) touched by recent physical-page writes
    /// (DirectStorage completions) immediately (`due = frame`) right before a
    /// one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame);
            self.in_textures.put_locked(slot);
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    pub(super) fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
            self.in_textures.put_locked(slot);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Makes again the host slots of placed textures whose host copy changed
    /// since the last call ([`levels_changed`]).
    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        {
            let tabled_placed = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            for &start in &starts {
                slots.extend(tabled_placed.slots_at(start));
            }
        }
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None, true);
    }

    /// Tracks an in-place texture re-upload on `list` whose host slot already
    /// points to the record at `handle`, so a concurrent decoration bake on
    /// another `VICTORY_THIN=1` worker promotes the upload before sampling it
    /// without queuing a redundant post-submit descriptor flip into `FLIPS`.
    pub(crate) fn texture_slot_pending_upload(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None, false);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()), true);
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    pub(super) fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = self.write_neutral_for(index, &view);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = crate::descriptor::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    pub(super) fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>, needs_flip: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        push_pending_list_flip(PendingListFlip {
            id,
            origin,
            flip: Flip { after: 0, heap, index, handle, key, late },
            needs_flip,
        });
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some((mut flip, needs_flip)) = take_pending_list_flip(guard.id()) else {
                return;
            };
            if !needs_flip {
                return;
            }
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any already-submitted deferred slot flip or view remake for this
    /// heap requires settling in-flight GPU submissions before exposing real
    /// textures to a one-shot decoration bake draw. Unsubmitted
    /// `PENDING_LIST_FLIPS` are promoted directly by
    /// [`HostHeap::take_pending_list_flips`] and do not need GPU settles.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        push_pending_list_flip(item);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        let mut flipped = 0;
        let mut late_flipped = 0;
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    pub(super) fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => self.write_null_for(index, &view),
            None => self.write_cached_null_view(index),
        }
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    pub(super) fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    pub(super) fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, std::sync::atomic::Ordering::SeqCst);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            if tabled_out() && self.in_textures.contains(index) {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
                self.in_textures.remove(index);
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    pub(super) fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    pub(super) fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    pub(super) fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        if !texture {
            if self.in_textures.contains(index) {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if self.in_textures.remove(index) {
                    textures.remove(index);
                }
            }
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        if !read_now {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            // Dekker publish-then-check against `tabled_in`: set `in_textures`
            // first and issue a `SeqCst` fence before re-reading `tabled_stamp`
            // so a concurrent `tabled_in` cannot miss the newly queued slot.
            self.in_textures.put_locked(index);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            if seen && tabled_out() && self.tabled_stamp(index) == now | TABLED_READ {
                if self.in_textures.remove(index) {
                    textures.remove(index);
                }
                return;
            }
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else if self.in_textures.contains(index) {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_textures.remove(index) {
                textures.remove(index);
            }
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all_mod(part, parts)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Fast path of [`HostHeap::note_buffer`] when clearing slot `index` to null
    /// (skips `View` matching and updates `SLOT_STRIDES` once).
    pub(super) fn note_buffer_null(&self, index: u32) {
        if self.sampler {
            return;
        }
        if self.in_textures.contains(index) {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_textures.remove(index) {
                textures.remove(index);
            }
        }
        if self.in_placed.contains(index) {
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_placed.remove(index) {
                placed.forget(index);
            }
        }
        if self.in_tabled_placed.contains(index) {
            let mut tp = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_tabled_placed.remove(index) {
                tp.forget(index);
            }
        }
        self.write_stride(index, 0);
        if self.buffers.remove(index) {
            self.changed.put(index);
        }
    }

    /// Fast path of [`HostHeap::note_buffer`] for a `View::Shader(resource, desc)`
    /// whose `HostTexture` copy is already resolved (skips redundant `buffer_bytes`,
    /// `placed_view`, and `view_elements` checks and never produces placed stale slots).
    pub(super) fn note_buffer_object_texture(
        &self,
        index: u32,
        resource: crate::object::This,
        desc: &Option<[u32; 10]>,
        seen: bool,
        frame: u64,
    ) {
        if self.sampler {
            return;
        }
        OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let texture = crate::resource::title_fills(resource);
        self.queue_texture(index, texture, seen, if texture { frame } else { 0 });
        if self.in_placed.contains(index) {
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_placed.remove(index) {
                placed.forget(index);
            }
        }
        if self.in_tabled_placed.contains(index) {
            let mut tp = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_tabled_placed.remove(index) {
                tp.forget(index);
            }
        }
        let kind = match desc {
            Some(d) if d[0] != 0 => integer_format_kind(crate::resource::pc_format(d[0])),
            _ => crate::resource::texture_format(resource)
                .filter(|&f| f != 0)
                .map_or(0, integer_format_kind),
        };
        self.write_stride(index, kind);
        if self.buffers.remove(index) {
            self.changed.put(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    pub(super) fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Only queue texture objects the title itself fills (`title_fills`):
        // render targets, depth buffers, UAV textures, and null SRVs hold host
        // contents and were immediately evicted on dequeue after locking
        // `self.textures` twice across recording/sync threads.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::resource::title_fills(*r as crate::object::This)
            }
            _ => false,
        };
        let frame = if texture { crate::frame::current() } else { 0 };
        self.queue_texture(index, texture, seen, frame);
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says. Tabled static slots
        // still register their address in `tabled_placed` so `detach_placed_texture`
        // and `texture_views_remade` never miss pinned `ID3D12Resource`s.
        let mut tabled_placed_addr: Option<u64> = None;
        let placed_view = match view {
            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if self.tabled_lately(index, frame) {
                    tabled_placed_addr = Some(at);
                    None
                } else {
                    // (And the level the view starts at: word 4 of a texture
                    // view's description, after format, dimension, mapping
                    // and a pad.)
                    let mip0 = crate::resource::first_mip(desc);
                    let held = if mip0 == 0 {
                        None
                    } else {
                        Some(crate::resource::placed_bytes_from(resource, mip0))
                    };
                    Some((resource, at, desc[4], held))
                }
            }
            _ => None,
        };
        let stale = if let Some((resource, start, first, held_opt)) = placed_view {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            match placed.bytes(resource) {
                Some(bytes) => {
                    let end = start.saturating_add(bytes);
                    let held = match held_opt {
                        None => end,
                        Some(h) => h.map_or(u64::MAX, |h| start.saturating_add(h)),
                    };
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    self.in_placed.put_locked(index);
                    for &slot in &stale {
                        self.in_placed.remove(slot);
                    }
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    if self.in_placed.remove(index) {
                        placed.forget(index);
                    }
                    Vec::new()
                }
            }
        } else if self.in_placed.contains(index) {
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_placed.remove(index) {
                placed.forget(index);
            }
            Vec::new()
        } else {
            Vec::new()
        };
        if let Some(at) = tabled_placed_addr {
            let mut tp = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            tp.note(index, at);
            self.in_tabled_placed.put_locked(index);
        } else if self.in_tabled_placed.contains(index) {
            let mut tp = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_tabled_placed.remove(index) {
                tp.forget(index);
            }
        }
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                self.in_textures.remove(slot);
                textures.remove(slot);
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        let was = if stride.is_some() {
            self.buffers.put_locked(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table, skipping the
    /// Write-Combined store when our cached CPU shadow already holds `word`.
    #[inline]
    pub(super) fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            if let Some(cached) = self.stride_shadow.get(index as usize) {
                if cached.load(std::sync::atomic::Ordering::Relaxed) == word {
                    return;
                }
                cached.store(word, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), releasing any host resources pinned in `self.kept` for those
    /// slots so idle textures and shadow buffers can be evicted promptly.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        // Release `self.kept` BEFORE marking the dynamic slots free so the
        // slots remain exclusively owned by this caller during clearing and
        // `kept` is never locked inside `self.next`. `kept_present` skips empty
        // slots (e.g. unused dynamic slab tails) 64 at a time without locking.
        let slot_end = (first.saturating_add(n)).min(self.count + self.dynamic);
        let mut retired = Vec::new();
        self.kept_present.for_each_in(first..slot_end, |index| {
            self.keep_batched(index, None, &mut retired);
        });
        if !retired.is_empty() {
            crate::host::retire_resources(retired);
        }
        let woke = {
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let end = (at.saturating_add(n)).min(self.dynamic) as usize;
            let given = guard.1.clear_range(at as usize, end.saturating_sub(at as usize));
            if given > 0 {
                self.free.fetch_add(given, std::sync::atomic::Ordering::Release);
                self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                self.wait_gate.note_released();
                if self.waiters.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                    self.released.notify_all();
                }
                true
            } else {
                false
            }
        };
        if woke {
            crate::list::thin::wake_on_release();
        }
    }

    /// Detaches any static bindless descriptor slots at title texture address
    /// `addr` that currently pin `target_raw` (an unmapped placed texture),
    /// replacing those slots with null descriptors and returning the detached
    /// `ID3D12Resource` handles for the caller to verify final COM refcount and
    /// retire safely. Never acquires any `resource` lock.
    pub(crate) fn detach_placed_texture(
        &self,
        addr: u64,
        target_raw: *mut std::ffi::c_void,
    ) -> Vec<ID3D12Resource> {
        use windows::core::Interface;
        if self.sampler {
            return Vec::new();
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.slots_at(addr)
        };
        {
            let tabled_placed = self.tabled_placed.lock().unwrap_or_else(|e| e.into_inner());
            slots.extend(tabled_placed.slots_at(addr));
        }
        if slots.is_empty() {
            return Vec::new();
        }
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        let mut detached = Vec::new();
        for slot in slots {
            let _made = self.made.lock(slot);
            if !self
                .kept_in(slot)
                .is_some_and(|r| r.as_raw() == target_raw)
            {
                continue;
            }
            self.quick_is(slot, 0);
            let key = self.made.get(slot).unwrap_or(0);
            self.made.set(slot, 0);
            if key != 0 {
                match view_at(key as u32, (key >> 32) as u32) {
                    Some(view) => self.write_null_for(slot, &view),
                    None => self.write_cached_null_view(slot),
                }
            } else {
                self.write_cached_null_view(slot);
            }
            self.clear_twin(slot);
            self.write_stride(slot, 0);
            if let Some(old) = self.swap_kept(slot, None) {
                detached.push(old);
            }
            STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        detached
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    #[cfg(test)]
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let mut retired = Vec::new();
        self.make_at_batched(index, view, &mut retired);
        crate::host::retire_resources(retired);
    }

    /// Batched variant of [`HostHeap::make_at`] that accumulates deduplicated
    /// replaced resources in `retired` so the caller retires them under a single lock.
    pub(crate) fn make_at_batched(&self, index: u32, view: &View, retired: &mut Vec<ID3D12Resource>) {
        let kept = make_twinned(view, self.at(index), self.twin(index));
        if kept.is_none() {
            self.write_null_for(index, view);
        } else {
            self.put(index);
        }
        if self.has_raw_twins() {
            self.twin_made(index, kept.is_some() && twinned(view));
        }
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        self.keep_batched(index, kept.flatten(), retired);
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]).
    #[cfg(test)]
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        let mut retired = Vec::new();
        let listed = self.make_listed_batched(recording, words, index, &mut retired);
        crate::host::retire_resources(retired);
        listed
    }

    /// Batched variant of [`HostHeap::make_listed`] that accumulates deduplicated
    /// replaced resources in `retired` and performs a single table lookup on hit.
    pub(crate) fn make_listed_batched(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.recording = recording;
                views.next = 0;
                views.made.clear();
            }
            let twins = self.has_raw_twins() && (index as usize) < self.twins.len();
            if let Some(existing) = views.made.get(&words)
                && (!twins || existing.twin || !twinned(&existing.view))
            {
                self.copy_from(index, views.slot(existing.at));
                if twins {
                    if existing.twin {
                        self.copy_from(self.raw + index, views.slot(existing.at + 1));
                        self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        self.clear_twin(index);
                    }
                }
                self.write_stride(index, existing.stride_word);
                self.keep_ref_batched(index, existing.kept.as_ref(), retired);
                return Some(existing.listed);
            }
            let view = super::view_at(words[1], words[2])?;
            // (A constant buffer's bytes are copied for each draw; an RTAS
            // view's host GPU VA may change after a TLAS build in the same list.)
            if matches!(view, View::Constant(..)) || tlas_view_va(&view).is_some() {
                return None;
            }
            // Only create and reserve a raw twin slot when this host heap
            // actually maintains raw twins (`raw_twins=true`). On NVIDIA's 1M
            // capped view heap (`raw_twins=false`), skipping twin creation
            // eliminates ~31,825 wasted D3D12 view creations/frame and doubles
            // per-recording `ListViews` capacity.
            let make_twin = twins && twinned(&view);
            let slots_needed = 1 + u32::from(make_twin);
            let at = views.next;
            if at + slots_needed > ListViews::SLOTS {
                return None;
            }
            let twin_slot = make_twin.then(|| views.slot(at + 1));
            let kept = make_twinned(&view, views.slot(at), twin_slot)?;
            views.next = at + slots_needed;
            let stride_word = view_stride_word(&view);
            let listed = Listed {
                kind: crate::draw::view_kind(&view),
                texture: is_texture_view(&view),
                ready: (0, 0, false),
                tabled: None,
            };
            self.copy_from(index, views.slot(at));
            if twins {
                if make_twin {
                    self.copy_from(self.raw + index, views.slot(at + 1));
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.clear_twin(index);
                }
            }
            self.write_stride(index, stride_word);
            self.keep_ref_batched(index, kept.as_ref(), retired);
            views.made.insert(
                words,
                ListView { view, at, twin: make_twin, stride_word, kept, listed },
            );
            Some(listed)
        })
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    pub(super) fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

}
