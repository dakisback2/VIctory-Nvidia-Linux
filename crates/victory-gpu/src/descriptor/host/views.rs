use std::sync::Mutex;

use super::super::View;
use super::*;
use crate::host::host;


/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
pub(super) fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    pub(super) const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Thread-owned batch of `CBV_BATCH` (256) CPU-only staging view slots for
/// bulk `CreateConstantBufferView` + coalesced `CopyDescriptors` in
/// `descriptor::constant_slots`. Honors `VICTORY_VIEW_COPY=0`.
pub(super) fn staged_cbv_batch() -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, usize)> {
    const THREADS: u32 = 128;
    const CBV_BATCH: usize = 256;
    struct BatchStage {
        start: usize,
        step: usize,
        _heap: ID3D12DescriptorHeap,
    }
    // SAFETY: CPU-only descriptor heap; each thread owns a disjoint slice of `CBV_BATCH` slots.
    unsafe impl Send for BatchStage {}
    // SAFETY: as above.
    unsafe impl Sync for BatchStage {}
    static STAGE: std::sync::OnceLock<Option<BatchStage>> = std::sync::OnceLock::new();
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            // SAFETY: plain CPU-only descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: THREADS * CBV_BATCH as u32,
                    ..Default::default()
                })
            }
            .ok()?;
            // SAFETY: live heap, plain queries.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                )
            };
            Some(BatchStage {
                start,
                step,
                _heap: heap,
            })
        })
        .as_ref()?;
    let place = PLACE.try_with(|p| p.0).ok().flatten()? as usize;
    Some((
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: stage.start + place * CBV_BATCH * stage.step,
        },
        stage.step,
        CBV_BATCH,
    ))
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
pub(super) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The unsigned integer format with the layout of a 16-bit float or
/// signed integer format (one, two or four channels), if `format` is one.
pub(crate) fn half_format(format: u32) -> Option<u32> {
    match format {
        // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
        10 | 14 => Some(12),
        // R16G16_FLOAT and _SINT: R16G16_UINT.
        34 | 38 => Some(36),
        // R16_FLOAT and _SINT: R16_UINT.
        54 | 59 => Some(57),
        _ => None,
    }
}

/// `view` as a shader is shown it where it moves a buffer's 16-bit
/// channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`): a buffer view in a
/// 16-bit float or signed format, in the unsigned format of the same
/// layout, through which every 16-bit pattern is read and stored as it
/// is. `None` for every other view: the title's own serves (an unsigned
/// one already carries the bits; a texture can only be viewed in the
/// formats it was made for).
pub(crate) fn half_view(view: &View) -> Option<View> {
    // Buffer views: dimension 1 in the title's description of either kind.
    pub(super) const BUFFER: u32 = 1;
    match view {
        View::Shader(resource, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Shader(*resource, Some(desc)))
        }
        View::Unordered(resource, counter, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Unordered(*resource, *counter, Some(desc)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Placed(*unordered, *resource, desc))
        }
        _ => None,
    }
}

/// The format of `view`, a buffer view through which a shader moves
/// 16-bit channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`), if those integers
/// are not what the console gives: a format of wider channels, a
/// normalised one or a signed 8-bit one, whose values the console converts
/// to and from halves. `None` for the formats the integers serve exactly
/// (16 bits a channel of any kind, through [`half_view`] where needed, and
/// unsigned channels of fewer bits; the title's are 16-bit unsigned) and
/// for any other view.
pub(crate) fn half_inexact(view: &View) -> Option<u32> {
    // Buffer views: dimension 1 in the title's description of either kind.
    pub(super) const BUFFER: u32 = 1;
    // R16G16B16A16, R16G16 and R16 (float, unsigned, signed), then
    // R10G10B10A2, R8G8B8A8, R8G8 and R8 unsigned.
    pub(super) const EXACT: [u32; 13] = [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62];
    let format = match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == BUFFER => {
            desc[0]
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => desc[0],
        _ => return None,
    };
    (!EXACT.contains(&format)).then_some(format)
}

pub(super) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The format the host makes a typed buffer view of title memory in.
/// Translated shaders declare every typed buffer load and store as 32-bit
/// float (`bufferLoad.f32`/`bufferStore.f32` in `victory_shader`'s
/// `emit/lower.rs`), and a view in a 32-bit integer format may convert
/// between float and integer values on the way: a store of an integer's bits
/// as a float is written as the integer the float rounds to (zero for most),
/// where the console moves the bits. The float format of the same width
/// moves them unchanged and matches what the shader declares. Element sizes,
/// and so every offset taken from them, stay the same. The view-kind bits a
/// d16 store reads (`SLOT_STRIDES`) come from the title's own words, not
/// from this. (meeyao/victory-8gb-linux: meshlet culling appends packed
/// meshlet numbers to an `R32_UINT` list this way.)
pub(super) fn bit_exact_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R32G32B32A32_UINT | DXGI_FORMAT_R32G32B32A32_SINT => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_UINT | DXGI_FORMAT_R32G32B32_SINT => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_UINT | DXGI_FORMAT_R32G32_SINT => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT => DXGI_FORMAT_R32_FLOAT,
        other => other,
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
pub(super) fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// Console TLAS GPU VA for an RTAS SRV view, or `None` for any other view.
pub(super) fn tlas_view_va(view: &View) -> Option<u64> {
    pub(super) const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => None,
    }
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    pub(super) const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
pub(super) fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// Single-pass decode of a buffer view's `(range_start, range_len, extent_base, extent_width, (stride, raw, format))`.
fn buffer_view_info(view: &View) -> Option<(u64, u64, u64, u64, (u32, bool, u32))> {
    const BUFFER: u32 = 1;
    let (base, width, words, unordered): (u64, u64, &[u32; 10], bool) = match view {
        View::Shader(r, Some(desc)) if desc[1] == BUFFER => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            (data as u64, len, desc, false)
        }
        View::Unordered(r, _, Some(desc)) if desc[1] == BUFFER => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            (data as u64, len, desc, true)
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
            desc[..10].try_into().ok()?,
            *unordered,
        ),
        _ => return None,
    };
    let (first, count, stride, raw, format) = if unordered {
        let d = uav_desc(words);
        // SAFETY: buffer UAV union member.
        let b = unsafe { d.Anonymous.Buffer };
        (
            b.FirstElement,
            b.NumElements,
            b.StructureByteStride,
            b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
            d.Format.0 as u32,
        )
    } else {
        let d = srv_desc(words);
        // SAFETY: buffer SRV union member.
        let b = unsafe { d.Anonymous.Buffer };
        (
            b.FirstElement,
            b.NumElements,
            b.StructureByteStride,
            b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
            d.Format.0 as u32,
        )
    };
    let element = if stride > 0 {
        u64::from(stride)
    } else if raw {
        4
    } else {
        let bytes = crate::resource::element(format).map(|(b, _)| b);
        if unordered { bytes? } else { bytes.unwrap_or(0) }
    };
    let address = base + first * element;
    let len = u64::from(count) * element;
    Some((address, len, base, width, (stride, raw, format)))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len, base, width, elements) = buffer_view_info(view)?;
    if len == 0 {
        return None;
    }
    let shadow = if view_extent()
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        shadow
    } else {
        crate::shadow::find(address, len)?
    };
    let shadow = view_home_exact(&shadow, address, len, elements).unwrap_or(shadow);
    Some((shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
pub(super) fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
pub(super) fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
pub(super) fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
pub(super) fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

pub(super) fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    if let Some(home) = view_home_exact(&shadow, start, u64::from(own.NumElements) * unit, kind) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    desc.Format = bit_exact_format(desc.Format);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
pub(super) fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let mut address = address;
    if let Some(home) = view_home_exact(&shadow, start, u64::from(own.NumElements) * unit, kind) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let buf_desc = unsafe { shadow.buffer.GetDesc() };
    if buf_desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    desc.Format = bit_exact_format(desc.Format);
    let width = buf_desc.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
pub(super) fn fits(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    castable_r9g9b9e5: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // Relaxed format casting: `R32_UINT`/`R32_TYPELESS` UAV textures created
    // with `pCastableFormats` including `R9G9B9E5_SHAREDEXP` (67) accept direct
    // `R9G9B9E5_SHAREDEXP` SRVs without overwriting the view format.
    if castable_r9g9b9e5 && !unordered && view == 67 && matches!(own, 39 | 42) {
        return true;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
pub(super) fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
pub(super) fn constant_bytes(size: u32) -> u32 {
    pub(super) const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Result of copying or creating a per-frame cached CPU SRV descriptor for
/// a `View::Shader` texture object ([`copy_cached_object_srv`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CachedSrv {
    /// Cached CPU descriptor was copied directly into the destination slot
    /// while holding the shard lock.
    Copied,
    /// Host refused the view (`fits` returned false); caller should write null.
    Refused,
    /// Caching disabled (`VICTORY_VIEW_COPY=0`), unavailable, stale frame, or shard full.
    Bypass,
}

/// Writes an SRV of texture object `resource` (`copy`) into `at`. Returns `true`
/// if created, `false` if the host refuses the view format/flags.
pub(super) fn make_object_texture_srv(
    device: &ID3D12Device,
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc: &Option<[u32; 10]>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    let texture = &copy.texture;
    // The title's views of textures with a stencil plane, as it
    // describes them (format, dimension, component mapping, a
    // pad, then first level, levels, plane): each distinct one
    // once. They say how its shaders read the stencil plane
    // (the lighting takes each pixel's material class and its
    // "inside a room" bit from it).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: a live resource.
        let own = unsafe { texture.GetDesc() }.Format.0;
        if matches!(own, 19..=22 | 44..=47) {
            static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                seen.push((own, *desc));
                tracing::info!(
                    ?resource,
                    texture_format = own,
                    view = ?desc,
                    "shader view of a depth-stencil texture"
                );
            }
        }
    }
    let mut desc = desc.as_ref().map(srv_desc);
    if copy.castable_r9g9b9e5
        && crate::resource::texture_format(resource) == Some(67)
    {
        match &mut desc {
            Some(d) if d.Format == DXGI_FORMAT_UNKNOWN => {
                d.Format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
            }
            None => {
                // SAFETY: a live texture.
                let td = unsafe { texture.GetDesc() };
                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    ..Default::default()
                };
                match td.Dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                        d.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                            MipLevels: u32::from(td.MipLevels),
                            ..Default::default()
                        };
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D if td.DepthOrArraySize > 1 => {
                        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                        d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                            MipLevels: u32::from(td.MipLevels),
                            ArraySize: u32::from(td.DepthOrArraySize),
                            ..Default::default()
                        };
                    }
                    _ => {
                        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                        d.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                            MipLevels: u32::from(td.MipLevels),
                            ..Default::default()
                        };
                    }
                }
                desc = Some(d);
            }
            _ => {}
        }
    }
    if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false, copy.castable_r9g9b9e5) {
        return false;
    }
    if copy.base > 0
        && let Some(desc) = &mut desc
    {
        from_base(desc, copy.base);
    }
    // SAFETY: a live texture and a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(
            texture,
            desc.as_ref().map(std::ptr::from_ref),
            at,
        )
    };
    true
}

type SrvCacheMap = std::collections::HashMap<
    (u64, u64),
    u32,
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

struct SrvShardState {
    frame: u64,
    next: u32,
    map: SrvCacheMap,
}

#[repr(align(64))]
struct SrvShard(std::sync::RwLock<SrvShardState>);

/// Process-wide 16-shard `RwLock` CPU-only SRV cache shared across all
/// `victory-records`, `victory-thin`, and submitting threads.
///
/// Stores zero `ID3D12Resource` handles (never pins VRAM) and clears each shard
/// lazily when `frame` advances. Keyed by `(view_key, copy.serial)` where
/// `HostTexture::serial` is monotonically unique per `ID3D12Resource` creation
/// with immutable `base`/`castable_r9g9b9e5`, making ABA impossible even while
/// `frame == 0`. `CopyDescriptorsSimple` executes while holding the shard lock,
/// preventing any frame-rollover race on the source slot.
pub(super) struct SharedSrvCache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    shards: [SrvShard; Self::SHARDS],
}

// SAFETY: CPU-only descriptor heap partitioned into `SHARDS` disjoint regions;
// every access to shard `s`'s slots holds `shards[s]`'s `RwLock` (read for
// immutable copies, write for creation/rollover).
unsafe impl Send for SharedSrvCache {}
// SAFETY: as above.
unsafe impl Sync for SharedSrvCache {}

impl SharedSrvCache {
    pub(super) const SHARDS: usize = 16;
    pub(super) const SHARD_SLOTS: u32 = 512;

    pub(super) fn new(host: &crate::host::Host) -> Option<Self> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: Self::SHARDS as u32 * Self::SHARD_SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .ok()?;
        // SAFETY: live heap, plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind) as usize,
            )
        };
        let shards = std::array::from_fn(|_| {
            SrvShard(std::sync::RwLock::new(SrvShardState {
                frame: u64::MAX,
                next: 0,
                map: SrvCacheMap::with_capacity_and_hasher(64, Default::default()),
            }))
        });
        Some(Self {
            _heap: heap,
            start,
            step,
            shards,
        })
    }

    #[inline]
    fn shard_index(key: u64) -> usize {
        ((key as usize) ^ ((key >> 32) as usize)) & (Self::SHARDS - 1)
    }

    #[inline]
    fn slot(&self, shard: usize, idx: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + (shard * Self::SHARD_SLOTS as usize + idx as usize) * self.step,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_or_create(
        &self,
        device: &ID3D12Device,
        key: u64,
        resource: crate::object::This,
        copy: &crate::resource::HostTexture,
        desc: &Option<[u32; 10]>,
        frame: u64,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> CachedSrv {
        let s_idx = Self::shard_index(key);
        let cache_key = (key, copy.serial);
        {
            let shard = self.shards[s_idx].0.read().unwrap_or_else(|e| e.into_inner());
            if shard.frame == frame
                && let Some(&idx) = shard.map.get(&cache_key)
            {
                let src = self.slot(s_idx, idx);
                // SAFETY: `src` stays immutable while this shard's read guard is
                // held; `dst` is an in-bounds caller-locked destination slot.
                unsafe {
                    device.CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                }
                return CachedSrv::Copied;
            }
            if shard.frame != u64::MAX && frame < shard.frame {
                return CachedSrv::Bypass;
            }
        }
        let mut shard = self.shards[s_idx].0.write().unwrap_or_else(|e| e.into_inner());
        if shard.frame != frame {
            if shard.frame != u64::MAX && frame < shard.frame {
                return CachedSrv::Bypass;
            }
            shard.frame = frame;
            shard.next = 0;
            shard.map.clear();
        }
        if let Some(&idx) = shard.map.get(&cache_key) {
            let src = self.slot(s_idx, idx);
            // SAFETY: holding this shard's write guard; `src` is live and `dst` is caller-locked.
            unsafe {
                device.CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
            return CachedSrv::Copied;
        }
        if shard.next >= Self::SHARD_SLOTS {
            return CachedSrv::Bypass;
        }
        let idx = shard.next;
        let handle = self.slot(s_idx, idx);
        if !make_object_texture_srv(device, resource, copy, desc, handle) {
            return CachedSrv::Refused;
        }
        shard.next = idx + 1;
        shard.map.insert(cache_key, idx);
        // SAFETY: `handle` was just populated under this shard's write guard;
        // `dst` is an in-bounds caller-locked destination slot.
        unsafe {
            device.CopyDescriptorsSimple(1, dst, handle, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
        CachedSrv::Copied
    }

    #[cfg(test)]
    pub(super) fn entry_count(&self, key: u64) -> usize {
        self.shards[Self::shard_index(key)]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .map
            .len()
    }
}

/// Copies a cached per-frame CPU SRV descriptor for `View::Shader(resource, desc)`
/// into `dst` (creating and caching it on first miss in the process-wide 16-shard
/// [`SharedSrvCache`]).
pub(super) fn copy_cached_object_srv(
    key: u64,
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc: &Option<[u32; 10]>,
    frame: u64,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> CachedSrv {
    static COPY_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*COPY_ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_COPY").is_none_or(|v| v != "0")) {
        return CachedSrv::Bypass;
    }
    let Some(host) = host() else {
        return CachedSrv::Bypass;
    };
    static CACHE: std::sync::OnceLock<Option<SharedSrvCache>> = std::sync::OnceLock::new();
    let Some(cache) = CACHE.get_or_init(|| SharedSrvCache::new(host)).as_ref() else {
        return CachedSrv::Bypass;
    };
    cache.copy_or_create(&host.device, key, resource, copy, desc, frame, dst)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
pub(super) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
pub(super) fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                if !make_object_texture_srv(device, resource, &copy, desc, at) {
                    return None;
                }
                Some(Some(copy.texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else if let Some(desc) = desc
                && desc[1] == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
                && crate::hwrt::active()
            {
                let console_tlas_va = u64::from(desc[4]) | u64::from(desc[5]) << 32;
                if let Some((host_va, kept)) = crate::hwrt::tlas_for_descriptor(console_tlas_va) {
                    let host_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_UNKNOWN,
                        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            RaytracingAccelerationStructure:
                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: host_va },
                        },
                    };
                    // SAFETY: valid descriptor slot and host TLAS address.
                    unsafe {
                        device.CreateShaderResourceView(
                            None::<&ID3D12Resource>,
                            Some(&host_desc),
                            at,
                        );
                    }
                    Some(Some(kept))
                } else {
                    None
                }
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, false) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let mut desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            desc.Filter = crate::sampler::filter_for_host(desc.Filter, host.aniso_point_mip_supported);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, host.aniso_point_mip_supported);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
pub(super) fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    let lost = base.saturating_sub(t.MostDetailedMip);
    t.MostDetailedMip = t.MostDetailedMip.saturating_sub(base);
    if t.MipLevels != u32::MAX {
        t.MipLevels = t.MipLevels.saturating_sub(lost).max(1);
    }
    t.ResourceMinLODClamp = (t.ResourceMinLODClamp - base as f32).max(0.0);
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
pub(super) fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    pub(super) fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
pub(super) fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
pub(super) fn keep_shown() -> u8 {
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
pub(super) static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(super) fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
pub(super) fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
pub(super) fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The 12-byte `[tag, i, generation]` record headers last seen of a heap, held
/// ([`HostHeap::copied_begin`]). Storing only the 12-byte header cuts the
/// comparison array by 62.5% (7.3 MiB vs 19.4 MiB) and ignores trailing bytes
/// that `HostHeap::mirror` never reads.
pub(crate) struct Copied<'a> {
    pub(super) at: *mut [u32; 3],
    pub(super) len: usize,
    pub(super) step: usize,
    pub(super) _held: std::sync::MutexGuard<'a, Vec<[u32; 3]>>,
}

// SAFETY: the entries are reached through `changes_headers*` alone, whose
// callers take slot ranges disjoint from one another; the guard stays with the
// thread that holds it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// Compares the 12-byte `[tag, i, generation]` headers of `records` (`step`
    /// bytes per slot from `first` on) copied into a staging buffer against the
    /// last-seen headers, updating them and appending `(slot, header)` to `out`.
    ///
    /// # Safety
    /// No other concurrent call overlaps `[first, first + records.len() / step)`.
    pub(crate) unsafe fn changes_headers(
        &self,
        first: u32,
        records: &[u8],
        out: &mut Vec<(u32, [u32; 3])>,
    ) {
        let start = first as usize;
        let count = (records.len() / self.step).min(self.len.saturating_sub(start));
        if count == 0 {
            return;
        }
        // SAFETY: within `self.len`; caller guarantees disjoint slot ranges.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(start), count) };
        changed_headers(last, &records[..count * self.step], self.step, first, out);
    }

    /// Zero-copy direct comparison of `count` live title descriptor slots
    /// (`step` bytes each, starting at 4-byte-aligned `base`) pinned under
    /// `watch::title_memory_reading_now()` + `views::shown_bytes()`.
    ///
    /// # Safety
    /// - `[base, base + count * step)` must remain mapped and readable for the
    ///   entire call, with `base` 4-byte aligned and `step >= 12 && step % 4 == 0`.
    /// - No other concurrent call overlaps `[first, first + count)`.
    pub(crate) unsafe fn changes_headers_live(
        &self,
        first: u32,
        base: *const u8,
        count: usize,
        out: &mut Vec<(u32, [u32; 3])>,
    ) {
        let start = first as usize;
        let count = count.min(self.len.saturating_sub(start));
        if count == 0 {
            return;
        }
        // SAFETY: within `self.len`; caller guarantees disjoint slot ranges and live memory.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(start), count) };
        // SAFETY: caller's preconditions on `base`, `count`, and `step`.
        unsafe { changed_headers_live(last, base, self.step, first, out) };
    }
}

/// Packs two little-endian `u32` header words into one `u64` for fast comparison.
#[inline(always)]
fn pack_u32_pair(w0: u32, w1: u32) -> u64 {
    u64::from(w0) | (u64::from(w1) << 32)
}

/// Compares 12-byte `[tag, i, generation]` headers of `step`-byte records in
/// `records` against `last`, updating `last` and appending `(slot, header)` to
/// `out` for every slot whose header changed.
pub(super) fn changed_headers(
    last: &mut [[u32; 3]],
    records: &[u8],
    step: usize,
    first: u32,
    out: &mut Vec<(u32, [u32; 3])>,
) {
    if step < 12 {
        return;
    }
    let count = last.len().min(records.len() / step);
    let base = records.as_ptr();
    #[cfg(target_endian = "little")]
    if step == 32 {
        let mut idx = 0usize;
        while idx + 4 <= count {
            // SAFETY: `idx + 4 <= count` and `step == 32`, so `(idx + 3) * 32 + 12 <= records.len()`.
            let (c0_01, c0_2, c1_01, c1_2, c2_01, c2_2, c3_01, c3_2) = unsafe {
                let p = base.add(idx * 32);
                (
                    p.cast::<u64>().read_unaligned(),
                    p.add(8).cast::<u32>().read_unaligned(),
                    p.add(32).cast::<u64>().read_unaligned(),
                    p.add(40).cast::<u32>().read_unaligned(),
                    p.add(64).cast::<u64>().read_unaligned(),
                    p.add(72).cast::<u32>().read_unaligned(),
                    p.add(96).cast::<u64>().read_unaligned(),
                    p.add(104).cast::<u32>().read_unaligned(),
                )
            };
            let o0 = last[idx];
            let o1 = last[idx + 1];
            let o2 = last[idx + 2];
            let o3 = last[idx + 3];
            let d0 = (pack_u32_pair(o0[0], o0[1]) ^ c0_01) | u64::from(o0[2] ^ c0_2);
            let d1 = (pack_u32_pair(o1[0], o1[1]) ^ c1_01) | u64::from(o1[2] ^ c1_2);
            let d2 = (pack_u32_pair(o2[0], o2[1]) ^ c2_01) | u64::from(o2[2] ^ c2_2);
            let d3 = (pack_u32_pair(o3[0], o3[1]) ^ c3_01) | u64::from(o3[2] ^ c3_2);
            if (d0 | d1 | d2 | d3) != 0 {
                if d0 != 0 {
                    let cur = [c0_01 as u32, (c0_01 >> 32) as u32, c0_2];
                    last[idx] = cur;
                    out.push((first + idx as u32, cur));
                }
                if d1 != 0 {
                    let cur = [c1_01 as u32, (c1_01 >> 32) as u32, c1_2];
                    last[idx + 1] = cur;
                    out.push((first + idx as u32 + 1, cur));
                }
                if d2 != 0 {
                    let cur = [c2_01 as u32, (c2_01 >> 32) as u32, c2_2];
                    last[idx + 2] = cur;
                    out.push((first + idx as u32 + 2, cur));
                }
                if d3 != 0 {
                    let cur = [c3_01 as u32, (c3_01 >> 32) as u32, c3_2];
                    last[idx + 3] = cur;
                    out.push((first + idx as u32 + 3, cur));
                }
            }
            idx += 4;
        }
        while idx < count {
            // SAFETY: `idx < count` and `step == 32`, so `idx * 32 + 12 <= records.len()`.
            let (c01, c2) = unsafe {
                let p = base.add(idx * 32);
                (
                    p.cast::<u64>().read_unaligned(),
                    p.add(8).cast::<u32>().read_unaligned(),
                )
            };
            let o = last[idx];
            if ((pack_u32_pair(o[0], o[1]) ^ c01) | u64::from(o[2] ^ c2)) != 0 {
                let cur = [c01 as u32, (c01 >> 32) as u32, c2];
                last[idx] = cur;
                out.push((first + idx as u32, cur));
            }
            idx += 1;
        }
        return;
    }
    for (idx, old) in last[..count].iter_mut().enumerate() {
        // SAFETY: `idx < count` and `step >= 12`, so `idx * step + 12 <= records.len()`.
        let cur = unsafe {
            let p = base.add(idx * step);
            [
                p.cast::<u32>().read_unaligned(),
                p.add(4).cast::<u32>().read_unaligned(),
                p.add(8).cast::<u32>().read_unaligned(),
            ]
        };
        if *old != cur {
            *old = cur;
            out.push((first + idx as u32, cur));
        }
    }
}

/// Live-memory variant of [`changed_headers`] reading each header word via
/// relaxed atomic loads so concurrent title writes to the same heap page cause
/// neither Rust data-race UB nor torn word reads. Uses a 4-slot unrolled
/// `AtomicU64 + AtomicU32` fast path for standard 32-byte-strided 8-byte-aligned
/// D3D12 descriptor heaps (93%+ unchanged slots take 1 combined branch per 4 slots).
///
/// # Safety
/// `[base, base + last.len() * step)` must be mapped and readable for the call,
/// `base` must be 4-byte aligned, and `step >= 12 && step.is_multiple_of(4)`.
pub(super) unsafe fn changed_headers_live(
    last: &mut [[u32; 3]],
    base: *const u8,
    step: usize,
    first: u32,
    out: &mut Vec<(u32, [u32; 3])>,
) {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    debug_assert!(step >= 12 && step.is_multiple_of(4) && (base as usize).is_multiple_of(4));
    #[cfg(target_endian = "little")]
    if step == 32 && (base as usize).is_multiple_of(8) {
        let count = last.len();
        let mut idx = 0usize;
        while idx + 4 <= count {
            // SAFETY: `idx + 4 <= count`, `step == 32`, `base` is 8-byte aligned
            // inside the caller-verified mapped range, and every slot starts on an
            // 8-byte boundary so `AtomicU64` at +0/+32/+64/+96 and `AtomicU32` at
            // +8/+40/+72/+104 are properly aligned and in bounds.
            let (c0_01, c0_2, c1_01, c1_2, c2_01, c2_2, c3_01, c3_2) = unsafe {
                let p = base.add(idx * 32);
                (
                    (*p.cast::<AtomicU64>()).load(Relaxed),
                    (*p.add(8).cast::<AtomicU32>()).load(Relaxed),
                    (*p.add(32).cast::<AtomicU64>()).load(Relaxed),
                    (*p.add(40).cast::<AtomicU32>()).load(Relaxed),
                    (*p.add(64).cast::<AtomicU64>()).load(Relaxed),
                    (*p.add(72).cast::<AtomicU32>()).load(Relaxed),
                    (*p.add(96).cast::<AtomicU64>()).load(Relaxed),
                    (*p.add(104).cast::<AtomicU32>()).load(Relaxed),
                )
            };
            let o0 = last[idx];
            let o1 = last[idx + 1];
            let o2 = last[idx + 2];
            let o3 = last[idx + 3];
            let d0 = (pack_u32_pair(o0[0], o0[1]) ^ c0_01) | u64::from(o0[2] ^ c0_2);
            let d1 = (pack_u32_pair(o1[0], o1[1]) ^ c1_01) | u64::from(o1[2] ^ c1_2);
            let d2 = (pack_u32_pair(o2[0], o2[1]) ^ c2_01) | u64::from(o2[2] ^ c2_2);
            let d3 = (pack_u32_pair(o3[0], o3[1]) ^ c3_01) | u64::from(o3[2] ^ c3_2);
            if (d0 | d1 | d2 | d3) != 0 {
                if d0 != 0 {
                    let cur = [c0_01 as u32, (c0_01 >> 32) as u32, c0_2];
                    last[idx] = cur;
                    out.push((first + idx as u32, cur));
                }
                if d1 != 0 {
                    let cur = [c1_01 as u32, (c1_01 >> 32) as u32, c1_2];
                    last[idx + 1] = cur;
                    out.push((first + idx as u32 + 1, cur));
                }
                if d2 != 0 {
                    let cur = [c2_01 as u32, (c2_01 >> 32) as u32, c2_2];
                    last[idx + 2] = cur;
                    out.push((first + idx as u32 + 2, cur));
                }
                if d3 != 0 {
                    let cur = [c3_01 as u32, (c3_01 >> 32) as u32, c3_2];
                    last[idx + 3] = cur;
                    out.push((first + idx as u32 + 3, cur));
                }
            }
            idx += 4;
        }
        while idx < count {
            // SAFETY: `idx < count`, `step == 32`, `base` is 8-byte aligned inside
            // the caller-verified mapped range.
            let (c01, c2) = unsafe {
                let p = base.add(idx * 32);
                (
                    (*p.cast::<AtomicU64>()).load(Relaxed),
                    (*p.add(8).cast::<AtomicU32>()).load(Relaxed),
                )
            };
            let o = last[idx];
            if ((pack_u32_pair(o[0], o[1]) ^ c01) | u64::from(o[2] ^ c2)) != 0 {
                let cur = [c01 as u32, (c01 >> 32) as u32, c2];
                last[idx] = cur;
                out.push((first + idx as u32, cur));
            }
            idx += 1;
        }
        return;
    }
    let stride_u32 = step / 4;
    let words = base.cast::<AtomicU32>();
    for (idx, old) in last.iter_mut().enumerate() {
        // SAFETY: `idx < last.len()`, `stride_u32 >= 3`, and `words` is 4-byte aligned
        // within the caller-verified mapped range.
        let cur = unsafe {
            let p = words.add(idx * stride_u32);
            [
                (*p).load(Relaxed),
                (*p.add(1)).load(Relaxed),
                (*p.add(2)).load(Relaxed),
            ]
        };
        if *old != cur {
            *old = cur;
            out.push((first + idx as u32, cur));
        }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
#[cfg(test)]
pub(super) fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    pub(super) const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}



/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
pub(super) fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    pub(super) const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
pub(super) fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
pub(super) fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
pub(super) fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    pub(super) const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
/// Permanent 18-descriptor CPU-only heap holding pre-created immutable null
/// views across all SRV dimensions, CBV, and UAV dimensions so clearing or
/// deferring any slot (`make_null`, `clear_twin`, `null_raw_at`, `null_raw_uav_at`,
/// `null_for`) performs a single `CopyDescriptorsSimple` instead of calling
/// `Create*View` + copy thousands of times per frame.
struct NullViews {
    _heap: ID3D12DescriptorHeap,
    base: usize,
    step: usize,
}

// SAFETY: non-shader-visible CPU descriptor heap read immutably after init.
unsafe impl Send for NullViews {}
// SAFETY: descriptors inside the CPU-only heap are never mutated after init.
unsafe impl Sync for NullViews {}

impl NullViews {
    const BUFFER_SRV: usize = 0;
    /// Texture SRVs for D3D12_SRV_DIMENSION 2..=10 (`dim - 2`).
    const TEX_SRV_BASE: usize = 1;
    const TEX2D_SRV: usize = Self::TEX_SRV_BASE + 2; // dim == 4
    const CBV: usize = 10;
    const BUFFER_UAV: usize = 11;
    const RAW_BUFFER_UAV: usize = 12;
    const TEX1D_UAV: usize = 13;
    const TEX1D_ARRAY_UAV: usize = 14;
    const TEX2D_UAV: usize = 15;
    const TEX2D_ARRAY_UAV: usize = 16;
    const TEX3D_UAV: usize = 17;
    const COUNT: u32 = 18;

    #[inline]
    fn handle(&self, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.base + slot * self.step,
        }
    }
}

fn cached_null_views() -> Option<&'static NullViews> {
    static CACHED: std::sync::OnceLock<Option<NullViews>> = std::sync::OnceLock::new();
    CACHED
        .get_or_init(|| {
            let host = host()?;
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: plain non-shader-visible CPU descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: NullViews::COUNT,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
            .ok()?;
            // SAFETY: live heap.
            let (base, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(kind) as usize,
                )
            };
            let at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + slot * step };
            null_buffer_view(at(NullViews::BUFFER_SRV));
            for dim in 2..=10u32 {
                let mut w = [0u32; 10];
                w[1] = dim;
                null_like(&w, at(NullViews::TEX_SRV_BASE + (dim - 2) as usize));
            }
            let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            let buf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            let raw_buf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let tex_uavs = [
                (NullViews::TEX1D_UAV, Some(D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32)),
                (NullViews::TEX1D_ARRAY_UAV, Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32)),
                (NullViews::TEX2D_UAV, Some(D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32)),
                (NullViews::TEX2D_ARRAY_UAV, Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32)),
                (NullViews::TEX3D_UAV, Some(D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32)),
            ];
            // SAFETY: slots inside our CPU-only heap; null resource allowed with desc.
            unsafe {
                host.device.CreateConstantBufferView(Some(&cbv), at(NullViews::CBV));
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&buf_uav),
                    at(NullViews::BUFFER_UAV),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&raw_buf_uav),
                    at(NullViews::RAW_BUFFER_UAV),
                );
                for (slot, dim) in tex_uavs {
                    let uav = null_uav_desc(dim);
                    host.device.CreateUnorderedAccessView(
                        None::<&ID3D12Resource>,
                        None::<&ID3D12Resource>,
                        Some(&uav),
                        at(slot),
                    );
                }
            }
            Some(NullViews {
                _heap: heap,
                base,
                step,
            })
        })
        .as_ref()
}

pub(super) fn cached_null_view() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    cached_null_views().map(|n| n.handle(NullViews::TEX2D_SRV))
}

pub(super) fn cached_null_buffer_view() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    cached_null_views().map(|n| n.handle(NullViews::BUFFER_SRV))
}

pub(super) fn cached_null_raw_uav() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    cached_null_views().map(|n| n.handle(NullViews::RAW_BUFFER_UAV))
}

/// Returns a pre-created immutable CPU null descriptor matching `null_for(view)`.
pub(super) fn cached_null_for(view: &View) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    let nulls = cached_null_views()?;
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let slot = match view {
        View::Unordered(r, _, desc) => {
            if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) {
                NullViews::BUFFER_UAV
            } else {
                match desc.map(|d| D3D12_UAV_DIMENSION(d[1] as i32)) {
                    Some(D3D12_UAV_DIMENSION_TEXTURE1D) => NullViews::TEX1D_UAV,
                    Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => NullViews::TEX1D_ARRAY_UAV,
                    Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => NullViews::TEX2D_ARRAY_UAV,
                    Some(D3D12_UAV_DIMENSION_TEXTURE3D) => NullViews::TEX3D_UAV,
                    _ => NullViews::TEX2D_UAV,
                }
            }
        }
        View::Placed(true, resource, desc) => {
            if resource[0] == 1 {
                NullViews::BUFFER_UAV
            } else {
                match D3D12_UAV_DIMENSION(desc[1] as i32) {
                    D3D12_UAV_DIMENSION_TEXTURE1D => NullViews::TEX1D_UAV,
                    D3D12_UAV_DIMENSION_TEXTURE1DARRAY => NullViews::TEX1D_ARRAY_UAV,
                    D3D12_UAV_DIMENSION_TEXTURE2DARRAY => NullViews::TEX2D_ARRAY_UAV,
                    D3D12_UAV_DIMENSION_TEXTURE3D => NullViews::TEX3D_UAV,
                    _ => NullViews::TEX2D_UAV,
                }
            }
        }
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            NullViews::BUFFER_SRV
        }
        View::Placed(false, resource, _) if resource[0] == 1 => NullViews::BUFFER_SRV,
        View::Shader(_, Some(desc)) => {
            if (2..=10).contains(&desc[1]) {
                NullViews::TEX_SRV_BASE + (desc[1] - 2) as usize
            } else {
                NullViews::TEX2D_SRV
            }
        }
        View::Placed(false, _, desc) => {
            if (2..=10).contains(&desc[1]) {
                NullViews::TEX_SRV_BASE + (desc[1] - 2) as usize
            } else {
                NullViews::TEX2D_SRV
            }
        }
        View::Constant(..) => NullViews::CBV,
        _ => NullViews::TEX2D_SRV,
    };
    Some(nulls.handle(slot))
}

pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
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
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}
