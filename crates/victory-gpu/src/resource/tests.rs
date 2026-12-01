use super::*;
#[cfg(not(windows))]
use super::host::{alias_compatible, texture_floor_bytes};
use crate::object::slot;

/// `VICTORY_E5_TARGETS`: R16G16B16A16_FLOAT stands in for R9G9B9E5
/// targets only when the switch names it; R11G11B10_FLOAT does
/// otherwise, whatever else it says.
#[test]
fn r9g9b9e5_targets_stand_in_as_the_switch_says() {
    assert_eq!(e5_stand_in_for(None), 26);
    assert_eq!(e5_stand_in_for(Some("r11g11b10")), 26);
    assert_eq!(e5_stand_in_for(Some("r16g16b16a16")), 10);
    assert_eq!(e5_stand_in_for(Some("R16G16B16A16")), 10);
    for other in ["", "0", "1", "r11g11b10 ", " r16g16b16a16"] {
        assert_eq!(e5_stand_in_for(Some(other)), 26, "{other:?}");
    }
}

#[test]
fn a8_unorm_is_not_in_the_r8_typeless_family() {
    // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
    // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
    // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
    // so it must stand alone rather than fold into R8_TYPELESS.
    assert_eq!(family(60), 60);
    for f in 61..=64 {
        assert_eq!(family(f), 60);
    }
    assert_eq!(family(65), 65);
    // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
    assert_eq!(family(59), 53);
    assert_eq!(family(66), 66);
}

type Release = extern "system" fn(This) -> u32;
type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
type Address = extern "system" fn(This) -> u64;

const PROPERTIES: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 0,
    visible_nodes: 0,
};

fn buffer(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    }
}

fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        width,
        height,
        format,
        mip_levels: mips,
        layout: 0,
        ..buffer(0)
    }
}

fn heap(size: u64) -> This {
    let desc = HeapDesc {
        size,
        properties: PROPERTIES,
        alignment: 0,
        flags: 0,
    };
    let mut heap = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
        S_OK
    );
    heap
}

#[test]
fn heaps_are_zeroed_aligned_memory() {
    let heap = heap(1 << 20);
    // SAFETY: a heap we just made.
    let memory = unsafe { &(*heap.cast::<Heap>()).memory };
    assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
    let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
    slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
    // SAFETY: written above.
    assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

    let bad = HeapDesc {
        size: 1 << 20,
        properties: PROPERTIES,
        alignment: 3,
        flags: 0,
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
        E_INVALIDARG
    );
}

#[test]
fn device_setup_heap_properties_and_resources_at_addresses() {
    let device = crate::device::device();
    // GetCustomHeapProperties (0xd0): the struct comes back through the
    // hidden first argument, which is also returned.
    type Custom =
        extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
    let mut p = PROPERTIES;
    let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
    assert_eq!(back, &raw mut p);
    assert_eq!(
        (
            p.kind,
            p.cpu_pages,
            p.pool,
            p.creation_nodes,
            p.visible_nodes
        ),
        (4, 3, 1, 1, 1),
        "upload: custom, write-back, L0"
    );
    slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
    assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

    // 0x428: a buffer over memory the title owns, as the title asks.
    type At = extern "system" fn(
        This,
        u64,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HRESULT;
    let memory = vec![0u8; 0x1_0000];
    let address = memory.as_ptr() as u64;
    let mut r = std::ptr::null();
    let create = slot::<At>(device, 0x428);
    let desc = buffer(0x1_0000);
    let null = std::ptr::null();
    assert_eq!(
        create(
            device,
            address,
            &desc,
            u32::MAX,
            null,
            &RESOURCE_IIDS[0],
            &mut r
        ),
        0
    );
    assert_eq!(slot::<Address>(r, 0x58)(r), address);
    assert_eq!(slot::<Release>(r, 0x10)(r), 0);
    // The title's memory is still there after the release.
    assert_eq!(memory[0xffff], 0);
    assert_ne!(
        create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
        0
    );
}

#[test]
fn sizes_cover_every_mip() {
    let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
    assert_eq!(size(&buffer(256)), Some(KIB_64));
    // Textures take their console layout and its alignment (4 KiB
    // standard swizzle when the description leaves it to the library):
    // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
    // the console.
    let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
    let rgba = texture(256, 256, 28, 0);
    assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
    let bc7 = footprint(&texture(512, 512, 98, 10));
    let console = AllocationInfo {
        size: 0x56000,
        alignment: 0x1000,
    };
    assert_eq!(bc7, Some(console));
    assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
    // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
    assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
    assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
    // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
    let linear = ResourceDesc {
        layout: 1,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&linear).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        0
    );
    let display = ResourceDesc {
        layout: 0x10a,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&display).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        10
    );

    let mut info = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let descs = [buffer(100), texture(256, 256, 28, 0)];
    allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
    assert_eq!(
        info,
        AllocationInfo {
            size: KIB_64 + size(&descs[1]).unwrap(),
            alignment: KIB_64
        }
    );
    allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
    assert_eq!(info.size, u64::MAX);
}

#[test]
fn upload_footprints_follow_the_pc_rules() {
    let null = std::ptr::null();
    let mut layouts = [NO_FOOTPRINT; 2];
    let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
    let mut footprints = |desc: &ResourceDesc, first, count| {
        let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
        copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
        (layouts, rows, sizes, total)
    };
    // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
    let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
    assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
    // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
    // packed row, rounded up to 512.
    assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
    assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
    assert_eq!(t, l[1].offset + 256 * 29 + 200);
    // BC1: rows of 4x4 blocks, 8 bytes each.
    let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
    assert_eq!((r[0], s[0]), (16, 128));
    let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
    assert_eq!(t, u64::MAX, "no second subresource");
}

#[test]
fn depth_stencil_footprints_follow_the_pc_plane_order() {
    // Native D3D12 reports the same layout for both depth/stencil families
    // and their view formats. Mips vary fastest, then array slices, then planes.
    let expected = [
        (512, 39, 16, 8),
        (4_608, 39, 8, 4),
        (6_656, 39, 16, 8),
        (10_752, 39, 8, 4),
        (12_800, 60, 16, 8),
        (16_896, 60, 8, 4),
        (18_944, 60, 16, 8),
        (23_040, 60, 8, 4),
    ];
    for format in (19..=22).chain(44..=47) {
        let desc = ResourceDesc {
            depth_or_array_size: 2,
            ..texture(16, 8, format, 2)
        };
        let mut layouts = [NO_FOOTPRINT; 8];
        let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
        copyable_footprints(
            std::ptr::null(),
            &desc,
            0,
            8,
            512,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            sizes.as_mut_ptr(),
            &mut total,
        );

        assert_eq!(
            layouts.map(|l| (l.offset, l.format, l.width, l.height)),
            expected,
            "format {format}"
        );
        assert!(
            layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
            "format {format}"
        );
        assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
        assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
        assert_eq!(total, 24_072, "format {format}");
        assert!(subresource(&desc, 8).is_none(), "format {format}");
    }
}

/// A 4x4 texture filled from a title buffer through our list and queue,
/// then read back from the host GPU.
#[cfg(windows)]
#[test]
fn buffer_data_reaches_the_host_texture() {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    let iid = &RESOURCE_IIDS[0];
    const COPY_DEST: u32 = 0x400;
    let (mut image, mut source) = (null, null);
    let rgba = texture(4, 4, 28, 1);
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &rgba,
            COPY_DEST,
            null.cast(),
            iid,
            &mut image
        ),
        S_OK
    );
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(1024),
            0,
            null.cast(),
            iid,
            &mut source
        ),
        S_OK
    );
    let (data, _) = buffer_bytes(source).unwrap();
    // SAFETY: the buffer holds 1024 bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }

    let queue_iid = guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    );
    let allocator_iid = guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    let list_iid = guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    let (mut queue, mut allocator, mut list) = (null, null, null);
    let queue_desc = [0u32; 4];
    assert_eq!(
        crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
        S_OK
    );
    assert_eq!(
        crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
        S_OK
    );
    assert_eq!(
        crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
        S_OK
    );

    #[repr(C)]
    struct Location {
        resource: This,
        kind: u32,
        footprint: PlacedFootprint,
    }
    let rows = PlacedFootprint {
        offset: 0,
        format: 28,
        width: 4,
        height: 4,
        depth: 1,
        row_pitch: 256,
    };
    let to = Location {
        resource: image,
        kind: 0,
        footprint: PlacedFootprint { offset: 0, ..rows },
    };
    let from = Location {
        resource: source,
        kind: 1,
        footprint: rows,
    };
    type Copy =
        extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
    slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
    slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
    slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

    // Read the host texture back into a readback buffer.
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1024,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();
    let host_image = host_resource(image).unwrap();
    let back = host.new_list().unwrap();
    let (_, before) = host_transition(image, 0x800).unwrap();
    // The upload list holds the texture until it is reset.
    assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
    use windows::core::Interface;
    let out_to = Location {
        resource: readback.as_raw().cast_const().cast(),
        kind: 1,
        footprint: rows,
    };
    let out_from = Location {
        resource: host_image.as_raw().cast_const().cast(),
        kind: 0,
        footprint: to.footprint,
    };
    // SAFETY: an open list, live resources, locations in the host layout.
    unsafe {
        back.list.ResourceBarrier(&[crate::host::transition(
            host_image,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        back.list.CopyTextureRegion(
            (&raw const out_to).cast(),
            0,
            0,
            0,
            (&raw const out_from).cast(),
            None,
        );
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for row in 0..4 {
        let at = row * 256;
        assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
    }
}

/// A 16-bit depth texture the title also asks unordered access for gets
/// a colour twin, and the host copies one into the other, both ways: a
/// pattern put into the twin is copied to the depth texture, the twin
/// is overwritten with zeros, and the pattern comes back from the depth
/// texture. A copy the host does not allow ends the test (with the
/// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
/// build).
#[cfg(windows)]
#[test]
fn a_depth_texture_and_its_twin_copy_into_each_other() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 55, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(twin) = twin_resource(depth) else {
        return; // twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
    // Both R16 typeless: one a depth texture, one with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (53, 2));
    assert_eq!((t.Format.0, t.Flags.0), (53, 4));

    // Four rows of four 16-bit texels, 256 bytes apart as copies place
    // them: the pattern, then as many zeros.
    let mut pattern = vec![0u8; 1024];
    for row in 0..4 {
        for b in 0..8 {
            pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
        }
    }
    let (upload, data) = host.upload_buffer(2048).unwrap();
    // SAFETY: the buffer's mapping, 2048 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
        std::ptr::write_bytes(data.add(1024), 0, 1024);
    }
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1024,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();

    // A texture's one subresource; the four rows of a buffer at `offset`.
    let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT(53),
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        },
    };
    let (written, tested, source, dest) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let moved = crate::host::transition;
    let list = host.new_list().unwrap();
    // SAFETY: an open list and live resources; the two textures are one
    // size in one format family.
    unsafe {
        let l = &list.list;
        // The pattern into the twin, the twin into the depth texture.
        l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
        l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
        l.ResourceBarrier(&[moved(twin, dest, source)]);
        l.CopyResource(host_depth, twin);
        // Zeros over the twin, then the depth texture back into it.
        l.ResourceBarrier(&[moved(twin, source, dest)]);
        l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
        l.ResourceBarrier(&[moved(host_depth, dest, source)]);
        l.CopyResource(twin, host_depth);
        // The twin read back; both textures to the states they had.
        l.ResourceBarrier(&[moved(twin, dest, source)]);
        l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
        l.ResourceBarrier(&[
            moved(twin, source, written),
            moved(host_depth, source, tested),
        ]);
    }
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for row in 0..4 {
        let at = row * 256;
        assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
    }
}

/// A depth texture with a stencil plane that the title also asks
/// unordered access for gets a twin of the stencil plane, and what
/// shaders write there is in the stencil plane once the list is closed:
/// a pattern put into the twin is read back from the plane.
#[cfg(windows)]
#[test]
fn a_stencil_planes_twin_reaches_the_plane() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 45, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(twin) = twin_resource(depth) else {
        return; // twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
    // R24G8 typeless with depth, R8 typeless with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (44, 2));
    assert_eq!((t.Format.0, t.Flags.0), (60, 4));

    // Four rows of four texels, 256 bytes apart as copies place them.
    let mut pattern = vec![0u8; 1024];
    for row in 0..4 {
        for b in 0..4 {
            pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
        }
    }
    let (upload, data) = host.upload_buffer(1024).unwrap();
    // SAFETY: the buffer's mapping, 1024 bytes.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        // Room for the rows as the host places them (512 bytes apart
        // for the stencil plane on NVIDIA, not 256).
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();
    // How the host lays the stencil plane (subresource 1) out in a buffer.
    let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    // SAFETY: a plain query writing one footprint.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
    }
    let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(60),
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };

    // A subresource of a texture; rows of a buffer.
    let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed,
            },
        }
    };
    let (written, source, dest) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let moved = crate::host::transition;

    // The pattern into the twin, where a shader would write it.
    let fill = host.new_list().unwrap();
    // SAFETY: an open list and live resources.
    unsafe {
        let l = &fill.list;
        l.ResourceBarrier(&[moved(twin, written, dest)]);
        l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
        l.ResourceBarrier(&[moved(twin, dest, written)]);
    }
    fill.close();
    host.execute(&[&fill]);

    // A list in which a shader writes the twin: closing it copies the
    // twin into the stencil plane.
    let list = host.new_list().unwrap();
    assert!(list.twin_use(depth, true, true));
    list.twins_written();
    list.close();
    host.execute(&[&list]);

    // The stencil plane read back from the state the list left it in.
    let state = host_copy(depth).unwrap().state.load(Relaxed);
    let state = D3D12_RESOURCE_STATES(state as i32);
    let back = host.new_list().unwrap();
    // SAFETY: an open list and live resources; a whole subresource.
    unsafe {
        let l = &back.list;
        l.ResourceBarrier(&[moved(host_depth, state, source)]);
        let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        l.ResourceBarrier(&[moved(host_depth, source, state)]);
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 4096,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
    };
    let pitch = plane.Footprint.RowPitch as usize;
    for row in 0..4 {
        let (at, from) = (row * pitch, row * 256);
        assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
    }
}

/// The depth plane of a depth-stencil texture is drawn from the plane's
/// twin when the list that wrote the twin closes: class numbers are put
/// into the twin of a texture in the console's 16-bit depth-stencil
/// format, and draws with the depth test "equal" at the depth the
/// title's lighting computes for a class (the number times the float
/// nearest 1/65535) then cover the texels of that class and no other.
#[cfg(windows)]
#[test]
fn a_depth_planes_twin_is_drawn_into_the_plane() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::core::s;
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 118, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(plane) = twin_plane_resource(depth) else {
        return; // these twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
    // R24G8 typeless with depth, R16 typeless with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (44, 2));
    assert_eq!((t.Format.0, t.Flags.0), (53, 4));

    // Four rows of four class numbers (16 bits each), 256 bytes apart
    // as copies place them. 128 and 129 are the classes whose 24-bit
    // depth lies nearest a half step.
    const CLASSES: [u16; 16] = [
        8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
    ];
    let mut pattern = vec![0u8; 1024];
    for (i, class) in CLASSES.into_iter().enumerate() {
        let at = i / 4 * 256 + i % 4 * 2;
        pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
    }
    let (upload, data) = host.upload_buffer(1024).unwrap();
    // SAFETY: the buffer's mapping, 1024 bytes.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
    let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    };
    let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    // The colour target the draws cover: 4x4, 8 bits a texel.
    let target = {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(61),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    };
    let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(format),
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };
    // A texture's one subresource; rows of a buffer.
    let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed,
            },
        }
    };
    let (written, source, dest, tested, drawn) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let moved = crate::host::transition;

    // The class numbers into the twin, where a shader would write them.
    let fill = host.new_list().unwrap();
    // SAFETY: an open list and live resources.
    unsafe {
        let l = &fill.list;
        l.ResourceBarrier(&[moved(plane, written, dest)]);
        l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
        l.ResourceBarrier(&[moved(plane, dest, written)]);
    }
    fill.close();
    host.execute(&[&fill]);

    // A list in which a shader writes the twins: closing it draws the
    // depth plane's twin into the plane.
    let list = host.new_list().unwrap();
    assert!(list.twin_use(depth, true, true));
    list.twins_written();
    list.close();
    host.execute(&[&list]);

    // The draws: a triangle over the target at the depth of a class,
    // as the title's lighting places its rectangles.
    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
float z = float(number) * asfloat(0x37800080);
return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
    let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
    let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    let mut formats = [DXGI_FORMAT(0); 8];
    formats[0] = DXGI_FORMAT(61);
    // SAFETY: plain creation; the description points at live data.
    let (signature, pipeline) = unsafe {
        let signature: ID3D12RootSignature =
            host.device.CreateRootSignature(0, &vs[..]).unwrap();
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&signature),
            VS: code(&vs[..]),
            PS: code(&ps[..]),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            // As the title's lighting: test "equal", nothing written.
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            DSVFormat: DXGI_FORMAT(45),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState =
            host.device.CreateGraphicsPipelineState(&desc).unwrap();
        (signature, pipeline)
    };
    let state = host_copy(depth).unwrap().state.load(Relaxed);
    let state = D3D12_RESOURCE_STATES(state as i32);
    let colour = host.rtv(Some(&target), None);
    let depth_view = host.dsv(
        host_depth,
        Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(45),
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        }),
    );
    let back = host.new_list().unwrap();
    // SAFETY: an open list and live resources and views.
    unsafe {
        let l = &back.list;
        if state != tested {
            l.ResourceBarrier(&[moved(host_depth, state, tested)]);
        }
        l.ClearRenderTargetView(colour, &[0.0; 4], None);
        l.SetGraphicsRootSignature(&signature);
        l.SetPipelineState(&pipeline);
        l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 4.0,
            Height: 4.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }]);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
        // Classes 65 and 129 are drawn; the others are not.
        for class in [65u32, 129] {
            l.SetGraphicsRoot32BitConstant(0, class, 0);
            l.DrawInstanced(3, 1, 0, 0);
        }
        l.ResourceBarrier(&[moved(&target, drawn, source)]);
        let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for (i, class) in CLASSES.into_iter().enumerate() {
        let covered = read[i / 4 * 256 + i % 4] != 0;
        let drawn = matches!(class, 65 | 129);
        assert_eq!(covered, drawn, "texel {i}, class {class}");
    }
}

#[test]
fn committed_and_placed_resources_map_at_their_gpu_address() {
    let null = std::ptr::null();
    let mut committed = null;
    let hr = create_committed(
        null,
        &PROPERTIES,
        0,
        &buffer(256),
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut committed,
    );
    assert_eq!(hr, S_OK);
    let mut data = std::ptr::null_mut();
    assert_eq!(
        slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
        S_OK
    );
    assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
    // SAFETY: the buffer is at least 256 zeroed bytes.
    assert_eq!(unsafe { *data.add(255) }, 0);
    assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

    let heap = heap(4 * KIB_64);
    let place = |offset, desc: &ResourceDesc, out: &mut This| {
        create_placed(
            null,
            heap,
            offset,
            desc,
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            out,
        )
    };
    let mut placed = null;
    assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
    // SAFETY: a heap we made.
    let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
    assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
    let mut other = null;
    assert_eq!(
        place(4 * KIB_64, &buffer(1), &mut other),
        E_INVALIDARG,
        "past the end"
    );
    assert_eq!(
        place(100, &buffer(1), &mut other),
        E_INVALIDARG,
        "misaligned"
    );
    // The resource keeps the heap alive.
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
    assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
}

#[test]
fn texture_floor_scales_with_vram_budget() {
    const GIB: u64 = 1 << 30;
    assert_eq!(texture_floor_bytes(None), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
    assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
    assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
}

/// A placed texture viewed from a later level has a host copy of that
/// and the smaller levels; a view from an earlier one gets another.
#[cfg(windows)]
#[test]
fn a_placed_texture_is_kept_from_the_level_viewed() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    if crate::host::host().is_none() || !held_only() {
        return;
    }
    // 256x256 BC7, nine levels, 4 KiB blocks.
    let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let whole = placed_bytes(&desc).unwrap();
    let part = placed_bytes_from(&desc, 2).unwrap();
    assert!(part * 8 < whole, "{part} of {whole}");
    assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
    // SAFETY: memory of our own that stays.
    let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let texture = texture_at(at as u64, &desc).unwrap();
    want_level(texture, 2);
    let copy = host_copy(texture).unwrap();
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
    want_level(texture, 5);
    assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
    want_level(texture, 0);
    let more = host_copy(texture).unwrap();
    // SAFETY: as above.
    let d = unsafe { more.texture.GetDesc() };
    assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
    assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn alias_compatibility_checks_format_width_and_shape() {
    const R32_UINT: u32 = 42;
    const R9G9B9E5: u32 = 67;
    const RGBA16F: u32 = 10;
    const UAV: u32 = 0x4;
    const DEPTH: u32 = 0x2;

    let src_1mip = ResourceDesc { flags: UAV, ..texture(256, 128, R32_UINT, 1) };
    let dst_1mip = texture(256, 128, R9G9B9E5, 1);
    assert!(alias_compatible(&dst_1mip, &src_1mip, true));
    assert!(alias_compatible(&dst_1mip, &src_1mip, false));

    // Multi-mip (like ScreenProbes 2048x456, 4 mips) requires `whole = true`.
    let src_4mip = ResourceDesc { flags: UAV, ..texture(256, 128, R32_UINT, 4) };
    let dst_4mip = texture(256, 128, R9G9B9E5, 4);
    assert!(alias_compatible(&dst_4mip, &src_4mip, true));
    assert!(!alias_compatible(&dst_4mip, &src_4mip, false));

    // Mismatched dimensions, mip count, texel width, depth flag, or buffer rejected.
    assert!(!alias_compatible(&texture(128, 128, R9G9B9E5, 1), &src_1mip, true));
    assert!(!alias_compatible(&texture(256, 128, R9G9B9E5, 2), &src_1mip, true));
    assert!(!alias_compatible(&texture(256, 128, RGBA16F, 1), &src_1mip, true));
    assert!(!alias_compatible(
        &dst_1mip,
        &ResourceDesc { flags: DEPTH | UAV, ..texture(256, 128, R32_UINT, 1) },
        true,
    ));
    assert!(!alias_compatible(&buffer(1024), &src_1mip, true));
}

/// Cross-list bindless format-alias sync: a compute shader writes packed
/// `R9G9B9E5` texels into an `R32_UINT` UAV texture in List 1 (closed
/// without any table SRV read of the alias), and List 2 reads the placed
/// `R9G9B9E5` alias texture directly in `SHADER_RESOURCE` state (as
/// `ResourceDescriptorHeap[]` shaders like `CS_Primary_Trace` do).
/// Repeated with two distinct colors to prove zero staleness/strobing.
#[cfg(windows)]
#[test]
fn bindless_format_alias_syncs_across_lists_and_updates() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::core::s;
    let Some(host) = crate::host::host() else {
        return;
    };
    if !alias_enabled() {
        return;
    }
    const R32_UINT: u32 = 42;
    const R9G9B9E5: u32 = 67;
    const UAV_FLAG: u32 = 0x4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;

    let null = std::ptr::null();
    let src_desc = ResourceDesc {
        flags: UAV_FLAG,
        ..texture(4, 4, R32_UINT, 1)
    };
    let mut source = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &src_desc,
            UNORDERED_ACCESS,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut source,
        ),
        S_OK
    );
    let addr = slot::<Address>(source, 0x58)(source);
    let placed_desc = texture(4, 4, R9G9B9E5, 1);
    // SAFETY: `ResourceDesc` is 56 bytes (14 u32 words).
    let placed_words: [u32; 14] =
        unsafe { std::ptr::from_ref(&placed_desc).cast::<[u32; 14]>().read_unaligned() };
    let placed = texture_at(addr, &placed_words).unwrap();

    assert!(has_aliases(source));
    assert!(aliases_of_addr(source as usize).contains(&placed));
    assert_eq!(alias_of(placed), Some(source));

    let host_src = host_resource(source).unwrap();
    let host_placed = host_resource(placed).unwrap();

    // Compute shader 1: writes a constant packed R9G9B9E5 word into R32_UINT UAV.
    // Compute shader 2: loads texel (0,0) from R9G9B9E5 SRV into a float4 UAV buffer.
    const WRITER: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0), DescriptorTable(UAV(u0))"
cbuffer C : register(b0) { uint packed; };
RWTexture2D<uint> dst : register(u0);
[RootSignature(RS)]
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
dst[id.xy] = packed;
}
"#;
    const READER: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> src : register(t0);
RWStructuredBuffer<float4> out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
out_buf[0] = src.Load(int3(0, 0, 0));
}
"#;
    let writer_bc = crate::host::compile(WRITER, s!("main"), s!("cs_5_1")).unwrap();
    let reader_bc = crate::host::compile(READER, s!("main"), s!("cs_5_1")).unwrap();
    let make_pso = |bc: &[u8]| unsafe {
        let rs: ID3D12RootSignature = host.device.CreateRootSignature(0, bc).unwrap();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bc.as_ptr().cast(),
                BytecodeLength: bc.len(),
            },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&desc).unwrap();
        (rs, pso)
    };
    let (writer_rs, writer_pso) = make_pso(&writer_bc);
    let (reader_rs, reader_pso) = make_pso(&reader_bc);

    // Shader-visible CBV/SRV/UAV heap: slot 0 = source UAV, slot 1 = placed SRV.
    let (heap, stride) = unsafe {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        };
        let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&desc).unwrap();
        let stride = host
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + stride };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT(R32_UINT as i32),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(host_src, None, Some(&uav_desc), cpu0);
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT(R9G9B9E5 as i32),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 0x1688, // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        host.device
            .CreateShaderResourceView(host_placed, Some(&srv_desc), cpu1);
        (heap, stride)
    };
    let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: gpu0.ptr + stride as u64,
    };

    let out_uav = host.uav_buffer(64).unwrap();
    let readback = {
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buf,
                )
                .unwrap();
        }
        buf.unwrap()
    };

    // Two distinct packed R9G9B9E5 colors (exp=16 -> scale 1/256):
    //   pass 0: (256, 128,  64) / 256 = (1.0, 0.5, 0.25)
    //   pass 1: ( 64, 256, 128) / 256 = (0.25, 1.0, 0.5)
    let cases: [(u32, [f32; 4]); 2] = [
        ((16 << 27) | (64 << 18) | (128 << 9) | 256, [1.0, 0.5, 0.25, 1.0]),
        ((16 << 27) | (128 << 18) | (256 << 9) | 64, [0.25, 1.0, 0.5, 1.0]),
    ];

    for (pass, (packed, expected)) in cases.into_iter().enumerate() {
        // List A: compute shader writes `source` via UAV, then closes (NO read of `placed`).
        let write_list = host.new_list().unwrap();
        write_list.alias_writing(source);
        crate::list::ensure_state(&write_list, source, UNORDERED_ACCESS);
        write_list.aliases_written();
        unsafe {
            let l = &write_list.list;
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&writer_rs);
            l.SetPipelineState(&writer_pso);
            l.SetComputeRoot32BitConstant(0, packed, 0);
            l.SetComputeRootDescriptorTable(1, gpu0);
            l.Dispatch(1, 1, 1);
        }
        write_list.close();
        host.execute(&[&write_list]);

        // Closing List A must leave `placed` synced and ready in SHADER_RESOURCE.
        assert_eq!(
            host_copy(placed).unwrap().state.load(Relaxed),
            SHADER_RESOURCE,
            "pass {pass}: placed alias should rest in SHADER_RESOURCE after writer list closes"
        );

        // List B: directly samples `placed` WITHOUT calling `texture::alias` or transitioning `placed`!
        let read_list = host.new_list().unwrap();
        unsafe {
            let l = &read_list.list;
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&reader_rs);
            l.SetPipelineState(&reader_pso);
            l.SetComputeRootDescriptorTable(0, gpu1);
            l.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[crate::host::transition(
                &out_uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyBufferRegion(&readback, 0, &out_uav, 0, 16);
            l.ResourceBarrier(&[crate::host::transition(
                &out_uav,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        read_list.close();
        host.execute(&[&read_list]);

        let mut mapped = std::ptr::null_mut();
        let got: [f32; 4] = unsafe {
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut mapped))
                .unwrap();
            let vals = std::slice::from_raw_parts(mapped.cast::<f32>(), 4);
            let out = [vals[0], vals[1], vals[2], vals[3]];
            readback.Unmap(0, None);
            out
        };
        assert_eq!(got, expected, "pass {pass}: bindless alias read stale data");
    }

    // Release source: reverse registration must be cleaned up.
    assert_eq!(slot::<Release>(source, 0x10)(source), 0);
    assert!(aliases_of_addr(source as usize).is_empty());
    assert_eq!(alias_of(placed), None);
}

/// Reverse creation order (`placed` created before `source`) + same-list
/// mid-list flushes (`flush_alias_source` and `flush_aliases`) + multi-mip
/// (`4` mips, like `ScreenProbes` `2048x456`) sync.
#[cfg(windows)]
#[test]
fn bindless_format_alias_syncs_reverse_order_same_list_and_all_mips() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let Some(host) = crate::host::host() else {
        return;
    };
    if !alias_enabled() || !alias_whole() {
        return;
    }
    const R32_UINT: u32 = 42;
    const R9G9B9E5: u32 = 67;
    const UAV_FLAG: u32 = 0x4;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;

    // Allocate dedicated address so `placed` can be created BEFORE `source`.
    let mem = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let addr = mem as u64;

    let placed_desc = texture(8, 8, R9G9B9E5, 4);
    let placed_words: [u32; 14] =
        unsafe { std::ptr::from_ref(&placed_desc).cast::<[u32; 14]>().read_unaligned() };
    let placed = texture_at(addr, &placed_words).unwrap();
    assert_eq!(alias_of(placed), None, "source does not exist yet");

    let src_desc = ResourceDesc {
        flags: UAV_FLAG,
        ..texture(8, 8, R32_UINT, 4)
    };
    let mut source = std::ptr::null();
    assert_eq!(
        create_at_address(
            std::ptr::null(),
            addr,
            &src_desc,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut source,
        ),
        S_OK
    );
    // `register_source_aliases` must have linked the already-existing `placed`.
    assert!(has_aliases(source));
    assert!(aliases_of_addr(source as usize).contains(&placed));
    assert_eq!(alias_of(placed), Some(source));

    let host_src = host_resource(source).unwrap();
    let host_placed = host_resource(placed).unwrap();
    let placed_copy = host_copy(placed).unwrap();

    let mip_fp = |width: u32, height: u32, fmt: u32, offset: u64| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(fmt as i32),
            Width: width,
            Height: height,
            Depth: 1,
            RowPitch: 256,
        },
    };
    let whole = |tex: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(tex) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    let rows = |buf: &ID3D12Resource, fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };

    // Upload buffer layout (each mip on a 2048-byte slot):
    //   0x0000: pass A mip 0 (8x8), 0x0800: pass A mip 1 (4x4), 0x1000: pass A mip 2 (2x2)
    //   0x2000: pass B mip 0 (8x8)
    let (upload, up_ptr) = host.upload_buffer(16384).unwrap();
    let fill_mip = |base: usize, w: usize, h: usize, word: u32| unsafe {
        for y in 0..h {
            for x in 0..w {
                std::ptr::copy_nonoverlapping(
                    word.to_le_bytes().as_ptr(),
                    up_ptr.add(base + y * 256 + x * 4),
                    4,
                );
            }
        }
    };
    let word_a0 = 0x8101_0100u32;
    let word_a1 = 0x8202_0040u32;
    let word_a2 = 0x8400_8080u32;
    let word_b0 = 0x8303_00c0u32;
    fill_mip(0x0000, 8, 8, word_a0);
    fill_mip(0x0800, 4, 4, word_a1);
    fill_mip(0x1000, 2, 2, word_a2);
    fill_mip(0x2000, 8, 8, word_b0);

    let readback = {
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16384,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buf,
                )
                .unwrap();
        }
        buf.unwrap()
    };

    // Single command list: write mips 0..2 -> flush_alias_source -> snapshot mips 0..2;
    // then overwrite mip 0 -> flush_aliases -> snapshot mip 0 again.
    let list = host.new_list().unwrap();
    crate::list::ensure_state(&list, source, COPY_DEST);
    unsafe {
        list.list.CopyTextureRegion(&whole(host_src, 0), 0, 0, 0, &rows(&upload, mip_fp(8, 8, R32_UINT, 0x0000)), None);
        list.list.CopyTextureRegion(&whole(host_src, 1), 0, 0, 0, &rows(&upload, mip_fp(4, 4, R32_UINT, 0x0800)), None);
        list.list.CopyTextureRegion(&whole(host_src, 2), 0, 0, 0, &rows(&upload, mip_fp(2, 2, R32_UINT, 0x1000)), None);
    }
    list.note_alias_dirty(source);
    list.flush_alias_source(source);
    assert!(list.alias_is_fresh(source as usize));

    // Read back mips 0, 1, 2 of `placed` mid-list.
    list.settle(&placed_copy, COPY_SOURCE);
    unsafe {
        list.list.CopyTextureRegion(&rows(&readback, mip_fp(8, 8, R9G9B9E5, 0x0000)), 0, 0, 0, &whole(host_placed, 0), None);
        list.list.CopyTextureRegion(&rows(&readback, mip_fp(4, 4, R9G9B9E5, 0x0800)), 0, 0, 0, &whole(host_placed, 1), None);
        list.list.CopyTextureRegion(&rows(&readback, mip_fp(2, 2, R9G9B9E5, 0x1000)), 0, 0, 0, &whole(host_placed, 2), None);
    }

    // Overwrite mip 0 of `source` in the SAME list, then flush via `flush_aliases()`.
    crate::list::ensure_state(&list, source, COPY_DEST);
    unsafe {
        list.list.CopyTextureRegion(&whole(host_src, 0), 0, 0, 0, &rows(&upload, mip_fp(8, 8, R32_UINT, 0x2000)), None);
    }
    list.note_alias_dirty(source);
    assert!(!list.alias_is_fresh(source as usize));
    list.flush_aliases();
    list.settle(&placed_copy, COPY_SOURCE);
    unsafe {
        list.list.CopyTextureRegion(&rows(&readback, mip_fp(8, 8, R9G9B9E5, 0x2000)), 0, 0, 0, &whole(host_placed, 0), None);
    }
    list.close();
    host.execute(&[&list]);

    let mut mapped = std::ptr::null_mut();
    unsafe {
        readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16384 }), Some(&mut mapped))
            .unwrap();
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 16384);
        let read_word = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(read_word(0x0000), word_a0, "mip 0 after flush_alias_source");
        assert_eq!(read_word(0x0800), word_a1, "mip 1 after flush_alias_source");
        assert_eq!(read_word(0x1000), word_a2, "mip 2 after flush_alias_source");
        assert_eq!(read_word(0x2000), word_b0, "mip 0 after same-list overwrite + flush_aliases");
        readback.Unmap(0, None);
    }

    assert_eq!(slot::<Release>(source, 0x10)(source), 0);
    assert!(aliases_of_addr(source as usize).is_empty());
}

/// Cross-list twin reconciliation in `HostList::prelude()` must run
/// `record_plane_pass` (not only `record_twin_copy`) when a prior list left
/// a 2-plane depth+stencil twin ahead of `depth` and the next list reads `depth`.
#[cfg(windows)]
#[test]
fn prelude_syncs_depth_plane_twin_across_lists() {
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    const DEPTH_WRITE: u32 = 0x10;
    const COPY_SOURCE: u32 = 0x800;

    let Some(host) = crate::host::host() else {
        return; // no host GPU
    };
    let null = std::ptr::null();
    let desc = ResourceDesc {
        flags: 6, // ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS
        ..texture(4, 4, 118, 1) // D16_UNORM_S8_UINT -> R24G8 depth + R16 plane twin
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth,
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(tw) = twin(depth) else {
        return;
    };
    let Some(plane) = twin_plane_resource(depth) else {
        return;
    };

    // Upload known class value 128 into every texel of `twin.plane` (R16 typeless).
    let class: u16 = 128;
    let mut pattern = vec![0u8; 1024];
    for row in 0..4usize {
        for col in 0..4usize {
            let at = row * 256 + col * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
    }
    let (upload, data) = host.upload_buffer(1024).unwrap();
    // SAFETY: mapped 1024-byte upload buffer.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
    let readback: ID3D12Resource = {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let bdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &bdesc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    };

    let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let rows = |buffer: &ID3D12Resource, format: i32| D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT(format),
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        },
    };

    // List 1: clear `depth` to 0.0 and populate `twin.plane` with class=128.
    let prep = host.new_list().unwrap();
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    let dsv = host.dsv(host_depth, Some(&dsv_desc));
    let moved = crate::host::transition;
    unsafe {
        prep.list.ClearDepthStencilView(
            dsv,
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            0.0,
            0,
            None,
        );
        prep.list.ResourceBarrier(&[moved(
            plane,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        prep.list.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, 53), None);
        prep.list.ResourceBarrier(&[moved(
            plane,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    prep.close();
    host.execute(&[&prep]);

    // Simulate a prior list leaving `depth` behind `twin` (bit 0 = 1).
    tw.behind.store(1, Ordering::Relaxed);

    // List 2: uses `depth` directly (`needs[0] = true`), so `prelude()`
    // must copy `twin.colour` AND run `record_plane_pass(depth, plane)`.
    let reader = host.new_list().unwrap();
    assert!(reader.twin_use(depth, false, false));
    crate::list::ensure_state(&reader, depth, COPY_SOURCE);
    unsafe {
        reader
            .list
            .CopyTextureRegion(&rows(&readback, 44), 0, 0, 0, &whole(host_depth), None);
    }
    reader.close();
    host.execute(&[&reader]);

    let mut mapped = std::ptr::null_mut();
    unsafe {
        readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped))
            .unwrap();
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 1024);
        let expected_z = ((f32::from(class) * f32::from_bits(0x3780_0080)) * 16_777_215.0)
            .round() as u32;
        for row in 0..4usize {
            for col in 0..4usize {
                let at = row * 256 + col * 4;
                let word = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                let z24 = word & 0x00FF_FFFF;
                assert!(
                    z24.abs_diff(expected_z) <= 1,
                    "prelude must sync depth plane via record_plane_pass at ({col},{row}): got z24={z24:#x}, expected ~{expected_z:#x}"
                );
            }
        }
        readback.Unmap(0, None);
    }

    assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
}

/// A resource-specific UAV barrier on a 2-plane depth+stencil texture must
/// emit UAV barriers on both `twin.colour` (stencil) and `twin.plane` (depth).
#[cfg(windows)]
#[test]
fn uav_barrier_on_two_plane_depth_covers_both_colour_and_plane_twins() {
    use windows::core::Interface;
    let Some(host) = crate::host::host() else {
        return; // no host GPU
    };
    let null = std::ptr::null();
    let desc = ResourceDesc {
        flags: 6, // ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS
        ..texture(4, 4, 118, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            0x10, // DEPTH_WRITE
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth,
        ),
        S_OK
    );
    let Some(colour) = twin_resource(depth) else {
        return;
    };
    let Some(plane) = twin_plane_resource(depth) else {
        return;
    };
    let list = host.new_list().unwrap();
    let uav = crate::list::Barrier {
        kind: 2,
        flags: 0,
        first: depth,
        second: 0,
        last: 0,
    };
    let mut out = Vec::new();
    crate::list::push_host_barriers(&list, &uav, &mut out);
    assert_eq!(out.len(), 2, "expected UAV barriers for both stencil and depth twins");
    assert_eq!(out[0].kind, 2);
    assert_eq!(out[1].kind, 2);
    assert_eq!(out[0].first, colour.as_raw().cast_const().cast());
    assert_eq!(out[1].first, plane.as_raw().cast_const().cast());
    list.close();
    assert_eq!(slot::<Release>(depth, 0x10)(depth), 0);
}

/// Hardware test for zero-copy D3D12 relaxed format casting (`R32_UINT` UAV ->
/// `R9G9B9E5_SHAREDEXP` SRV) via `ID3D12Device10::CreateCommittedResource3`.
#[cfg(windows)]
#[test]
fn relaxed_format_casting_r32_uint_uav_to_r9g9b9e5_srv_zero_copy() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let Some(host) = crate::host::host() else {
        return;
    };
    if !host.relaxed_format_casting || !castable_alias_enabled() || !alias_enabled() {
        eprintln!("relaxed_format_casting={} (skipping)", host.relaxed_format_casting);
        return;
    }
    const R32_UINT: u32 = 42;
    const R9G9B9E5: u32 = 67;
    const UAV_FLAG: u32 = 0x4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;

    let mem = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let addr = mem as u64;

    let src_desc = ResourceDesc {
        flags: UAV_FLAG,
        ..texture(4, 4, R32_UINT, 1)
    };
    let mut source = std::ptr::null();
    assert_eq!(
        create_at_address(
            std::ptr::null(),
            addr,
            &src_desc,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut source,
        ),
        S_OK
    );
    let placed_desc = texture(4, 4, R9G9B9E5, 1);
    let placed_words: [u32; 14] =
        unsafe { std::ptr::from_ref(&placed_desc).cast::<[u32; 14]>().read_unaligned() };
    let placed = texture_at(addr, &placed_words).unwrap();
    assert_eq!(alias_of(placed), Some(source));

    let src_copy = host_copy(source).unwrap();
    let placed_copy = host_copy(placed).unwrap();
    assert!(src_copy.castable_r9g9b9e5, "R32_UINT UAV source should be castable");
    assert!(
        std::sync::Arc::ptr_eq(&src_copy, &placed_copy),
        "placed R9G9B9E5 alias should zero-copy share source HostTexture"
    );

    // Shader 1: write packed R9G9B9E5 value to R32_UINT UAV.
    // R=256 (0.5 * 2^(16-15) = 1.0), G=128 (0.5), B=64 (0.25), E=16:
    // packed = (16 << 27) | (64 << 18) | (128 << 9) | 256 = 0x8101_0100.
    // Decoded: (1.0, 0.5, 0.25).
    const WRITE_HLSL: &str = r#"
#define RS "DescriptorTable(UAV(u0))"
RWTexture2D<uint> dst : register(u0);
[RootSignature(RS)]
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst[id.xy] = 0x81010100u;
}
"#;
    // Shader 2: sample placed R9G9B9E5_SHAREDEXP SRV directly from the SAME resource.
    const READ_HLSL: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> src : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    float4 v = src.Load(int3(2, 1, 0));
    out_buf.Store4(0, asuint(v));
}
"#;
    let w_code = crate::host::compile(WRITE_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let r_code = crate::host::compile(READ_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let make_pso = |code: &[u8]| -> (ID3D12RootSignature, ID3D12PipelineState) {
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, code).unwrap();
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&pso_desc).unwrap();
            let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
            (root, pso)
        }
    };
    let (w_root, w_pso) = make_pso(&w_code);
    let (r_root, r_pso) = make_pso(&r_code);

    let heap: ID3D12DescriptorHeap = unsafe {
        host.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .unwrap()
    };
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
    let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };

    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    unsafe {
        host.device.CreateUnorderedAccessView(&src_copy.texture, None::<&ID3D12Resource>, Some(&uav_desc), cpu0);
        host.device.CreateShaderResourceView(&placed_copy.texture, Some(&srv_desc), cpu1);
    }

    let out_buf = host.uav_buffer(256).unwrap();
    let readback = host.read_back_buffer(256).unwrap();

    let list = host.new_list().unwrap();
    list.settle(&src_copy, UNORDERED_ACCESS);
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&w_root);
        list.list.SetPipelineState(&w_pso);
        list.list.SetComputeRootDescriptorTable(0, gpu0);
        list.list.Dispatch(1, 1, 1);
    }
    list.settle(&src_copy, SHADER_RESOURCE);
    unsafe {
        list.list.SetComputeRootSignature(&r_root);
        list.list.SetPipelineState(&r_pso);
        list.list.SetComputeRootDescriptorTable(0, gpu1);
        list.list.SetComputeRootUnorderedAccessView(1, out_buf.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[crate::host::transition(
            &out_buf,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list.CopyBufferRegion(&readback, 0, &out_buf, 0, 16);
    }
    list.close();
    host.execute(&[&list]);

    let mut mapped = std::ptr::null_mut();
    let got: [f32; 4] = unsafe {
        readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut mapped))
            .unwrap();
        let vals = *mapped.cast::<[f32; 4]>();
        readback.Unmap(0, None);
        vals
    };
    assert!(
        (got[0] - 1.0).abs() < 1e-4 && (got[1] - 0.5).abs() < 1e-4 && (got[2] - 0.25).abs() < 1e-4,
        "expected (1.0, 0.5, 0.25) from zero-copy R9G9B9E5 cast SRV, got {got:?}"
    );
    eprintln!("RTX 5080 zero-copy relaxed format casting R32_UINT -> R9G9B9E5_SHAREDEXP verified: {got:?}");
    assert_eq!(slot::<Release>(source, 0x10)(source), 0);
}
