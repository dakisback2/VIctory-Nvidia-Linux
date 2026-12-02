use super::*;

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: WrittenPages::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    #[test]
    fn written_pages_stripe_insert_collect_all_le_and_remove() {
        let mut wp = WrittenPages::new();
        assert!(wp.is_empty());
        // Cross 64-page (4 MiB) stripe boundaries at 64 and 128.
        assert_eq!(wp.insert(62, 10), 0);
        assert_eq!(wp.insert(63, 20), 0);
        assert_eq!(wp.insert(64, 15), 0);
        assert_eq!(wp.insert(130, 30), 0);
        assert_eq!(wp.insert(63, 25), 20);
        assert_eq!(wp.collect_range(62, 66), vec![(62, 10), (63, 25), (64, 15)]);
        assert_eq!(wp.collect_range(63, 65), vec![(63, 25), (64, 15)]);
        assert_eq!(wp.collect_range(65, 130), Vec::new());

        let taken = [10u64, 25, 15, 0];
        assert!(wp.all_le(62, 66, &taken, 0));
        let stale = [10u64, 24, 15, 0];
        assert!(!wp.all_le(62, 66, &stale, 0));
        // `ranged` covers the whole stripe even when `taken` is lower.
        assert!(wp.all_le(62, 66, &stale, 25));

        let mut seen = vec![0u64; 4];
        let mut out = Vec::new();
        wp.diff_into_seen(62, 66, 62, 62 * PAGE, 66 * PAGE, 62 * PAGE, 66 * PAGE, &mut seen, &mut out);
        assert_eq!(out, vec![(62, 0), (63, 0), (64, 0)]);
        assert_eq!(seen, vec![10, 25, 15, 0]);
        out.clear();
        wp.diff_into_seen(62, 66, 62, 62 * PAGE, 66 * PAGE, 62 * PAGE, 66 * PAGE, &mut seen, &mut out);
        assert!(out.is_empty());

        wp.remove_range(63, 65);
        assert!(wp.contains_key(&62));
        assert!(!wp.contains_key(&63));
        assert!(!wp.contains_key(&64));
        assert!(wp.contains_key(&130));
        wp.remove_range(0, 200);
        assert!(wp.is_empty());
    }
}

#[cfg(test)]
#[allow(clippy::undocumented_unsafe_blocks)]
mod watch_tests {
    use super::fault::writable;
use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards_for(p / BLOCK + 1).held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards_for(p / BLOCK).held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards_for(p / BLOCK).held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards_for(at / BLOCK);
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards_for(at / BLOCK).left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            assert!(holes.iter().all(|&block| {
                let g = guards_for(block);
                !g.held.contains(block) && !g.absent.contains(block)
            }));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let block = p / BLOCK + block;
            let g = guards_for(block);
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().written.get(&(p / PAGE + 1)).copied();
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::views::title_memory_view(one, bytes, section as usize, 0);
            crate::views::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::views::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The shard-compact set of blocks against a `BTreeSet` oracle, including
    /// automatic reclamation of emptied 4 GiB pieces.
    #[test]
    fn blocks_are_a_set() {
        for shard in [0usize, 7, 63] {
            let (mut set, mut other) = (Blocks::new_for_shard(shard), BTreeSet::new());
            let mut seed = 1u64 ^ (shard as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = |n: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize % n
            };
            for round in 0..15_000usize {
                // Blocks belonging to `shard` around piece and slot boundaries.
                let piece = [0usize, 1, 3][next(3)];
                let slot = [0usize, 1, 15][next(3)];
                let bit = next(64);
                let block = (piece << 16) | (slot << 12) | (shard << 6) | bit;
                if next(3) == 0 {
                    assert_eq!(set.remove(block), other.remove(&block));
                } else {
                    assert_eq!(set.insert(block), other.insert(block));
                }
                assert_eq!(set.contains(block), other.contains(&block));
                if round.is_multiple_of(64) {
                    let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                    let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                    assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                    assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                    assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                    assert_eq!(set.len(), other.len());
                }
            }
            assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
            // `insert_all` and `remove_all` across wide ranges touch only `shard`'s stripes
            // and reclaim emptied pieces completely.
            let stripe = (2 << 16) | (5 << 12) | (shard << 6);
            set.insert_all(stripe..stripe + 64);
            assert!(set.all(stripe, stripe + 64));
            set.remove_all(0..usize::MAX);
            assert_eq!(set.len(), 0);
            assert_eq!(set.piece_count(), 0, "emptied pieces must be reclaimed");
        }
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::views::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::views::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// DirectStorage physical-page writes (`title_memory_written(..., true)`)
    /// note exact 4 KiB written parts in `JOURNAL` without opening
    /// `PAGE_READONLY` guards, so both `writes` and `Tracked::take` see the
    /// exact sub-pages written with zero `VirtualProtect` churn.
    #[test]
    fn title_memory_written_pages_keeps_guards_and_records_exact_parts() {
        let (section, one, two) = two_views(2 * BLOCK);
        let tracked = track(one, 2 * BLOCK, true).expect("view is tracked");
        assert_eq!(tracked.take(one, one + 2 * BLOCK), vec![(one, one + 2 * BLOCK)]);
        assert!(tracked.take(one, one + 2 * BLOCK).is_empty());
        assert!(!writable(one), "view is guarded read-only");
        assert!(published(one, one + 2 * BLOCK));

        // DirectStorage writes 8 KiB at offset +12 KiB inside block 0 (4 KiB parts 3..5).
        let write_at = one + 3 * KERNEL_PAGE;
        let write_len = 2 * KERNEL_PAGE;
        title_memory_written(write_at, write_len, true);

        // Guard stays read-only and published (zero VirtualProtect).
        assert!(!writable(one), "title_memory_written must not unprotect guarded blocks");
        assert!(published(one, one + 2 * BLOCK));
        // Both the primary view and its alias report the exact 4 KiB parts written.
        assert_eq!(tracked.take(one, one + 2 * BLOCK), vec![(write_at, write_at + write_len)]);
        assert!(tracked.take(one, one + 2 * BLOCK).is_empty());

        let tracked_two = track(two, 2 * BLOCK, true).expect("alias view is tracked");
        let _ = tracked_two.take(two, two + 2 * BLOCK);
        title_memory_written(one + BLOCK + KERNEL_PAGE, KERNEL_PAGE, true);
        assert_eq!(
            tracked_two.take(two, two + 2 * BLOCK),
            vec![(two + BLOCK + KERNEL_PAGE, two + BLOCK + 2 * KERNEL_PAGE)]
        );
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    /// Writing through an unguarded alias (`writing` when `other` itself is
    /// not `PROTECTED`) must still invalidate guarded aliases of those same
    /// physical pages so discrete host copies do not stay stale.
    #[test]
    fn writing_through_unguarded_alias_invalidates_guarded_view() {
        let (section, guarded, other) = two_views(BLOCK);
        let page = guarded / PAGE;
        let gblock = guarded / BLOCK;
        assert_eq!(guard(guarded, guarded + BLOCK), Some(vec![page]));
        assert_eq!(guard(guarded, guarded + BLOCK), Some(Vec::new()));
        // Unprotect `other` without changing `guarded`'s protection, then put
        // `guarded` back in `clean` + `PUBLISHED` while `other` stays unguarded
        // (no `PROTECTED` bit on `other`).
        let _ = open_range(other, other + BLOCK, false);
        assert!(writable(other));
        assert!(!writable(guarded));
        {
            let mut g = guard_lock(guard_shard(gblock));
            g.clean.insert(gblock);
            PUBLISHED.set(gblock);
        }
        assert!(published(guarded, guarded + BLOCK));
        // `writing(other)` skips `open_range` because `other` is not `PROTECTED`,
        // yet must still invalidate `guarded` via `invalidate_aliases`.
        writing(other, BLOCK);
        assert!(!published(guarded, guarded + BLOCK), "unguarded alias write must clear PUBLISHED");
        assert_eq!(guard(guarded, guarded + BLOCK), Some(vec![page]));
        drop_views(section, &[guarded, other], BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
#[allow(clippy::undocumented_unsafe_blocks)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50);
        writes_to_views_are_not_lost::<3>(50);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0);
    }

    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past) = (&by_bits, &past);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::views::beside(word, 8));
                            if let Some((to, _guard)) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Placeholders registered via `title_memory_placeholder` (as xmem does)
    /// are recognized as known holes even on hosts/Wine without
    /// `NtQueryVirtualMemory(MemoryRegionInformationEx = 7)`, and cleared on
    /// `title_memory_allocated` and `title_memory_freed`.
    #[test]
    fn registered_placeholder_holes_are_known_on_wine_and_windows() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, released at the end.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        assert_ne!(at, 0);
        super::title_memory_placeholder(at, BLOCKS * PAGE);
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE), "uncommitted placeholder block 0 must be recognized");
        assert!(super::placeholder(at / PAGE + 7), "uncommitted placeholder block 7 must be recognized");
        assert!(!super::placeholder(at / PAGE + 5), "mapped view block 5 must not report as uncommitted placeholder");
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "range with registered placeholder holes must publish whole");
        // Write to mapped block 5, re-ask, and confirm whole range re-publishes.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(42) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Unmap block 5 back to a placeholder; re-ask and confirm whole range stays published.
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (third, all) = ask(second);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Allocating non-placeholder memory over block 0 clears its placeholder status.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::PLACEHOLDERS.any(at / PAGE, at / PAGE + 1));
        assert!(super::PLACEHOLDERS.any(at / PAGE + 1, at / PAGE + 2));
        assert!(!super::published(at, end));
        let (_, all) = ask(third);
        assert_eq!(all, []);
        // Freeing the remaining blocks clears PLACEHOLDERS and guards cleanly.
        super::title_memory_unmapping(at + PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        super::title_memory_freed(at, BLOCKS * PAGE);
        assert!(!super::PLACEHOLDERS.any(at / PAGE, at / PAGE + BLOCKS));
        unsafe {
            for b in 0..BLOCKS {
                VirtualFree((at + b * PAGE) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }

    /// `shards_in` maps arbitrary block ranges (including wrap-around past
    /// shard 63 and spans >= 64 stripes) to exact 64-bit shard masks, and
    /// concurrent threads guarding/faulting independent views across stripes
    /// never deadlock or lose writes.
    #[test]
    fn guard_shards_mask_and_parallel_faults_are_exact() {
        use super::{BLOCK, STRIPE_SHIFT, shards_in};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        let stripe = 1usize << STRIPE_SHIFT;
        assert_eq!(shards_in(5, 5), 0);
        assert_eq!(shards_in(0, stripe), 1u64 << 0);
        assert_eq!(shards_in(stripe - 1, stripe + 1), (1u64 << 0) | (1u64 << 1));
        assert_eq!(shards_in(63 * stripe, 65 * stripe), (1u64 << 63) | (1u64 << 0));
        assert_eq!(shards_in(0, 64 * stripe), u64::MAX);
        assert_eq!(shards_in(7, 72 * stripe), u64::MAX);

        // Concurrent guard + VEH write fault across 4 independent sections.
        let mut views = Vec::new();
        for _ in 0..4 {
            // SAFETY: fresh pagefile sections mapped RW.
            let view = unsafe {
                let sec = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
                assert!(!sec.is_null());
                MapViewOfFile(sec, FILE_MAP_WRITE, 0, 0, BLOCK)
            };
            assert_ne!(view.Value as usize, 0);
            views.push(view);
        }
        let addrs: Vec<usize> = views.iter().map(|v| v.Value as usize).collect();
        std::thread::scope(|s| {
            for (idx, &at) in addrs.iter().enumerate() {
                s.spawn(move || {
                    for iter in 0u8..16 {
                        assert!(writes(at, at + BLOCK, true).is_some());
                        // SAFETY: mapped RW view; write faults into VEH and opens its shard.
                        unsafe { (at as *mut u8).write_volatile(iter.wrapping_add(idx as u8)) };
                        let (_, written) = writes(at, at + BLOCK, true).expect("view");
                        assert!(written.iter().any(|&(p, _)| p == at / PAGE));
                    }
                });
            }
        });
        for &at in &addrs {
            super::title_memory_unmapping(at, BLOCK);
        }
        for v in views {
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(v) };
        }
    }

    /// Re-guarding scattered dirty blocks inside one shard bridges across
    /// intervening already-`PAGE_READONLY` blocks into a single `VirtualProtect`
    /// while preserving clean/protected state and subsequent VEH write faults.
    #[test]
    fn bridged_guard_reprotects_across_protected_gaps() {
        use super::{BLOCK, PAGE, published};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        const N: usize = 6;
        let size = N * BLOCK;
        // SAFETY: fresh 6-block pagefile section mapped RW.
        let view = unsafe {
            let sec = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, size as u32, std::ptr::null());
            assert!(!sec.is_null());
            MapViewOfFile(sec, FILE_MAP_WRITE, 0, 0, size)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // First pass guards all 6 blocks and marks them in `VIEW_BLOCKS`.
        let (t0, _) = writes(at, at + size, true).expect("view");
        assert!(published(at, at + size));
        // Fault blocks 0, 2, 4 so blocks 1, 3, 5 stay `g.protected` as bridge gaps.
        for b in [0usize, 2, 4] {
            // SAFETY: mapped RW view; VEH opens only the faulted block.
            unsafe { ((at + b * BLOCK) as *mut u8).write_volatile((b + 1) as u8) };
        }
        assert!(published(at + BLOCK, at + 2 * BLOCK));
        assert!(published(at + 3 * BLOCK, at + 4 * BLOCK));
        // Re-guard all 6 blocks: blocks 0, 2, 4 bridge across 1 and 3 in one `VirtualProtect`.
        let (t1, pages) = writes(at, at + size, true).expect("view");
        for b in 0..N {
            let w = pages.iter().find(|&&(p, _)| p == (at + b * BLOCK) / PAGE).map_or(0, |&(_, w)| w);
            if matches!(b, 0 | 2 | 4) {
                assert!(w > t0, "block {b} should report written after fault");
            } else {
                assert!(w <= t0, "bridge block {b} should stay clean");
            }
        }
        assert!(published(at, at + size), "all 6 blocks should be protected and clean after bridged guard");
        // Verify both a previously-dirty block (2) and a bridge block (3) still fault and report writes.
        for b in [2usize, 3] {
            // SAFETY: mapped view; VEH opens the faulted block.
            unsafe { ((at + b * BLOCK + 16) as *mut u8).write_volatile(0x5a) };
        }
        let (_, pages2) = writes(at, at + size, true).expect("view");
        for b in 0..N {
            let w = pages2.iter().find(|&&(p, _)| p == (at + b * BLOCK) / PAGE).map_or(0, |&(_, w)| w);
            if matches!(b, 2 | 3) {
                assert!(w > t1, "block {b} should fault and report written after bridged guard");
            } else {
                assert!(w <= t1, "untouched block {b} should stay clean");
            }
        }
        super::title_memory_unmapping(at, size);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// Saturated `fread` lengths (`usize::MAX`) must never hang under guard
    /// locks, and overlapping concurrent `KernelWrite` guards on the same block
    /// must remain active until the LAST reader drops.
    #[test]
    fn saturated_kernel_writing_and_overlapping_refcount_are_safe() {
        use super::{BLOCK, PROTECTED};
        use windows_sys::Win32::System::Memory::*;
        // Saturated length must complete promptly without spinning 2^42 times.
        let huge = super::kernel_writing(0x1_0000, usize::MAX);
        drop(huge);
        assert!(!PROTECTED.any(1, usize::MAX));

        // Overlapping `KernelWrite`s on a real view block keep it unguarded
        // until both readers finish.
        let size = BLOCK;
        // SAFETY: fresh 1-block pagefile section mapped RW.
        let view = unsafe {
            let sec = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, size as u32, std::ptr::null());
            assert!(!sec.is_null());
            MapViewOfFile(sec, FILE_MAP_WRITE, 0, 0, size)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let _ = writes(at, at + size, true).expect("view");
        assert!(PROTECTED.any(at / BLOCK, at / BLOCK + 1));

        let k1 = super::kernel_writing(at, size);
        let k2 = super::kernel_writing(at, size);
        assert!(!PROTECTED.any(at / BLOCK, at / BLOCK + 1));
        // Dropping the first reader MUST keep the block unguarded while `k2` lives.
        drop(k1);
        let _ = writes(at, at + size, true);
        assert!(
            !PROTECTED.any(at / BLOCK, at / BLOCK + 1),
            "second overlapping KernelWrite must prevent re-guarding"
        );
        // Once the second reader drops, `writes` may guard the block again.
        drop(k2);
        let _ = writes(at, at + size, true);
        assert!(PROTECTED.any(at / BLOCK, at / BLOCK + 1));

        super::title_memory_unmapping(at, size);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// `crosses_reservation` must detect interior reservations/gaps wholly
    /// inside `[a_first, b_last)`, not only endpoint straddling.
    #[test]
    fn crosses_reservation_detects_interior_gaps() {
        use super::bits::crosses_reservation;
        let bounds = [(10, 20), (30, 40), (60, 70)];
        // Wholly inside one reservation: does not cross.
        assert!(!crosses_reservation(&bounds, 10, 20));
        assert!(!crosses_reservation(&bounds, 12, 18));
        // Wholly outside any known reservation: does not cross.
        assert!(!crosses_reservation(&bounds, 0, 10));
        assert!(!crosses_reservation(&bounds, 20, 30));
        assert!(!crosses_reservation(&bounds, 70, 90));
        // Endpoint straddling: crosses.
        assert!(crosses_reservation(&bounds, 5, 15));
        assert!(crosses_reservation(&bounds, 15, 25));
        assert!(crosses_reservation(&bounds, 15, 35));
        // Interior reservation strictly inside `[a_first, b_last)`: MUST cross!
        assert!(crosses_reservation(&bounds, 25, 45));
        assert!(crosses_reservation(&bounds, 5, 50));
    }

    /// `title_memory_freed` prunes `JOURNAL.written` and `JOURNAL.parts`, and
    /// `track()` heals stale `NON_WATCHED` bits if a VA is reused as
    /// `MEM_WRITE_WATCH`.
    #[test]
    fn journal_pruned_on_free_and_non_watched_self_heals() {
        use super::{NON_WATCHED, PAGE, journal, title_memory_freed, track};
        use windows_sys::Win32::System::Memory::*;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let size = 2 * PAGE;
        // SAFETY: fresh write-watched allocation.
        let p = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!p.is_null());
        let at = p as usize;
        let first = at / PAGE;
        let last = first + 2;
        // Poison `NON_WATCHED` as if an earlier non-watched allocation lived here.
        NON_WATCHED.set_range(first, last);
        // `track()` must clear the stale `NON_WATCHED` bit and track writes.
        let tracked = track(at, size, true).expect("track must heal stale NON_WATCHED");
        // SAFETY: committed allocation.
        unsafe { (at as *mut u8).write_volatile(0x42) };
        let dirty = tracked.take(at, at + size);
        assert!(!dirty.is_empty());
        assert!(journal().written.contains_key(&first));
        // Freeing must prune `JOURNAL.written` and `JOURNAL.parts`.
        title_memory_freed(at, size);
        assert!(!journal().written.contains_key(&first));
        assert!(!journal().parts.contains_key(&first));
        // SAFETY: our allocation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    /// Word-mask clearing (`Blocks::clear_word_mask`), batched `forget_journal_batch`,
    /// and partly-mapped placeholder fast-path in `protect_here` keep guard/publish
    /// state exact across mapped views and placeholder holes.
    #[test]
    fn word_mask_clear_forget_batch_and_placeholder_gap_fast_path() {
        use super::{Blocks, HAS_PARTS, PAGE, PUBLISHED, STRIPE_SHIFT, forget_journal_batch, guard_shard, journal, journal_mut, next_asking};
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::*;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // 1. Unit check `Blocks::clear_word_mask` returns exact prior bits & reclaims empty pieces.
        let base_block = 64 * 17;
        let shard = guard_shard(base_block);
        let w = base_block >> STRIPE_SHIFT;
        let mut blk = Blocks::new_for_shard(shard);
        blk.insert(base_block + 1);
        blk.insert(base_block + 5);
        blk.insert(base_block + 9);
        let cleared = blk.clear_word_mask(w, (1u64 << 1) | (1u64 << 5) | (1u64 << 3));
        assert_eq!(cleared, (1u64 << 1) | (1u64 << 5));
        assert!(!blk.contains(base_block + 1));
        assert!(!blk.contains(base_block + 5));
        assert!(blk.contains(base_block + 9));
        let cleared2 = blk.clear_word_mask(w, 1u64 << 9);
        assert_eq!(cleared2, 1u64 << 9);
        assert_eq!(blk.word(w), 0);

        // 2. `forget_journal_batch` clears partial-page entries across multiple ranges.
        let p0 = 0x7_a000_0000usize / PAGE;
        let p1 = p0 + 4;
        {
            let mut j = journal_mut();
            let now = next_asking();
            j.note(p0, 0b0011, now);
            j.note(p1, 0b1100, now);
        }
        assert!(HAS_PARTS.load(std::sync::atomic::Ordering::Acquire));
        forget_journal_batch(&[(p0 * PAGE, PAGE), (p1 * PAGE, PAGE)], true);
        assert!(!journal().parts.contains_key(&p0));
        assert!(!journal().parts.contains_key(&p1));
        assert!(!journal().written.contains_key(&p0));
        assert!(!journal().written.contains_key(&p1));

        // 3. Partly-mapped placeholder registered with both `title_memory_placeholder`
        // and `title_memory_view` protects mapped runs and marks placeholder gaps absent+held.
        const BLOCKS: usize = 4;
        // SAFETY: allocating a 4-block placeholder and a 2-block anonymous section.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            (at, section)
        };
        assert_ne!(at, 0);
        assert!(!section.is_null());
        super::title_memory_placeholder(at, BLOCKS * PAGE);
        crate::views::title_memory_section(section as usize, (2 * PAGE) as u64);
        let map_block = |idx: usize, off: u64| {
            // SAFETY: splitting and mapping one block of our test placeholder/section.
            unsafe {
                let to = at + idx * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    off,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert!(!view.Value.is_null());
                crate::views::title_memory_view(to, PAGE, section as usize, off);
            }
        };
        map_block(0, 0);
        map_block(2, PAGE as u64);
        let end = at + BLOCKS * PAGE;
        let _ = super::writes(at, end, true).expect("partly-mapped placeholder is a view");
        assert!(super::published(at, end), "mapped runs + placeholder gaps must publish cleanly");
        assert!(PUBLISHED.all(at / PAGE, end / PAGE));

        // Clean up views, section, and placeholder.
        super::title_memory_unmapping_batch(&[(at, PAGE), (at + 2 * PAGE, PAGE)]);
        // SAFETY: unmapping the two views we mapped above and freeing the placeholder.
        unsafe {
            for idx in [0usize, 2] {
                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + idx * PAGE) as *mut _ };
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            super::title_memory_freed(at, BLOCKS * PAGE);
            crate::views::title_memory_section_gone(section as usize);
            VirtualFree(at as *mut _, 0, MEM_RELEASE);
            CloseHandle(section);
        }
    }

    /// Stage C lazy demand-readback (`watch/demand.rs`): verifies `PAGE_NOACCESS`
    /// read fault, write fault, transparent `safecopy::copy`, `kernel_writing`
    /// pre-pull, `pull_demand_range`, `disarm_demand_range`, concurrent dual-thread
    /// single-pull deduplication, `guard_with_publishable` skipping `DEMAND` blocks,
    /// aliased-view refusal, and lock-free unmap disarm on real Win32 views.
    #[test]
    fn demand_noaccess_read_write_safecopy_kernel_concurrent_and_disarm() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use super::demand::clear_demand_handler;
        use super::{
            BLOCK, arm_demand_blocks, demand_stats, disarm_demand_range, has_demand_in,
            kernel_writing, pull_demand_range, register_demand_handler,
        };
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::*;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        const BLOCKS: usize = 5;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: creating a 5-block placeholder + anonymous pagefile section + 1-block alias slot + 1 write-watch block.
        let (at, alias_at, section, ww_at) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let alias_at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (BLOCKS * BLOCK) as u32,
                std::ptr::null(),
            );
            let ww_at = VirtualAlloc(
                std::ptr::null(),
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            (at, alias_at, section, ww_at)
        };
        assert_ne!(at, 0);
        assert_ne!(alias_at, 0);
        assert!(!section.is_null());
        assert_ne!(ww_at, 0);

        super::title_memory_placeholder(at, BLOCKS * BLOCK);
        super::title_memory_placeholder(alias_at, BLOCK);
        crate::views::title_memory_section(section as usize, (BLOCKS * BLOCK) as u64);
        // Map blocks 0..BLOCKS as one contiguous physical-page view.
        // SAFETY: mapping our test section onto the reserved placeholder.
        let mapped = unsafe {
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                at as *const _,
                0,
                BLOCKS * BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(!mapped.Value.is_null());
        crate::views::title_memory_view(at, BLOCKS * BLOCK, section as usize, 0);

        let first_block = at / BLOCK;
        let ww_block = ww_at / BLOCK;
        let pulls = Arc::new([const { AtomicUsize::new(0) }; BLOCKS]);
        let saw_beside = Arc::new([const { AtomicUsize::new(0) }; BLOCKS]);
        let pulls_cb = pulls.clone();
        let saw_beside_cb = saw_beside.clone();
        register_demand_handler(move |block, _is_write, beside| {
            if block == ww_block {
                let target = beside.unwrap_or(block * BLOCK);
                // SAFETY: `target` is our committed `MEM_WRITE_WATCH` block restored to RW.
                unsafe { (target as *mut u8).write_volatile(0xB7) };
                return true;
            }
            let Some(rel) = block.checked_sub(first_block).filter(|&r| r < BLOCKS) else {
                return false;
            };
            pulls_cb[rel].fetch_add(1, Ordering::SeqCst);
            let target = if let Some(addr) = beside {
                saw_beside_cb[rel].fetch_add(1, Ordering::SeqCst);
                addr
            } else {
                block * BLOCK
            };
            let fill = 0xA0u8 + rel as u8;
            // SAFETY: `target` is our 64 KiB `WholeView` (or restored RW title block).
            unsafe { (target as *mut u8).write_volatile(fill) };
            true
        });

        let all_blocks: Vec<usize> = (first_block..first_block + BLOCKS).collect();
        // Physical-page views not yet marked `g.clean` by `watch::writes()` must
        // refuse arming so pending CPU writes cannot be dropped.
        assert_eq!(arm_demand_blocks(&all_blocks), 0, "un-guarded view blocks must not arm");
        let (asked0, dirty0, via_guard0) =
            super::any_written_since(at, at + BLOCKS * BLOCK, 0, true).expect("view");
        assert!(dirty0 && via_guard0);
        let (_, dirty1, _) =
            super::any_written_since(at, at + BLOCKS * BLOCK, asked0, true).expect("view");
        assert!(!dirty1, "unchanged clean view must report false from any_written_since");

        assert_eq!(arm_demand_blocks(&all_blocks), BLOCKS);
        assert!(has_demand_in(at, BLOCKS * BLOCK));
        assert!(super::title_memory_has_demand_sections(&[(section as usize, 0, BLOCK)]));
        assert!(
            crate::views::beside(at, BLOCK).is_none(),
            "views::beside must refuse armed DEMAND blocks to prevent stale reads"
        );

        // `writes()` / `guard_with_publishable()` must skip DEMAND blocks without
        // turning `PAGE_NOACCESS` into `PAGE_READONLY` or marking them published.
        let _ = super::writes(at, at + BLOCKS * BLOCK, true);
        assert!(has_demand_in(at, BLOCKS * BLOCK));
        assert!(!super::published(at, at + BLOCKS * BLOCK));

        // Block 0: CPU READ fault materializes `0xA0` via `beside`.
        // SAFETY: VEH intercepts `PAGE_NOACCESS` and restores access before resuming.
        let b0 = unsafe { (at as *const u8).read_volatile() };
        assert_eq!(b0, 0xA0);
        assert_eq!(pulls[0].load(Ordering::SeqCst), 1);
        assert_eq!(saw_beside[0].load(Ordering::SeqCst), 1);
        assert!(!has_demand_in(at, BLOCK));

        // Block 1: CPU WRITE fault materializes `0xA1` at offset 0, then lands `0xCD` at offset 4.
        // SAFETY: VEH intercepts WRITE fault on `PAGE_NOACCESS` block 1.
        unsafe { ((at + BLOCK + 4) as *mut u8).write_volatile(0xCD) };
        // SAFETY: block 1 is now `PAGE_READWRITE`.
        assert_eq!(unsafe { ((at + BLOCK) as *const u8).read_volatile() }, 0xA1);
        // SAFETY: block 1 offset 4 holds our written byte.
        assert_eq!(unsafe { ((at + BLOCK + 4) as *const u8).read_volatile() }, 0xCD);
        assert_eq!(pulls[1].load(Ordering::SeqCst), 1);
        // Dirty un-scanned view block 1 must refuse arming until `writes()` re-guards it clean.
        assert_eq!(arm_demand_blocks(&[first_block + 1]), 0, "dirty view block must refuse arm");

        // Block 2: `safecopy::copy` must transparently materialize `0xA2` (NOT read zeros!).
        let mut dst = [0u8; 16];
        // SAFETY: `dst` is 16 bytes; block 2 is our `PAGE_NOACCESS` view.
        let copied = unsafe { crate::safecopy::copy(dst.as_mut_ptr(), (at + 2 * BLOCK) as *const u8, 16) };
        assert!(copied, "safecopy::copy must trigger demand pull instead of failing");
        assert_eq!(dst[0], 0xA2);
        assert_eq!(pulls[2].load(Ordering::SeqCst), 1);

        // Block 3: `pull_demand_range`, then re-arm + `kernel_writing`, then re-arm + `disarm_demand_range`.
        pull_demand_range(at + 3 * BLOCK, BLOCK);
        assert_eq!(pulls[3].load(Ordering::SeqCst), 1);
        assert!(!has_demand_in(at + 3 * BLOCK, BLOCK));
        // SAFETY: block 3 was just materialized to `PAGE_READWRITE`.
        assert_eq!(unsafe { ((at + 3 * BLOCK) as *const u8).read_volatile() }, 0xA3);

        let _ = super::writes(at + 3 * BLOCK, at + 4 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 3]), 1);
        let kw = kernel_writing(at + 3 * BLOCK, BLOCK);
        assert_eq!(pulls[3].load(Ordering::SeqCst), 2);
        assert!(!has_demand_in(at + 3 * BLOCK, BLOCK));
        drop(kw);

        let _ = super::writes(at + 3 * BLOCK, at + 4 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 3]), 1);
        disarm_demand_range(at + 3 * BLOCK, BLOCK);
        assert_eq!(pulls[3].load(Ordering::SeqCst), 2, "disarm must not call pull");
        assert!(!has_demand_in(at + 3 * BLOCK, BLOCK));
        // SAFETY: block 3 was disarmed back to `PAGE_READWRITE`.
        assert_eq!(unsafe { ((at + 3 * BLOCK) as *const u8).read_volatile() }, 0xA3);

        // Block 4: concurrent dual-thread READ fault invokes `pull` exactly once.
        let addr4 = at + 4 * BLOCK;
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = barrier.clone();
        let t1 = std::thread::spawn(move || {
            b1.wait();
            // SAFETY: block 4 is armed `PAGE_NOACCESS` and materialized on fault.
            unsafe { (addr4 as *const u8).read_volatile() }
        });
        barrier.wait();
        // SAFETY: as above.
        let v_main = unsafe { (addr4 as *const u8).read_volatile() };
        let v_peer = t1.join().expect("peer thread");
        assert_eq!(v_main, 0xA4);
        assert_eq!(v_peer, 0xA4);
        assert_eq!(pulls[4].load(Ordering::SeqCst), 1, "concurrent fault must pull exactly once");

        // Block 3 (physical view via `beside`): 500-iter concurrent arm/disarm vs READ + `safecopy`.
        let addr3 = at + 3 * BLOCK;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_r = stop.clone();
        let reader = std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            let mut reads = 0usize;
            while !stop_r.load(Ordering::Acquire) || reads < 500 {
                // SAFETY: `addr3` stays mapped throughout; VEH handles `PAGE_NOACCESS`.
                let v = unsafe { (addr3 as *const u8).read_volatile() };
                assert_eq!(v, 0xA3, "concurrent read must see materialized byte");
                // SAFETY: `dst` is 16 bytes and `addr3` stays mapped.
                let ok = unsafe { crate::safecopy::copy(dst.as_mut_ptr(), addr3 as *const u8, 16) };
                assert!(ok, "concurrent safecopy must not fail during disarm/re-arm race");
                assert_eq!(dst[0], 0xA3);
                reads += 1;
            }
        });
        for _ in 0..500 {
            let _ = super::writes(addr3, addr3 + BLOCK, true);
            let _ = arm_demand_blocks(&[first_block + 3]);
            std::thread::yield_now();
            disarm_demand_range(addr3, BLOCK);
        }
        stop.store(true, Ordering::Release);
        reader.join().expect("reader thread");

        // `MEM_WRITE_WATCH` block (`beside == None`): 500-iter concurrent arm/disarm vs
        // READ + `safecopy` + WRITE stress test exercising both READ and WRITE re-arm races.
        // SAFETY: seed byte 0 with `0xB7` before starting the concurrent race.
        unsafe { (ww_at as *mut u8).write_volatile(0xB7) };
        let stop_ww = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_ww_r = stop_ww.clone();
        let ww_peer = std::thread::spawn(move || {
            let mut dst = [0u8; 16];
            let mut iters = 0usize;
            while !stop_ww_r.load(Ordering::Acquire) || iters < 500 {
                // SAFETY: `ww_at` stays committed throughout; VEH handles `PAGE_NOACCESS`.
                let v = unsafe { (ww_at as *const u8).read_volatile() };
                assert_eq!(v, 0xB7);
                // SAFETY: `dst` is 16 bytes and `ww_at` stays committed.
                let ok = unsafe { crate::safecopy::copy(dst.as_mut_ptr(), ww_at as *const u8, 16) };
                assert!(ok, "concurrent MEM_WRITE_WATCH safecopy must not fail");
                assert_eq!(dst[0], 0xB7);
                // SAFETY: offset 8 write exercises concurrent WRITE fault during arm/disarm ping-pong.
                unsafe { ((ww_at + 8) as *mut u8).write_volatile((iters & 0xFF) as u8) };
                iters += 1;
            }
        });
        for _ in 0..500 {
            let _ = arm_demand_blocks(&[ww_block]);
            std::thread::yield_now();
            disarm_demand_range(ww_at, BLOCK);
        }
        stop_ww.store(true, Ordering::Release);
        ww_peer.join().expect("ww peer thread");
        disarm_demand_range(ww_at, BLOCK);

        // `title_memory_pull_demand_sections` materializes armed view block 2 before remap.
        let _ = super::writes(at + 2 * BLOCK, at + 3 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 2]), 1);
        let pulls2_before = pulls[2].load(Ordering::SeqCst);
        super::title_memory_pull_demand_sections(&[(section as usize, (2 * BLOCK) as u64, BLOCK)]);
        assert_eq!(pulls[2].load(Ordering::SeqCst), pulls2_before + 1);
        assert!(!has_demand_in(at + 2 * BLOCK, BLOCK));

        // Sub-64 KiB `title_memory_written` on an armed block (aligned start OR
        // interior offset) must materialize rather than silently disarm; whole-64 KiB
        // `title_memory_written` disarms without calling `pull`.
        let _ = super::writes(at + 2 * BLOCK, at + 3 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 2]), 1);
        let pulls2_sub0 = pulls[2].load(Ordering::SeqCst);
        super::title_memory_written(at + 2 * BLOCK, 4096, true);
        assert_eq!(pulls[2].load(Ordering::SeqCst), pulls2_sub0 + 1, "leading partial write must materialize");
        assert!(!has_demand_in(at + 2 * BLOCK, BLOCK));

        let _ = super::writes(at + 2 * BLOCK, at + 3 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 2]), 1);
        let pulls2_sub1 = pulls[2].load(Ordering::SeqCst);
        super::title_memory_written(at + 2 * BLOCK + 4096, 4096, true);
        assert_eq!(pulls[2].load(Ordering::SeqCst), pulls2_sub1 + 1, "interior partial write must materialize");
        assert!(!has_demand_in(at + 2 * BLOCK, BLOCK));

        let _ = super::writes(at + 2 * BLOCK, at + 3 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 2]), 1);
        let pulls2_full = pulls[2].load(Ordering::SeqCst);
        super::title_memory_written(at + 2 * BLOCK, BLOCK, true);
        assert_eq!(pulls[2].load(Ordering::SeqCst), pulls2_full, "whole-block write disarms without pull");
        assert!(!has_demand_in(at + 2 * BLOCK, BLOCK));

        // Multi-page view split: when block 0 of a 3-block view is armed and
        // block 2 is being unmapped, checking/pulling the full containing view
        // span `(at, 3 * BLOCK)` preserves block 0's GPU byte (`0xA0`).
        // SAFETY: clobber byte 0 with a sentinel before re-guarding and re-arming block 0.
        unsafe { (at as *mut u8).write_volatile(0x00) };
        let _ = super::writes(at, at + BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block]), 1);
        assert!(!super::title_memory_has_demand_ranges(&[(at + 2 * BLOCK, BLOCK)]));
        assert!(super::title_memory_has_demand_ranges(&[(at, 3 * BLOCK)]));
        let pulls0_before_split = pulls[0].load(Ordering::SeqCst);
        super::title_memory_pull_demand_ranges(&[(at, 3 * BLOCK)]);
        assert_eq!(pulls[0].load(Ordering::SeqCst), pulls0_before_split + 1);
        // SAFETY: block 0 was materialized before view split and still shows `0xA0`.
        assert_eq!(unsafe { (at as *const u8).read_volatile() }, 0xA0);

        // Aliasing an ALREADY-ARMED block via `title_memory_view` (outside
        // `title_memory_remapping`) must pull GPU bytes before exposing the
        // alias so both views observe `0xA0`, then refuse re-arming.
        // SAFETY: clobber byte 0 with a sentinel before re-guarding and re-arming block 0.
        unsafe { (at as *mut u8).write_volatile(0x00) };
        let _ = super::writes(at, at + BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block]), 1);
        let pulls0_before_alias = pulls[0].load(Ordering::SeqCst);
        // SAFETY: mapping an alias of page 0 at `alias_at`.
        let alias_view = unsafe {
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                alias_at as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(!alias_view.Value.is_null());
        crate::views::title_memory_view(alias_at, BLOCK, section as usize, 0);
        assert_eq!(
            pulls[0].load(Ordering::SeqCst),
            pulls0_before_alias + 1,
            "mapping an alias onto an armed block must materialize GPU bytes"
        );
        assert!(!has_demand_in(at, BLOCK));
        // SAFETY: block 0 was materialized to `PAGE_READWRITE` and shares physical backing with `alias_at`.
        assert_eq!(unsafe { (at as *const u8).read_volatile() }, 0xA0);
        // SAFETY: `alias_at` maps the same physical page 0.
        assert_eq!(unsafe { (alias_at as *const u8).read_volatile() }, 0xA0);
        assert_eq!(arm_demand_blocks(&[first_block]), 0, "aliased block must not arm");

        // Re-guard and re-arm unaliased block 1, then verify `title_memory_unmapping` disarms cleanly.
        let _ = super::writes(at + BLOCK, at + 2 * BLOCK, true);
        assert_eq!(arm_demand_blocks(&[first_block + 1]), 1);
        let pulls_before_unmap = pulls[1].load(Ordering::SeqCst);
        super::title_memory_unmapping(at, BLOCKS * BLOCK);
        assert!(!has_demand_in(at, BLOCKS * BLOCK));
        assert_eq!(pulls[1].load(Ordering::SeqCst), pulls_before_unmap);
        let stats = demand_stats();
        assert!(stats[1] >= 3 && stats[2] >= 1 && stats[3] >= 3 && stats[4] >= 2);

        // Clean up handler, views, section, and placeholders.
        clear_demand_handler();
        super::title_memory_unmapping(alias_at, BLOCK);
        // SAFETY: unmapping test views and freeing placeholders/section/write-watch block.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), mapped, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), alias_view, MEM_PRESERVE_PLACEHOLDER);
            super::title_memory_freed(at, BLOCKS * BLOCK);
            super::title_memory_freed(alias_at, BLOCK);
            super::title_memory_freed(ww_at, BLOCK);
            crate::views::title_memory_section_gone(section as usize);
            VirtualFree(at as *mut _, 0, MEM_RELEASE);
            VirtualFree(alias_at as *mut _, 0, MEM_RELEASE);
            VirtualFree(ww_at as *mut _, 0, MEM_RELEASE);
            CloseHandle(section);
        }
    }
}
