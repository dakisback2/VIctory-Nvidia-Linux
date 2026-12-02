//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether `prepare` reads `src` from title memory on the CPU.
    pub(super) fn reads_from_cpu(&self) -> bool {
        self.from.is_some()
    }

    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        if !free && let Some(to) = self.from {
            if self.len <= 4096 {
                let mut stack = [0u8; 4096];
                let slice = &mut stack[..self.len];
                // (What is not there reads as zeros, as any copy's source.)
                copy_mapped(slice.as_mut_ptr(), self.src as *const u8, self.len, false);
                // SAFETY: the list's own upload memory of that many bytes.
                unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), to as *mut u8, self.len) };
                return None;
            }
            let mut bytes = vec![0u8; self.len];
            copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let matched = if self.len <= 4096 {
            let mut stack = [0u8; 4096];
            let there = &mut stack[..self.len];
            read_into(self.dst as *const u8, there) && there == bytes.as_slice()
        } else {
            thread_local! {
                static VERIFY_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            VERIFY_BUF.with(|buf| {
                let mut there = buf.borrow_mut();
                if there.len() < self.len {
                    there.resize(self.len, 0);
                }
                let slice = &mut there[..self.len];
                let ok = read_into(self.dst as *const u8, slice) && slice == bytes.as_slice();
                if there.capacity() > (1 << 20) {
                    *there = Vec::new();
                }
                ok
            })
        };
        matched.then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether `step` reads any of the joined `ranges` on the CPU.
pub(super) fn step_reads(step: &Step, ranges: &[(usize, usize)]) -> bool {
    match step {
        &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(ranges, src, src + len),
        Step::Texture(staging) => {
            let (at, len) = staging.memory();
            touches(ranges, at, at + len)
        }
        &Step::Plane((at, len), _) => touches(ranges, at, at.saturating_add(len)),
        Step::Host(_, (from, to)) => touches(ranges, *from, *to),
        Step::Placed(p) => p.from.is_some() && touches(ranges, p.src, p.src + p.len),
        _ => false,
    }
}

pub(super) fn enhanced_barriers(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Returns `list` as [`ID3D12GraphicsCommandList7`] when Enhanced Barriers are
/// supported on `host` (ensuring every buffer-barrier caller uses the exact
/// same enhanced-vs-legacy decision on a given command list).
#[inline]
pub(super) fn enhanced_list7(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
) -> Option<ID3D12GraphicsCommandList7> {
    enhanced_barriers(host)
        .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
        .flatten()
}

#[inline]
fn merge_access(a: D3D12_BARRIER_ACCESS, b: D3D12_BARRIER_ACCESS) -> D3D12_BARRIER_ACCESS {
    if a == D3D12_BARRIER_ACCESS_COMMON || b == D3D12_BARRIER_ACCESS_COMMON {
        D3D12_BARRIER_ACCESS_COMMON
    } else {
        a | b
    }
}

/// Synchronizes only the specified `(buffer, access_before, access_after)` pairs
/// across shading, copy, and indirect stages via Enhanced Buffer Barriers
/// (avoiding global ROP/RT/texture drains and over-broad cache flushes),
/// falling back to [`wait_for_all`] if Enhanced Barriers are unavailable.
///
/// # Safety
/// An open list; every resource in `buffers` is live for the call.
unsafe fn sync_buffers(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    buffers: &[(&ID3D12Resource, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS)],
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
) {
    if buffers.is_empty() {
        return;
    }
    // SAFETY: the caller's; borrowed `pResource` inside `ManuallyDrop`.
    unsafe {
        if enhanced_barriers(host) && let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
            let mut barriers: [D3D12_BUFFER_BARRIER; 2] = std::array::from_fn(|_| D3D12_BUFFER_BARRIER::default());
            let mut n = 0usize;
            for &(buf, access_before, access_after) in buffers.iter().take(2) {
                if n > 0 && barriers[0].pResource.as_ref().is_some_and(|b| b.as_raw() == buf.as_raw()) {
                    barriers[0].AccessBefore = merge_access(barriers[0].AccessBefore, access_before);
                    barriers[0].AccessAfter = merge_access(barriers[0].AccessAfter, access_after);
                    continue;
                }
                barriers[n] = D3D12_BUFFER_BARRIER {
                    SyncBefore: sync_before,
                    SyncAfter: sync_after,
                    AccessBefore: access_before,
                    AccessAfter: access_after,
                    pResource: std::mem::transmute_copy(buf),
                    Offset: 0,
                    Size: u64::MAX,
                };
                n += 1;
            }
            list7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: n as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: barriers.as_ptr(),
                },
            }]);
            return;
        }
        wait_for_all(host, list);
    }
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    // SAFETY: the caller's.
    unsafe {
        if enhanced_barriers(host) && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). Returns the destination shadow's id if placed,
    /// or `None` if the copy is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> Option<u64> {
        if !on() {
            return None;
        }
        let host = host()?;
        let to = crate::shadow::peek(dst as u64, len as u64)?;
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => Some(self.scratch_at(len as u64)?),
            None => return None,
        };
        let at = to.offset(dst as u64);
        let sync_all_buf = D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
            | D3D12_BARRIER_SYNC_INDEX_INPUT
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let between = self.between_reused(host, len as u64)?;
                    // SAFETY: open list; `from`, `to`, and `between` are live buffers held on the list with valid offsets.
                    unsafe {
                        sync_buffers(
                            host,
                            &self.list,
                            &[(&from.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE)],
                            sync_all_buf,
                            D3D12_BARRIER_SYNC_COPY,
                        );
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        sync_buffers(
                            host,
                            &self.list,
                            &[(&to.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_DEST)],
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COPY,
                        );
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        // Leave reusable intermediate buffer in COMMON so later
                        // same-buffer copies in this list promote cleanly to COPY_DEST.
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                    }
                } else {
                    // SAFETY: open list; distinct live buffers held on the list with valid offsets.
                    unsafe {
                        sync_buffers(
                            host,
                            &self.list,
                            &[
                                (&to.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST),
                                (&from.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE),
                            ],
                            sync_all_buf,
                            D3D12_BARRIER_SYNC_COPY,
                        );
                        self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64);
                    }
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => {
                // SAFETY: open list; `from` is scratch upload memory held on the list, `to` is live.
                unsafe {
                    sync_buffers(
                        host,
                        &self.list,
                        &[(&to.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST)],
                        sync_all_buf,
                        D3D12_BARRIER_SYNC_COPY,
                    );
                    self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
                }
            }
            (None, None) => return None,
        }
        // SAFETY: open list; make copied bytes visible to later readers/writers of `to.buffer`.
        unsafe {
            sync_buffers(
                host,
                &self.list,
                &[(&to.buffer, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COMMON)],
                D3D12_BARRIER_SYNC_COPY,
                sync_all_buf,
            );
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        // `sync_buffers(..., COPY -> sync_all_buf)` already synchronized `to.buffer`
        // for all subsequent shading/copy/indirect stages; preserve the list's
        // UAV-dirty tracking while registering the CPU copy-back range.
        {
            let _preserve = self.preserve_uav_sync();
            to.gpu_writes(self, dst as u64, len as u64);
        }
        let to_id = to.id();
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        drop(deferred);
        self.has_placed.store(true, Ordering::Release);
        self.changed_something();
        Some(to_id)
    }

    /// If an earlier [`HostList::place_copy`] in this list wrote `[address, address + size)`
    /// into a host shadow buffer (with no intervening CPU copy or host step overwriting it),
    /// returns `(buffer, gpu_va)` suitable for binding directly as a 256-byte-aligned CBV so
    /// the draw reads the placed GPU copy's bytes in command-list order without a CPU fill or stall.
    /// When the destination address is not 256-byte aligned (or sits within 256 bytes of the
    /// shadow buffer's end), copies the bytes on the GPU into a reusable 256-byte-aligned
    /// device-local bump buffer owned by this list.
    pub(crate) fn placed_constant(&self, address: u64, size: u32) -> Option<(ID3D12Resource, u64)> {
        if size == 0 || !self.has_placed.load(Ordering::Acquire) {
            return None;
        }
        let from = address as usize;
        let to = from.checked_add(size as usize)?;
        let cbv_size = u64::from(size.min(64 << 10).next_multiple_of(256));
        let found = {
            let deferred = self.deferred();
            let mut hit = None;
            for step in deferred.copies.iter().rev() {
                match step {
                    Step::Placed(p) if p.dst <= from && to <= p.dst + p.len => {
                        hit = Some(p.shadow.clone());
                        break;
                    }
                    Step::Placed(p) if p.dst < to && from < p.dst + p.len => break,
                    Step::Copy(dst, _, len) if *dst < to && from < *dst + *len => break,
                    Step::Run(_) => break,
                    _ => {}
                }
            }
            hit
        }?;
        let offset = found.offset_in(address)?;
        let gpu = found.gpu(address);
        let width = found.width();
        if gpu.is_multiple_of(256) && offset.checked_add(cbv_size)? <= width {
            return Some((found.buffer.clone(), gpu));
        }
        let copy_len = u64::from(size.min(64 << 10));
        if offset.checked_add(copy_len)? > width {
            return None;
        }
        let host = host()?;
        let (cbv_buf, cbv_gpu, at) = self.place_cbv_at(host, cbv_size)?;
        let sync_all_buf = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY;
        // SAFETY: open list, live buffers, ranges validated inside both buffers.
        unsafe {
            sync_buffers(
                host,
                &self.list,
                &[(&found.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE)],
                sync_all_buf,
                D3D12_BARRIER_SYNC_COPY,
            );
            self.list.CopyBufferRegion(&cbv_buf, at, &found.buffer, offset, copy_len);
            sync_buffers(
                host,
                &self.list,
                &[(
                    &cbv_buf,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_CONSTANT_BUFFER | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                )],
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_ALL_SHADING,
            );
        }
        Some((cbv_buf, cbv_gpu + at))
    }

    /// Bump-allocates `cbv_size` (256-byte-aligned) bytes from this list's reusable
    /// device-local CBV staging buffer, growing by doubling if exhausted in one recording.
    fn place_cbv_at(&self, host: &Host, cbv_size: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let mut slot = self.place_cbv.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buf, gpu, cap, next)) = slot.as_mut()
            && *next + cbv_size <= *cap
        {
            let at = *next;
            *next += cbv_size;
            return Some((buf.clone(), *gpu, at));
        }
        let prev = slot.as_ref().map_or(0, |(_, _, cap, _)| *cap);
        let alloc = prev.saturating_mul(2).max(cbv_size).max(64 << 10).next_multiple_of(1 << 16);
        let (buf, alloc) = take_local_uav(host, alloc)?;
        name(&buf, || format!("placed constant copies {alloc:#x}"));
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let old = slot.replace((buf.clone(), gpu, alloc, cbv_size));
        drop(slot);
        if let Some((old_buf, ..)) = old {
            self.keep(&old_buf);
        }
        Some((buf, gpu, 0))
    }

    /// For a copy of `[src, src + len)` into a texture: a reusable buffer
    /// (left in `COPY_SOURCE`) that holds what shaders wrote there, at this
    /// place of the list. Call [`Self::release_place_source`] right after
    /// recording the consuming `CopyTextureRegion` so the buffer returns to
    /// `COMMON` for reuse on later copies in the same recording.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between_reused(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        let sync_all_buf = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY;
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            sync_buffers(
                host,
                &self.list,
                &[(&from.buffer, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE)],
                sync_all_buf,
                D3D12_BARRIER_SYNC_COPY,
            );
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        Some(between)
    }

    /// Transitions the reusable [`Self::place_source`] intermediate buffer back
    /// from `COPY_SOURCE` to `COMMON` once its `CopyTextureRegion` is recorded.
    pub(crate) fn release_place_source(&self, buffer: &ID3D12Resource) {
        // SAFETY: an open list; `buffer` was left in `COPY_SOURCE` by `place_source`.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A reusable buffer on the card for same-buffer and texture-source copies
    /// on this list, grown by doubling as needed (older smaller buffers stay
    /// alive until reset).
    fn between_reused(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let needed = len.max(64 << 10).next_multiple_of(1 << 16);
        let mut slot = self.place_between.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev.saturating_mul(2).max(needed).next_multiple_of(1 << 16);
        let (buffer, alloc) = take_local_uav(host, alloc)?;
        name(&buffer, || format!("bytes between copies {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
