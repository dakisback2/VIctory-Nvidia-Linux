use super::super::{VIEW_TAG, View, view_alive, view_at};
use super::*;
use crate::host::host;

/// Appends `old` to `retired` if no equal COM pointer is already present.
#[inline]
fn push_retired(retired: &mut Vec<ID3D12Resource>, old: ID3D12Resource) {
    use windows::core::Interface;
    let raw = old.as_raw();
    if retired.last().is_some_and(|r| r.as_raw() == raw) {
        return;
    }
    if !retired.iter().any(|r| r.as_raw() == raw) {
        retired.push(old);
    }
}

impl HostHeap {
    /// Copies a cached pre-built CPU null descriptor directly into shader-visible
    /// slot `index` in a single `CopyDescriptorsSimple` call.
    #[inline]
    fn copy_cached_null(&self, index: u32, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if let Some(host) = host() {
            // SAFETY: `src` is a live immutable CPU descriptor; `self.cpu(index)` is in bounds.
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(index),
                    src,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
    }

    /// Writes a generic null SRV into view-heap slot `index` via a single
    /// cached CPU-to-shader-visible copy (or staged fallback).
    pub(super) fn write_cached_null_view(&self, index: u32) {
        if self.sampler {
            return;
        }
        if let Some(src) = cached_null_view() {
            self.copy_cached_null(index, src);
        } else {
            null_view(self.at(index));
            self.put(index);
        }
    }

    /// Writes a kind-matched null descriptor for `view` into view-heap slot
    /// `index`, preferring the immutable cached null descriptors over per-slot
    /// `Create*View` COM calls.
    pub(super) fn write_null_for(&self, index: u32, view: &View) {
        if self.sampler {
            return;
        }
        if let Some(src) = cached_null_for(view) {
            self.copy_cached_null(index, src);
        } else {
            null_for(view, self.at(index));
            self.put(index);
        }
    }

    /// Writes the neutral grey stand-in texture descriptor for `view` into
    /// view-heap slot `index` (when 2D or 2D array), else a kind-matched null
    /// descriptor. Returns the pinned neutral texture when used.
    pub(super) fn write_neutral_for(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        if self.sampler {
            return None;
        }
        if let Some((src, tex)) = cached_neutral_for(view) {
            self.copy_cached_null(index, src);
            return Some(tex);
        }
        self.write_null_for(index, view);
        None
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    #[cfg(test)]
    pub(crate) fn make_null(&self, index: u32) {
        self.make_null_with(index, None);
    }

    /// Batched variant of [`HostHeap::make_null`] that accumulates deduplicated
    /// replaced resources in `retired` so the caller retires them under a single lock.
    pub(crate) fn make_null_batched(&self, index: u32, retired: &mut Vec<ID3D12Resource>) {
        self.make_null_with(index, Some(retired));
    }

    fn make_null_with(&self, index: u32, retired: Option<&mut Vec<ID3D12Resource>>) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            self.write_cached_null_view(index);
            self.write_stride(index, 0);
        }
        if self.has_raw_twins() {
            self.clear_twin(index);
        }
        match retired {
            Some(buf) => self.keep_batched(index, None, buf),
            None => self.keep(index, None),
        }
    }

    /// Where the raw twin of slot `index` is made.
    pub(super) fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    pub(super) fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether this heap maintains shadow raw-buffer twin descriptors.
    #[inline]
    pub(crate) fn has_raw_twins(&self) -> bool {
        !self.twins.is_empty()
    }

    /// The raw twin of slot `index` is a null view again.
    pub(super) fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            if let Some(src) = cached_null_buffer_view() {
                self.copy_cached_null(self.raw + index, src);
            } else {
                null_buffer_view(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    pub(super) fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if let Some(old) = self.swap_kept(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// Batched variant of [`HostHeap::keep`] that collects deduplicated replaced
    /// resources into `retired` for a single `retire_resources` call per chunk.
    pub(super) fn keep_batched(&self, index: u32, resource: Option<ID3D12Resource>, retired: &mut Vec<ID3D12Resource>) {
        if let Some(old) = self.swap_kept(index, resource) {
            push_retired(retired, old);
        }
    }

    /// Like [`HostHeap::keep_batched`], borrowing `resource` so repeated writes
    /// of the same resource skip COM `AddRef`/`Release`.
    pub(super) fn keep_ref_batched(
        &self,
        index: u32,
        resource: Option<&ID3D12Resource>,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        self.keep_ref_with(index, resource, Some(retired));
    }

    pub(super) fn keep_ref_with(
        &self,
        index: u32,
        resource: Option<&ID3D12Resource>,
        retired: Option<&mut Vec<ID3D12Resource>>,
    ) {
        if resource.is_none() && !self.kept_present.contains(index) {
            return;
        }
        let Some(slot_mutex) = self.kept.get(index as usize) else {
            return;
        };
        use windows::core::Interface;
        let target_raw = resource.map(Interface::as_raw);
        let old = {
            let mut slot = slot_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().map(Interface::as_raw) == target_raw {
                return;
            }
            if resource.is_some() {
                self.kept_present.put_locked(index);
            } else {
                self.kept_present.remove(index);
            }
            std::mem::replace(&mut *slot, resource.cloned())
        };
        if let Some(old) = old {
            match retired {
                Some(buf) => push_retired(buf, old),
                None => crate::host::retire_resource(old),
            }
        }
    }

    pub(super) fn swap_kept(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        if resource.is_none() && !self.kept_present.contains(index) {
            return None;
        }
        let slot = self.kept.get(index as usize)?;
        use windows::core::Interface;
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        // The same again: nothing to retire.
        if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
            return None;
        }
        if resource.is_some() {
            self.kept_present.put_locked(index);
        } else {
            self.kept_present.remove(index);
        }
        std::mem::replace(&mut *slot, resource)
    }

    /// What slot `index` views.
    pub(super) fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        if !self.kept_present.contains(index) {
            return None;
        }
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        if let Some(src) = cached_null_buffer_view() {
            self.copy_cached_null(index, src);
        } else {
            null_buffer_view(self.at(index));
            self.put(index);
        }
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        if let Some(src) = cached_null_raw_uav() {
            self.copy_cached_null(index, src);
        } else if let Some(host) = host() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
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
            // SAFETY: a slot of our heap; a null resource is allowed with a desc.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    self.at(index),
                )
            };
            self.put(index);
        } else {
            return;
        }
        if self.has_raw_twins() {
            self.clear_twin(index);
        }
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    #[cfg(test)]
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        // SAFETY: live buffer.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        let mut retired = Vec::new();
        self.constant_at_batched(index, buffer, base, gpu, size, &mut retired);
        crate::host::retire_resources(retired);
    }

    /// Batched variant of [`HostHeap::constant_at`] that takes a precomputed
    /// `buffer_gpu` base VA and accumulates deduplicated replaced resources in
    /// `retired` so the caller retires them under a single lock.
    pub(crate) fn constant_at_batched(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: u64,
        gpu: u64,
        size: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        let Some(host) = host() else { return };
        let stage0 = staged(false, 0);
        let stage1 = self.has_raw_twins().then(|| staged(false, 1)).flatten();
        self.constant_at_prepared(host, stage0, stage1, index, buffer, buffer_gpu, gpu, size, retired);
    }

    /// Pre-resolved inner helper for [`HostHeap::constant_at_batched`] and
    /// `descriptor::constant_slots`: avoids repeated per-slot `host()` and
    /// thread-local `staged()` lookups, and skips `buffer.clone()` when the
    /// slot already keeps `buffer`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn constant_at_prepared(
        &self,
        host: &crate::host::Host,
        stage0: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        stage1: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: u64,
        gpu: u64,
        size: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        let dst = self.cpu(index);
        // SAFETY: a slot of our heap (or thread-local stage heap); the memory is the caller's.
        unsafe {
            match stage0 {
                Some(s0) => {
                    host.device.CreateConstantBufferView(Some(&desc), s0);
                    host.device.CopyDescriptorsSimple(1, dst, s0, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                }
                None => host.device.CreateConstantBufferView(Some(&desc), dst),
            }
        };
        // A program that reads it as raw bytes reads its twin.
        if self.has_raw_twins() {
            if desc.SizeInBytes > 0 && (index as usize) < self.twins.len() {
                let first = (gpu - buffer_gpu) / 4;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: desc.SizeInBytes / 4,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                let twin_dst = self.cpu(self.raw + index);
                // SAFETY: as above, and a slot of our heaps.
                unsafe {
                    match stage1 {
                        Some(s1) => {
                            host.device.CreateShaderResourceView(buffer, Some(&raw), s1);
                            host.device.CopyDescriptorsSimple(1, twin_dst, s1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                        }
                        None => host.device.CreateShaderResourceView(buffer, Some(&raw), twin_dst),
                    }
                };
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin(index);
            }
        }
        self.write_stride(index, 0);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_ref_batched(index, holds.then_some(buffer), retired);
    }

    /// Batched CBV writer for `descriptor::constant_slots`: when raw buffer twins
    /// are inactive (`self.twins.is_empty()`) and a thread-local CPU staging
    /// slice is available, stages up to 256 CBVs and copies them into the
    /// shader-visible heap in a single coalesced `CopyDescriptors` /
    /// `CopyDescriptorsSimple` call.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn constant_slots_batch(
        &self,
        host: &crate::host::Host,
        stage_batch: Option<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, usize)>,
        stage0: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        stage1: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        slots: &[(usize, u32, u64, u32)],
        buffer: &ID3D12Resource,
        buffer_gpu: u64,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if !self.twins.is_empty() || stage_batch.is_none() {
            for &(_, index, gpu, size) in slots {
                self.constant_at_prepared(host, stage0, stage1, index, buffer, buffer_gpu, gpu, size, retired);
            }
            return;
        }
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let kept_target = holds.then_some(buffer);
        let (stage_base, stage_step, batch_cap) = stage_batch.unwrap();
        const MAX_BATCH: usize = 256;
        let chunk_max = batch_cap.min(MAX_BATCH);
        let mut dst_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_BATCH];
        let mut dst_sizes = [0u32; MAX_BATCH];

        for chunk in slots.chunks(chunk_max) {
            let mut ranges = 0usize;
            let mut prev_end = u32::MAX;
            for (k, &(_, index, gpu, size)) in chunk.iter().enumerate() {
                let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu,
                    SizeInBytes: constant_bytes(size),
                };
                let s_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: stage_base.ptr + k * stage_step,
                };
                // SAFETY: thread-owned CPU-only staging slot; buffer memory belongs to the caller.
                unsafe {
                    host.device.CreateConstantBufferView(Some(&desc), s_handle);
                }
                if ranges > 0 && index == prev_end {
                    dst_sizes[ranges - 1] += 1;
                    prev_end = index.wrapping_add(1);
                } else {
                    dst_starts[ranges] = self.cpu(index);
                    dst_sizes[ranges] = 1;
                    ranges += 1;
                    prev_end = index.wrapping_add(1);
                }
            }
            let total = chunk.len() as u32;
            // SAFETY: valid live staging and shader-visible heap descriptor ranges; sum(dst_sizes) == total.
            unsafe {
                if ranges == 1 {
                    host.device.CopyDescriptorsSimple(
                        total,
                        dst_starts[0],
                        stage_base,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                } else {
                    host.device.CopyDescriptors(
                        ranges as u32,
                        dst_starts.as_ptr(),
                        Some(dst_sizes.as_ptr()),
                        1,
                        &stage_base,
                        Some(&total),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
            for &(_, index, _, _) in chunk {
                self.write_stride(index, 0);
                self.keep_ref_batched(index, kept_target, retired);
            }
        }
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    pub(super) fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    pub(super) fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    pub(super) fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    pub(super) fn copy_to(&self, to: u32, which: u32) {
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    pub(super) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The 12-byte `[tag, i, generation]` record headers last seen of the
    /// title's heap (`step` bytes per slot), held for threads that compare
    /// what they read of its changed pages beside one another
    /// ([`Copied::changes_headers`]; `super::sync_heaps`).
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize, [0u32; 3]);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New constant-buffer records the title copied into slots `slots` in
    /// `frame` wait for the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// New `PLACED` records the title copied into slots `slots` in `frame`
    /// wait for a draw normally, or flush immediately ahead of a bake
    /// ([`HostHeap::copied_before_bake`]).
    pub(crate) fn copied_wait_placed(&self, frame: u64, slots: Vec<u32>) {
        self.waiting_placed.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`] and [`HostHeap::copied_wait_placed`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut out = Vec::new();
        {
            let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
            while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
                out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
            }
        }
        {
            let mut placed = self.waiting_placed.lock().unwrap_or_else(|e| e.into_inner());
            while placed.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
                out.extend(placed.pop_front().into_iter().flat_map(|(_, slots)| slots));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Like [`HostHeap::copied_before`], for a decoration/ped texture bake:
    /// drains expired CBV slots AND immediately flushes every pending `PLACED`
    /// record regardless of `COPIED_GRACE` so newly copied bindless textures
    /// enter `TextureQueue` before the bake samples them.
    pub(crate) fn copied_before_bake(&self, frame: u64) -> Vec<u32> {
        let mut out = Vec::new();
        {
            let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
            while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
                out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
            }
        }
        {
            let mut placed = self.waiting_placed.lock().unwrap_or_else(|e| e.into_inner());
            for (_, slots) in placed.drain(..) {
                out.extend(slots);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Whether lock-free `quick` mirror lookup is enabled (`VICTORY_QUICK_MIRROR`).
    #[inline]
    pub(crate) fn quick_enabled(&self) -> bool {
        quick_mirror()
    }

    /// Fast lock-free read of the last mirrored record key in slot `index` (0 if none),
    /// assuming the caller already checked [`HostHeap::quick_enabled`].
    #[inline]
    pub(crate) fn quick_key_raw(&self, index: u32) -> u64 {
        self.quick
            .get(index as usize)
            .map_or(0, |k| k.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Mirrors a newly recorded view whose `[tag, i, generation]` words and
    /// [`View`] are already in hand, avoiding a title-memory re-read and a
    /// redundant `view_at` lookup/clone.
    pub(crate) fn mirror_known(&self, index: u32, handle: u64, record: [u32; 3], view: &View) {
        let _ = self.mirror_record_core(index, handle, record, false, Some(view), false, None);
    }

    /// Mirrors slot `index` from title memory at `handle` (`for_draw = false`),
    /// discarding the view return value so already-mirrored slots avoid cloning
    /// `View`, and batching replaced resources into `retired`.
    pub(crate) fn mirror_discard(&self, index: u32, handle: u64, retired: &mut Vec<ID3D12Resource>) {
        if index >= self.count {
            return;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let record = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let _ = self.mirror_record_core(index, handle, record, false, None, false, Some(retired));
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let record = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        self.mirror_record(index, handle, record, for_draw)
    }

    /// Same as [`HostHeap::mirror`], using an already-read `[tag, i, generation]`
    /// descriptor header (avoids re-reading title memory during `sync_heaps`).
    pub(crate) fn mirror_record(&self, index: u32, handle: u64, record: [u32; 3], for_draw: bool) -> Option<View> {
        self.mirror_record_core(index, handle, record, for_draw, None, true, None)
    }

    /// Batched variant of [`HostHeap::mirror_record`] accumulating replaced
    /// resources into `retired` to avoid locking `RETIRED` per slot and
    /// skipping the unused `View` clone on hit.
    pub(crate) fn mirror_record_batched(
        &self,
        index: u32,
        handle: u64,
        record: [u32; 3],
        for_draw: bool,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        let _ = self.mirror_record_core(index, handle, record, for_draw, None, false, Some(retired));
    }

    /// Multi-slot batched mirror for `sync_heaps` (`for_draw = false`): locks
    /// each 32-slot sub-batch's unique `Made` stripes in strictly ascending
    /// order (deadlock-free), stages/resolves all descriptors (cached nulls,
    /// frame-pinned `SyncSrvCache` hits, and `staged_cbv_batch` views), flushes
    /// them in a single `CopyDescriptors` COM call before publishing `quick`
    /// keys, drops stripe locks, and unmakes any stale placed slots.
    pub(crate) fn mirror_records_batch(
        &self,
        items: &[(u32, u64, [u32; 3])],
        frame: u64,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if items.is_empty() {
            return;
        }
        let (Some(host), Some(null_view_handle)) = (host(), cached_null_view()) else {
            for &(index, handle, rec) in items {
                self.mirror_record_batched(index, handle, rec, false, retired);
            }
            return;
        };
        if self.sampler || self.has_raw_twins() {
            for &(index, handle, rec) in items {
                self.mirror_record_batched(index, handle, rec, false, retired);
            }
            return;
        }
        const BATCH: usize = 32;
        static ONES: [u32; BATCH] = [1u32; BATCH];
        let quick_on = quick_mirror();
        let stage_batch = staged_cbv_batch();

        for chunk in items.chunks(BATCH) {
            let mut active = [(0u32, 0u64, [0u32; 3]); BATCH];
            let mut active_n = 0usize;
            for &(index, handle, rec) in chunk {
                if index >= self.count {
                    continue;
                }
                if rec[0] != VIEW_TAG {
                    if self.shows_none(index) {
                        if let Some(pos) = active[..active_n].iter().position(|a| a.0 == index) {
                            active[pos] = (index, handle, rec);
                        }
                        continue;
                    }
                } else {
                    let key = u64::from(rec[2]) << 32 | u64::from(rec[1]);
                    if quick_on && self.quick_key_raw(index) == key && view_alive(rec[1], rec[2]) {
                        if let Some(pos) = active[..active_n].iter().position(|a| a.0 == index) {
                            active[pos] = (index, handle, rec);
                        }
                        continue;
                    }
                }
                if let Some(pos) = active[..active_n].iter().position(|a| a.0 == index) {
                    active[pos] = (index, handle, rec);
                } else {
                    active[active_n] = (index, handle, rec);
                    active_n += 1;
                }
            }
            if active_n == 0 {
                continue;
            }

            // Acquire all needed `Made` stripe locks in strictly ascending stripe order.
            let mut stripes = [0u16; BATCH];
            for k in 0..active_n {
                stripes[k] = Made::stripe(active[k].0) as u16;
            }
            stripes[..active_n].sort_unstable();
            let mut unique_n = 0usize;
            for k in 0..active_n {
                if unique_n == 0 || stripes[k] != stripes[unique_n - 1] {
                    stripes[unique_n] = stripes[k];
                    unique_n += 1;
                }
            }
            let mut guards: [Option<std::sync::MutexGuard<'_, ()>>; BATCH] =
                std::array::from_fn(|_| None);
            for k in 0..unique_n {
                guards[k] = Some(self.made.lock_stripe(stripes[k] as usize));
            }

            let mut dsts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BATCH];
            let mut srcs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BATCH];
            let mut copy_n = 0usize;
            let mut pub_quick = [(0u32, 0u64); BATCH];
            let mut pub_n = 0usize;
            let mut stage_used = 0usize;
            let mut pending_stale: Vec<(u32, Vec<(u32, u64)>)> = Vec::new();

            let mut push_copy = |dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE| {
                // D3D12 forbids duplicate destination handles in one `CopyDescriptors` call.
                if let Some(pos) = dsts[..copy_n].iter().position(|d| d.ptr == dst.ptr) {
                    srcs[pos] = src;
                } else {
                    dsts[copy_n] = dst;
                    srcs[copy_n] = src;
                    copy_n += 1;
                }
            };
            let mut push_pub = |index: u32, key: u64| {
                if let Some(pos) = pub_quick[..pub_n].iter().position(|&(i, _)| i == index) {
                    pub_quick[pos].1 = key;
                } else {
                    pub_quick[pub_n] = (index, key);
                    pub_n += 1;
                }
            };

            for &(index, handle, [tag, i, generation]) in &active[..active_n] {
                let shown = self.made.get(index).unwrap_or(0);
                let key = u64::from(generation) << 32 | u64::from(i);
                if tag == VIEW_TAG && shown == key && view_alive(i, generation) {
                    continue;
                }
                let owned_view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
                let Some(view) = owned_view.as_ref() else {
                    if shown != 0 {
                        self.quick_is(index, 0);
                        self.made.set(index, 0);
                        push_copy(self.cpu(index), null_view_handle);
                        self.keep_batched(index, None, retired);
                        self.note_tlas_slot(index, None);
                        self.note_buffer_null(index);
                        push_pub(index, 0);
                    }
                    continue;
                };
                if shown == key {
                    continue;
                }
                // Fast path for already-realized texture-object SRVs: probe `made_copy`
                // (`make = false`) so lazy textures still fall through to `waiting_texture()`,
                // while already-created copies skip `buffer_bytes`, `host_waits`, and `placed`.
                if key != 0
                    && let View::Shader(resource, desc) = view
                    && desc.is_none_or(|d| d[1] != 1)
                    && let Some(copy) = crate::resource::made_copy(*resource as crate::object::This)
                {
                    let res = *resource as crate::object::This;
                    self.note_buffer_object_texture(index, res, desc, false, frame);
                    self.quick_is(index, 0);
                    self.made.set(index, key);
                    let created = match cached_object_srv(key, res, &copy, desc, frame) {
                        CachedSrv::Handle(src_handle) => {
                            push_copy(self.cpu(index), src_handle);
                            true
                        }
                        CachedSrv::Refused => {
                            push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                            false
                        }
                        CachedSrv::Bypass => {
                            if let Some((stage_base, stage_step, batch_cap)) = stage_batch
                                && stage_used < batch_cap
                            {
                                let s_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                                    ptr: stage_base.ptr + stage_used * stage_step,
                                };
                                let ok = make_object_texture_srv(&host.device, res, &copy, desc, s_handle);
                                if ok {
                                    stage_used += 1;
                                    push_copy(self.cpu(index), s_handle);
                                } else {
                                    push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                                }
                                ok
                            } else {
                                let ok = make_object_texture_srv(&host.device, res, &copy, desc, self.at(index));
                                if ok {
                                    self.put(index);
                                } else {
                                    push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                                }
                                ok
                            }
                        }
                    };
                    self.keep_ref_with(index, created.then_some(&copy.texture), Some(retired));
                    self.note_tlas_slot(index, None);
                    push_pub(index, key);
                    continue;
                }

                let stale = self.note_buffer(index, Some(view), false);
                let waiting = view.waiting_texture();
                if let Some(texture) = waiting {
                    crate::descriptor::wait_for(texture, handle);
                }
                let later = view.is_buffer() || waiting.is_some();
                if later
                    && keep_views()
                    && shown != 0
                    && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
                {
                    let kin = kin(&old, view);
                    if kin == Kin::Same {
                        KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if !stale.is_empty() {
                            pending_stale.push((index, stale));
                        }
                        continue;
                    }
                    if is_texture_view(&old) {
                        let kept = kin.kept(keep_shown());
                        rewritten(kin, kept);
                        if kept {
                            if !stale.is_empty() {
                                pending_stale.push((index, stale));
                            }
                            continue;
                        }
                    }
                }
                self.quick_is(index, 0);
                self.made.set(index, if later { 0 } else { key });
                if later {
                    push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                    self.keep_batched(index, None, retired);
                    self.note_tlas_slot(index, None);
                    push_pub(index, 0);
                } else {
                    let kept = if let Some((stage_base, stage_step, batch_cap)) = stage_batch
                        && stage_used < batch_cap
                    {
                        let s_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: stage_base.ptr + stage_used * stage_step,
                        };
                        let k = make_twinned(view, s_handle, None);
                        if k.is_some() {
                            stage_used += 1;
                            push_copy(self.cpu(index), s_handle);
                        } else {
                            push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                        }
                        k
                    } else {
                        let k = make_twinned(view, self.at(index), None);
                        if k.is_none() {
                            push_copy(self.cpu(index), cached_null_for(view).unwrap_or(null_view_handle));
                        } else {
                            self.put(index);
                        }
                        k
                    };
                    self.keep_batched(index, kept.flatten(), retired);
                    self.note_tlas_slot(index, tlas_view_va(view));
                    push_pub(index, key);
                }
                if !stale.is_empty() {
                    pending_stale.push((index, stale));
                }
            }

            if copy_n == 1 {
                // SAFETY: live CPU source handle and locked in-bounds shader-visible destination slot.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        dsts[0],
                        srcs[0],
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            } else if copy_n > 1 {
                // SAFETY: `copy_n <= BATCH`; all `dsts[..copy_n]` are distinct in-bounds
                // shader-visible heap slots protected by `guards`, and all `srcs[..copy_n]`
                // are live CPU descriptors pinned for this batch's fixed `frame`.
                unsafe {
                    host.device.CopyDescriptors(
                        copy_n as u32,
                        dsts.as_ptr(),
                        Some(ONES.as_ptr()),
                        copy_n as u32,
                        srcs.as_ptr(),
                        Some(ONES.as_ptr()),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }

            for &(index, key) in &pub_quick[..pub_n] {
                if key != 0 {
                    self.quick_is(index, key);
                }
            }
            drop(guards);
            for (index, stale) in pending_stale {
                self.unmake_stale(index, stale);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mirror_record_core(
        &self,
        index: u32,
        handle: u64,
        [tag, i, generation]: [u32; 3],
        for_draw: bool,
        known_view: Option<&View>,
        need_view: bool,
        retired: Option<&mut Vec<ID3D12Resource>>,
    ) -> Option<View> {
        if index >= self.count {
            return None;
        }
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
        {
            if !need_view {
                if known_view.is_some() || view_alive(i, generation) {
                    return None;
                }
            } else if let Some(view) = known_view {
                return Some(view.clone());
            } else if let Some(view) = view_at(i, generation) {
                return Some(view);
            }
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        if !need_view && tag == VIEW_TAG && shown == key && (known_view.is_some() || view_alive(i, generation)) {
            return None;
        }
        let owned_view = if known_view.is_some() {
            None
        } else {
            (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
        };
        let Some(view) = known_view.or(owned_view.as_ref()) else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null_with(index, retired);
                self.note_tlas_slot(index, None);
                self.note_buffer_null(index);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                self.note_buffer_null(index);
            }
            return None;
        };
        if shown != key {
            // Fast path for already-realized texture-object SRVs: probe `made_copy`
            // (`make = false`) so lazy textures still fall through to `waiting_texture()`
            // (or on-draw creation in `make_twinned`), while already-created copies skip
            // redundant `buffer_bytes`, `host_waits`, and `placed` lookups.
            if !self.sampler
                && key != 0
                && let View::Shader(resource, desc) = view
                && desc.is_none_or(|d| d[1] != 1)
                && let Some(copy) = crate::resource::made_copy(*resource as crate::object::This)
            {
                let res = *resource as crate::object::This;
                let frame = crate::frame::current();
                self.note_buffer_object_texture(index, res, desc, for_draw, frame);
                self.quick_is(index, 0);
                self.made.set(index, key);
                let created = match cached_object_srv(key, res, &copy, desc, frame) {
                    CachedSrv::Handle(src_handle) => {
                        self.copy_from(index, src_handle);
                        true
                    }
                    CachedSrv::Refused => {
                        self.write_null_for(index, view);
                        false
                    }
                    CachedSrv::Bypass => {
                        let ok = host().is_some_and(|h| {
                            make_object_texture_srv(&h.device, res, &copy, desc, self.at(index))
                        });
                        if ok {
                            self.put(index);
                        } else {
                            self.write_null_for(index, view);
                        }
                        ok
                    }
                };
                if self.has_raw_twins() {
                    self.clear_twin(index);
                }
                self.keep_ref_with(index, created.then_some(&copy.texture), retired);
                self.note_tlas_slot(index, None);
                self.quick_is(index, key);
                drop(held);
                return if need_view { owned_view.or_else(|| known_view.cloned()) } else { None };
            }
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                crate::descriptor::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && shown != 0
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return if need_view { owned_view.or_else(|| known_view.cloned()) } else { None };
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return if need_view { owned_view.or_else(|| known_view.cloned()) } else { None };
                    }
                }
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            let kept = if later {
                None
            } else {
                make_twinned(view, self.at(index), self.twin(index))
            };
            if kept.is_none() {
                self.write_null_for(index, view);
            } else {
                self.put(index);
            }
            if self.has_raw_twins() {
                self.twin_made(index, kept.is_some() && twinned(view));
            }
            match retired {
                Some(buf) => self.keep_batched(index, kept.flatten(), buf),
                None => self.keep(index, kept.flatten()),
            }
            self.note_tlas_slot(index, if later { None } else { tlas_view_va(view) });
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        if need_view { owned_view.or_else(|| known_view.cloned()) } else { None }
    }

    /// Tracks or removes a slot holding a `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`
    /// view for live host-TLAS descriptor refresh.
    pub(super) fn note_tlas_slot(&self, index: u32, console_va: Option<u64>) {
        if let Some(va) = console_va {
            let mut slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.insert(index, va);
            self.in_tlas.put_locked(index);
            self.has_tlas_slots.store(true, std::sync::atomic::Ordering::Release);
        } else if self.has_tlas_slots.load(std::sync::atomic::Ordering::Acquire) && self.in_tlas.contains(index) {
            let mut slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            if self.in_tlas.remove(index) {
                slots.remove(&index);
                if slots.is_empty() {
                    self.has_tlas_slots.store(false, std::sync::atomic::Ordering::Release);
                }
            }
        }
    }

    /// Rewrites every live RTAS descriptor slot targeting `console_va` to point
    /// at the newly built or resized host DXR TLAS `host_va`.
    pub(crate) fn refresh_tlas(&self, console_va: u64, host_va: u64, kept: &ID3D12Resource) {
        if self.sampler || !self.has_tlas_slots.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let matching: Vec<u32> = {
            let slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots
                .iter()
                .filter_map(|(&idx, &va)| (va == console_va).then_some(idx))
                .collect()
        };
        if matching.is_empty() {
            return;
        }
        let Some(host) = host() else { return };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                    Location: host_va,
                },
            },
        };
        for index in matching {
            let _held = self.made.lock(index);
            let still_matches = {
                let slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
                slots.get(&index) == Some(&console_va)
            };
            if !still_matches {
                continue;
            }
            // SAFETY: valid heap slot and live host TLAS GPU VA.
            unsafe {
                host.device.CreateShaderResourceView(
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    self.at(index),
                );
            }
            self.put(index);
            self.keep(index, Some(kept.clone()));
        }
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    pub(super) fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}
