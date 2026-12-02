use super::*;

/// Striped monotonic generation counter bumped whenever a [`HostList`] becomes
/// UAV-dirty or resets, so [`HostList::filter_unsynced_uav_bufs_with_sync`] can
/// skip redundant per-buffer drains on sources already synchronized since the
/// last shader/copy write without locking `Deferred` on every dirty mark.
static LIST_UAV_GEN: [std::sync::atomic::AtomicU64; 1024] =
    [const { std::sync::atomic::AtomicU64::new(1) }; 1024];

/// Striped owner stamp (`&HostList as usize as u64`) paired with
/// `GFX_CLEAN_BIT` in `Deferred::uav_synced.0`: equals `list_id` only while
/// `list` is guaranteed to have zero unsynchronized graphics UAV writes (and
/// zero unsynchronized prior-list UAV writes) since its last global UAV
/// barrier (`note_uav_clean`). Hash collisions conservatively evict the other
/// list back to `ALL_SHADING | COPY`, so a graphics barrier is never missed.
static LIST_GFX_CLEAN_OWNER: [std::sync::atomic::AtomicU64; 1024] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 1024];

const GFX_CLEAN_BIT: u64 = 1u64 << 63;

#[inline]
fn list_uav_slot(list: &HostList) -> usize {
    ((std::ptr::from_ref(list) as usize) >> 6) & (LIST_UAV_GEN.len() - 1)
}

#[inline]
fn list_uav_id(list: &HostList) -> u64 {
    std::ptr::from_ref(list) as usize as u64
}

thread_local! {
    /// True while [`HostList::place_copy`] registers its deferred CPU copy-back
    /// right after already synchronizing `to.buffer` to all shader/copy/indirect
    /// stages via `sync_buffers`, so `defer_gpu_write` does not spuriously mark
    /// the list UAV-dirty.
    static IN_SYNCED_PLACE_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// True while binding compute-stage UAVs (`HostList::compute_uav_scope`) so
    /// `defer_gpu_write` marks compute-only UAV dirtiness without escalating
    /// subsequent indirect clamp barriers to `ALL_SHADING`.
    static IN_COMPUTE_UAV_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RAII guard returned by [`HostList::preserve_uav_sync`].
pub(super) struct PreserveUavSync(bool);

impl Drop for PreserveUavSync {
    fn drop(&mut self) {
        IN_SYNCED_PLACE_COPY.with(|flag| flag.set(self.0));
    }
}

struct ComputeUavScope(bool);

impl Drop for ComputeUavScope {
    fn drop(&mut self) {
        IN_COMPUTE_UAV_SCOPE.with(|flag| flag.set(self.0));
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// All noted commands' GPU durations in order, plus total GPU time between
    /// the first and last timestamp (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn timing_samples(&self, frequency: u64) -> (f64, Vec<(f64, String)>) {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return (0.0, Vec::new());
        };
        if count == 0 {
            return (0.0, Vec::new());
        }
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return (0.0, Vec::new());
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let scale = 1e3 / frequency.max(1) as f64;
        let total = stamps[count].saturating_sub(stamps[0]) as f64 * scale;
        let samples = (0..count)
            .map(|i| (stamps[i + 1].saturating_sub(stamps[i]) as f64 * scale, notes[i].0.clone()))
            .collect();
        (total, samples)
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let (_, mut times) = self.timing_samples(frequency);
        for (_, text) in &mut times {
            *text = text.chars().take(300).collect();
        }
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.twins_to_depth();
        self.flush_aliases();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.take_coming();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        #[cfg(feature = "diagnostics")]
        self.close_breadcrumbs();
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    pub(super) fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        self.changed_something();
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let old_deferred = std::mem::take(&mut *self.deferred());
        drop(old_deferred);
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.alias_writes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.has_writing_aliases.store(false, Ordering::Relaxed);
        self.has_dirty_aliases.store(false, Ordering::Relaxed);
        self.plane_clobbered.store(false, Ordering::Relaxed);
        self.has_placed.store(false, Ordering::Relaxed);
        let slot = list_uav_slot(self);
        let id = list_uav_id(self);
        let _ = LIST_GFX_CLEAN_OWNER[slot].compare_exchange(
            id,
            0,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        LIST_UAV_GEN[slot].fetch_add(1, Ordering::AcqRel);
        self.uav_dirty.store(true, Ordering::Release);
        // Every submission of the list has finished: return GPU-idle `COMMON`
        // device-local scratch buffers to `SPARE_LOCAL_UAVS` so idle lists in
        // `IDLE`/`BACKS` hold 0 MB of `buf_pool` VRAM while active lists pop
        // warm buffers with zero `CreatePlacedResource` churn.
        let returned_batches = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            args.1 = 0;
            std::mem::take(&mut args.0)
        };
        if !returned_batches.is_empty() {
            use crate::indirect::batch::{JOBS, SLOT};
            give_local_uavs(returned_batches, u64::from(BATCHES * JOBS * SLOT));
        }
        if let Some((buf, cap)) = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_local_uav(buf, cap);
        }
        if let Some((buf, cap)) = self.place_between.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_local_uav(buf, cap);
        }
        if let Some((buf, _, cap, _)) = self.place_cbv.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_local_uav(buf, cap);
        }
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.reset_breadcrumbs();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Returns true once if a mid-list [`HostList::pass_plane`] overwrote the
    /// command list's graphics state and the caller must replay its draw state.
    pub(crate) fn take_plane_clobbered(&self) -> bool {
        self.plane_clobbered.swap(false, Ordering::Relaxed)
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        let deferred = self.deferred();
        let has_deferred = !deferred.copies.is_empty() || deferred.budget_zeroed;
        drop(deferred);
        has_deferred || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    pub(crate) fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// Batched version of [`HostList::settle`]: acquires `self.states` once
    /// and submits all needed texture transitions in a single `ResourceBarrier`
    /// call (flushing early if the same texture appears twice).
    pub(super) fn settle_many(&self, items: &[(&std::sync::Arc<crate::resource::HostTexture>, u32)]) {
        if items.is_empty() {
            return;
        }
        self.changed_something();
        let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(items.len());
        let mut seen: Vec<usize> = Vec::with_capacity(items.len());
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        for &(copy, raw_wanted) in items {
            let wanted = legal_for(copy.flags(), raw_wanted);
            let key = std::sync::Arc::as_ptr(copy) as usize;
            let before = match states.entry(key) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert((wanted, wanted, copy.clone()));
                    None
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let before = std::mem::replace(&mut o.get_mut().1, wanted);
                    (before != wanted).then_some(before)
                }
            };
            if let Some(before) = before {
                if seen.contains(&key) {
                    // SAFETY: an open list and live textures kept in `states`.
                    unsafe { self.list.ResourceBarrier(&barriers) };
                    barriers.clear();
                    seen.clear();
                }
                seen.push(key);
                barriers.push(transition(
                    &copy.texture,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATES(wanted as i32),
                ));
            }
        }
        drop(states);
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Whole-resource overwrite of depth texture `resource` (e.g. `CopyResource`
    /// or full-plane `ClearDepthStencilView`): skips copying stale colour-twin
    /// data into `depth` since every texel is about to be overwritten, and
    /// marks the colour twin behind `depth`.
    pub(crate) fn twin_overwrite(&self, resource: crate::object::This) -> bool {
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        // `depth` is completely overwritten: do not request a prelude sync into
        // `depth` (unless an earlier read in this list already set `needs[0]`),
        // clear any pending inline `twin -> depth` / `pass_plane`, and mark the
        // colour twin behind `depth`.
        u.behind[0] = Some(false);
        u.late = false;
        u.behind[1] = Some(true);
        self.changed_something();
        true
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // Run the depth-plane pass inline right away instead of deferring to
        // list close so subsequent draws/reads in this list test against the
        // updated depth plane rather than stale data; callers restore their
        // graphics state via `take_plane_clobbered` + `draw::State::replay`.
        let run_plane = copy && !colour && twin.plane.is_some();
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
            if run_plane {
                self.pass_plane(&depth, &twin);
                self.plane_clobbered.store(true, Ordering::Relaxed);
            }
        } else if colour {
            if let Some(plane) = &twin.plane {
                self.settle_many(&[(&twin.colour, UNORDERED_ACCESS), (plane, UNORDERED_ACCESS)]);
            } else {
                self.settle(&twin.colour, UNORDERED_ACCESS);
            }
            return true;
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    pub(super) fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle_many(&[(depth, DEPTH_WRITE), (plane, PIXEL_SHADER_RESOURCE)]);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    pub(super) fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle_many(&[(from, COPY_SOURCE), (to, COPY_DEST)]);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    pub(super) fn twins_to_depth(&self) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            if let Some(plane) = &twin.plane {
                self.settle_many(&[(depth, DEPTH_WRITE), (plane, PIXEL_SHADER_RESOURCE)]);
                record_plane_pass(&self.list, &depth.texture, &plane.texture);
                self.settle_many(&[(plane, UNORDERED_ACCESS), (depth, SHADER_RESOURCE)]);
            } else {
                self.settle(depth, SHADER_RESOURCE);
            }
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    pub(super) fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// The draw or dispatch being prepared binds `source` as a UAV: if `source`
    /// has placed format-alias views, record it as being written so
    /// [`HostList::aliases_written`] marks it dirty once the draw is bound.
    pub(crate) fn alias_writing(&self, source: crate::object::This) {
        if !crate::resource::has_aliases(source) {
            return;
        }
        let Some(copy) = crate::resource::host_copy(source) else {
            return;
        };
        let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        let entry = writes.entry(source as usize).or_insert_with(|| AliasWrite {
            source: copy,
            writing: false,
            dirty: false,
            synced: false,
        });
        entry.writing = true;
        self.has_writing_aliases.store(true, Ordering::Release);
    }

    /// The draw or dispatch just prepared is about to execute: promote all
    /// UAV-bound aliased targets from `writing` to `dirty`.
    pub(crate) fn aliases_written(&self) {
        if !self.has_writing_aliases.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        let mut any = false;
        for entry in writes.values_mut().filter(|e| e.writing) {
            entry.writing = false;
            entry.dirty = true;
            entry.synced = false;
            any = true;
        }
        drop(writes);
        if any {
            self.has_dirty_aliases.store(true, Ordering::Release);
            self.changed_something();
        }
    }

    /// Records an immediate write to `source` (RTV draw, copy, resolve, clear):
    /// if `source` has placed format-alias views, mark it dirty for the next
    /// barrier/sync or list close.
    pub(crate) fn note_alias_dirty(&self, source: crate::object::This) {
        if !crate::resource::has_aliases(source) {
            return;
        }
        let Some(copy) = crate::resource::host_copy(source) else {
            return;
        };
        let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        let entry = writes.entry(source as usize).or_insert_with(|| AliasWrite {
            source: copy,
            writing: false,
            dirty: false,
            synced: false,
        });
        let changed = !entry.dirty || entry.synced;
        entry.dirty = true;
        entry.synced = false;
        drop(writes);
        if changed {
            self.has_dirty_aliases.store(true, Ordering::Release);
            self.changed_something();
        }
    }

    /// Whether `source` is currently bound as a UAV by the draw/dispatch being
    /// prepared (used to prevent a zero-copy aliased SRV in the same draw from
    /// transitioning `source` out of `UNORDERED_ACCESS`).
    pub(crate) fn alias_is_writing(&self, source: usize) -> bool {
        if !self.has_writing_aliases.load(Ordering::Acquire) {
            return false;
        }
        self.alias_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&source)
            .is_some_and(|e| e.writing)
    }

    /// Whether `source`'s placed aliases were already synced in this list with
    /// no subsequent write (lets table SRV [`crate::texture::alias`] skip a
    /// redundant copy right after a barrier flush).
    pub(crate) fn alias_is_fresh(&self, source: usize) -> bool {
        let writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        writes.get(&source).is_some_and(|e| e.synced && !e.dirty)
    }

    /// Called after table-SRV [`crate::texture::alias`] copied `source` into
    /// `placed`: if `source` is not currently being written by the same draw
    /// and has only this single alias, clear its dirty flag so list close does
    /// not repeat the copy.
    pub(crate) fn alias_synced_table(&self, source: usize, placed: crate::object::This) {
        if !self.has_dirty_aliases.load(Ordering::Acquire) {
            return;
        }
        let aliases = crate::resource::aliases_of_addr(source);
        if aliases.len() != 1 || aliases[0] != placed {
            return;
        }
        let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = writes.get_mut(&source)
            && !entry.writing
            && entry.dirty
        {
            entry.dirty = false;
            entry.synced = true;
            if !writes.values().any(|e| e.dirty) {
                self.has_dirty_aliases.store(false, Ordering::Release);
            }
        }
    }

    /// Flushes any dirty format aliases of `source` (before a transition or
    /// resource-specific UAV barrier on `source`).
    pub(crate) fn flush_alias_source(&self, source: crate::object::This) {
        if source.is_null() || !self.has_dirty_aliases.load(Ordering::Acquire) {
            return;
        }
        let addr = source as usize;
        let copy = {
            let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = writes.get_mut(&addr) else {
                return;
            };
            if !entry.dirty {
                return;
            }
            entry.dirty = false;
            entry.synced = true;
            let copy = entry.source.clone();
            if !writes.values().any(|e| e.dirty) {
                self.has_dirty_aliases.store(false, Ordering::Release);
            }
            copy
        };
        for placed in crate::resource::aliases_of_addr(addr) {
            // Zero-copy castable aliases share `copy`: the caller's own
            // transition or UAV barrier already synchronizes `source`.
            if crate::resource::host_copy(placed)
                .is_some_and(|p| std::sync::Arc::ptr_eq(&p, &copy))
            {
                continue;
            }
            crate::texture::alias_sync(self, placed, addr, &copy);
        }
    }

    /// Flushes all dirty host-written textures to their placed format-alias
    /// views (on global UAV/enhanced barriers, pipeline syncs, and list close).
    pub(crate) fn flush_aliases(&self) {
        if !self.has_dirty_aliases.swap(false, Ordering::AcqRel) {
            return;
        }
        let dirty: Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> = {
            let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
            writes
                .iter_mut()
                .filter(|(_, e)| e.dirty)
                .map(|(&addr, e)| {
                    e.dirty = false;
                    e.synced = true;
                    (addr, e.source.clone())
                })
                .collect()
        };
        for (addr, copy) in dirty {
            for placed in crate::resource::aliases_of_addr(addr) {
                crate::texture::alias_sync(self, placed, addr, &copy);
            }
        }
    }
}

/// Planned state transitions and depth-twin syncs for one [`HostList`]'s
/// prelude, computed sequentially in submission order so recording can run
/// in parallel across distinct lists.
pub(super) struct PreludePlan {
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    to_plane: Vec<D3D12_RESOURCE_BARRIER>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

// SAFETY: `D3D12_RESOURCE_BARRIER` borrows raw `ID3D12Resource` pointers whose
// underlying host textures are kept alive by `HostList::states` and `syncs`
// for the entire duration of the scoped parallel prelude recording pass.
unsafe impl Send for PreludePlan {}
// SAFETY: as above; `record_prelude` only reads `&PreludePlan`.
unsafe impl Sync for PreludePlan {}

impl HostList {
    /// Computes the state transitions and depth-twin copies required ahead of
    /// this list, updating textures' tracked real states sequentially. Call
    /// [`Self::record_prelude`] afterwards (possibly in parallel across
    /// distinct lists) to record the D3D12 prelude command list.
    pub(super) fn plan_prelude(&self) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        {
            let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            for u in twins.values() {
                let real = u.twin.behind.load(Ordering::Relaxed);
                let mut behind = [real & 1 != 0, real & 2 != 0];
                for side in [0, 1] {
                    if u.needs[side] && behind[side] {
                        syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                        behind = [false; 2];
                    }
                }
                let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
                let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
                u.twin.behind.store(left, Ordering::Relaxed);
            }
        }
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and (after any depth-plane pass for
        // twin -> depth syncs on 2-plane depth+stencil textures) from there
        // to the state the list starts with (or back to its real state if
        // the list does not track it).
        let mut to_copy = Vec::new();
        let mut to_plane = Vec::new();
        let mut barriers = Vec::new();
        if syncs.is_empty() {
            barriers.extend(states.values().filter_map(|(first, last, copy)| {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                (real != *first)
                    .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
            }));
        } else {
            let mut copying: ByCopy<u32> = ByCopy::default();
            for (depth, twin, colour) in &syncs {
                let has_plane = !*colour && twin.plane.is_some();
                let (from, to) = if *colour {
                    (depth, &twin.colour)
                } else {
                    (&twin.colour, depth)
                };
                for (texture, state, final_state) in [
                    (from, COPY_SOURCE, COPY_SOURCE),
                    (to, COPY_DEST, if has_plane { DEPTH_WRITE } else { COPY_DEST }),
                ] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    let real = texture.state.load(Ordering::Relaxed);
                    copying.insert(key, final_state);
                    if real != state {
                        to_copy.push(transition(
                            &texture.texture,
                            host_state(real),
                            host_state(state),
                        ));
                    }
                    if !states.contains_key(&key) && final_state != real {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(final_state),
                            host_state(real),
                        ));
                    }
                }
                if has_plane && let Some(plane) = &twin.plane {
                    to_plane.push(transition(
                        &depth.texture,
                        host_state(COPY_DEST),
                        host_state(DEPTH_WRITE),
                    ));
                    let key = std::sync::Arc::as_ptr(plane) as usize;
                    let real = plane.state.load(Ordering::Relaxed);
                    copying.insert(key, PIXEL_SHADER_RESOURCE);
                    if real != PIXEL_SHADER_RESOURCE {
                        to_plane.push(transition(
                            &plane.texture,
                            host_state(real),
                            host_state(PIXEL_SHADER_RESOURCE),
                        ));
                    }
                    if !states.contains_key(&key) && PIXEL_SHADER_RESOURCE != real {
                        barriers.push(transition(
                            &plane.texture,
                            host_state(PIXEL_SHADER_RESOURCE),
                            host_state(real),
                        ));
                    }
                }
            }
            barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                let real = copying.get(key).copied().unwrap_or(real);
                (real != *first)
                    .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
            }));
        }
        if barriers.is_empty() && syncs.is_empty() {
            return None;
        }
        Some(PreludePlan {
            syncs,
            to_copy,
            to_plane,
            barriers,
        })
    }

    /// Records a planned prelude into this list's dedicated `(allocator, list)`.
    pub(super) fn record_prelude(&self, plan: &PreludePlan) -> Option<ID3D12CommandList> {
        let Some((allocator, list)) = self
            .prelude
            .get_or_init(|| host().and_then(|h| h.make_prelude()))
            .as_ref()
        else {
            fail(format_args!("no host list for a state prelude"));
        };
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live (kept by `self.states` and `plan.syncs`).
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                if !plan.to_copy.is_empty() {
                    list.ResourceBarrier(&plan.to_copy);
                }
                for (depth, twin, colour) in &plan.syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !plan.to_plane.is_empty() {
                    list.ResourceBarrier(&plan.to_plane);
                }
                for (depth, twin, colour) in &plan.syncs {
                    if !*colour && let Some(plane) = &twin.plane {
                        record_plane_pass(list, &depth.texture, &plane.texture);
                    }
                }
                if !plan.barriers.is_empty() {
                    list.ResourceBarrier(&plan.barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    #[allow(dead_code)]
    pub(super) fn prelude(&self) -> Option<ID3D12CommandList> {
        let plan = self.plan_prelude()?;
        self.record_prelude(&plan)
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        let dred = dred_on();
        if !dred && !timing() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            if dred {
                let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
                const UNICODE: u32 = 0;
                // SAFETY: an open list; the marker is copied when recorded.
                unsafe {
                    self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
                };
            }
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
        }
    }

    /// Records a lightweight GPU-side `WriteBufferImmediate` marker pair
    /// (`MARKER_IN = step`, `MARKER_OUT = step - 1`) before a shader execution
    /// or pipeline bind when `VICTORY_GPU_BREADCRUMBS=1` is set (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn gpu_breadcrumb(&self, kind: &'static str, pipeline: &str, args: [u32; 3]) {
        if !gpu_breadcrumbs_on() {
            return;
        }
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        let mut bc = self.breadcrumbs.lock().unwrap_or_else(|e| e.into_inner());
        if bc.slot.is_none() {
            bc.slot = BreadSlot::alloc();
        }
        let Some(va) = bc.slot.as_ref().map(|s| s.gpu_va) else {
            return;
        };
        let pipe = if pipeline.is_empty() {
            u16::MAX
        } else if bc.names.last().is_some_and(|n| n == pipeline) {
            (bc.names.len() - 1) as u16
        } else if let Some(idx) = bc.names.iter().position(|n| n == pipeline) {
            idx as u16
        } else if bc.names.len() < u16::MAX as usize {
            bc.names.push(pipeline.to_owned());
            (bc.names.len() - 1) as u16
        } else {
            u16::MAX
        };
        bc.steps.push(BreadStep { kind, pipe, args });
        let step = bc.steps.len() as u32;
        let params = [
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: va, Value: step },
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: va + 4, Value: step - 1 },
        ];
        let modes = [
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
        ];
        // SAFETY: an open list; `va` lies in the persistently live READBACK
        // buffer (permanently in `D3D12_RESOURCE_STATE_COPY_DEST`).
        unsafe {
            list2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), Some(modes.as_ptr()));
        }
    }

    /// Marks the end of all recorded breadcrumbs on this list so a completed
    /// list reads `out == total`.
    #[cfg(feature = "diagnostics")]
    pub(super) fn close_breadcrumbs(&self) {
        if !gpu_breadcrumbs_on() {
            return;
        }
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        let bc = self.breadcrumbs.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(slot), total) = (bc.slot.as_ref(), bc.steps.len() as u32) else {
            return;
        };
        if total == 0 {
            return;
        }
        let param = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: slot.gpu_va + 4,
            Value: total,
        };
        let mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
        // SAFETY: an open list; `slot.gpu_va` is permanently COPY_DEST.
        unsafe {
            list2.WriteBufferImmediate(1, &param, Some(&mode));
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn reset_breadcrumbs(&self) {
        if !gpu_breadcrumbs_on() {
            return;
        }
        let mut bc = self.breadcrumbs.lock().unwrap_or_else(|e| e.into_inner());
        bc.names.clear();
        bc.steps.clear();
        if let Some(slot) = &bc.slot {
            slot.zero();
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn breadcrumb_summary(&self) -> Option<String> {
        if !gpu_breadcrumbs_on() {
            return None;
        }
        let bc = self.breadcrumbs.lock().unwrap_or_else(|e| e.into_inner());
        let total = bc.steps.len() as u32;
        if total == 0 {
            return None;
        }
        let (marker_in, marker_out) = bc.slot.as_ref().map_or((0, 0), BreadSlot::read);
        if marker_out >= total {
            return Some(format!("done({marker_out}/{total})"));
        }
        if marker_in == 0 && marker_out == 0 {
            return Some(format!("unstarted(0/{total})"));
        }
        let fmt_step = |step_1based: u32| -> String {
            let s = &bc.steps[(step_1based - 1) as usize];
            let pipe = bc.names.get(s.pipe as usize).map_or("", String::as_str);
            format!(
                "#{step_1based}:{} {} ({},{},{})",
                s.kind, pipe, s.args[0], s.args[1], s.args[2]
            )
        };
        let from = marker_out.max(1);
        let to = (marker_out + 4).min(total);
        let mut around: Vec<String> = (from..=to).map(fmt_step).collect();
        if marker_in > to && marker_in <= total {
            around.push(format!("... in={}", fmt_step(marker_in)));
        }
        Some(format!(
            "STUCK(in={marker_in}, out={marker_out}/{total}, around=[{}])",
            around.join(" | ")
        ))
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty()
                && !deferred.budget_zeroed)
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    pub(super) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if !IN_SYNCED_PLACE_COPY.with(std::cell::Cell::get) {
            if IN_COMPUTE_UAV_SCOPE.with(std::cell::Cell::get) {
                self.note_compute_uav_dirty();
            } else {
                self.note_uav_dirty();
            }
        }
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset. Pooled via [`SHARED_UPLOADS`] when `card_steps` may fill it on
    /// the GPU (`size <= 4 MiB`), avoiding per-copy `CreateCommittedResource`
    /// and `mapped()` Copy-queue stalls.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        if card_steps::stage() > 1 {
            let (chunk, bucket, pooled) = take_shared_upload(host, size)?;
            let buffer = chunk.buffer.clone();
            let data = chunk.data as *mut u8;
            if pooled {
                self.deferred().shared_uploads.push((chunk, bucket));
            } else {
                self.deferred().hold_upload(buffer.clone(), bucket);
            }
            return Some((buffer, data));
        }
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    /// As [`HostList::scratch`], returning the upload buffer, its base GPU VA,
    /// the sub-allocation GPU VA, and the CPU write pointer so callers can pass
    /// the base VA directly to `HostHeap::constant_at_batched` without a second
    /// `GetGPUVirtualAddress()` COM call.
    pub(crate) fn scratch_held_base(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        Some((buffer, base, base + at, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    pub(super) fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (s.chunks[s.current].0.data, s.chunks[s.current].0.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// Returns this list as [`ID3D12GraphicsCommandList7`] when Enhanced
    /// Barriers are supported on the host device so indirect clamp barriers
    /// and list-close cleanup stay strictly consistent on every buffer.
    #[inline]
    pub(crate) fn enhanced_list7(&self) -> Option<ID3D12GraphicsCommandList7> {
        place::enhanced_list7(host()?, &self.list)
    }

    /// Whether per-list indirect budget telemetry (`MESH_GROUPS`, `BUDGET_NOTES`)
    /// is read back from device-local `card_budget` buffers to CPU-mapped memory
    /// at every list close. Enabled by default in `diagnostics` and test builds
    /// (or via `VICTORY_INDIRECT_STATS=1`); when off under Enhanced Barriers,
    /// release builds skip the per-list `COMPUTE -> COPY` drain, PCIe
    /// `CopyBufferRegion`, `Step::Host` closure, and CPU-mapped `budget` buffer
    /// while keeping full GPU budget clamping intact.
    #[inline]
    pub(crate) fn indirect_stats() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            if let Some(v) = std::env::var_os("VICTORY_INDIRECT_STATS") {
                v != "0"
            } else {
                cfg!(feature = "diagnostics") || cfg!(test)
            }
        })
    }

    /// The host resource and GPU address of the list's indirect-work budget,
    /// zeroed at each submission from the first use after a reset on, together
    /// with `(already_used, needs_copy_barrier)`:
    /// - `already_used`: whether an earlier clamp in this recording already initialized it.
    /// - `needs_copy_barrier`: whether `zero_card_budget` just emitted
    ///   `WriteBufferImmediate` under Enhanced Barriers and deferred the
    ///   `COPY/COPY_DEST -> COMPUTE_SHADING/UNORDERED_ACCESS` barrier so the
    ///   caller can fuse it into its first clamp's pre-barrier group.
    pub(crate) fn budget_target(&self) -> Option<(ID3D12Resource, u64, bool, bool)> {
        self.budget_target_with_stats(Self::indirect_stats())
    }

    pub(crate) fn budget_target_with_stats(
        &self,
        stats: bool,
    ) -> Option<(ID3D12Resource, u64, bool, bool)> {
        let enhanced = self.enhanced_list7().is_some();
        if enhanced && !stats && card_budget() {
            let mut deferred = self.deferred();
            let already_used = deferred.budget_zeroed;
            let card = if let Some((b, _)) = &deferred.card_budget_buf {
                Some(b.clone())
            } else if let Some(b) = self.card_budget.get().and_then(Option::as_ref) {
                Some(b.clone())
            } else if !already_used {
                let made = self.take_card_budget();
                let out = made.as_ref().map(|(b, _)| b.clone());
                deferred.card_budget_buf = made;
                out
            } else {
                None
            };
            if let Some(card) = card {
                let needs_copy_barrier = if !already_used {
                    deferred.budget_zeroed = true;
                    drop(deferred);
                    self.zero_card_budget(&card, false)
                } else {
                    drop(deferred);
                    false
                };
                // SAFETY: a live buffer owned by `self` (or this recording's `Deferred`).
                let gpu = unsafe { card.GetGPUVirtualAddress() };
                return Some((card, gpu, already_used, needs_copy_barrier));
            }
            drop(deferred);
        }
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer_local(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        let already_used = deferred.budget_zeroed;
        let card = if let Some((b, _)) = &deferred.card_budget_buf {
            Some(b.clone())
        } else if let Some(b) = self.card_budget.get().and_then(Option::as_ref) {
            Some(b.clone())
        } else if !already_used {
            let made = self.take_card_budget();
            let out = made.as_ref().map(|(b, _)| b.clone());
            deferred.card_budget_buf = made;
            out
        } else {
            None
        };
        let mut needs_copy_barrier = false;
        if !already_used {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = &card {
                needs_copy_barrier = self.zero_card_budget(card, true);
            }
        } else {
            drop(deferred);
        }
        let target = card.unwrap_or_else(|| buffer.clone());
        // SAFETY: a live buffer owned by `self` (or this recording's `Deferred`).
        let gpu = unsafe { target.GetGPUVirtualAddress() };
        Some((target, gpu, already_used, needs_copy_barrier))
    }

    /// Takes a pooled device-local buffer for the list's indirect-work budget
    /// ([`card_budget`]) when the list supports `WriteBufferImmediate`; returned
    /// automatically to `SPARE_LOCAL_UAVS` when `Deferred` drops on reset.
    pub(super) fn take_card_budget(&self) -> Option<(ID3D12Resource, u64)> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let (buffer, alloc) = take_local_uav(host()?, 256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some((buffer, alloc))
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget via `WriteBufferImmediate`. Under Enhanced Barriers,
    /// returns `true` so the caller fuses `COPY -> COMPUTE_SHADING` into its
    /// first clamp's pre-barrier group; on legacy barriers, emits
    /// `COPY_DEST -> UNORDERED_ACCESS` immediately and returns `false`.
    pub(super) fn zero_card_budget(&self, card: &ID3D12Resource, zero_stats: bool) -> bool {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return false;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        let count = if zero_stats { zeros.len() as u32 } else { 1 };
        if self.enhanced_list7().is_some() {
            // SAFETY: an open list; `card` stays in `COMMON` under Enhanced
            // Barriers, written via `WriteBufferImmediate` (`COPY`/`COPY_DEST`).
            // The caller fuses `COPY -> COMPUTE_SHADING` into its pre-barrier.
            unsafe {
                list2.WriteBufferImmediate(count, zeros.as_ptr(), None);
            }
            return true;
        }
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording (implicitly promoted to
        // `COPY_DEST` by `WriteBufferImmediate` in D3D12).
        unsafe {
            list2.WriteBufferImmediate(count, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        false
    }

    /// Emits the standalone `COPY/COPY_DEST -> COMPUTE_SHADING/UNORDERED_ACCESS`
    /// Enhanced Barrier for a freshly zeroed `card` budget buffer if a clamp
    /// caller returned early before fusing it into its pre-barrier group.
    pub(crate) fn finish_card_budget_barrier(&self, card: &ID3D12Resource) {
        let Some(list7) = self.enhanced_list7() else {
            return;
        };
        // SAFETY: an open list; `card` stays in `COMMON` under Enhanced Barriers.
        unsafe {
            let barrier = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                pResource: std::mem::transmute_copy(card),
                Offset: 0,
                Size: u64::MAX,
            };
            list7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: &barrier,
                },
            }]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    /// Under Enhanced Barriers without [`Self::indirect_stats`], `card` stays
    /// in `COMMON` and needs no trailing `COMPUTE -> COPY` drain or PCIe copy.
    pub(super) fn card_budget_out(&self) {
        let enhanced = self.enhanced_list7();
        if enhanced.is_some() && !Self::indirect_stats() {
            return;
        }
        let card = {
            let deferred = self.deferred();
            if !deferred.budget_zeroed {
                return;
            }
            deferred
                .card_budget_buf
                .as_ref()
                .map(|(b, _)| b.clone())
                .or_else(|| self.card_budget.get().and_then(Option::as_ref).cloned())
        };
        let (Some(card), Some(Some((mapped, _)))) = (card, self.budget.get()) else {
            return;
        };
        if let Some(list7) = enhanced {
            // SAFETY: an open list; both buffers are the list's own and stay in
            // `COMMON` under Enhanced Barriers.
            unsafe {
                let barrier = D3D12_BUFFER_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_COPY,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    pResource: std::mem::transmute_copy(&card),
                    Offset: 0,
                    Size: u64::MAX,
                };
                list7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &barrier,
                    },
                }]);
                self.list.CopyBufferRegion(mapped, 4, &card, 4, 16);
            }
            return;
        }
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, &card, 4, 16);
            self.list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, taken from `SPARE_LOCAL_UAVS` and returned
    /// on [`HostList::reset`]. Smaller buffers replaced mid-list stay alive
    /// until reset.
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let (buffer, alloc) = take_local_uav(host()?, alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Suppresses `defer_gpu_write`'s `note_uav_dirty()` on this thread while
    /// [`HostList::place_copy`] registers a copy whose destination buffer was
    /// already synchronized to all shader/copy/indirect stages via `sync_buffers`.
    pub(super) fn preserve_uav_sync(&self) -> PreserveUavSync {
        let prev = IN_SYNCED_PLACE_COPY.with(|flag| flag.replace(true));
        PreserveUavSync(prev)
    }

    /// Marks the current thread as binding compute-stage UAVs so any
    /// [`HostList::defer_gpu_write`] inside the guard marks compute-only UAV
    /// dirtiness instead of escalating subsequent clamp barriers to `ALL_SHADING`.
    #[allow(dead_code)]
    pub(crate) fn compute_uav_scope(&self) -> impl Drop + use<> {
        let prev = IN_COMPUTE_UAV_SCOPE.with(|flag| flag.replace(true));
        ComputeUavScope(prev)
    }

    /// Records that a compute dispatch may have written UAV/buffer memory since
    /// the last global UAV barrier on this list, without escalating
    /// graphics-stage barrier scope when no graphics UAV write occurred.
    #[allow(dead_code)]
    pub(crate) fn note_compute_uav_dirty(&self) {
        LIST_UAV_GEN[list_uav_slot(self)].fetch_add(1, Ordering::AcqRel);
        self.uav_dirty.store(true, Ordering::Release);
    }

    /// Records that a graphics draw, copy, build, or unknown stage may have
    /// written UAV/buffer memory since the last global UAV barrier on this list.
    pub(crate) fn note_uav_dirty(&self) {
        let slot = list_uav_slot(self);
        let id = list_uav_id(self);
        let _ = LIST_GFX_CLEAN_OWNER[slot].compare_exchange(
            id,
            0,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        LIST_UAV_GEN[slot].fetch_add(1, Ordering::AcqRel);
        self.uav_dirty.store(true, Ordering::Release);
    }

    /// Records that a global UAV barrier has just synchronized all prior
    /// graphics and compute shader writes on this list.
    pub(crate) fn note_uav_clean(&self) {
        let slot = list_uav_slot(self);
        let id = list_uav_id(self);
        let uav_gen = LIST_UAV_GEN[slot].load(Ordering::Acquire) & !GFX_CLEAN_BIT;
        self.uav_dirty.store(false, Ordering::Release);
        {
            let mut deferred = self.deferred();
            deferred.uav_synced.0 = uav_gen | GFX_CLEAN_BIT;
            deferred.uav_synced.1.clear();
        }
        LIST_GFX_CLEAN_OWNER[slot].store(id, Ordering::Release);
    }

    /// Returns whether shader or GPU writes may be unsynchronized since the
    /// last global UAV barrier on this list.
    pub(crate) fn is_uav_dirty(&self) -> bool {
        self.uav_dirty.load(Ordering::Acquire)
    }

    /// Returns whether a global UAV barrier is needed before reading shader-written
    /// indirect argument buffers, clearing the dirty flag when returning `true`.
    pub(crate) fn take_uav_dirty(&self) -> bool {
        self.uav_dirty.swap(false, Ordering::AcqRel)
    }

    /// Filters `bufs` to the distinct buffers not yet synchronized for indirect
    /// clamp compute reads at this list's current UAV-dirty generation, marking
    /// newly synced buffers in `Deferred::uav_synced`. Returns `(0, _)`
    /// immediately when `!self.is_uav_dirty()`, and otherwise also returns the
    /// minimal sound `SyncBefore` stage mask (`COMPUTE_SHADING | COPY` when
    /// only compute dispatches have written UAVs since the last global UAV
    /// barrier, else `ALL_SHADING | COPY`).
    pub(crate) fn filter_unsynced_uav_bufs_with_sync<'a>(
        &self,
        bufs: &[&'a ID3D12Resource],
        out: &mut [&'a ID3D12Resource],
    ) -> (usize, D3D12_BARRIER_SYNC) {
        let fallback_sync = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY;
        if bufs.is_empty() || !self.is_uav_dirty() {
            return (0, fallback_sync);
        }
        let slot = list_uav_slot(self);
        let id = list_uav_id(self);
        let uav_gen = LIST_UAV_GEN[slot].load(Ordering::Acquire) & !GFX_CLEAN_BIT;
        let mut deferred = self.deferred();
        let gfx_clean = (deferred.uav_synced.0 & GFX_CLEAN_BIT) != 0
            && LIST_GFX_CLEAN_OWNER[slot].load(Ordering::Acquire) == id;
        let expected_tag = if gfx_clean { uav_gen | GFX_CLEAN_BIT } else { uav_gen };
        if deferred.uav_synced.0 != expected_tag {
            deferred.uav_synced.0 = expected_tag;
            deferred.uav_synced.1.clear();
        }
        let mut n = 0usize;
        for &buf in bufs {
            if n >= out.len() {
                break;
            }
            let raw = buf.as_raw() as usize;
            if !deferred.uav_synced.1.contains(&raw) {
                deferred.uav_synced.1.push(raw);
                out[n] = buf;
                n += 1;
            }
        }
        let sync_before = if gfx_clean {
            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY
        } else {
            fallback_sync
        };
        (n, sync_before)
    }

    /// Convenience wrapper over [`Self::filter_unsynced_uav_bufs_with_sync`].
    #[cfg(test)]
    pub(crate) fn filter_unsynced_uav_bufs<'a>(
        &self,
        bufs: &[&'a ID3D12Resource],
        out: &mut [&'a ID3D12Resource],
    ) -> usize {
        self.filter_unsynced_uav_bufs_with_sync(bufs, out).0
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// popped from `SPARE_LOCAL_UAVS` and returned on [`HostList::reset`],
    /// the batch's place in it, and the state the buffer is in. Round-robins
    /// across 4 scratch buffers so consecutive batches in a list avoid
    /// `INDIRECT_ARGUMENT -> UAV` pipeline drain stalls waiting on earlier
    /// indirect draws.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        const RING: usize = 4;
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let n = args.1 as usize;
        let bank = n / (RING * BATCHES as usize);
        let in_bank = n % (RING * BATCHES as usize);
        let buf_idx = bank * RING + (in_bank % RING);
        let slot = (in_bank / RING) as u32;
        while args.0.len() <= buf_idx {
            let size = u64::from(BATCHES * JOBS * SLOT);
            let (made, _) = take_local_uav(host()?, size)?;
            name(&made, || format!("indirect batches {size:#x}"));
            args.0.push(made);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if slot == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        };
        Some((args.0[buf_idx].clone(), slot * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    /// When Enhanced Barriers are active, batch scratch buffers stay in
    /// `COMMON` throughout the recording, so only the slot counter resets.
    pub(super) fn batches_common(&self) {
        const RING: usize = 4;
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let n = std::mem::take(&mut args.1) as usize;
        if n == 0 || self.enhanced_list7().is_some() {
            return;
        }
        let bank = (n - 1) / (RING * BATCHES as usize);
        let in_bank = (n - 1) % (RING * BATCHES as usize);
        let used = (bank * RING + (in_bank + 1).min(RING)).min(args.0.len());
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted. When Enhanced Barriers are active,
    /// `scratch` stays in `COMMON` and needs no trailing transition.
    pub(super) fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        if self.enhanced_list7().is_some() {
            return;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Keeps every resource in `resources` alive until the list is reset,
    /// acquiring `self.deferred()` once and avoiding COM `QueryInterface`.
    pub(crate) fn keep_resources(&self, resources: &[&ID3D12Resource]) {
        if resources.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        deferred.kept.reserve(resources.len());
        for &resource in resources {
            deferred.kept.push(resource.clone().into());
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    pub(super) fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], own_bits: Option<&[u64]>) {
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Refresh(..))
                && card_steps::Taken::bit_set(own_bits, i)
            {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    batch.fill();
                    batch.title_written_range(dst, dst + len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    if free {
                        batch.fill();
                        batch.title_written_range(p.dst, p.dst + p.len);
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) => {
                    batch.fill();
                    batch.title_written();
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    crate::watch::ask_once_end();
                    continue;
                }
                Step::Host(work, _) => {
                    work();
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    if batch.note_write(shadow, *address, *len) {
                        shadow.writing(*address, *len);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due_staging(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
    }
}
