//! Host DXR 1.1 BLAS/TLAS build, refit, post-build info, and copy execution.

use super::*;

const SYNC_AS_READ: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
        | D3D12_BARRIER_SYNC_RAYTRACING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0,
);
const ACCESS_AS_RW: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
);

/// Builds a whole-buffer Enhanced Barrier descriptor borrowing `res` inside
/// `ManuallyDrop`.
///
/// # Safety
/// `res` must remain alive until the enclosing `ID3D12GraphicsCommandList7::Barrier`
/// call returns.
#[inline]
unsafe fn buf_barrier(
    res: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: non-owning borrow inside `ManuallyDrop`; caller guarantees liveness.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Emits one Enhanced Buffer Barrier group on `list7`.
///
/// # Safety
/// `list7` must be open and every borrowed `pResource` in `barriers` must be live.
#[inline]
unsafe fn emit_buffer_barriers(
    list7: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_BUFFER_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    // SAFETY: caller's invariants.
    unsafe {
        list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: barriers.as_ptr(),
            },
        }]);
    }
}

/// Emits one Enhanced Global Barrier group on `list7`.
///
/// # Safety
/// `list7` must be open.
#[inline]
unsafe fn emit_global_barrier(list7: &ID3D12GraphicsCommandList7, barrier: D3D12_GLOBAL_BARRIER) {
    // SAFETY: caller's invariants.
    unsafe {
        list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: &barrier,
            },
        }]);
    }
}

impl HwRtManager {
    /// Looks up or decodes a Rockstar meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    pub(super) fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        let now_ms = crate::host::coarse_ms();
        {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key) {
                entry.last_used_ms.store(now_ms, Ordering::Relaxed);
                list.keep(&entry.buffer);
                return Some((entry.gpu_va, entry.icount));
            }
        }
        let mut bytes = Vec::new();
        let (_, decoded_icount) =
            decode_rockstar_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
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
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            DECODED_IB_BYTES.fetch_add(width, Ordering::Relaxed);
            Arc::new(DecodedIb {
                buffer,
                gpu_va,
                icount: decoded_icount,
                bytes: width,
                last_used_ms: AtomicU64::new(now_ms),
            })
        };
        list.keep(&entry.buffer);
        let ret = (entry.gpu_va, entry.icount);
        let replaced = {
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            cache.insert(key, entry)
        };
        drop(replaced);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some(ret)
    }

    pub(super) fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        let Some(scratch) = self.ensure_scratch(list, wave_scratch) else {
            wave.clear();
            return;
        };
        // SAFETY: live scratch buffer kept on `list`.
        let scratch_base = unsafe { scratch.GetGPUVirtualAddress() };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            list.keep(&r.dest_as.buffer);
            if let Some(ref src) = r.src_as {
                list.keep(&src.buffer);
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };

            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                if r.is_refit {
                    "hwrt blas refit".into()
                } else if r.is_rehydrate {
                    "hwrt blas rehyd".into()
                } else {
                    "hwrt blas build".into()
                }
            });
            #[cfg(feature = "diagnostics")]
            list.gpu_breadcrumb(
                if r.is_refit {
                    "hwrt_refit"
                } else if r.is_rehydrate {
                    "hwrt_rehyd"
                } else {
                    "hwrt_blas"
                },
                if r.is_refit {
                    "refit"
                } else if r.is_rehydrate {
                    "rehydrate"
                } else {
                    "blas"
                },
                [
                    r.geoms.len() as u32,
                    r.dest_va as u32,
                    (r.dest_va >> 32) as u32,
                ],
            );

            // SAFETY: open list, live resources kept on `list`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        // Complete all concurrent BLAS builds/refits in this wave. Under Enhanced
        // Barriers, synchronize only `scratch` and the wave's `dest_as` buffers
        // instead of draining graphics/mesh/pixel/ROP queues via legacy `UAV(NULL)`.
        // When a wave requests postbuild info (rare new builds, never per-frame
        // refits), use legacy `UAV(NULL)` so `vkd3d-proton`'s `CURRENT_SIZE`
        // internal AS header read always observes the completed BVH build.
        let has_postbuild = wave.iter().any(|r| !r.postbuild.is_empty());
        if !has_postbuild && let Some(list7) = self.enhanced_list7(list) {
            let mut barriers: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(wave.len() + 1);
            // SAFETY: `scratch` and every `r.dest_as.buffer` stay live through `emit_buffer_barriers`.
            unsafe {
                barriers.push(buf_barrier(
                    &scratch,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                ));
                for r in wave.iter() {
                    barriers.push(buf_barrier(
                        &r.dest_as.buffer,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                        SYNC_AS_READ,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        ACCESS_AS_RW,
                    ));
                }
                emit_buffer_barriers(&list7, &barriers);
            }
        } else {
            // SAFETY: open list.
            unsafe { list4.ResourceBarrier(&[uav_barrier]) };
            list.note_uav_clean();
        }
        STATS[11].fetch_add(1, Ordering::Relaxed);

        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        let mut pb_items: Vec<(u64, &[(u64, u32)])> = Vec::new();
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                pb_items.push((r.dest_as.gpu_va, r.postbuild));
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if !pb_items.is_empty() {
            self.emit_postbuild_batch(list, list4, &pb_items);
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            // Round to power-of-two buckets (>= 64 KiB) so `HostList::plane_upload`
            // reuses `SPARE` chunks instead of churning odd-sized upload buffers
            // and evicting 256 KiB / 4 MiB list scratch chunks.
            let alloc = (bytes.len() as u64).max(64 << 10).next_power_of_two();
            let Some(buf) = list.plane_upload(alloc, (0, 0), move |dst| {
                // SAFETY: `plane_upload` allocated `alloc >= bytes.len()` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
            }) else {
                prepared.clear();
                return;
            };
            list.keep(&buf);
            // SAFETY: live upload buffer kept on `list`.
            unsafe { buf.GetGPUVirtualAddress() }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute/copy writes to VBs/IBs and prior BLAS builds
        // are visible to this batch (skip when no UAV writes occurred since the
        // last UAV barrier on this list).
        if list.is_uav_dirty() {
            if let Some(list7) = self.enhanced_list7(list) {
                // Stage-scoped global barrier: sync prior shading/copy/AS writes
                // only into `BUILD_RAYTRACING_ACCELERATION_STRUCTURE` without
                // stalling graphics/pixel pipelines or clearing `uav_dirty`.
                // SAFETY: open list.
                unsafe {
                    emit_global_barrier(
                        &list7,
                        D3D12_GLOBAL_BARRIER {
                            SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING
                                | D3D12_BARRIER_SYNC_COPY
                                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                            SyncAfter: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | D3D12_BARRIER_ACCESS_COPY_DEST
                                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | ACCESS_AS_RW,
                        },
                    );
                }
            } else {
                // SAFETY: open list.
                unsafe { list4.ResourceBarrier(&[uav_barrier]) };
                list.note_uav_clean();
            }
        }

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB so huge static rehydrate bursts stay
        // VRAM-friendly while per-frame dynamic refit batches run in 1 wave.
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && (cur_base_flags & !ALLOW_COMPACT)
                            == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va && Arc::strong_count(src_entry) == 1 {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Arc::strong_count(dst_entry) == 1
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => {
                        let now_ms = crate::host::coarse_ms();
                        src_as.last_used_ms.store(now_ms, Ordering::Relaxed);
                        dest_as.last_used_ms.store(now_ms, Ordering::Relaxed);
                        Some((src_as, dest_as, uf, us))
                    }
                    RefitPlan::AllocDest(src_as) => {
                        src_as.last_used_ms.store(crate::host::coarse_ms(), Ordering::Relaxed);
                        self.alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.console_size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        })
                    }
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let console_size = if pb.exact_console_size {
                        info.ResultDataMaxSizeInBytes
                    } else {
                        256
                    };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        console_size,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                #[cfg(feature = "diagnostics")]
                dest_va: pb.dest_va,
                #[cfg(feature = "diagnostics")]
                is_rehydrate: pb.is_rehydrate,
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
    }

    pub(super) fn execute_blas_batch(&self, list: &HostList, builds: &[OwnedBuild]) {
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();

        enum DecodeJob {
            Quant24 {
                build_i: usize,
                geom_i: usize,
                vb_va: u64,
                vcount: u32,
                stride: u64,
            },
            MeshletIb {
                build_i: usize,
                geom_i: usize,
                ib_va: u64,
                icount: u32,
                vertex_count: u32,
                flip_winding: bool,
            },
            StdIbMax {
                build_i: usize,
                geom_i: usize,
                ib_va: u64,
                icount: u32,
                is_u16: bool,
            },
        }
        impl DecodeJob {
            #[inline]
            fn key(&self) -> (usize, usize, u8) {
                match *self {
                    Self::Quant24 { build_i, geom_i, .. } => (build_i, geom_i, 0),
                    Self::MeshletIb { build_i, geom_i, .. } | Self::StdIbMax { build_i, geom_i, .. } => {
                        (build_i, geom_i, 1)
                    }
                }
            }
        }
        enum DecodeOut {
            Quant24(Vec<u8>, [f32; 3], [f32; 3], u32, [f32; 3]),
            MeshletIb(Vec<u8>, u32),
            StdIbMax(Option<u32>),
            Failed,
        }

        // Parallelize pure CPU geometry decoding/validation across worker threads
        // for multi-BLAS world-load bursts and large multi-geometry BLASes.
        let mut jobs: Vec<DecodeJob> = Vec::new();
        let mut outputs: Vec<Mutex<Option<DecodeOut>>> = Vec::new();
        if builds.len() >= 4 || builds.iter().any(|b| b.geometries.len() >= 4) {
            for (build_i, b) in builds.iter().enumerate() {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
                let flags = pc_build_flags(b.flags, want_compaction);
                let was_update_req = (flags.0 as u32
                    & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                    != 0;
                let dynamic_blas = !b.is_rehydrate
                    && ((flags.0
                        & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0)
                        != 0
                        || was_update_req);
                for (geom_i, g) in b.geometries.iter().enumerate() {
                    if let OwnedGeometry::Triangles {
                        index_format,
                        vertex_format,
                        index_count,
                        vertex_count,
                        index_buffer,
                        vertex_buffer,
                        vertex_stride,
                        ..
                    } = *g
                    {
                        if vertex_buffer == 0 || vertex_count == 0 {
                            continue;
                        }
                        let flip_winding = (vertex_stride & 0x8000) != 0;
                        let actual_stride = vertex_stride & 0x7FFF;
                        if vertex_format == ROCKSTAR_QUANT24_VFMT {
                            jobs.push(DecodeJob::Quant24 {
                                build_i,
                                geom_i,
                                vb_va: vertex_buffer,
                                vcount: vertex_count,
                                stride: actual_stride,
                            });
                        }
                        if index_format == ROCKSTAR_MESHLET_IFMT {
                            if !dynamic_blas && index_buffer != 0 && index_count >= 3 {
                                jobs.push(DecodeJob::MeshletIb {
                                    build_i,
                                    geom_i,
                                    ib_va: index_buffer,
                                    icount: index_count,
                                    vertex_count,
                                    flip_winding,
                                });
                            }
                        } else if !was_update_req && index_buffer != 0 && index_count >= 3 {
                            let ifmt = pc_index_format(index_format);
                            if matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                                jobs.push(DecodeJob::StdIbMax {
                                    build_i,
                                    geom_i,
                                    ib_va: index_buffer,
                                    icount: (index_count / 3) * 3,
                                    is_u16: ifmt == DXGI_FORMAT_R16_UINT,
                                });
                            }
                        }
                    }
                }
            }
            if jobs.len() >= 4 {
                outputs = (0..jobs.len()).map(|_| Mutex::new(None)).collect();
                crate::land::each_under(jobs.len(), &|j| {
                    let res = match jobs[j] {
                        DecodeJob::Quant24 { vb_va, vcount, stride, .. } => {
                            let mut buf = Vec::new();
                            match decode_rockstar_quant24_vb(vb_va, vcount, stride, &mut buf) {
                                Some((_, bias, scale, swizzle, first_pos)) => {
                                    DecodeOut::Quant24(buf, bias, scale, swizzle, first_pos)
                                }
                                None => DecodeOut::Failed,
                            }
                        }
                        DecodeJob::MeshletIb { ib_va, icount, vertex_count, flip_winding, .. } => {
                            let mut buf = Vec::new();
                            match decode_rockstar_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut buf) {
                                Some((_, decoded_icount)) => DecodeOut::MeshletIb(buf, decoded_icount),
                                None => DecodeOut::Failed,
                            }
                        }
                        DecodeJob::StdIbMax { ib_va, icount, is_u16, .. } => {
                            DecodeOut::StdIbMax(scan_std_ib_max(ib_va, icount, is_u16))
                        }
                    };
                    *outputs[j].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                });
            } else {
                jobs.clear();
            }
        }
        let mut next_job = 0usize;
        let mut take_predecoded = |build_i: usize, geom_i: usize, slot: u8| -> Option<DecodeOut> {
            let want = (build_i, geom_i, slot);
            while next_job < jobs.len() && jobs[next_job].key() < want {
                next_job += 1;
            }
            if next_job < jobs.len() && jobs[next_job].key() == want {
                let out = outputs[next_job].lock().unwrap_or_else(|e| e.into_inner()).take();
                next_job += 1;
                out
            } else {
                None
            }
        };

        let mut stage: Vec<u8> = Vec::new();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for (build_i, b) in builds.iter().enumerate() {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            let dynamic_blas = !b.is_rehydrate
                && ((flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0
                    || was_update_req);
            let exact_console_size = !b.is_rehydrate
                && !was_update_req
                && (!want_compaction
                    || (b.flags
                        & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32)
                        != 0);
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            for (geom_i, g) in b.geometries.iter().enumerate() {
                match *g {
                    OwnedGeometry::Triangles {
                        flags: gflags,
                        transform3x4,
                        index_format,
                        vertex_format,
                        index_count,
                        vertex_count,
                        index_buffer,
                        vertex_buffer,
                        vertex_stride,
                    } => {
                        if vertex_buffer == 0 || vertex_count == 0 {
                            continue;
                        }
                        // Bit 15 of StrideInBytes is Rockstar's winding-flip flag
                        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
                        let flip_winding = (vertex_stride & 0x8000) != 0;
                        let actual_stride = vertex_stride & 0x7FFF;

                        let (vfmt, host_vb, vstride, vb_staged) =
                            if vertex_format == ROCKSTAR_QUANT24_VFMT {
                                let decoded = match take_predecoded(build_i, geom_i, 0) {
                                    Some(DecodeOut::Quant24(bytes, bias, scale, swizzle, first_pos)) => {
                                        let vb_off = align_stage(&mut stage);
                                        stage.extend_from_slice(&bytes);
                                        Some((vb_off, bias, scale, swizzle, first_pos))
                                    }
                                    Some(DecodeOut::Failed) => None,
                                    _ => decode_rockstar_quant24_vb(
                                        vertex_buffer,
                                        vertex_count,
                                        actual_stride,
                                        &mut stage,
                                    ),
                                };
                                let Some((vb_off, bias, scale, swizzle, first_pos)) = decoded
                                else {
                                    static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                                    if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                                        tracing::warn!(
                                            rehydrate = b.is_rehydrate,
                                            dest = format_args!("{:#x}", b.dest_va),
                                            vb = format_args!("{vertex_buffer:#x}"),
                                            vertex_count,
                                            actual_stride,
                                            "hwrt: failed to decode Rockstar quant24 VB; skipping geometry"
                                        );
                                    }
                                    continue;
                                };
                                let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
                                if qn < 6 {
                                    tracing::debug!(
                                        idx = qn,
                                        rehydrate = b.is_rehydrate,
                                        dest = format_args!("{:#x}", b.dest_va),
                                        vcount = vertex_count,
                                        swizzle,
                                        bias = ?bias,
                                        scale = ?scale,
                                        v0 = ?first_pos,
                                        "hwrt: decoded Rockstar quant24 3D vertex buffer"
                                    );
                                }
                                (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
                            } else {
                                let vfmt = pc_vertex_format(vertex_format);
                                let Some(valign) = dxr_vertex_align(vfmt) else {
                                    static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                                    if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                                        tracing::warn!(
                                            console_fmt = vertex_format,
                                            pc_fmt = vfmt.0,
                                            rehydrate = b.is_rehydrate,
                                            "hwrt: unsupported BLAS vertex format; skipping geometry"
                                        );
                                    }
                                    continue;
                                };
                                let fmt_sz = format_bytes(vfmt);
                                let vstride = if actual_stride != 0 {
                                    actual_stride
                                } else {
                                    fmt_sz
                                };
                                let vbytes = u64::from(vertex_count.saturating_sub(1))
                                    .saturating_mul(vstride)
                                    .saturating_add(fmt_sz.max(vstride))
                                    .max(16);
                                let Some(sh) = crate::shadow::find(vertex_buffer, vbytes) else {
                                    continue;
                                };
                                sh.refresh(list, vertex_buffer, vbytes);
                                list.keep(&sh.buffer);
                                let host_vb = sh.gpu(vertex_buffer);
                                if host_vb == 0
                                    || !host_vb.is_multiple_of(valign)
                                    || !vstride.is_multiple_of(valign)
                                {
                                    continue;
                                }
                                (vfmt, host_vb, vstride, false)
                            };

                        let (host_ib, icount, ifmt_eff, vcount_eff, ib_staged) =
                            if index_format == ROCKSTAR_MESHLET_IFMT {
                                if index_buffer == 0 || index_count < 3 {
                                    continue;
                                }
                                if dynamic_blas {
                                    // Dynamic/skinned (`ALLOW_UPDATE`) BLASes rebuild/refit every
                                    // frame with the same immutable meshlet IB: cache the decoded
                                    // buffer once (static one-shot BLASes pack into `stage` below).
                                    let Some((ib_gpu, decoded_icount)) = self.cached_meshlet_ib(
                                        list,
                                        index_buffer,
                                        index_count,
                                        vertex_count,
                                        flip_winding,
                                    ) else {
                                        static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                                        if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                                            tracing::warn!(
                                                rehydrate = b.is_rehydrate,
                                                dest = format_args!("{:#x}", b.dest_va),
                                                ib = format_args!("{index_buffer:#x}"),
                                                index_count,
                                                vertex_count,
                                                "hwrt: failed to decode Rockstar meshlet IB; skipping geometry"
                                            );
                                        }
                                        continue;
                                    };
                                    (ib_gpu, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count, false)
                                } else {
                                    // Static rehydrated BLASes are built once: pack into the
                                    // shared batch upload chunk without allocating per-mesh buffers.
                                    let decoded = match take_predecoded(build_i, geom_i, 1) {
                                        Some(DecodeOut::MeshletIb(bytes, decoded_icount)) => {
                                            let ib_off = align_stage(&mut stage);
                                            stage.extend_from_slice(&bytes);
                                            Some((ib_off, decoded_icount))
                                        }
                                        Some(DecodeOut::Failed) => None,
                                        _ => decode_rockstar_meshlet_ib(
                                            index_buffer,
                                            index_count,
                                            vertex_count,
                                            flip_winding,
                                            &mut stage,
                                        ),
                                    };
                                    let Some((ib_off, decoded_icount)) = decoded else {
                                        static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                                        if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                                            tracing::warn!(
                                                rehydrate = b.is_rehydrate,
                                                dest = format_args!("{:#x}", b.dest_va),
                                                ib = format_args!("{index_buffer:#x}"),
                                                index_count,
                                                vertex_count,
                                                "hwrt: failed to decode Rockstar meshlet IB; skipping geometry"
                                            );
                                        }
                                        continue;
                                    };
                                    STATS[9].fetch_add(1, Ordering::Relaxed);
                                    (ib_off, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count, true)
                                }
                            } else {
                                let ifmt = pc_index_format(index_format);
                                if index_count > 0
                                    || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN)
                                {
                                    if index_buffer == 0
                                        || index_count < 3
                                        || !matches!(
                                            ifmt,
                                            DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT
                                        )
                                    {
                                        continue;
                                    }
                                    let icount = (index_count / 3) * 3;
                                    let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                                    let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                                    let Some(sh) = crate::shadow::find(index_buffer, ibytes) else {
                                        continue;
                                    };
                                    sh.refresh(list, index_buffer, ibytes);
                                    list.keep(&sh.buffer);
                                    let host_ib = sh.gpu(index_buffer);
                                    if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                                        continue;
                                    }
                                    let mut eff_vc = vertex_count;
                                    // Guard against OOB indices in CPU-readable index buffers.
                                    // Shared terrain/patch pools sometimes pass a sub-patch
                                    // `vertex_count` smaller than `max_idx + 1`: expand the
                                    // vertex count when the same shadow buffer covers it.
                                    // On DXR 1.1 updates (`was_update_req`), index buffers are
                                    // immutable by spec, so reuse the cached `max_idx` to avoid
                                    // per-frame `VirtualQuery` + linear CPU index scans.
                                    let ib_key = (index_buffer, icount, ifmt.0);
                                    let cached_max = if was_update_req {
                                        self.validated_ibs
                                            .read()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .get(&ib_key)
                                            .copied()
                                    } else {
                                        None
                                    };
                                    let scanned_max = if let Some(m) = cached_max {
                                        Some(m)
                                    } else {
                                        let m_opt = match take_predecoded(build_i, geom_i, 1) {
                                            Some(DecodeOut::StdIbMax(m)) => m,
                                            _ => scan_std_ib_max(
                                                index_buffer,
                                                icount,
                                                ifmt == DXGI_FORMAT_R16_UINT,
                                            ),
                                        };
                                        if let Some(m) = m_opt
                                            && dynamic_blas
                                        {
                                            self.validated_ibs
                                                .write()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .insert(ib_key, m);
                                        }
                                        m_opt
                                    };
                                    if let Some(max_idx) = scanned_max
                                        && max_idx >= vertex_count
                                    {
                                        let exp_vc = max_idx.saturating_add(1);
                                        let exp_bytes = u64::from(max_idx)
                                            .saturating_mul(vstride)
                                            .saturating_add(format_bytes(vfmt).max(vstride));
                                        if !vb_staged
                                            && let Some(sh_exp) =
                                                crate::shadow::find(vertex_buffer, exp_bytes)
                                            && sh_exp.gpu(vertex_buffer) == host_vb
                                        {
                                            sh_exp.refresh(list, vertex_buffer, exp_bytes);
                                            list.keep(&sh_exp.buffer);
                                            eff_vc = exp_vc;
                                        } else {
                                            static OOB_IB: AtomicU64 = AtomicU64::new(0);
                                            if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                                                tracing::warn!(
                                                    rehydrate = b.is_rehydrate,
                                                    dest = format_args!("{:#x}", b.dest_va),
                                                    console_ifmt = index_format,
                                                    vertex_count,
                                                    icount,
                                                    max_idx,
                                                    "hwrt: BLAS standard IB has OOB index; skipping geometry"
                                                );
                                            }
                                            continue;
                                        }
                                    }
                                    (host_ib, icount, ifmt, eff_vc, false)
                                } else {
                                    let vc = (vertex_count / 3) * 3;
                                    if vc < 3 {
                                        continue;
                                    }
                                    (0, 0, DXGI_FORMAT_UNKNOWN, vc, false)
                                }
                            };

                        let (host_tx, tx_staged) = if transform3x4 != 0 {
                            if let Some(sh) = crate::shadow::find(transform3x4, 48) {
                                sh.refresh(list, transform3x4, 48);
                                list.keep(&sh.buffer);
                                let tx = sh.gpu(transform3x4);
                                if tx.is_multiple_of(16) {
                                    (tx, false)
                                } else if title_readable(transform3x4, 48) {
                                    let tx_off = align_stage(&mut stage);
                                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                                    let slice = unsafe {
                                        std::slice::from_raw_parts(transform3x4 as *const u8, 48)
                                    };
                                    stage.extend_from_slice(slice);
                                    (tx_off, true)
                                } else {
                                    (0, false)
                                }
                            } else {
                                (0, false)
                            }
                        } else {
                            (0, false)
                        };

                        let gi = host_geoms.len();
                        if vb_staged {
                            patches.push((gi, 1));
                        }
                        if ib_staged {
                            patches.push((gi, 2));
                        }
                        if tx_staged {
                            patches.push((gi, 3));
                        }
                        host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                    Transform3x4: host_tx,
                                    IndexFormat: ifmt_eff,
                                    VertexFormat: vfmt,
                                    IndexCount: icount,
                                    VertexCount: vcount_eff,
                                    IndexBuffer: host_ib,
                                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                        StartAddress: host_vb,
                                        StrideInBytes: vstride,
                                    },
                                },
                            },
                        });
                    }
                    OwnedGeometry::Aabbs {
                        flags: gflags,
                        count,
                        start_address,
                        stride,
                    } => {
                        if start_address == 0 || count == 0 || stride < 24 {
                            continue;
                        }
                        let bytes = count.saturating_mul(stride);
                        let Some(sh) = crate::shadow::find(start_address, bytes) else {
                            continue;
                        };
                        sh.refresh(list, start_address, bytes);
                        list.keep(&sh.buffer);
                        let host_aabb = sh.gpu(start_address);
                        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
                            continue;
                        }
                        host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                    AABBCount: count,
                                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                        StartAddress: host_aabb,
                                        StrideInBytes: stride,
                                    },
                                },
                            },
                        });
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    #[cfg(feature = "diagnostics")]
                    is_rehydrate: b.is_rehydrate,
                    was_update_req,
                    exact_console_size,
                    flags,
                    geoms: host_geoms,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    pub(super) fn execute_build(
        &self,
        list: &HostList,
        state: &mut crate::draw::State,
        b: &OwnedBuild,
    ) {
        if !b.is_tlas {
            self.execute_blas_batch(list, std::slice::from_ref(b));
            return;
        }
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let has_instances = n > 0 && b.instance_descs_va != 0;
            // Phase 1: Resolve all fallible inputs & buffers BEFORE inserting into
            // `as_map` or emitting any GPU barriers/dispatches on shared buffers
            // (`dst_inst_buf` / `pool.stats`), so an early return can neither expose
            // an unbuilt TLAS to trace shaders nor leave a shared buffer in a non-UAV state.
            let prebuild_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if has_instances { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: 0,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer (`InstanceDescs` is ignored by prebuild query).
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut info) };
            let Some(scratch) = self.ensure_scratch(list, info.ScratchDataSizeInBytes) else {
                return;
            };

            // Coprime stride (29) cycles liveness sampling across all TLASes built
            // per frame (e.g. 5-6 TLASes/frame) instead of aliasing onto one.
            const SAMPLE_STRIDE: u64 = 29;
            let mut stats_copied_with_sample = false;

            let remap_prep = if has_instances {
                let ibytes = u64::from(n) * 64;
                let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs shadow not found"
                    );
                    return;
                };
                let Some(dst_inst_buf) = self.ensure_instances(list, ibytes) else {
                    return;
                };
                Some((ibytes, src_shadow, dst_inst_buf))
            } else {
                None
            };

            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            let want_log = tlas_n <= 5 || tlas_n.is_multiple_of(600);

            let remap_ready = if let Some((ibytes, src_shadow, dst_inst_buf)) = remap_prep {
                if tlas_n.is_multiple_of(SAMPLE_STRIDE) {
                    self.harvest_used_sample();
                }
                // Snapshot-at-submit persistent versioned BLAS remap table ring:
                // 85–95% of TLAS builds reuse the already-resident ring slot with
                // zero `plane_upload` allocation and zero 128–256 KiB WC `memcpy`,
                // writing only an 8-byte `(slot_byte_off, table_mask)` descriptor
                // into `list.scratch(16)` at submit time.
                let approx_blas = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let rec_cap = self.tlas_table_cap(approx_blas);
                let Some(table_ring) = self.ensure_table_ring(list, rec_cap) else {
                    return;
                };
                let Some((meta_gpu_va, meta_ptr)) = list.scratch(16) else {
                    return;
                };
                let sample_cap = table_ring.slot_cap;

                let (stats_buf, sample_plan) = {
                    let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    let want_sample = tlas_n >= SAMPLE_STRIDE
                        && tlas_n.is_multiple_of(SAMPLE_STRIDE)
                        && pool.pending_sample.is_none();
                    let plan = if want_sample
                        && let (Some((rb, _)), Some(zero)) = (&pool.stats_rb, &pool.zero_buf)
                    {
                        let rb = rb.clone();
                        let zero = zero.clone();
                        list.keep(&rb);
                        list.keep(&zero);
                        let words = (sample_cap as usize)
                            .min((USED_BITSET_BYTES as usize) * 8)
                            .div_ceil(32);
                        let bitset_bytes = (words as u64 * 4).min(USED_BITSET_BYTES);
                        let ready_at_sub = Arc::new(AtomicU64::new(0));
                        let vas = Arc::new(Mutex::new(Vec::new()));
                        pool.pending_sample = Some(UsedSample {
                            ready_at_sub: ready_at_sub.clone(),
                            vas: vas.clone(),
                            words,
                            recorded_at_ms: crate::host::coarse_ms(),
                        });
                        Some((rb, zero, bitset_bytes, ready_at_sub, vas))
                    } else {
                        None
                    };
                    (pool.stats.clone(), plan)
                };
                Some((
                    ibytes,
                    src_shadow,
                    dst_inst_buf,
                    table_ring,
                    meta_gpu_va,
                    meta_ptr as usize,
                    stats_buf,
                    sample_plan,
                ))
            } else {
                None
            };

            let Some(dest_as) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                256,
                allow_update,
                flags.0,
                0,
                Vec::new(),
                prebuild_inputs.NumDescs,
                false,
            ) else {
                if remap_ready
                    .as_ref()
                    .is_some_and(|(_, _, _, _, _, _, _, plan)| plan.is_some())
                {
                    self.pool.lock().unwrap_or_else(|e| e.into_inner()).pending_sample = None;
                }
                return;
            };

            let list7 = self.enhanced_list7(list);

            // Phase 2 (infallible): Record submit-time table metadata write,
            // GPU remap dispatch, TLAS build, and stage-scoped barriers.
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if let Some((
                ibytes,
                src_shadow,
                dst_inst_buf,
                table_ring,
                meta_gpu_va,
                meta_addr,
                stats_buf,
                sample_plan,
            )) = remap_ready
            {
                src_shadow.refresh(list, b.instance_descs_va, ibytes);
                list.keep(&src_shadow.buffer);
                let src_gpu = src_shadow.gpu(b.instance_descs_va);
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;
                let ring_va = table_ring.gpu_va;
                #[cfg(feature = "diagnostics")]
                let ring_cap = table_ring.slot_cap;
                let (sample_ready, sample_vas) = match &sample_plan {
                    Some((_, _, _, r, v)) => (Some(r.clone()), Some(v.clone())),
                    None => (None, None),
                };
                list.defer_host(move || {
                    let Some(mgr) = manager() else { return };
                    let t0 = std::time::Instant::now();
                    let (slot_byte_off, table_mask) =
                        mgr.publish_blas_table(&table_ring, sample_vas.as_deref());
                    let packed = u64::from(slot_byte_off) | (u64::from(table_mask) << 32);
                    // SAFETY: `meta_addr` is a 256-byte aligned 16-byte slice
                    // from `list.scratch(16)` owned by this `HostList` until
                    // `reset()` (which drops `deferred.copies` before returning
                    // scratch chunks).
                    unsafe {
                        (meta_addr as *mut u64).write(packed);
                    }
                    if let Some(ref ready) = sample_ready {
                        ready.store(crate::host::submissions().0, Ordering::Release);
                    }
                    STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                });

                let sample_used = sample_plan.is_some();
                let record_counts = want_log;

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                // Bit 0: `g_stats[0..16)` counts (1 of 600); bit 1: `g_stats[16..)` BLAS liveness bitset (1 of 29).
                let record_stats = u32::from(record_counts) | (u32::from(sample_used) << 1);
                let params: [u32; 4] = [n, 0, src_bias, record_stats];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| "hwrt tlas remap".into());
                #[cfg(feature = "diagnostics")]
                list.gpu_breadcrumb("hwrt_remap", "remap", [n, ring_cap, src_bias]);
                // SAFETY: open list, live buffers kept on list, state clobber flagged below.
                unsafe {
                    if let Some(ref list7) = list7 {
                        if let Some((_, ref zero_buf, bitset_bytes, _, _)) = sample_plan {
                            let to_dest = buf_barrier(
                                &stats_buf,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_COPY_DEST,
                            );
                            emit_buffer_barriers(list7, &[to_dest]);
                            list4.CopyBufferRegion(
                                &stats_buf,
                                USED_BITSET_OFFSET,
                                zero_buf,
                                0,
                                bitset_bytes,
                            );
                            let to_uav = buf_barrier(
                                &stats_buf,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_COPY_DEST,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            );
                            if list.is_uav_dirty() {
                                let src_sync = buf_barrier(
                                    &src_shadow.buffer,
                                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                        | D3D12_BARRIER_ACCESS_COPY_DEST,
                                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                );
                                emit_buffer_barriers(list7, &[to_uav, src_sync]);
                            } else {
                                emit_buffer_barriers(list7, &[to_uav]);
                            }
                        } else if list.is_uav_dirty() {
                            let src_sync = buf_barrier(
                                &src_shadow.buffer,
                                D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                    | D3D12_BARRIER_ACCESS_COPY_DEST,
                                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            );
                            emit_buffer_barriers(list7, &[src_sync]);
                        }
                    } else {
                        if let Some((_, ref zero_buf, bitset_bytes, _, _)) = sample_plan {
                            let stats_to_dest = D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Transition: std::mem::ManuallyDrop::new(
                                        D3D12_RESOURCE_TRANSITION_BARRIER {
                                            pResource: std::mem::transmute_copy(&stats_buf),
                                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                                        },
                                    ),
                                },
                            };
                            let stats_to_uav = D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Transition: std::mem::ManuallyDrop::new(
                                        D3D12_RESOURCE_TRANSITION_BARRIER {
                                            pResource: std::mem::transmute_copy(&stats_buf),
                                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        },
                                    ),
                                },
                            };
                            list4.ResourceBarrier(&[stats_to_dest]);
                            list4.CopyBufferRegion(
                                &stats_buf,
                                USED_BITSET_OFFSET,
                                zero_buf,
                                0,
                                bitset_bytes,
                            );
                            list4.ResourceBarrier(&[stats_to_uav]);
                        }
                        if list.is_uav_dirty() {
                            list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                            list.note_uav_clean();
                        }
                    }
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, ring_va);
                    list4.SetComputeRootShaderResourceView(3, meta_gpu_va);
                    list4.SetComputeRootUnorderedAccessView(4, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, stats_buf.GetGPUVirtualAddress());
                    list4.Dispatch(n.div_ceil(64), 1, 1);

                    if let Some(ref list7) = list7 {
                        let inst_to_build = buf_barrier(
                            &dst_inst_buf,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        );
                        if let Some((ref rb, _, bitset_bytes, _, _)) = sample_plan {
                            let stats_to_src = buf_barrier(
                                &stats_buf,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            );
                            emit_buffer_barriers(list7, &[inst_to_build, stats_to_src]);
                            if want_log {
                                list4.CopyBufferRegion(
                                    rb,
                                    0,
                                    &stats_buf,
                                    0,
                                    USED_BITSET_OFFSET + bitset_bytes,
                                );
                                stats_copied_with_sample = true;
                            } else {
                                list4.CopyBufferRegion(
                                    rb,
                                    USED_BITSET_OFFSET,
                                    &stats_buf,
                                    USED_BITSET_OFFSET,
                                    bitset_bytes,
                                );
                            }
                            let stats_to_uav = buf_barrier(
                                &stats_buf,
                                D3D12_BARRIER_SYNC_COPY,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            );
                            emit_buffer_barriers(list7, &[stats_to_uav]);
                        } else {
                            emit_buffer_barriers(list7, &[inst_to_build]);
                        }
                    } else {
                        let inst_to_read = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: std::mem::transmute_copy(&dst_inst_buf),
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    },
                                ),
                            },
                        };
                        if let Some((ref rb, _, bitset_bytes, _, _)) = sample_plan {
                            let stats_to_src = D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Transition: std::mem::ManuallyDrop::new(
                                        D3D12_RESOURCE_TRANSITION_BARRIER {
                                            pResource: std::mem::transmute_copy(&stats_buf),
                                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        },
                                    ),
                                },
                            };
                            let stats_to_uav = D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Transition: std::mem::ManuallyDrop::new(
                                        D3D12_RESOURCE_TRANSITION_BARRIER {
                                            pResource: std::mem::transmute_copy(&stats_buf),
                                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        },
                                    ),
                                },
                            };
                            list4.ResourceBarrier(&[inst_to_read, stats_to_src]);
                            if want_log {
                                list4.CopyBufferRegion(
                                    rb,
                                    0,
                                    &stats_buf,
                                    0,
                                    USED_BITSET_OFFSET + bitset_bytes,
                                );
                                stats_copied_with_sample = true;
                            } else {
                                list4.CopyBufferRegion(
                                    rb,
                                    USED_BITSET_OFFSET,
                                    &stats_buf,
                                    USED_BITSET_OFFSET,
                                    bitset_bytes,
                                );
                            }
                            list4.ResourceBarrier(&[stats_to_uav]);
                        } else {
                            list4.ResourceBarrier(&[inst_to_read]);
                        }
                    }
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                state.clobber_compute();
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            list.keep(&dest_as.buffer);

            #[cfg(feature = "diagnostics")]
            list.note_op(|| "hwrt tlas build".into());
            #[cfg(feature = "diagnostics")]
            list.gpu_breadcrumb(
                "hwrt_tlas",
                "tlas",
                [inputs.NumDescs, b.dest_va as u32, (b.dest_va >> 32) as u32],
            );
            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                    },
                    None,
                );
                if let Some(ref list7) = list7 {
                    let as_done = buf_barrier(
                        &dest_as.buffer,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                        SYNC_AS_READ,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        ACCESS_AS_RW,
                    );
                    let scratch_done = buf_barrier(
                        &scratch,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    );
                    if let Some(ref dst_inst_buf) = dst_inst_used {
                        let inst_done = buf_barrier(
                            dst_inst_buf,
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        );
                        emit_buffer_barriers(list7, &[as_done, scratch_done, inst_done]);
                    } else {
                        emit_buffer_barriers(list7, &[as_done, scratch_done]);
                    }
                    if !b.postbuild.is_empty() {
                        list4.ResourceBarrier(&[uav_barrier]);
                    }
                } else {
                    if let Some(ref dst_inst_buf) = dst_inst_used {
                        let inst_to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: std::mem::transmute_copy(dst_inst_buf),
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                    } else {
                        list4.ResourceBarrier(&[uav_barrier]);
                    }
                    list.note_uav_clean();
                }
            }
            self.emit_postbuild_batch(list, &list4, &[(dest_as.gpu_va, &b.postbuild)]);
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            if want_log {
                let (remap_matched, remap_missed, first_missed_blas) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` if not
                        // already merged into this list's liveness sample copy
                        // and no other list has an active liveness sample copy.
                        // SAFETY: persistently mapped readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        if !stats_copied_with_sample && pool.pending_sample.is_none() {
                            list.keep(&pool.stats);
                            list.keep(rb);
                            if let Some(ref list7) = list7 {
                                // SAFETY: open list, buffers kept on list.
                                unsafe {
                                    let to_src = buf_barrier(
                                        &pool.stats,
                                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        D3D12_BARRIER_SYNC_COPY,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                    );
                                    let to_uav = buf_barrier(
                                        &pool.stats,
                                        D3D12_BARRIER_SYNC_COPY,
                                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                    );
                                    emit_buffer_barriers(list7, &[to_src]);
                                    list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 16);
                                    emit_buffer_barriers(list7, &[to_uav]);
                                }
                            } else {
                                let to_src = D3D12_RESOURCE_BARRIER {
                                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                        Transition: std::mem::ManuallyDrop::new(
                                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                                // SAFETY: non-owning borrow inside `ManuallyDrop`; `pool.stats` outlives the barrier call.
                                                pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            },
                                        ),
                                    },
                                };
                                let to_uav = D3D12_RESOURCE_BARRIER {
                                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                        Transition: std::mem::ManuallyDrop::new(
                                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                                // SAFETY: non-owning borrow inside `ManuallyDrop`; `pool.stats` outlives the barrier call.
                                                pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                                StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            },
                                        ),
                                    },
                                };
                                // SAFETY: open list, buffers kept on list.
                                unsafe {
                                    list4.ResourceBarrier(&[to_src]);
                                    list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 16);
                                    list4.ResourceBarrier(&[to_uav]);
                                }
                            }
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let decoded_ibs = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner()).len();
                let active_blas = self
                    .pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .active_blas_recent
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    tbl_hits = STATS[14].load(Ordering::Relaxed),
                    tbl_ups = STATS[15].load(Ordering::Relaxed),
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    ev_ov = EVICT_KINDS[0].load(Ordering::Relaxed),
                    ev_unmap = EVICT_KINDS[1].load(Ordering::Relaxed),
                    ev_idle = EVICT_KINDS[2].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    decoded_ibs,
                    decoded_ib_mb = DECODED_IB_BYTES.load(Ordering::Relaxed) >> 20,
                    bvh_mb = BVH_BYTES.load(Ordering::Relaxed) >> 20,
                    bvh_pool_mb = BVH_POOL_BYTES.load(Ordering::Relaxed) >> 20,
                    active_blas,
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    /// Batches postbuild info queries across one or more acceleration structures
    /// at disjoint 16-byte offsets inside `pool.postbuild` so an entire BLAS
    /// wave pays only one `UAV -> COPY_SOURCE` and one `COPY_SOURCE -> UAV`
    /// barrier instead of `2N` barriers.
    pub(super) fn emit_postbuild_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        items: &[(u64, &[(u64, u32)])],
    ) {
        struct Entry {
            as_gpu_va: u64,
            pc_type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE,
            bytes: u64,
            dest_va: u64,
            #[cfg(feature = "diagnostics")]
            info_type: u32,
            sh: Arc<crate::shadow::Shadow>,
        }
        let mut entries: Vec<Entry> = Vec::new();
        for &(as_gpu_va, descs) in items {
            for &(dest_va, info_type) in descs {
                if dest_va == 0 || info_type == 0x10 {
                    continue;
                }
                let (pc_type, bytes) = match info_type {
                    0 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE, 8u64),
                    2 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16u64),
                    3 => (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE, 8u64),
                    _ => continue,
                };
                let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                    continue;
                };
                sh.refresh(list, dest_va, bytes);
                sh.gpu_writes(list, dest_va, bytes);
                list.keep(&sh.buffer);
                entries.push(Entry {
                    as_gpu_va,
                    pc_type,
                    bytes,
                    dest_va,
                    #[cfg(feature = "diagnostics")]
                    info_type,
                    sh,
                });
            }
        }
        if entries.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        // SAFETY: live resource kept on `list`.
        let pb_base = unsafe { pb_buf.GetGPUVirtualAddress() };
        const SLOTS: usize = 65536 / 16;
        let to_src = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: non-owning borrow inside `ManuallyDrop`; `pb_buf` outlives the barrier call.
                    pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        };
        let to_uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: non-owning borrow inside `ManuallyDrop`; `pb_buf` outlives the barrier call.
                    pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                }),
            },
        };
        for chunk in entries.chunks(SLOTS) {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hwrt postbuild ({})", chunk.len()));
            #[cfg(feature = "diagnostics")]
            if let Some(first) = chunk.first() {
                list.gpu_breadcrumb("hwrt_postbuild", "pb", [first.info_type, chunk.len() as u32, first.dest_va as u32]);
            }
            // SAFETY: open list, live buffers kept on list; disjoint 16-byte slots inside `pb_buf`.
            unsafe {
                for (slot, e) in chunk.iter().enumerate() {
                    let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                        DestBuffer: pb_base + (slot as u64) * 16,
                        InfoType: e.pc_type,
                    };
                    list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[e.as_gpu_va]);
                }
                list4.ResourceBarrier(std::slice::from_ref(&to_src));
                for (slot, e) in chunk.iter().enumerate() {
                    list4.CopyBufferRegion(&e.sh.buffer, e.sh.offset(e.dest_va), &pb_buf, (slot as u64) * 16, e.bytes);
                }
                list4.ResourceBarrier(std::slice::from_ref(&to_uav));
            }
            list.note_uav_dirty();
        }
    }

    pub(super) fn execute_copy(&self, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut is_blas = false;
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                existing.last_used_ms.store(crate::host::coarse_ms(), Ordering::Relaxed);
                is_blas = existing.kind == AsKind::Blas;
                // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
                // so a future build/update at `src` allocates a fresh buffer without
                // mutating `dest`!
                let old = map.insert(dest, existing);
                STATS[4].fetch_add(1, Ordering::Relaxed);
                old
            } else {
                None
            }
        };
        drop(replaced);
        if is_blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
    }
}
