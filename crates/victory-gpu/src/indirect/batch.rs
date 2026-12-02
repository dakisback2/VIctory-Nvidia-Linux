//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 1024;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// The source buffers a pass can read (bits 0..3 of the job's first word).
pub(crate) const SOURCES: usize = 16;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), SRV(t9), SRV(t10), SRV(t11), SRV(t12), SRV(t13), SRV(t14), SRV(t15), SRV(t16), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
ByteAddressBuffer src8 : register(t8);
ByteAddressBuffer src9 : register(t9);
ByteAddressBuffer src10 : register(t10);
ByteAddressBuffer src11 : register(t11);
ByteAddressBuffer src12 : register(t12);
ByteAddressBuffer src13 : register(t13);
ByteAddressBuffer src14 : register(t14);
ByteAddressBuffer src15 : register(t15);
// The count, 12 bytes of nothing, then per job: source (bits 0-3), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; nothing.
ByteAddressBuffer jobs : register(t16);
RWByteAddressBuffer dst_args : register(u0);
globallycoherent RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[1024];
groupshared uint sum_costs[16];
#if STATS
groupshared uint max_cost[16];
groupshared uint mesh_max[16];
groupshared uint mesh_sum[16];
#endif
groupshared uint fits_bits[32];
groupshared uint fast_all_fit;
uint load1(uint source, uint at) {
    if (source == 0u) return src0.Load(at);
    if (source < 8u) {
        if (source < 4u) {
            if (source < 2u) return src1.Load(at);
            return source == 2u ? src2.Load(at) : src3.Load(at);
        }
        if (source < 6u) return source == 4u ? src4.Load(at) : src5.Load(at);
        return source == 6u ? src6.Load(at) : src7.Load(at);
    }
    if (source < 12u) {
        if (source < 10u) return source == 8u ? src8.Load(at) : src9.Load(at);
        return source == 10u ? src10.Load(at) : src11.Load(at);
    }
    if (source < 14u) return source == 12u ? src12.Load(at) : src13.Load(at);
    return source == 14u ? src14.Load(at) : src15.Load(at);
}
uint3 load3(uint source, uint at) {
    if (source == 0u) return src0.Load3(at);
    if (source < 8u) {
        if (source < 4u) {
            if (source < 2u) return src1.Load3(at);
            return source == 2u ? src2.Load3(at) : src3.Load3(at);
        }
        if (source < 6u) return source == 4u ? src4.Load3(at) : src5.Load3(at);
        return source == 6u ? src6.Load3(at) : src7.Load3(at);
    }
    if (source < 12u) {
        if (source < 10u) return source == 8u ? src8.Load3(at) : src9.Load3(at);
        return source == 10u ? src10.Load3(at) : src11.Load3(at);
    }
    if (source < 14u) return source == 12u ? src12.Load3(at) : src13.Load3(at);
    return source == 14u ? src14.Load3(at) : src15.Load3(at);
}
uint4 load4(uint source, uint at) {
    if (source == 0u) return src0.Load4(at);
    if (source < 8u) {
        if (source < 4u) {
            if (source < 2u) return src1.Load4(at);
            return source == 2u ? src2.Load4(at) : src3.Load4(at);
        }
        if (source < 6u) return source == 4u ? src4.Load4(at) : src5.Load4(at);
        return source == 6u ? src6.Load4(at) : src7.Load4(at);
    }
    if (source < 12u) {
        if (source < 10u) return source == 8u ? src8.Load4(at) : src9.Load4(at);
        return source == 10u ? src10.Load4(at) : src11.Load4(at);
    }
    if (source < 14u) return source == 12u ? src12.Load4(at) : src13.Load4(at);
    return source == 14u ? src14.Load4(at) : src15.Load4(at);
}
uint add_sat_budget(uint a, uint b) {
    return (a > BUDGET || b > BUDGET || (BUDGET + 1u - a) <= b) ? (BUDGET + 1u) : (a + b);
}
uint clamp_job_loaded(uint4 job, out uint out_kind, out uint out_words, out uint out_dst, out uint out_asked) {
    uint src_id = job.x & 15u;
    uint kind = (job.x >> 4) & 15u;
    uint words = min((job.x >> 8) & 15u, 5u);
    out_kind = kind;
    out_words = words;
    out_dst = job.z;
    uint record[5] = {0, 0, 0, 0, 0};
    if (words == 3u) {
        uint3 r3 = load3(src_id, job.y);
        record[0] = r3.x; record[1] = r3.y; record[2] = r3.z;
    } else if (words >= 4u) {
        uint4 r4 = load4(src_id, job.y);
        record[0] = r4.x; record[1] = r4.y; record[2] = r4.z; record[3] = r4.w;
        if (words == 5u) {
            record[4] = load1(src_id, job.y + 16u);
        }
    } else {
        for (uint w = 0u; w < words; w++) {
            record[w] = load1(src_id, job.y + w * 4u);
        }
    }
    uint cost = 0u;
    uint asked = 0u;
    if (kind <= 1u) {
        if (record[0] >= 1u << 23) {
            record[0] = 0;
            record[1] = 0;
        }
        record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
        cost = record[0] * record[1];
    } else if (kind == 2u) {
        uint3 g = uint3(record[0], record[1], record[2]);
        g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        record[0] = g.x;
        record[1] = g.y;
        record[2] = g.z;
    } else {
        if (record[0] > 65535u) {
            record[0] = 0;
            record[1] = 0;
            record[2] = 0;
        }
        asked = record[0];
        record[1] = min(record[1], 1u);
        record[2] = min(record[2], 1u);
        cost = record[0] * record[1] * record[2] * 128u;
    }
    out_asked = asked;
    if (words == 3u) {
        dst_args.Store3(job.z, uint3(record[0], record[1], record[2]));
    } else if (words >= 4u) {
        dst_args.Store4(job.z, uint4(record[0], record[1], record[2], record[3]));
        if (words == 5u) {
            dst_args.Store(job.z + 16u, record[4]);
        }
    } else {
        for (uint s = 0u; s < words; s++) {
            dst_args.Store(job.z + s * 4u, record[s]);
        }
    }
    return cost * (job.x >> 16);
}
uint clamp_job(uint slot, out uint out_kind, out uint out_words, out uint out_dst, out uint out_asked) {
    return clamp_job_loaded(jobs.Load4(16u + slot * 16u), out_kind, out_words, out_dst, out_asked);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    // Issue both the job count and wave 0's job descriptors in flight in the
    // same PCIe upload-memory burst before branching on `count` (`jobs` is
    // always `TABLE = 16 + 16 * 1024` bytes, so `16 + gi * 16` is in bounds
    // for all `gi < 32` and lanes >= `count` never consume `prefetched_job`).
    uint count_raw = jobs.Load(0);
    uint4 prefetched_job = (gi < 32u) ? jobs.Load4(16u + gi * 16u) : uint4(0, 0, 0, 0);
    uint count = min(count_raw, 1024u);
    if (count == 0u) {
        return;
    }
    uint lane_count = WaveGetLaneCount();
    // Uniform single-wave fast path for small batches (<= 32 jobs on RTX 5080):
    // warp 1 exits immediately; wave 0 runs with zero LDS traffic, zero
    // group barriers, and a single global budget atomic in the common case.
    if (count <= min(lane_count, 32u)) {
        if (gi >= lane_count) {
            return;
        }
        uint kind = 0u;
        uint words = 0u;
        uint job_z = 0u;
        uint asked = 0u;
        uint cost = 0u;
        if (gi < count) {
            cost = clamp_job_loaded(prefetched_job, kind, words, job_z, asked);
        }
        uint lo = WaveActiveSum(cost & 0xFFFFu);
        uint hi = WaveActiveSum(cost >> 16u) + (lo >> 16u);
        uint total = (hi > (BUDGET >> 16u)) ? (BUDGET + 1u) : ((hi << 16u) | (lo & 0xFFFFu));
        if (total > BUDGET) {
            total = BUDGET + 1u;
        }
#if STATS
        uint biggest_all = WaveActiveMax(cost);
        uint m_max = WaveActiveMax(asked);
        uint m_sum = WaveActiveSum(min(asked, 1u << 24));
#endif
        uint all_ok = 0u;
        uint before = 0u;
        if (gi == 0u) {
#if STATS
            if (m_sum > 0u) {
                uint was;
                budget.InterlockedMax(4, m_max, was);
                budget.InterlockedAdd(8, m_sum, was);
            }
#endif
            if (total == 0u) {
                all_ok = 1u;
            } else {
                // `budget` is `globallycoherent` and monotonically non-decreasing
                // from 0: a plain coherent load + single CAS succeeds in 1 L2
                // atomic on the common path and receives the exact value in `prev`
                // on concurrent batch contention.
                before = budget.Load(0);
                for (uint attempt = 0u; attempt < 2u; attempt++) {
                    if (before < BUDGET && total <= BUDGET - before) {
                        uint prev;
                        budget.InterlockedCompareExchange(0, before, before + total, prev);
                        if (prev == before) {
                            all_ok = 1u;
#if STATS
                            if (biggest_all >= (1u << 22)) {
                                uint told;
                                budget.InterlockedMax(16, biggest_all, told);
                            }
#endif
                            break;
                        }
                        before = prev;
                    } else {
                        break;
                    }
                }
            }
        }
        if (WaveReadLaneFirst(all_ok) != 0u) {
            return;
        }
        // Rare budget-overflow path: all lanes of wave 0 stay active so
        // `WaveReadLaneAt` reads every job's cost in lane order without LDS.
        before = WaveReadLaneFirst(before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0u; j < count; j++) {
                uint c = WaveReadLaneAt(cost, j);
                if (c > 0u && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint done = 0u;
            uint prev = before;
            if (gi == 0u) {
                budget.InterlockedCompareExchange(0, before, next, prev);
                done = (prev == before) ? 1u : 0u;
            }
            if (WaveReadLaneFirst(done) != 0u) break;
            before = WaveReadLaneFirst(prev);
        }
        uint at = before;
        uint my_fit = 1u;
#if STATS
        uint refused = 0u;
        uint biggest = 0u;
#endif
        for (uint k = 0u; k < count; k++) {
            uint c = WaveReadLaneAt(cost, k);
            uint fit = 1u;
            if (c > 0u) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
#if STATS
                refused += 1u - fit;
                biggest = max(biggest, c);
#endif
            }
            if (k == gi) {
                my_fit = fit;
            }
        }
#if STATS
        if (gi == 0u) {
            uint told;
            if (refused > 0u) {
                budget.InterlockedAdd(12, refused, told);
            }
            if (biggest >= (1u << 22)) {
                budget.InterlockedMax(16, biggest, told);
            }
        }
#endif
        if (gi < count && my_fit == 0u) {
            uint zero_words = min(words, kind > 1u ? 3u : 2u);
            for (uint s = 0u; s < zero_words; s++) {
                dst_args.Store(job_z + s * 4u, 0u);
            }
        }
        return;
    }
    uint local_sum = 0u;
#if STATS
    uint local_max = 0u;
    uint local_mesh_max = 0u;
    uint local_mesh_sum = 0u;
#endif
    // Clamp up to 1024 jobs in strided passes of 64 threads and store
    // optimistically; budget overflow (rare slow path) zeroes rejected slots.
    for (uint slot = gi; slot < count; slot += 64u) {
        uint kind;
        uint words;
        uint job_z;
        uint asked;
        uint cost = (slot < 32u)
            ? clamp_job_loaded(prefetched_job, kind, words, job_z, asked)
            : clamp_job(slot, kind, words, job_z, asked);
        costs[slot] = cost;
        local_sum = add_sat_budget(local_sum, cost);
#if STATS
        local_max = max(local_max, cost);
        if (kind > 2u) {
            local_mesh_max = max(local_mesh_max, asked);
            local_mesh_sum += min(asked, 1u << 24);
        }
#endif
    }
    // SM 6.0 wave-level reduction (split-16-bit exact saturating sum prevents
    // u32 overflow for up to 128-lane waves), collapsing tree barriers to 1.
    uint wave_count = max(1u, 64u / lane_count);
    uint active_waves = min(wave_count, (count + lane_count - 1u) / lane_count);
    uint wave_id = gi / lane_count;
    if (wave_id < active_waves) {
        uint lo = WaveActiveSum(local_sum & 0xFFFFu);
        uint hi = WaveActiveSum(local_sum >> 16u) + (lo >> 16u);
        uint w_sum = (hi > (BUDGET >> 16u)) ? (BUDGET + 1u) : ((hi << 16u) | (lo & 0xFFFFu));
        if (w_sum > BUDGET) {
            w_sum = BUDGET + 1u;
        }
#if STATS
        uint w_max = WaveActiveMax(local_max);
        uint w_mesh_max = WaveActiveMax(local_mesh_max);
        uint w_mesh_sum = WaveActiveSum(local_mesh_sum);
#endif
        if (WaveIsFirstLane()) {
            sum_costs[wave_id] = w_sum;
#if STATS
            max_cost[wave_id] = w_max;
            mesh_max[wave_id] = w_mesh_max;
            mesh_sum[wave_id] = w_mesh_sum;
#endif
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u) {
        uint total = 0u;
#if STATS
        uint biggest_all = 0u;
        uint m_max = 0u;
        uint m_sum = 0u;
#endif
        for (uint w = 0u; w < active_waves; w++) {
            total = add_sat_budget(total, sum_costs[w]);
#if STATS
            biggest_all = max(biggest_all, max_cost[w]);
            m_max = max(m_max, mesh_max[w]);
            m_sum += mesh_sum[w];
#endif
        }
        uint all_ok = 0u;
        if (total == 0u) {
            all_ok = 1u;
        } else {
            uint before = budget.Load(0);
            // Common fast path: entire batch fits within remaining budget in one atomic.
            for (uint attempt = 0u; attempt < 2u; attempt++) {
                if (before < BUDGET && total <= BUDGET - before) {
                    uint prev;
                    budget.InterlockedCompareExchange(0, before, before + total, prev);
                    if (prev == before) {
                        all_ok = 1u;
#if STATS
                        if (biggest_all >= (1u << 22)) {
                            uint told;
                            budget.InterlockedMax(16, biggest_all, told);
                        }
#endif
                        break;
                    }
                    before = prev;
                } else {
                    break;
                }
            }
            if (all_ok == 0u) {
                [allow_uav_condition]
                while (before < BUDGET) {
                    uint next = before;
                    for (uint j = 0; j < count; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                        }
                    }
                    if (next == before) break;
                    uint prev;
                    budget.InterlockedCompareExchange(0, before, next, prev);
                    if (prev == before) break;
                    before = prev;
                }
                uint at = before;
#if STATS
                uint refused = 0;
                uint biggest = 0;
#endif
                uint words_n = (count + 31u) >> 5u;
                for (uint w = 0u; w < words_n; w++) {
                    uint mask = 0u;
                    uint base = w << 5u;
                    uint end = min(base + 32u, count);
                    for (uint k = base; k < end; k++) {
                        uint c = costs[k];
                        uint fit = 1u;
                        if (c > 0u) {
                            fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                            at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
#if STATS
                            refused += 1u - fit;
                            biggest = max(biggest, c);
#endif
                        }
                        if (fit != 0u) {
                            mask |= (1u << (k - base));
                        }
                    }
                    fits_bits[w] = mask;
                }
#if STATS
                uint told;
                if (refused > 0) {
                    budget.InterlockedAdd(12, refused, told);
                }
                if (biggest >= (1u << 22)) {
                    budget.InterlockedMax(16, biggest, told);
                }
#endif
            }
        }
        fast_all_fit = all_ok;
#if STATS
        if (m_sum > 0u) {
            uint was;
            budget.InterlockedMax(4, m_max, was);
            budget.InterlockedAdd(8, m_sum, was);
        }
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (fast_all_fit != 0u) {
        return;
    }
    for (uint slot = gi; slot < count; slot += 64u) {
        if (((fits_bits[slot >> 5u] >> (slot & 31u)) & 1u) == 0u) {
            uint4 job = jobs.Load4(16 + slot * 16);
            uint kind = (job.x >> 4) & 15;
            uint words = min((job.x >> 8) & 15, 5);
            uint zero_words = min(words, kind > 1 ? 3u : 2u);
            for (uint s = 0; s < zero_words; s++) {
                dst_args.Store(job.z + s * 4, 0u);
            }
        }
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// Packs `(source < 16, offset: u32, kind < 16)` losslessly into a `u64` key.
#[inline]
fn pack_key(source: u32, offset: u32, kind: u32) -> u64 {
    (u64::from(offset) << 8) | u64::from((kind << 4) | source)
}

/// Inline job slots stored directly in [`Table`] before spilling to a hash map,
/// avoiding heap allocations for small indirect batches.
const INLINE_JOBS: usize = 8;

type BatchMap = std::collections::HashMap<
    u64,
    u32,
    std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// Number of jobs added so far (`<= JOBS`).
    count: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// Inline packed `(source, offset, kind)` keys for the first `INLINE_JOBS` jobs.
    inline_keys: [u64; INLINE_JOBS],
    /// Execution counts (`1..=TIMES`) for the first `INLINE_JOBS` jobs.
    inline_times: [u8; INLINE_JOBS],
    /// Execution counts for jobs `INLINE_JOBS..count`.
    extra_times: Vec<u8>,
    /// Spilled lookup table when `count > INLINE_JOBS`.
    overflow: Option<BatchMap>,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources, ..Table::default() }
    }

    /// Whether this batch reads argument records from host copy `id`.
    pub(crate) fn has_source(&self, id: u64) -> bool {
        id != 0 && self.sources.contains(&id)
    }

    /// Whether this batch reads argument records from any non-zero host copy in `ids`.
    #[allow(dead_code)]
    pub(crate) fn has_any_source(&self, ids: &[u64]) -> bool {
        ids.iter().any(|&id| id != 0 && self.sources.contains(&id))
    }

    /// The bound argument host-copy IDs (`0` for unused slots).
    #[allow(dead_code)]
    pub(crate) fn sources(&self) -> &[u64; SOURCES] {
        &self.sources
    }

    #[inline]
    fn times_mut(&mut self, i: u32) -> &mut u8 {
        let idx = i as usize;
        if idx < INLINE_JOBS {
            &mut self.inline_times[idx]
        } else {
            &mut self.extra_times[idx - INLINE_JOBS]
        }
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = pack_key(source, offset, kind);
        let table = self.at as *mut u32;
        let base = self.base;
        let place = |i: u32| u64::from(base + i * SLOT);
        let existing = match &self.overflow {
            None => (0..self.count as usize)
                .rev()
                .find(|&idx| self.inline_keys[idx] == key)
                .map(|idx| idx as u32),
            Some(map) => map.get(&key).copied(),
        };
        if let Some(i) = existing {
            let t = self.times_mut(i);
            if u32::from(*t) < TIMES {
                *t += 1;
                let times = u32::from(*t);
                // SAFETY: the job's own word of the table ([`Table::new`]).
                unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, times)) };
                return Some(place(i));
            }
        }
        let i = self.count;
        if i == JOBS {
            return None;
        }
        let idx = i as usize;
        if idx < INLINE_JOBS {
            self.inline_keys[idx] = key;
            self.inline_times[idx] = 1;
        } else {
            if self.overflow.is_none() {
                let mut map = BatchMap::with_capacity_and_hasher(32, Default::default());
                for (k_idx, &k) in self.inline_keys.iter().enumerate() {
                    map.insert(k, k_idx as u32);
                }
                self.overflow = Some(map);
            }
            self.extra_times.push(1);
            if let Some(map) = &mut self.overflow {
                map.insert(key, i);
            }
        }
        self.count = i + 1;
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * idx);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(place(i))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes), before what reads
/// the clamped records.
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    need_uav_barrier: bool,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    let mut pre = [
        D3D12_RESOURCE_BARRIER::default(),
        D3D12_RESOURCE_BARRIER::default(),
    ];
    let mut pre_n = 0usize;
    if need_uav_barrier {
        pre[pre_n] = uav_barrier();
        pre_n += 1;
    }
    // Buffers in `COMMON` implicitly promote to `UNORDERED_ACCESS` in D3D12,
    // so fresh ring buffers need no pre-transition barrier.
    if before != D3D12_RESOURCE_STATE_COMMON {
        pre[pre_n] = transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        pre_n += 1;
    }
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        if pre_n > 0 {
            l.ResourceBarrier(&pre[..pre_n]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(1, 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        l.ResourceBarrier(&[after]);
    }
}

/// Enhanced-Barrier variant of [`record`]: keeps `dst`, `budget`, and
/// `unsynced_sources` in `COMMON`, replacing legacy global `UAV` +
/// `UAV -> INDIRECT_ARGUMENT` full-pipeline drains with stage-scoped
/// `D3D12_BUFFER_BARRIER` calls (`COMPUTE_SHADING/UAV -> EXECUTE_INDIRECT/INDIRECT_ARGUMENT`
/// on `dst`, `ALL_SHADING|COPY -> COMPUTE_SHADING/SRV` only on source buffers
/// not yet synchronized at the list's current UAV-dirty generation, and fused
/// `COPY -> COMPUTE_SHADING/UAV` on `budget` right after `zero_card_budget`).
/// Because `budget` is `globallycoherent` and accessed exclusively through
/// L2-coherent atomics after `zero_card_budget`, consecutive batches need no
/// inter-batch `COMPUTE -> COMPUTE` drain on `budget`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_enhanced(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    (budget_buf, budget_gpu, budget_needs_copy_barrier): (&ID3D12Resource, u64, bool),
    sources: [u64; SOURCES],
    unsynced_sources: &[&ID3D12Resource],
    source_sync_before: D3D12_BARRIER_SYNC,
    jobs: u64,
) {
    let mut pre: [D3D12_BUFFER_BARRIER; SOURCES + 2] =
        std::array::from_fn(|_| D3D12_BUFFER_BARRIER::default());
    let mut pre_n = 0usize;
    let dst_raw = dst.as_raw();
    let budget_raw = budget_buf.as_raw();
    for &src_buf in unsynced_sources {
        let raw = src_buf.as_raw();
        if raw == dst_raw || raw == budget_raw {
            continue;
        }
        // SAFETY: borrowed COM pointer held in `ManuallyDrop`, live for `Barrier`.
        let p_res = unsafe { std::mem::transmute_copy(src_buf) };
        pre[pre_n] = D3D12_BUFFER_BARRIER {
            SyncBefore: source_sync_before,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            pResource: p_res,
            Offset: 0,
            Size: u64::MAX,
        };
        pre_n += 1;
    }
    if before != D3D12_RESOURCE_STATE_COMMON {
        // SAFETY: borrowed COM pointer held in `ManuallyDrop`, live for `Barrier`.
        let p_res = unsafe { std::mem::transmute_copy(dst) };
        pre[pre_n] = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            pResource: p_res,
            Offset: 0,
            Size: u64::MAX,
        };
        pre_n += 1;
    }
    if budget_needs_copy_barrier {
        // SAFETY: borrowed COM pointer held in `ManuallyDrop`, live for `Barrier`.
        let p_res = unsafe { std::mem::transmute_copy(budget_buf) };
        pre[pre_n] = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            pResource: p_res,
            Offset: 0,
            Size: u64::MAX,
        };
        pre_n += 1;
    }
    // SAFETY: an open list; our root signature and pipeline; live buffers kept
    // in `COMMON` under Enhanced Barriers (`Offset = 0, Size = u64::MAX`).
    unsafe {
        if pre_n > 0 {
            list7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: pre_n as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: pre.as_ptr(),
                },
            }]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget_gpu);
        l.Dispatch(1, 1, 1);
        let post = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            pResource: std::mem::transmute_copy(dst),
            Offset: 0,
            Size: u64::MAX,
        };
        list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: &post,
            },
        }]);
    }
}
