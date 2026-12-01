# Ray tracing in VIctory Nvidia Linux

VIctory Nvidia Linux supports three ray-tracing / indirect-light modes:

1. **Hardware DXR 1.1 RT-core raytracing (`--hw-rt`, default on, `VICTORY_HW_RT=1`)**:
   Lifts all 64 console `image_bvh*_intersect_ray` shaders to native DXR 1.1
   `RayQuery`, intercepting `XboxBvhBuilder.dll` calls (`victory-hle::modules::xboxbvh`)
   to build and GPU-refit native D3D12 BLAS/TLAS acceleration structures on NVIDIA
   RT cores (`crates/victory-gpu/src/hwrt/`).
2. **Software BVH traversal (`--no-hw-rt --ray-tracing`, `VICTORY_HW_RT=0 VICTORY_BVH_BUILDER=1`)**:
   Runs the title's own 52 `XboxBvhBuilder.dll` compute shaders and emulates
   `image_bvh64_intersect_ray` / `image_bvh_intersect_ray` in DXIL (`bvh.rs`,
   `emit/intersect*.rs`, `memory.rs`).
3. **Ambient fallback (`--no-hw-rt`, `VICTORY_HW_RT=0 VICTORY_AMBIENT=1.2`)**:
   Replaces missing ray-traced diffuse probe bounce light with a fast
   screen-space radiance estimate (`crates/victory-gpu/src/ambient.rs`).

## What the title does

The title's indirect light (probes, bounce, reflections) and the shadows of its
lamps and sun are ray traced. Without them, anything the sun does not hit
directly is black: interiors, shadowed faces, and rooms lit only by lamps.

On the console, traversal is ordinary compute-shader code using a per-thread
stack in LDS, raw 40-bit addresses of title memory, console-native 64/128-byte
BVH nodes (static world structures shipped packed/"dehydrated" and unpacked on
the GPU; dynamic structures built/refit every frame by `XboxBvhBuilder.dll`),
and the hardware node-test instructions `image_bvh64_intersect_ray` and
`image_bvh_intersect_ray`.

## Mode 1: Hardware DXR 1.1 RT-core raytracing (`--hw-rt`, default)

- **Shader lifting (`crates/victory-shader/src/emit/rayquery/`)**:
  - `detect.rs`: detects both `bvh64` and `bvh32` traversal loops across all 64
    trace shaders.
  - `callback.rs` & `attrs.rs`: lowers alpha-test / procedural callbacks and
    Near+Far cross-query hit attributes.
  - `emit.rs`: emits DXIL 6.5+ `RayQuery` instructions (`TraceRayInline`,
    `Proceed`, `CommittedStatus`, `CandidateType`, etc.) with exact `wave64 -> wave32`
    shader-binning lowering (`emit/wave32.rs`, `emit/lower/wave.rs`).
- **Host acceleration structures (`crates/victory-gpu/src/hwrt/`, `crates/victory-hle/src/modules/xboxbvh.rs`)**:
  - Intercepts `XboxBvhBuilder.dll` prebuild, single/batched BLAS build,
    rehydration, copy, and TLAS update calls via `unsafe` FFI entry points in
    `hwrt::api`.
  - Builds and refits native D3D12 `RaytracingAccelerationStructure` resources
    and updates RTAS SRVs in-place (`HostHeap::refresh_tlas`).

## Mode 2: Software BVH traversal fallback (`--no-hw-rt --ray-tracing`)

Kept intact as a reference and fallback:

1. **Builder programs**: all 52 `XboxBvhBuilder.dll` compute shaders translate
   with spilled user-data tables, root UAVs, and byte/16-bit buffer accesses.
2. **Title memory by raw address (`crates/victory-gpu/src/memory.rs`)**: a
   64 KiB page directory maps raw 40-bit console addresses to host GPU arenas
   for loads, stores, and atomics.
3. **Ray/node test in DXIL (`crates/victory-shader/src/bvh.rs`, `emit/intersect*.rs`)**:
   4-wide box slab tests + sorting network and watertight ray/triangle
   intersection, validated bit-for-bit against the Rust reference in
   `intersect_tests`.
4. **Builder safety gate (`pipeline.rs`, `draw/`)**: builder stages only run
   once every created builder pipeline has a valid host pipeline.

| Variable | Effect |
|---|---|
| `VICTORY_HW_RT` | `1` (default): DXR 1.1 RT-core raytracing; `0`: disable HW RT |
| `VICTORY_BVH_BUILDER=1` | Run the title's software BVH builder stages (when HW RT is off) |
| `VICTORY_BVH_FENCES=0` | Disable fences around builder buffer atomics |
| `VICTORY_BVH_SIZES_WAIT=1` | Wait on submissions that query compacted BVH sizes |
| `VICTORY_BVH_BOUNDS=0` | Disable bounds clamping on builder copies |
| `VICTORY_BVH_TRACE=1` | Log BVH size queries and copies (`--diag`) |
| `VICTORY_BVH_QUARANTINE=1` | Keep builder stores out of title memory |
| `VICTORY_MEMORY_CARD_MB` | Cap on raw title-memory arena VRAM (default `4096`) |
| `VICTORY_MEMORY_DUMP=<dir>` | Dump raw-memory arenas when a `go` file appears (`--diag`) |

## Mode 3: Ambient stand-in (`crates/victory-gpu/src/ambient.rs`)

When neither HW RT nor the software BVH builder is active, every ray misses and
`CS_ScreenProbes_TemporalResolve_*` leaves indoors black. `VICTORY_AMBIENT=<share>`
estimates bounce light from the previous frame's `CS_CacheScreenSpaceRadiance`
buffer, weighted across a 64x36 grid with depth/normal bilateral sampling and
crease shading (`VICTORY_AMBIENT_SHADE`, `VICTORY_AMBIENT_AIR`, or
`VICTORY_AMBIENT=constant:<level>`). Automatically disabled when HW RT or the
BVH builder is active.

## Where to look

- `crates/victory-shader/src/emit/rayquery/`: DXR 1.1 `RayQuery` lifting (`mod`, `detect`, `callback`, `attrs`, `emit`, `tests`).
- `crates/victory-gpu/src/hwrt/`: host DXR 1.1 BLAS/TLAS builder & refit (`mod`, `types`, `build`, `api`, `tests`).
- `crates/victory-hle/src/modules/xboxbvh.rs`: HLE interception of `XboxBvhBuilder.dll`.
- `crates/victory-shader/src/bvh.rs` & `crates/victory-shader/src/emit/intersect*.rs`: software ray/node reference and DXIL lowering.
- `crates/victory-shader/src/emit/lower/`: instruction lowering (`mem.rs` for raw memory, `wave.rs` for wave32/64).
- `crates/victory-gpu/src/memory.rs` & `crates/victory-gpu/src/ambient.rs`: raw-address memory arenas and ambient stand-in.
