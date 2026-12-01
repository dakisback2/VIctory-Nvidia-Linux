# Architecture

```
 user's files (outside repo)             VIctory Nvidia Linux (Proton + vkd3d-proton)
 ───────────────────────────             ────────────────────────────────────────────
 game assets ──────────────────────────► victory-pipeline + victory-game
                                         (victory-formats, victory-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 game executable ─► victory-loader ────► title code (native x86-64)
                    prepare, map, bind      │ imports
                                            ▼
                                         victory-hle ── host Win32/Wine (shared APIs)
                                            │ D3D12.X
                                            ▼
                                         victory-gpu ─► host D3D12 (vkd3d-proton -> NVIDIA Vulkan)
                                            │ shaders at pipeline creation
                                            ▼
                                         victory-shader ◄─► cache_dir
```

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time (`shaders` / `warm`) is only a warm-up.

## Crates

| Crate | Role |
|-------|------|
| `victory-core` | config, asset-policy guard, logging |
| `victory-pe` | read-only PE32+ and import-library analysis |
| `victory-loader` | prepare, map, bind and start the title image (`crash`, `tls`, `console_insn`) |
| `victory-hle` | console API implementations (`xmem`, `dstorage`, `d3d12x`, `xboxbvh`, `files`, `lifecycle`, etc.) |
| `victory-gpu` | D3D12.X objects, command lists, GPU memory sync, hardware DXR 1.1 RT (`hwrt`), and typed config (`config`) |
| `victory-shader` | Xbox RDNA2 (`gfx10`) shader containers → host DXIL (SM 6.6 + DXR 1.1 `RayQuery` + software BVH fallback) |
| `victory-formats` | GPU texture layouts (sizes, tiling, detiling), BCPack, audio codecs |
| `victory-pipeline` | converter trait, content-addressed cache |
| `victory-game` | title-specific formats, build identities, hooks |
| `apps/victory` | command-line front end (`run`, `shaders`, `warm`, `translate`) |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | stand-in "title" (our own code) for loader tests |

Everything except `victory-game` is platform-level and can be tested with
any Xbox Series title.

## Key Submodule Layouts

Large subsystems in `victory-shader` and `victory-gpu` are organized into focused submodules:

- **`victory-shader::emit::lower/`**: `mod.rs` (orchestrator & state), `valu.rs` (VALU ops), `sop.rs` (scalar ops), `mem.rs` (buffer/image/LDS/raw memory), `wave.rs` (wave32/wave64 cross-lane ops), `io_ops.rs` (export/interpolation/sampling), alongside `intersect.rs` (software BVH ray-node intersection) and `wave32.rs`.
- **`victory-shader::emit::rayquery/`**: `mod.rs`, `detect.rs` (BVH loop detection), `callback.rs` (inline ray-query callback), `attrs.rs` (Near+Far hit attributes), `emit.rs` (DXIL `RayQuery` emission).
- **`victory-gpu::config`**: centralized `OnceLock<GpuConfig>` holding promoted NVIDIA/Linux defaults and `VICTORY_*` overrides.
- **`victory-gpu::host/`**: `mod.rs` (device/queue/residency/trail), `util.rs` (list scratch/shader compile/DRED), `relay.rs` (async flights & relay copy-back), `submit.rs` (execution & settle), `list.rs` (`HostList` recording), `batch.rs` (refresh batching & mapped memory I/O), `present.rs` (swap chain & presenter), plus `aside.rs`, `awake.rs`, `card_steps.rs`, `frames_csv.rs`, `place.rs`, `send.rs`.
- **`victory-gpu::descriptor::host/`**: `mod.rs` (slots/spans/flips/texture queue), `heap.rs` (`HostHeap` allocation & dynamic slots), `sync.rs` (mirroring & TLAS refresh), `views.rs` (SRV/UAV/CBV creation & raw twins).
- **`victory-gpu::hwrt/`**: `mod.rs`, `types.rs`, `build.rs` (DXR 1.1 BLAS/TLAS build & GPU refit), `api.rs` (`unsafe` FFI entry points called by `victory-hle::modules::xboxbvh`).
- **`victory-gpu::draw/`**: `mod.rs`, `bind.rs` (roots & heaps), `textures.rs` (texture/bake sync), `dispatch.rs` (draw/dispatch & indirect clamping), `helpers.rs`.
- **`victory-gpu::resource/`**, **`victory-gpu::shadow/`**, **`victory-gpu::watch/`**, **`victory-gpu::views`**: host texture/buffer tracking, shadow buffer coherence, page write-watch guards, and multi-view section tracking.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `victory-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like
   the executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL we implement (e.g. `xgameruntime.dll`)
returns a pseudo handle; `GetProcAddress` on it finds our functions.
`LoadLibrary*` of a title DLL returns its mapped image, mapping it first if
nothing imports it. By name, as by import, a title gets only host DLLs
`HostPolicy` passes through, and `GetProcAddress` on one returns our
override where import binding would.
`QueryApiImpl` hands out our runtime objects by provider and interface id
(`victory-hle::modules::xgameruntime` lists the areas); online areas answer
as an offline console. Game saves are files under `VICTORY_DATA_DIR`.

Title storage is a drive on the console, and titles build paths on that.
`victory-hle::modules::files` binds every path-taking title import
(kernel32 and the C/C++ runtime) and rewrites paths on a virtual drive to
the host folder behind it; persistent local storage is one such drive over
a folder under `VICTORY_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0; mapped as a DLL it gets
another slot, so the loader redirects those loads (`victory-loader::tls`).
`victory run --execute` installs a crash reporter that names faults as
`module+rva` and unwinds the faulting thread's stack
(`victory-loader::crash`), and handles console-only CPU instructions such as
Intel/Xbox monitor/wait (`victory-loader::console_insn`).

## Shaders

`victory_shader::ir::build` turns a native RDNA2 (`gfx10`) program into SSA,
one instruction per machine instruction. `victory_shader::structure` then
removes `EXEC`: lane masks become per-lane booleans, wave-wide mask tests
become per-lane branches, and vector instructions keep a guard only where
a lane can reach them with its `EXEC` bit clear. `victory_shader::resource`
traces each descriptor and scalar memory address to the root parameter it
comes from (table, heap, root descriptor or constant). A descriptor a
waterfall loop reads from the first lane (`v_readfirstlane_b32`) is traced
to the per-lane load or choice that gives each lane its own and accessed
with a non-uniform heap index in one pass. `victory translate` runs every
shader it finds (containers, SGD5 files) through these passes and lists what
they cannot handle yet.
