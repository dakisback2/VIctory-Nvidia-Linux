#!/usr/bin/env bash
# Linux launcher: runs the Windows build under Proton-GE through umu-launcher
# (Series X, 1440p, hardware DXR 1.1 RT by default; GPU defaults live in Rust).
#
#   VICTORY_GAME_DIR=~/Games/MyDump scripts/play-linux.sh [options]
#   scripts/play-linux.sh [--diag] shaders <the shader archives>   # translate every shader ahead of time
#   scripts/play-linux.sh [--diag] warm --used                     # make pipelines earlier runs drew with
#   scripts/play-linux.sh [--diag] exe <args...>                   # any other victory.exe command
#
# Options for a game run:
#   --console <series-x|series-s>  console profile (default: series-x; env: VICTORY_CONSOLE)
#   --series-x      shorthand for --console series-x
#   --series-s      shorthand for --console series-s
#   --diag          the diagnostics build (scripts/build-linux.sh --diag)
#   --ray-tracing   enable the title's software BVH builder (VICTORY_BVH_BUILDER=1)
#   --hw-rt         hardware DXR 1.1 RT-core raytracing (default)
#   --no-hw-rt      disable hardware RT-core raytracing (VICTORY_HW_RT=0; enables ambient fallback)
#   --bench <route> a scripted run: keys from scripts/bench/<route>.keys, stopped when it ends
#   --skip-intro    press through the boot screens and logos (Enter/A at 12-50 s)
#   --proton-log    Wine's own log into the run folder (large)
#   --new-game      start at the opening scene: backs up saves, copies new-game template if present
#   --texture-waits wait longer for textures in the first frames and the first cutscene
#                   (VICTORY_EARLY_TEXTURES_MS=40, VICTORY_BAKE_TEXTURES_MS=10000)
#   --stock-wineserver  Proton-GE Latest as it is, even where the view-tree copy is installed
#   --overlay [mode]    built-in VIctory D3D12 performance overlay (default: full; modes: full|compact|minimal|fps|hidden|off)
#   --no-overlay        disable built-in VIctory performance overlay (VICTORY_OVERLAY=0)
#   --mangohud          enable MangoHud overlay and frame log (off by default)
#   --title-affinity <m> Pin ONLY guest title threads to an L3-local CCD mask in-process
#                       (keeps all host threads open for VIctory's Rust worker pools; preferred
#                       over --cpu-topology on multi-CCD CPUs). Default: auto (1ccd on multi-CCD
#                       CPUs with >=8 threads/CCD, else unset). Modes: auto|off|all|soft|host|
#                       1ccd|2ccd|1ccd-nosmt|2ccd-nosmt|mask:0x<hex> (env: VICTORY_TITLE_AFFINITY)
#   --cpu-topology <m>  Pin full Wine process CPU topology for the game run only (shader/pipeline
#                       prebuilds always use all host threads). Modes: all (default), 1ccd, 2ccd,
#                       1ccd-nosmt, 2ccd-nosmt, or raw N:c0,c1,... (env: VICTORY_CPU_TOPOLOGY)
#                       Note: restricts VIctory's Rust worker pools too; prefer --title-affinity.
#   --wayland           opt-in native Wayland Wine driver (PROTON_ENABLE_WAYLAND=1)
#   --performance       opt-in CachyOS game-performance power profile while running
#                       (VICTORY_GAME_PERFORMANCE=1; no LD_PRELOAD)
#
# Every game run leaves a folder in ~/.local/share/victory/runs/ (VICTORY_RUNS_DIR):
# run.json, victory.log, frames.csv, system.csv, marks.csv, marks/ (mangohud.csv with --mangohud).
# scripts/victory-report.py summarises one; scripts/victory-mark.sh marks a moment.
# Ctrl-C stops the title cleanly (SIGTERM, never SIGKILL: killing it with its
# mappings live can wedge the NVIDIA driver until a reboot).
#
# Every VICTORY_* default in victory-gpu/src/config.rs can be overridden from the environment.
# Runner & tuning settings (overridable):
#   PROTONPATH                   Proton build to use (default: view-tree copy, else Proton-GE Latest)
#   WINEPREFIX                   prefix for VIctory alone (default: ~/.local/share/victory/prefix)
#   VICTORY_EXE                  victory.exe to run (default: the cross-built build)
#   PROTON_USE_NTSYNC            1 when /dev/ntsync is accessible (override with PROTON_NO_NTSYNC=1)
#   PROTON_ENABLE_WAYLAND        1 for native winewayland.drv (default: XWayland)
#   VICTORY_TITLE_AFFINITY       guest-only CCD affinity (default: auto -> 1ccd on multi-CCD CPUs;
#                                override: off|all|soft|host|1ccd|2ccd|1ccd-nosmt|2ccd-nosmt|mask:0x...)
#   VICTORY_CPU_TOPOLOGY         full-process Wine topology: all|1ccd|2ccd|1ccd-nosmt|2ccd-nosmt|N:c0,... (default: all)
#   VKD3D_CONFIG                 vkd3d-proton flags (default: no_descriptor_heap,no_upload_hvv)
#   VKD3D_DISABLE_EXTENSIONS     disabled Vulkan extensions (default: VK_NV_raw_access_chains)
#   VKD3D_SWAPCHAIN_PRESENT_MODE IMMEDIATE|MAILBOX|FIFO|FIFO_RELAXED|FIFO_LATEST_READY (optional)
#   VKD3D_SWAPCHAIN_IMAGES       swapchain image count override (optional)
#   VKD3D_SWAPCHAIN_LATENCY_FRAMES max queued present latency frames (optional)
#   VICTORY_LOG_SYNC / _ANSI     synchronous stderr / ANSI color overrides for victory-core logging
# The whole script is one block: bash reads it all before running any of it,
# so a change to this file during a run cannot break that run.
{
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="$repo/target/x86_64-pc-windows-msvc"

# Linux path -> path Wine sees (its Z: drive is the Linux root).
winpath() { local p; p="$(realpath -m -- "$1")"; printf 'Z:%s' "${p//\//\\}"; }
usage() { sed -n '2,8p' "$0" >&2; exit 2; }

# Resolve a portable WINE_CPU_TOPOLOGY / PROTON_CPU_TOPOLOGY string from sysfs L3 CCDs.
resolve_cpu_topology() {
  local mode="${1:-}"
  case "$mode" in
    ""|all|off) return 0 ;;
  esac
  if [[ "$mode" =~ ^[0-9]+:[0-9]+(,[0-9]+)*$ ]]; then
    printf '%s\n' "$mode"
    return 0
  fi
  python3 -I - "$mode" <<'PY'
import glob, os, sys

mode = sys.argv[1]
want_ccds = {"1ccd": 1, "2ccd": 2, "1ccd-nosmt": 1, "2ccd-nosmt": 2}.get(mode)
if want_ccds is None:
    sys.stderr.write(
        f"invalid --cpu-topology '{mode}' (expected all, 1ccd, 2ccd, 1ccd-nosmt, 2ccd-nosmt, or N:c0,c1,...)\n"
    )
    sys.exit(2)
nosmt = mode.endswith("-nosmt")

def parse_cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))

def parse_size_kb(text: str) -> int:
    s = text.strip().upper()
    if s.endswith("K"):
        return int(s[:-1])
    if s.endswith("M"):
        return int(s[:-1]) * 1024
    if s.endswith("G"):
        return int(s[:-1]) * 1024 * 1024
    return int(s) if s.isdigit() else 0

groups: dict[tuple[int, ...], tuple[int, list[int]]] = {}
for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cache/index3/shared_cpu_list"):
    try:
        cpus = parse_cpulist(open(path).read())
    except OSError:
        continue
    if not cpus:
        continue
    size_kb = 0
    size_path = os.path.join(os.path.dirname(path), "size")
    try:
        size_kb = parse_size_kb(open(size_path).read())
    except (OSError, ValueError):
        pass
    key = tuple(cpus)
    prev = groups.get(key)
    if prev is None or size_kb > prev[0]:
        groups[key] = (size_kb, cpus)

if not groups:
    # Fallback when L3 sysfs is absent (containers/VMs): all online CPUs as one group.
    try:
        online = parse_cpulist(open("/sys/devices/system/cpu/online").read())
    except OSError:
        online = list(range(os.cpu_count() or 1))
    ordered_ccds = [online]
else:
    # Prefer largest L3 CCD first (picks 3D V-Cache CCD on asymmetric X3D CPUs),
    # tie-breaking by lowest CPU ID (CCD 0 on uniform Threadripper/Ryzen).
    ordered_ccds = [cpus for _, cpus in sorted(groups.values(), key=lambda item: (-item[0], item[1][0]))]

selected: list[int] = []
for ccd in ordered_ccds[:want_ccds]:
    selected.extend(ccd)
selected = sorted(set(selected))

if nosmt:
    primary: list[int] = []
    seen_cores: set[tuple[int, ...]] = set()
    for cpu in selected:
        sib_path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        try:
            sibs = tuple(parse_cpulist(open(sib_path).read()))
        except OSError:
            sibs = (cpu,)
        if sibs not in seen_cores:
            seen_cores.add(sibs)
            primary.append(sibs[0])
    selected = sorted(primary)

if not selected:
    sys.stderr.write(f"failed to resolve CPU topology '{mode}' from sysfs\n")
    sys.exit(2)

print(f"{len(selected)}:{','.join(str(c) for c in selected)}")
PY
}

# Auto-select guest-only 1ccd L3 affinity on multi-CCD CPUs (>=2 L3 domains
# where the primary CCD has >=8 logical threads and fits in 64-bit group 0).
# Wave 2 A/B on Threadripper 9960X (4x 32 MiB CCDs): 1ccd beat unpinned 48T
# across every metric (med 30.4 vs 28.9 fps, p95 65.0 vs 69.7 ms, 1%L 11.7 vs
# 10.9 fps, cb 11.9 vs 13.0 ms) while leaving all 48T open for Rust workers.
auto_title_affinity() {
  [[ -n "${PROTON_CPU_TOPOLOGY:-}${WINE_CPU_TOPOLOGY:-}" ]] && return 0
  python3 -I <<'PY'
import glob, os

def parse_cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))

def parse_size_kb(text: str) -> int:
    s = text.strip().upper()
    if s.endswith("K"):
        return int(s[:-1])
    if s.endswith("M"):
        return int(s[:-1]) * 1024
    if s.endswith("G"):
        return int(s[:-1]) * 1024 * 1024
    return int(s) if s.isdigit() else 0

groups: dict[tuple[int, ...], tuple[int, list[int]]] = {}
for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cache/index3/shared_cpu_list"):
    try:
        cpus = parse_cpulist(open(path).read())
    except OSError:
        continue
    if not cpus:
        continue
    size_kb = 0
    try:
        size_kb = parse_size_kb(open(os.path.join(os.path.dirname(path), "size")).read())
    except (OSError, ValueError):
        pass
    key = tuple(cpus)
    prev = groups.get(key)
    if prev is None or size_kb > prev[0]:
        groups[key] = (size_kb, cpus)

if len(groups) < 2:
    raise SystemExit(0)

ordered = [cpus for _, cpus in sorted(groups.values(), key=lambda item: (-item[0], item[1][0]))]
best = ordered[0]
if len(best) < 8 or max(best) >= 64:
    raise SystemExit(0)

mask = 0
for c in best:
    mask |= 1 << c
print(f"mask:0x{mask:x}")
PY
}

# Resolve a portable guest-only VICTORY_TITLE_AFFINITY value (mask:0x<hex>, soft,
# or host) from sysfs L3 CCDs while keeping all host CPUs open to VIctory's
# background Rust worker pools.
resolve_title_affinity() {
  local mode="${1:-}"
  mode="${mode#"${mode%%[![:space:]]*}"}"
  mode="${mode%"${mode##*[![:space:]]}"}"
  local lower="${mode,,}"
  case "$lower" in
    ""|auto) auto_title_affinity; return 0 ;;
    all|off|none) return 0 ;;
    host|0) printf 'host\n'; return 0 ;;
    soft|free|unlock|1) printf 'soft\n'; return 0 ;;
  esac
  if [[ "$lower" =~ ^mask:(0x)?([0-9a-f]+)$ ]]; then
    printf 'mask:0x%s\n' "${BASH_REMATCH[2]}"
    return 0
  fi
  if [[ "$lower" =~ ^0x([0-9a-f]+)$ ]]; then
    printf 'mask:0x%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi
  case "$lower" in
    1ccd|2ccd|1ccd-nosmt|2ccd-nosmt) ;;
    *)
      echo "invalid --title-affinity '$mode' (expected auto, off|all, soft|free|unlock|1, host|0, 1ccd, 2ccd, 1ccd-nosmt, 2ccd-nosmt, or mask:[0x]<hex>)" >&2
      return 2 ;;
  esac
  local topo
  topo="$(resolve_cpu_topology "$lower")" || return 2
  python3 -I - "$mode" "$topo" <<'PY'
import sys

mode, topo = sys.argv[1], sys.argv[2]
cpus = [int(c) for c in topo.split(":", 1)[1].split(",") if c]
if not cpus or max(cpus) >= 64:
    sys.stderr.write(
        f"cannot encode --title-affinity '{mode}' ({topo}) as a 64-bit group-0 mask\n"
    )
    sys.exit(2)
mask = 0
for c in cpus:
    mask |= 1 << c
print(f"mask:0x{mask:x}")
PY
}

# Fingerprint ONLY the vkd3d-proton knobs that alter serialized pipeline library
# blobs or SPIR-V codegen so runtime-only A/B flags (e.g. no_staggered_submit,
# no_upload_hvv, VKD3D_SWAPCHAIN_*) never wipe warm host-pipelines.bin caches.
vkd3d_pipeline_key() {
  local raw_cfg=() raw_ext=() cfg_tokens=() ext_tokens=() tok
  IFS=',' read -r -a raw_cfg <<< "${VKD3D_CONFIG:-}"
  for tok in "${raw_cfg[@]+"${raw_cfg[@]}"}"; do
    case "$tok" in
      no_descriptor_heap|descriptor_heap_robustness|no_default_heap_robustness|\
      force_static_cbv|force_raw_va_cbv|force_bindless_texel_buffer|\
      no_invariant_position|force_dynamic_msaa|dxr12|pipeline_library_no_serialize_spirv)
        cfg_tokens+=("$tok") ;;
    esac
  done
  IFS=',' read -r -a raw_ext <<< "${VKD3D_DISABLE_EXTENSIONS:-}"
  for tok in "${raw_ext[@]+"${raw_ext[@]}"}"; do
    [[ -n "$tok" ]] && ext_tokens+=("$tok")
  done
  local cfg_norm="" ext_norm=""
  if (( ${#cfg_tokens[@]} )); then
    cfg_norm=$(printf '%s\n' "${cfg_tokens[@]}" | LC_ALL=C sort -u | paste -sd, -)
  fi
  if (( ${#ext_tokens[@]} )); then
    ext_norm=$(printf '%s\n' "${ext_tokens[@]}" | LC_ALL=C sort -u | paste -sd, -)
  fi
  printf 'config=%s|ext=%s|quirks=%s\n' "$cfg_norm" "$ext_norm" "${VKD3D_SHADER_QUIRKS:-}"
}

# Filter environment to switches that affect shader translation or warm PSOs so
# pure-runtime A/B knobs (e.g. VICTORY_LAZY_LAND, VICTORY_SEND_BAR, async queue
# flags, affinity, overlay/capture/timing) never trigger 6-min shader prebuilds.
prebuild_switches_key() {
  local vkd3d_key="${1:-}"
  env | grep -E '^VICTORY_' \
    | grep -vE '^VICTORY_(KEYS|FRAMES_CSV|RUNS_DIR|PREBUILD|SYS_TELEMETRY|OVERLAY(_[A-Z0-9_]+)?|LOG(_[A-Z0-9_]+)?|TITLE_AFFINITY|CPU_TOPOLOGY|GAME_PERFORMANCE|FPS|LAZY_LAND(_[A-Z0-9_]+)?|SEND_BAR(_[A-Z0-9_]+)?|ASYNC_UPLOAD|ASYNC_COMPARE|LAND_SKIP|RELAY|RELAY_COPY|LATE_WAIT(_[A-Z0-9_]+)?|WINDOWS_BAR_MB|CARD_WINDOWS_MB|CARD_STEPS|CARD_AWAKE|CARD_BUFFERS_MIN_KB|CARD_BUFFERS_MIN_MB|CARD_REHASH_RUNS|GPU_TIMING|CAPTURE(_[A-Z0-9_]+)?|TEXTURE_STAGE_MS|TEXTURE_NO_WAIT|THIN|THIN_THREADS|DISPLAY_MODE|UPLOAD_AHEAD|WIDE_BACK|SETTLE_PRESENT|SHOW_AFTER)=' \
    | LC_ALL=C sort || true
  printf 'VKD3D_PIPELINE_KEY=%s\n' "$vkd3d_key"
}

# Options that apply to every command, taken out first.
profile=release console="${VICTORY_CONSOLE:-series-x}" bench="" proton_log=0 mangohud=0 stock_wineserver=0 new_game=0 hw_rt="${VICTORY_HW_RT:-1}" title_affinity="${VICTORY_TITLE_AFFINITY:-}" cpu_topology="${VICTORY_CPU_TOPOLOGY:-}" wayland=0 game_perf="${VICTORY_GAME_PERFORMANCE:-0}" args=()
while (( $# )); do
  case "$1" in
    --console) shift; console="${1:?--console needs series-x or series-s}" ;;
    --series-x) console=series-x ;;
    --series-s) console=series-s ;;
    --diag) profile=diag ;;
    --ray-tracing) export VICTORY_BVH_BUILDER="${VICTORY_BVH_BUILDER:-1}" ;;
    --hw-rt) hw_rt=1 ;;
    --no-hw-rt) hw_rt=0 ;;
    --bench) shift; bench="${1:?--bench needs a route name}" ;;
    --proton-log) proton_log=1 ;;
    --new-game) new_game=1 ;;
    --texture-waits)
      export VICTORY_EARLY_TEXTURES_MS="${VICTORY_EARLY_TEXTURES_MS:-40}"
      export VICTORY_BAKE_TEXTURES_MS="${VICTORY_BAKE_TEXTURES_MS:-10000}" ;;
    --no-texture-waits) ;; # the default now
    --skip-intro) export VICTORY_KEYS="${VICTORY_KEYS-12:Enter,16:Enter,20:A,25:Enter,30:A,35:Enter,40:A,50:Enter}" ;;
    --stock-wineserver) stock_wineserver=1 ;;
    --view-tree) ;; # the default where the copy is installed
    --overlay)
      if (( $# > 1 )) && [[ "$2" =~ ^(full|compact|minimal|fps|hidden|off|0|1)$ ]]; then
        shift
        export VICTORY_OVERLAY="$1"
      else
        export VICTORY_OVERLAY="full"
      fi ;;
    --overlay-compact) export VICTORY_OVERLAY="compact" ;;
    --overlay-minimal) export VICTORY_OVERLAY="minimal" ;;
    --overlay-fps) export VICTORY_OVERLAY="fps" ;;
    --no-overlay) export VICTORY_OVERLAY="0" ;;
    --mangohud) mangohud=1 ;;
    --no-mangohud) mangohud=0 ;;
    --title-affinity) shift; title_affinity="${1:?--title-affinity needs auto|off|all|soft|host|1ccd|2ccd|1ccd-nosmt|2ccd-nosmt|mask:0x...}" ;;
    --cpu-topology) shift; cpu_topology="${1:?--cpu-topology needs all|1ccd|2ccd|1ccd-nosmt|2ccd-nosmt|N:c0,...}" ;;
    --wayland) wayland=1 ;;
    --performance) game_perf=1 ;;
    --no-performance) game_perf=0 ;;
    -h|--help) sed -n '2,/^# The whole script is one block/p' "$0" | sed '$d'; exit 0 ;;
    *) args+=("$1") ;;
  esac
  shift
done
set -- "${args[@]+"${args[@]}"}"

if [[ "$hw_rt" == 0 ]]; then
  export VICTORY_HW_RT=0
fi
if (( wayland )); then
  export PROTON_ENABLE_WAYLAND=1
fi

# Raise soft open-file limit (often 1024) toward hard limit (e.g. 1048576):
# GTA 6 (.rpf archives), wineserver, ntsync objects, and Vulkan fds need headroom.
nofile_hard=$(ulimit -Hn 2>/dev/null || echo 0)
if [[ "$nofile_hard" == "unlimited" ]]; then
  ulimit -Sn 524288 2>/dev/null || true
elif [[ "$nofile_hard" =~ ^[0-9]+$ ]] && (( nofile_hard > 1024 )); then
  nofile_target=$(( nofile_hard < 524288 ? nofile_hard : 524288 ))
  ulimit -Sn "$nofile_target" 2>/dev/null || true
fi

# Kernel ntsync (/dev/ntsync) avoids wineserver/futex contention on RAGE's
# mutex/event-heavy loops. GE-Proton11-14 enables WINENTSYNC=1 by default
# unless PROTON_NO_NTSYNC=1; setting PROTON_USE_NTSYNC=1 also covers other
# Proton builds while keeping PROTON_NO_NTSYNC=1 functional for A/B tests.
if [[ "${PROTON_NO_NTSYNC:-0}" != 1 ]]; then
  if [[ -r /dev/ntsync && -w /dev/ntsync ]]; then
    export PROTON_USE_NTSYNC="${PROTON_USE_NTSYNC:-1}"
  else
    echo "note: /dev/ntsync not accessible; Proton will fall back to fsync/esync" >&2
  fi
fi

command -v umu-run >/dev/null || { echo "umu-run not found (README: install the umu-launcher zipapp)" >&2; exit 2; }
# GE-Proton11-14 with GE PR #1016's wineserver where it is installed: the
# title maps memory views by the hundred thousand, and the stock wineserver
# looks each one up in a list. Over the same 305 s of the intro (runs
# 20261126-221648 against -223848) frames went from 7.7 to 22.2 a second on
# average, 2349 to 6801 drawn, and the card's idle time a frame from
# 67-200 ms to 9-28 ms. How the copy is built: VIEW-TREE-NOTES.txt in it.
view_tree="$HOME/.local/share/victory/proton/GE-Proton11-14-viewtree"
if [[ -z "${PROTONPATH:-}" ]] && (( ! stock_wineserver )) && [[ -x "$view_tree/files/bin/wineserver" ]]; then
  export PROTONPATH="$view_tree"
fi
export PROTONPATH="${PROTONPATH:-$HOME/.local/share/Steam/compatibilitytools.d/Proton-GE Latest}"
export WINEPREFIX="${WINEPREFIX:-$HOME/.local/share/victory/prefix}"
export GAMEID="${GAMEID:-umu-0}"
[[ -d "$PROTONPATH" ]] || { echo "No Proton at $PROTONPATH; set PROTONPATH" >&2; exit 2; }
mkdir -p "$WINEPREFIX"

# vkd3d-proton older than v3.1-83 (GE-Proton11-12 and before) converts DXIL
# with dxil-spirv's legacy structurizer, which turned ~6% of the title's
# pipelines into invalid SPIR-V that NVIDIA's compiler crashed on (the title
# died as it loaded). GE-Proton11-13 and later have the rewritten one.
d3d12core="$PROTONPATH/files/lib/wine/vkd3d-proton/x86_64-windows/d3d12core.dll"
if command -v strings >/dev/null && [[ -f "$d3d12core" ]]; then
  vkd3d_version=$(strings "$d3d12core" | grep -m1 -oE '^v[0-9]+\.[0-9]+(\.[0-9]+)?(-[0-9]+)?-g[0-9a-f]+' || true)
  if [[ "$vkd3d_version" =~ ^v([0-9]+)\.([0-9]+)(\.[0-9]+)?(-([0-9]+))? ]]; then
    major=${BASH_REMATCH[1]} minor=${BASH_REMATCH[2]} since=${BASH_REMATCH[5]:-0}
    if (( major < 3 || (major == 3 && minor < 1) || (major == 3 && minor == 1 && since < 83) )); then
      echo "warning: $PROTONPATH has vkd3d-proton $vkd3d_version, older than v3.1-83: its legacy" \
        "DXIL structurizer crashes NVIDIA's shader compiler on this title. Use GE-Proton11-13 or later." >&2
    fi
  fi
fi

exe="${VICTORY_EXE:-}"
if [[ -z "$exe" ]]; then
  for c in "$target/$profile/victory.exe" \
           "$repo/target/release/victory.exe"; do
    [[ -f "$c" ]] && { exe="$c"; break; }
  done
fi
[[ -n "$exe" && -f "$exe" ]] || {
  echo "No victory.exe for the $profile build. Build it: scripts/build-linux.sh$([[ $profile == diag ]] && echo ' --diag')" >&2
  exit 2
}

# Caches and data (saves, settings) live on the Linux side, not inside the
# prefix, so a fresh prefix keeps them.
cache="${VICTORY_CACHE_DIR:-$HOME/.cache/victory/cache-pareto}"
data="${VICTORY_DATA_DIR:-$HOME/.local/share/victory/data}"
mkdir -p "$cache" "$data"
export VICTORY_CACHE_DIR="$(winpath "$cache")"
export VICTORY_DATA_DIR="$(winpath "$data")"
if [[ -n "${VICTORY_CONFIG:-}" ]]; then export VICTORY_CONFIG="$(winpath "$VICTORY_CONFIG")"; fi
if [[ "${VICTORY_OVERLAY_DUMP:-}" == /* ]]; then export VICTORY_OVERLAY_DUMP="$(winpath "$VICTORY_OVERLAY_DUMP")"; fi

# Microsoft's DXC (dxcompiler.dll, dxil.dll) beside the exe: under Wine our
# shaders only compile with it (no 3D without). Copied in from
# VICTORY_DXC_DIR when missing, so a rebuild keeps working.
dxc_dir="${VICTORY_DXC_DIR:-$HOME/.local/share/victory/dxc}"
for dll in dxcompiler.dll dxil.dll; do
  [[ -f "$(dirname "$exe")/$dll" ]] || { [[ -f "$dxc_dir/$dll" ]] && cp -f "$dxc_dir/$dll" "$(dirname "$exe")/"; } || true
done
[[ -f "$(dirname "$exe")/dxcompiler.dll" ]] || echo "warning: no dxcompiler.dll beside $exe or in $dxc_dir;" \
  "get dxcompiler.dll and dxil.dll from Microsoft's DirectXShaderCompiler release (bin/x64)." >&2

# vkd3d-proton settings for NVIDIA under Proton (A/B verified on RTX 5080, driver 620.73.04):
# - no_descriptor_heap: VK_EXT_descriptor_heap on NVIDIA 620.x leaks ~10 MB/s of
#   internal driver VRAM (shrinking VK_EXT_memory_budget heapBudget even while
#   D3D12 CurrentUsage is flat), hitting 16 GB max VRAM within minutes.
# - no_upload_hvv: keep D3D12_HEAP_TYPE_UPLOAD (texture staging, list scratch,
#   send buffers) in host RAM instead of consuming Resizable BAR VRAM.
# - Do NOT add no_staggered_submit (triggered Xid 13 MMU fault on RTX 5080 620.73.04,
#   run 20261202-000739) and do NOT clear VK_NV_raw_access_chains (enabling it caused
#   Xid 13 SM Warp MMU fault -> compute hang -> 30 s watchdog crash, run 20261202-002430).
# - Keep VKD3D_SWAPCHAIN_* unset by default: VIctory's built-in 3-buffer ALLOW_TEARING
#   swapchain beat MAILBOX (-6.4%) and IMMEDIATE+LATENCY_FRAMES=1 (-25.6%).
# - Do NOT enable VICTORY_WINDOWS_BAR_MB=1024 / VICTORY_CARD_WINDOWS_MB=0 by default:
#   moving loose windows to CPU-mapped ReBAR GPU_UPLOAD caused 172 ranges/f PCIe
#   readback stalls (gpuB 51.5 ms, -49% FPS in run 20261202-015021).
# - Keep VICTORY_SEND_BAR=0 by default until send.rs BAR pooling + WC burst staging
#   lands (run 20261202-040034 cut gpuB -1.54 ms / cb -1.31 ms with 0 Xids, but BAR
#   alloc churn + scalar WC writes regressed submit/p99).
export VKD3D_CONFIG="${VKD3D_CONFIG-no_descriptor_heap,no_upload_hvv}"
export VKD3D_DISABLE_EXTENSIONS="${VKD3D_DISABLE_EXTENSIONS-VK_NV_raw_access_chains}"
export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$HOME/.cache/victory/vkd3d}"
mkdir -p "$VKD3D_SHADER_CACHE_PATH"
# NVIDIA's own shader disk cache holds 1 GB unless told otherwise: the
# title's pipelines filled it, the driver trimmed what warm had made, and
# the first 20-30 s of the world compiled 1,100-1,300 pipelines again with
# 700-800 draws a frame left out (runs 20261126-232301 and -232829). The
# same two settings as WASDeKeys' launcher; warm and shaders get them too.
export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-12884901888}"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="${__GL_SHADER_DISK_CACHE_SKIP_CLEANUP:-1}"

cd "$repo"   # victory.toml is looked for in the working directory

# The exe goes in as a Wine path: given a Linux path, Proton starts it through
# its umu.exe wrapper and its output never reaches this terminal. (umu warns
# it cannot find the file; Proton finds it.) Linux paths in the arguments
# work as they are, since the working directory is on Wine's Z: drive.
win_exe="$(winpath "$exe")"

case "${1:-}" in
  shaders|warm) exec umu-run "$win_exe" "$@" ;;
  exe) shift; exec umu-run "$win_exe" "$@" ;;
esac
(( $# == 0 )) || usage

game="${VICTORY_GAME_DIR:-}"
[[ -n "$game" && -f "$game/game_scarlett_master.exe" ]] || {
  echo "Set VICTORY_GAME_DIR to your own dump folder containing game_scarlett_master.exe." >&2
  exit 2
}

# Silence per-shader / per-PSO info spam (~85% of log lines, >11k/min) while
# keeping startup pipeline summaries, VRAM/FPS/ReBAR telemetry, GPU_PROFILE,
# and all WARN/ERROR diagnostics. Override freely via VICTORY_LOG / RUST_LOG.
[[ -n "${VICTORY_LOG:-}${RUST_LOG:-}" ]] || export VICTORY_LOG=warn,victory_gpu=info,victory_gpu::pipeline=warn,victory_gpu::pipeline::known=info,victory_gpu::pipeline::library=info,victory_gpu::pipeline::make=info

# A scripted run: the route's keys, and how long it lasts.
bench_secs=0
if [[ -n "$bench" ]]; then
  route="$repo/scripts/bench/$bench.keys"
  [[ -f "$route" ]] || { echo "No route $route" >&2; exit 2; }
  keys=$(grep -vE '^[[:space:]]*(#|$)' "$route" | grep -v '^duration=' | tr -d ' ' | paste -sd, -)
  bench_secs=$(sed -n 's/^duration=\([0-9]*\).*/\1/p' "$route" | head -1)
  [[ -n "$bench_secs" ]] || { echo "$route has no duration=<seconds> line" >&2; exit 2; }
  export VICTORY_KEYS="$keys"
fi

# The title holds 19-21 GB in the world on a 30 GB PC; with less than that
# free it swaps, whatever else is set. Other programs held 12 GB and 9 GB of
# swap at the start of the 2026-11-26 runs.
avail_gb=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo)
if (( avail_gb < 20 )); then
  echo "note: ${avail_gb} GB of RAM is free; the title wants about 20 GB in the world, so closing other programs first cuts its swapping and stutter." >&2
fi

# The title fills about 15 GB of a 16 GB card. A program holding GPU memory
# of its own makes the driver page the title's: a dictation model's 4.9 GB
# took the opening from 24 to 3 frames a second (runs 20261126-225925,
# -231332), the card busy all the time.
if command -v nvidia-smi >/dev/null; then
  others=$(timeout 10 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' '$3 >= 1024 {printf "  %s (pid %s): %d MB\n", $2, $1, $3}')
  if [[ -n "$others" ]]; then
    printf 'warning: other programs hold GPU memory the title needs; quit them for full speed:\n%s\n' "$others" >&2
  fi
fi

# The title's shaders translated, and the pipelines earlier runs drew made,
# before the first frame: once per build and set of VICTORY_* switches. On a
# cold cache a first run otherwise drew a black screen for minutes while
# they were made on demand. About 70 s for the whole set the first time
# (and after a translator change), a few seconds when they are cached.
# VICTORY_PREBUILD=0 skips it; the log is in the cache folder.
vkd3d_stamp="$cache/pipelines/vkd3d-config"
vkd3d_key="$(vkd3d_pipeline_key)"
vkd3d_prev="$(cat "$vkd3d_stamp" 2>/dev/null || true)"
if [[ "$vkd3d_prev" == "no_descriptor_heap,no_upload_hvv" && "$vkd3d_key" == "config=no_descriptor_heap|ext=VK_NV_raw_access_chains|quirks=" ]]; then
  # Migrate legacy stamp format in place without wiping the warm pipeline cache.
  mkdir -p "$cache/pipelines"
  printf '%s\n' "$vkd3d_key" > "$vkd3d_stamp"
elif [[ "$vkd3d_prev" != "$vkd3d_key" ]]; then
  # Pipeline library blobs and vkd3d shader caches depend on descriptor_heap
  # and SPIR-V codegen flags (e.g. VK_NV_raw_access_chains), not on pure
  # submission/upload/swapchain switches like no_staggered_submit or no_upload_hvv.
  rm -f "$cache/pipelines/host-pipelines.bin" "$VKD3D_SHADER_CACHE_PATH"/vkd3d-proton.* 2>/dev/null || true
  mkdir -p "$cache/pipelines"
  printf '%s\n' "$vkd3d_key" > "$vkd3d_stamp"
fi
if [[ "${VICTORY_PREBUILD:-1}" != 0 ]]; then
  switches="$(prebuild_switches_key "$vkd3d_key")"
  stamp="$(sha256sum "$exe" | cut -c1-16) $(printf '%s' "$switches" | sha256sum | cut -c1-16)"
  stamp_file="$cache/prebuilt"
  if [[ "$(cat "$stamp_file" 2>/dev/null)" != "$stamp" ]]; then
    log="$cache/prebuild.log"
    echo "New build or switches: translating the title's shaders first (about 70 s the first time; log: $log)..." >&2
    if env -u PROTON_CPU_TOPOLOGY -u WINE_CPU_TOPOLOGY umu-run "$win_exe" shaders "$(winpath "$game/shaders.rpf")" > "$log" 2>&1; then
      sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'shaders in the cache, .*translate' >&2 || true
      if [[ -s "$cache/pipelines/early-pipelines.txt" ]]; then
        echo "making the pipelines earlier runs drew..." >&2
        env -u PROTON_CPU_TOPOLOGY -u WINE_CPU_TOPOLOGY VICTORY_LOG=warn umu-run "$win_exe" warm --used >> "$log" 2>&1 || true
        sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -E ' made in ' | tail -1 >&2 || true
      fi
      printf '%s\n' "$stamp" > "$stamp_file"
    else
      echo "warning: translating the shaders failed (see $log); the run translates them as it goes" >&2
    fi
  fi
fi

# Apply optional full-process CPU topology pinning first, then guest-only CCD
# affinity (after shader/PSO prebuilds, which always benefit from all host
# threads). On multi-CCD CPUs (>=2 L3 domains, >=8 logical threads on primary
# CCD), guest-only 1ccd affinity auto-enables unless overridden via
# --title-affinity / VICTORY_TITLE_AFFINITY or a full-process CPU topology.
if [[ -n "$cpu_topology" ]]; then
  resolved_topo="$(resolve_cpu_topology "$cpu_topology")"
  if [[ -n "$resolved_topo" ]]; then
    export PROTON_CPU_TOPOLOGY="$resolved_topo"
    export WINE_CPU_TOPOLOGY="$resolved_topo"
    export VICTORY_CPU_TOPOLOGY="$cpu_topology"
    echo "cpu topology ($cpu_topology): $resolved_topo" >&2
  else
    unset PROTON_CPU_TOPOLOGY WINE_CPU_TOPOLOGY
  fi
fi
if [[ -n "$title_affinity" ]]; then
  resolved_affinity="$(resolve_title_affinity "$title_affinity")"
  if [[ -n "$resolved_affinity" ]]; then
    export VICTORY_TITLE_AFFINITY="$resolved_affinity"
    echo "title affinity ($title_affinity): $resolved_affinity" >&2
  else
    unset VICTORY_TITLE_AFFINITY
  fi
elif [[ -z "${PROTON_CPU_TOPOLOGY:-}${WINE_CPU_TOPOLOGY:-}" ]]; then
  resolved_affinity="$(auto_title_affinity)"
  if [[ -n "$resolved_affinity" ]]; then
    export VICTORY_TITLE_AFFINITY="$resolved_affinity"
    echo "title affinity (auto multi-CCD 1ccd): $resolved_affinity" >&2
  fi
fi

# --new-game: the title's story saves (SARC*) and player records (Player~*)
# moved aside, never deleted, so every run starts at the opening scene and
# runs can be compared frame for frame. Settings stay.
if (( new_game )); then
  backup="$HOME/.local/share/victory/save-backups/$(date +%Y%m%d-%H%M%S)"
  moved=0
  while IFS= read -r -d '' save; do
    rel="${save#"$data"/}"
    mkdir -p "$backup/$(dirname "$rel")"
    mv "$save" "$backup/$rel" && moved=$((moved + 1))
  done < <(find "$data" -mindepth 5 -maxdepth 5 -path '*/saves/*' \( -name 'SARC*' -o -name 'Player~*' \) -print0)
  (( moved )) && echo "new game: $moved saves moved to $backup" >&2 || echo "new game: no saves to move" >&2
  # A player record from just after the terms of service were accepted, so
  # a new game does not ask again.
  template="$HOME/.local/share/victory/save-templates/new-game"
  if [[ -d "$template" ]]; then
    cp -a "$template/." "$data/" && echo "new game: player record from $template" >&2
  fi
fi

# The run's folder.
runs="${VICTORY_RUNS_DIR:-$HOME/.local/share/victory/runs}"
run="$runs/$(date +%Y%m%d-%H%M%S)${bench:+-bench-$bench}"
mkdir -p "$run/marks"
ln -sfn "$run" "$runs/latest"
: > "$run/marks.csv"
export VICTORY_FRAMES_CSV="$(winpath "$run/frames.csv")"
export VICTORY_SYS_TELEMETRY="$(winpath "$run/live-sys.txt")"
if (( proton_log )); then export PROTON_LOG=1 PROTON_LOG_DIR="$run"; fi
if (( mangohud )) && command -v mangohud >/dev/null; then
  export MANGOHUD=1
  export MANGOHUD_CONFIG="${MANGOHUD_CONFIG:-fps,frametime,frame_timing=1,gpu_stats,gpu_temp,gpu_core_clock,vram,cpu_stats,cpu_temp,ram,font_size=20,position=top-left,output_folder=$run,autostart_log=1,log_interval=0,toggle_hud=Shift_L+F12,toggle_logging=Shift_L+F2}"
fi
# (No gamemoderun: its preload cannot load inside umu's Steam Runtime
# container and only adds errors there. Opt-in --performance uses CachyOS's
# D-Bus game-performance wrapper, which has no LD_PRELOAD.)
launch_cmd=(umu-run "$win_exe" run "$(winpath "$game/game_scarlett_master.exe")" --console "$console" --execute)
if [[ "$game_perf" == 1 ]]; then
  export VICTORY_GAME_PERFORMANCE=1
  if command -v game-performance >/dev/null && command -v powerprofilesctl >/dev/null \
    && powerprofilesctl list 2>/dev/null | grep -q 'performance:'; then
    launch_cmd=(game-performance "${launch_cmd[@]}")
  else
    echo "note: --performance requested, but powerprofilesctl performance profile is unavailable" >&2
  fi
fi

started=$(date +%s)
python3 -I "$repo/scripts/victory-report.py" --write-run-json "$run" --start \
  --profile "$profile" --exe "$exe" --repo "$repo" ${bench:+--bench "$bench"} || true
# The run's end is written even if this script is killed outright (a
# terminal closed under it kills its group, traps or not): a watcher in a
# session of its own writes it, exit code -1, when this script is gone
# without having written it.
setsid bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 2; done
  grep -q "\"exit_code\"" "$2/run.json" 2>/dev/null ||
    python3 -I "$3" --write-run-json "$2" --end --exit-code -1 --seconds $(( $(date +%s) - $4 ))' \
  finisher $$ "$run" "$repo/scripts/victory-report.py" "$started" </dev/null >/dev/null 2>&1 &
# Not one of this script's jobs: the wait at the end must not wait for it
# (it waits for this script, and the two waited for each other until the
# terminal was closed, runs 20261126-233924 and -235120).
disown $!

# The title in a process group of its own, so that Ctrl-C here reaches this
# script only, which then asks the title to end.
echo "run folder: $run"
setsid "${launch_cmd[@]}" \
  > >(python3 -I -u -c 'import re, signal, sys, time
# Runs until the title closes its output: Ctrl-C and a closed terminal are
# for the script above, which stops the title.
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGHUP, signal.SIG_IGN)
colour = re.compile(r"\x1b\[[0-9;]*m")
screen = True
last_sec = -1
stamp = ""
with open(sys.argv[1], "a", buffering=1, errors="replace") as log:
    for line in sys.stdin:
        if screen:
            try:
                sys.stdout.write(line)
            except OSError:
                screen = False  # the terminal is gone: the log goes on
        sec = int(time.time())
        if sec != last_sec:
            last_sec = sec
            stamp = time.strftime("%H:%M:%S ", time.localtime(sec))
        clean = colour.sub("", line) if "\x1b" in line else line
        log.write(stamp + clean)' "$run/victory.log") 2>&1 &
title=$!
"$repo/scripts/victory-sampler.sh" "$run" $$ "$title" &
sampler=$!

stopping=0
stop() {
  (( stopping )) && return
  stopping=1
  # Ctrl-C again while the title ends changes nothing: this script waits
  # for it and writes the run's end.
  trap '' INT
  echo "stopping the title (SIGTERM)..." >&2 || true
  # The title's Wine process first (found below umu-run, never by a name
  # match across the system), then umu's own group; never SIGKILL.
  local wine
  wine=$("$repo/scripts/victory-title-pid.sh" "$title") && kill -TERM "$wine" 2>/dev/null || true
  kill -TERM -- -"$title" 2>/dev/null || true
}
# A closed terminal (SIGHUP) stops the title as Ctrl-C does, and the run's
# end is still written: output goes nowhere from then on (a write to the
# closed terminal would end this script under set -e before the end).
trap stop INT TERM
trap 'exec >/dev/null 2>&1; stop' HUP
if (( bench_secs > 0 )); then
  ( sleep "$bench_secs"; kill -TERM $$ 2>/dev/null ) &
  timer=$!
fi

code=0
while kill -0 "$title" 2>/dev/null; do
  wait "$title" && code=0 || code=$?
done
trap - INT TERM HUP
[[ -n "${timer:-}" ]] && kill "$timer" 2>/dev/null || true
kill "$sampler" 2>/dev/null || true
wait "$sampler" ${timer:+"$timer"} 2>/dev/null || true

# MangoHud names its files after the program; give them fixed names.
for f in "$run"/*_summary.csv; do [[ -e "$f" ]] && mv -f "$f" "$run/mangohud-summary.csv"; done
for f in "$run"/*.csv; do
  case "$(basename "$f")" in frames.csv|system.csv|marks.csv|mangohud*.csv) ;; *) mv -f "$f" "$run/mangohud.csv" ;; esac
done
python3 -I "$repo/scripts/victory-report.py" --write-run-json "$run" --end --exit-code "$code" \
  --seconds $(( $(date +%s) - started )) || true
echo "run finished (exit $code, $(( $(date +%s) - started )) s): $run" || true
echo "summary: scripts/victory-report.py $run" || true
exit "$code"
}
