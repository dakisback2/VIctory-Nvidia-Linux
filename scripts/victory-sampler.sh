#!/usr/bin/env bash
# Once a second, while the launcher <pid> lives, appends a row to <dir>/system.csv:
# the title's memory (the Wine process of victory.exe), the system's RAM and
# swap, the card's memory, load, clock and heat, and the CPUs' load.
# Started by play-linux.sh for every game run.
#
#   scripts/victory-sampler.sh <run dir> <launcher pid> <umu-run pid>
set -uo pipefail
dir="$1"
watch="$2"
root="${3:-}"
here="$(dirname "$0")"
out="$dir/system.csv"
live="$dir/live-sys.txt"
echo "t_s,victory_rss_mb,victory_swap_mb,mem_available_mb,swap_used_mb,commit_mb,vram_used_mb,gpu_util_pct,gpu_clock_mhz,gpu_temp_c,cpu_busy_pct,cpu_busiest_core_pct" > "$out"

cpu_temp_file=""
for h in /sys/class/hwmon/hwmon*; do
  [[ -r "$h/name" && -r "$h/temp1_input" ]] || continue
  case "$(cat "$h/name" 2>/dev/null)" in
    k10temp|zenpower|coretemp) cpu_temp_file="$h/temp1_input"; break ;;
  esac
done

declare -a prev_total=() prev_idle=()
cpu_whole=0
cpu_busiest=0
read_cpus() {
  # Per core (cpuN lines) and the whole (cpu): busy percentages since the last call.
  # Runs in the caller's shell so prev_total/prev_idle persist across iterations.
  local i=0 name user nice sys idle iow irq sirq steal rest total idle_all busiest=0 whole=0
  while read -r name user nice sys idle iow irq sirq steal rest; do
    [[ "$name" == cpu* ]] || break
    total=$((user + nice + sys + idle + iow + irq + sirq + steal))
    idle_all=$((idle + iow))
    if [[ -n "${prev_total[$i]:-}" ]]; then
      local dt=$((total - prev_total[i])) di=$((idle_all - prev_idle[i])) pct=0
      (( dt > 0 )) && pct=$(( (100 * (dt - di)) / dt ))
      if [[ "$name" == cpu ]]; then whole=$pct; elif (( pct > busiest )); then busiest=$pct; fi
    fi
    prev_total[$i]=$total
    prev_idle[$i]=$idle_all
    i=$((i + 1))
  done < /proc/stat
  cpu_whole=$whole
  cpu_busiest=$busiest
}

start=$(date +%s)
read_cpus
while kill -0 "$watch" 2>/dev/null; do
  sleep 1
  t=$(( $(date +%s) - start ))
  pid=""
  [[ -n "$root" ]] && pid=$("$here/victory-title-pid.sh" "$root" || true)
  rss=""; swap=""
  if [[ -n "$pid" && -r /proc/$pid/status ]]; then
    rss=$(awk '/^VmRSS:/ {printf "%.0f", $2/1024}' /proc/$pid/status)
    swap=$(awk '/^VmSwap:/ {printf "%.0f", $2/1024}' /proc/$pid/status)
  fi
  mem=$(awk '/^MemAvailable:/ {a=$2} /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} /^Committed_AS:/ {c=$2}
             END {printf "%.0f,%.0f,%.0f", a/1024, (st-sf)/1024, c/1024}' /proc/meminfo)
  IFS=',' read -r mem_avail sys_swap commit_mb <<< "$mem"
  gpu_raw=$(nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.gr,temperature.gpu,utilization.memory,power.draw,memory.total \
              --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  vram_used="" gpu_util="" gpu_clk="" gpu_temp="" gpu_mem_util="" gpu_power="" vram_total=""
  if [[ -n "$gpu_raw" ]]; then
    IFS=',' read -r vram_used gpu_util gpu_clk gpu_temp gpu_mem_util gpu_power vram_total <<< "$gpu_raw"
  fi
  gpu="$vram_used,$gpu_util,$gpu_clk,$gpu_temp"
  read_cpus
  cpus="$cpu_whole,$cpu_busiest"
  cpu_temp=""
  if [[ -n "$cpu_temp_file" && -r "$cpu_temp_file" ]]; then
    raw_mc=$(cat "$cpu_temp_file" 2>/dev/null || true)
    [[ "$raw_mc" =~ ^[0-9]+$ ]] && cpu_temp=$(awk -v t="$raw_mc" 'BEGIN {printf "%.1f", t/1000}')
  fi
  echo "$t,$rss,$swap,$mem,$gpu,$cpus" >> "$out"
  ts_ms=$(date +%s%3N 2>/dev/null || echo $(( $(date +%s) * 1000 )))
  printf 'ts_ms=%s\nrss_mb=%s\nproc_swap_mb=%s\nmem_avail_mb=%s\nsys_swap_mb=%s\ncommit_mb=%s\nvram_used_mb=%s\nvram_total_mb=%s\ngpu_util_pct=%s\ngpu_mem_util_pct=%s\ngpu_clock_mhz=%s\ngpu_temp_c=%s\ngpu_power_w=%s\ncpu_busy_pct=%s\ncpu_busiest_core_pct=%s\ncpu_temp_c=%s\n' \
    "$ts_ms" "$rss" "$swap" "$mem_avail" "$sys_swap" "$commit_mb" \
    "$vram_used" "$vram_total" "$gpu_util" "$gpu_mem_util" "$gpu_clk" "$gpu_temp" "$gpu_power" \
    "$cpu_whole" "$cpu_busiest" "$cpu_temp" > "$live.tmp" && mv -f "$live.tmp" "$live"
done
