#!/usr/bin/env bash
# Pre-configured launcher for VIctory Nvidia Linux (Series X 1440p + HW RT + auto
# multi-CCD guest affinity default). Passes all arguments through to
# scripts/play-linux.sh (e.g. --skip-intro, --new-game, --title-affinity 1ccd|2ccd|soft|off,
# --wayland, --performance, --help).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VICTORY_GAME_DIR="${VICTORY_GAME_DIR:-$HOME/Downloads/GTA6}"
export VICTORY_CONSOLE="${VICTORY_CONSOLE:-series-x}"
exec "$repo/scripts/play-linux.sh" "$@"
