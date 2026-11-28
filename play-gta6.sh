#!/usr/bin/env bash
# Pre-configured launcher for VIctory Nvidia Linux.
# Passes all arguments through to scripts/play-linux.sh (e.g. --skip-intro, --new-game, --help).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VICTORY_GAME_DIR="${VICTORY_GAME_DIR:-$HOME/Downloads/GTA6}"
export VICTORY_CONSOLE="${VICTORY_CONSOLE:-series-x}"
export VICTORY_DISPLAY_MODE="${VICTORY_DISPLAY_MODE:-2560x1440}"
exec "$repo/scripts/play-linux.sh" "$@"
