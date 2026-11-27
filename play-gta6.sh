#!/usr/bin/env bash
# Pre-configured launcher for victory-coolfox-linux pointing at /home/dak/Downloads/GTA6.
# Passes all arguments through to scripts/play-linux.sh (e.g. --skip-intro, --new-game, --help).
set -euo pipefail

export VICTORY_GAME_DIR="${VICTORY_GAME_DIR:-/home/dak/Downloads/GTA6}"
export VICTORY_CONSOLE="${VICTORY_CONSOLE:-series-x}"
export VICTORY_DISPLAY_MODE="${VICTORY_DISPLAY_MODE:-2560x1440}"
exec /home/dak/Games/victory-coolfox-linux/scripts/play-linux.sh "$@"
