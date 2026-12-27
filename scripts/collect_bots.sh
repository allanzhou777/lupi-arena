#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_BASE="${LUPI_SANDBOX_DIR:-/tmp}"

copied=0
for dir in "${SRC_BASE}"/lupi-eval-*; do
  [ -d "$dir/bots" ] || continue
  for bot_file in "$dir"/bots/*_bot.py; do
    [ -f "$bot_file" ] || continue
    base="$(basename "$bot_file")"
    cp "$bot_file" "${REPO_ROOT}/bots/${base}"
    echo "Copied ${base} from ${dir}"
    copied=$((copied + 1))
  done
done

echo "Total bot files collected: ${copied}"
