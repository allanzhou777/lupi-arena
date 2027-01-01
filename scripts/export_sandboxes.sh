#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <model_slug> [<model_slug> ...]" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_BASE="${LUPI_SANDBOX_DIR:-/tmp}"

for model in "$@"; do
  target="${OUT_BASE}/lupi-eval-${model}"
  rm -rf "$target"
  mkdir -p "$target"
  git -C "$REPO_ROOT" archive main | tar -x -C "$target"
  rm -f "${target}"/bots/*_bot.py "${target}/bots/reference_bots.py"
  rm -rf "${target}/docs" "${target}/results" "${target}/transcripts"
  echo "Exported clean isolated sandbox: $target"
done
