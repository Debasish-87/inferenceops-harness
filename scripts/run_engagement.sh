#!/usr/bin/env bash
# usage: scripts/run_engagement.sh configs/<client>/engagement.yaml [--stage baseline]
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <engagement.yaml> [--stage ...]"; exit 2; }
config="$(realpath "$1")"; shift
cd "$(dirname "$0")/.."
python -m ioh run --config "$config" "$@"
# record the exact environment of this successful run
{ echo "# $(date -u +%FT%TZ)"
  nvidia-smi 2>/dev/null | grep -o 'Driver Version: [0-9.]*.*CUDA Version: [0-9.]*' | sed 's/^/# /' || true
  python -m pip freeze 2>/dev/null || uv pip freeze; } > requirements.gpu.lock
