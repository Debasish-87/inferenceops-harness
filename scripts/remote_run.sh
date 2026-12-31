#!/usr/bin/env bash
# Run a stage on a rented/remote GPU box and bring the results back.
# usage: scripts/remote_run.sh user@host configs/<client>/engagement.yaml <env> <stage>
# The box needs ssh, rsync, Python 3.10+ and vLLM. Client files are copied to it: get approval first.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 user@host <config> <env> <stage>"; exit 2; }
host="$1"; config="$2"; env_name="$3"; stage="$4"
dir="${IOH_REMOTE_DIR:-ioh-run}"
cd "$(dirname "$0")/.."
[ -f "$config" ] || { echo "config not found: $config (give it relative to the harness root)"; exit 2; }
# only this client's folder leaves your machine: never other clients' files
client_dir="$(dirname "$config")"
rsync -az --exclude .git --exclude results --exclude '*.egg-info' --exclude __pycache__ \
  --exclude .venv --exclude '.env' \
  --include '/configs/_template/***' --include '/configs/envs/***' \
  --include '/configs/example_client/***' --include "/$client_dir/***" --exclude '/configs/*' \
  ./ "$host:$dir/"
q() { printf '%q' "$1"; }
status=0
ssh "$host" "cd $(q "$dir") && python3 -m pip install -q -e . && \
  python3 -m ioh run --config $(q "$config") --env $(q "$env_name") --stage $(q "$stage") \
  --base-dir ." || status=$?
# results_dir from an environment profile may be absolute on the remote box
results="$(ssh "$host" "cd $(q "$dir") && python3 -c 'import sys; from ioh.core.config import load_config; print(load_config(sys.argv[1], sys.argv[2]).results_dir)' $(q "$config") $(q "$env_name")")"
case "$results" in /*) from="$results" ;; *) from="$dir/$results" ;; esac
mkdir -p results && rsync -az "$host:$from/" results/
exit $status
