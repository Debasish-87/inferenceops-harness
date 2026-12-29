#!/usr/bin/env bash
# Run inside the environment that has (or will have) vLLM.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info >= (3, 10), "need Python 3.10+"'
python -m pip install -e ".[test]"
nvidia-smi --query-gpu=name,driver_version --format=csv || echo "WARNING: no GPU visible"
vllm --version || echo "WARNING: vllm not installed (pip install vllm, then pin that version)"
python -m pytest -q
