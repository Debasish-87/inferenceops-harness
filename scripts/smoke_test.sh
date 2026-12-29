#!/usr/bin/env bash
# Run on the GPU box first: starts the real vLLM with the FP16 baseline flags, sends 10 requests.
set -euo pipefail
cd "$(dirname "$0")/.."
# the harness has its own warmup; this only records whether vLLM's bench tool has one
vllm bench serve --help 2>/dev/null | grep -qi warmup \
  || echo "WARNING: 'vllm bench serve' shows no warmup flag; using the loadgen's manual warmup"
python - <<'PY'
from pathlib import Path
from ioh.config import load_config
from ioh.engine import Harness
from ioh.metrics import signals
from ioh.quality import evaluate

cfg = load_config("configs/example_client/engagement.yaml")
cfg.engagement_id = "smoke"
cfg.workload.num_requests, cfg.workload.warmup_requests = 10, 2
h = Harness(cfg, Path("."))
h.server.start(cfg.baseline.config.flags())
try:
    m, snaps = h.measure(h.server, "smoke", runs=1, concurrency=2, sample=True)
    print("completed", m["completed"], "ttft_p95_ms", m["ttft_p95_ms"], "tpot_p95_ms", m["tpot_p95_ms"])
    print("server signals", signals(snaps[0]) if snaps else "NONE - check /metrics")
    q = evaluate(h.server, h.items[:2])   # checks prompt_logprobs alignment on your vLLM version
    assert not q["skipped"], f"prompt_logprobs misaligned for {q['skipped']}"
    print("quality probe OK on", len(q["rows"]), "items")
    assert m["completed"] == 10, "some requests failed, see results/*/smoke/"
    print("SMOKE TEST PASSED")
finally:
    h.server.stop()
PY
