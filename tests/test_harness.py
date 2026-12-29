import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

from ioh import metrics, quality, recipes
from ioh.__main__ import run
from ioh.config import Engagement, load_config
from ioh.evidence import verify

ROOT = Path(__file__).resolve().parent.parent
MOCK = str(ROOT / "tests" / "mock_vllm.py")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_dict():
    d = yaml.safe_load((ROOT / "configs/example_client/engagement.yaml").read_text())
    for key in ("trace",):
        d["workload"][key] = str(ROOT / d["workload"][key])
    d["quality"]["eval_set"] = str(ROOT / d["quality"]["eval_set"])
    return d


def fast(tmp_path, **over):
    d = base_dict()
    d["serving"] = {"stack": "vllm", "endpoint": f"http://127.0.0.1:{free_port()}",
                    "command": [sys.executable, MOCK], "startup_timeout_s": 30}
    d["baseline"]["config"] = {"max_num_seqs": 2}
    d["workload"].update(concurrency_levels=[1, 16], num_requests=60, runs=2, warmup_requests=2,
                         rates_rps=[20, 60])
    d["optimization"] = {"recipes_allowed": ["queue_bottleneck"], "max_total_trials": 2,
                         "runs_per_trial": 2, "eval_rate_rps": 60,
                         "value_overrides": {"queue_bottleneck": {
                             "max_num_seqs": [32], "max_num_batched_tokens": [4096]}}}
    d["reliability"] = {"soak_duration_min": 0.03, "overload_requests": 20,
                        "oversized_prompt_tokens": 2000}
    d.update(over)
    path = tmp_path / "engagement.yaml"
    path.write_text(yaml.safe_dump(d))
    return path


def test_unknown_key_and_missing_slo_rejected():
    d = base_dict()
    d["typo"] = 1
    with pytest.raises(ValueError):
        Engagement.model_validate(d)
    d = base_dict()
    del d["slo"]
    with pytest.raises(ValueError):
        Engagement.model_validate(d)


def test_client_mode_needs_approval():
    d = base_dict()
    d["baseline"] = {"mode": "client", "endpoint": "http://x", "config": {"max_num_seqs": 1}}
    with pytest.raises(ValueError, match="approved"):
        Engagement.model_validate(d)


def test_goodput_needs_all_slos():
    slo = load_config(str(ROOT / "configs/example_client/engagement.yaml")).slo
    ok = {"ok": True, "output_tokens": 2, "ttft_ms": 1, "tpot_ms": 1, "e2el_ms": 2}
    s = metrics.summarize([ok, {**ok, "ttft_ms": 5000}, {"ok": False, "output_tokens": 0}], 1.0, slo)
    assert s["goodput_rps"] == 1 and s["throughput_rps"] == 2
    assert s["error_rate"] == pytest.approx(1 / 3)


def test_prometheus_and_percentile():
    text = 'vllm:num_preemptions_total{a="1"} 2\nvllm:num_preemptions_total{a="2"} 3\n'
    assert metrics.parse_prometheus(text)["vllm:num_preemptions_total"] == 5
    assert metrics.percentile([1, 2, 3, 4, 5], 50) == 3


@pytest.mark.parametrize("pad", [True, False])
def test_logprob_alignment_both_shapes(pad):
    lp = [{"6": {"logprob": -1.0, "rank": 1}}]
    assert quality.align([5, 6], ([None] + lp) if pad else lp) == [(-1.0, 6)]


def test_amdahl():
    assert recipes.amdahl(0.04, 2) == pytest.approx(1.0204, abs=1e-4)


def test_all_recipes_load():
    for f in recipes.RECIPE_DIR.glob("*.yaml"):
        recipes.load_recipe(f.stem)


def test_full_sprint_on_mock(tmp_path):
    path = fast(tmp_path)
    run(str(path), "all", str(tmp_path))
    root = tmp_path / "results/example_client/2026-12-sprint"
    trials = json.loads((root / "trials/results.json").read_text())["data"]
    assert trials["trials"][0]["status"] == "accepted", trials["trials"]
    assert trials["final_config"]["max_num_seqs"] == 32
    assert trials["trials"][1]["status"] == "rejected"      # no real effect
    rel = json.loads((root / "reliability/results.json").read_text())["data"]
    assert all(v["passed"] for v in rel["errors"].values()), rel["errors"]
    assert rel["cancel"]["passed"] and rel["recovery"]["passed"]
    for name in ("executive", "technical"):
        assert "## Limitations" in (root / f"reports/{name}.md").read_text()
    assert verify(str(root)) == []
    (root / "reports/executive.md").write_text("edited")
    assert verify(str(root)) == ["reports/executive.md: file hash mismatch"]


def test_slo_is_frozen(tmp_path):
    path = fast(tmp_path)
    run(str(path), "baseline", str(tmp_path))
    d = yaml.safe_load(path.read_text())
    d["slo"]["ttft_p95_ms"] = 9999
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(RuntimeError, match="SLO changed"):
        run(str(path), "report", str(tmp_path))


def test_client_mode_audit(tmp_path):
    port = free_port()
    server = subprocess.Popen([sys.executable, MOCK, "Qwen/Qwen2.5-7B-Instruct",
                               "--host", "127.0.0.1", "--port", str(port)])
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/health")
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        path = fast(tmp_path, engagement_type="audit",
                    serving={"stack": "openai_compatible"},
                    baseline={"mode": "client", "endpoint": f"http://127.0.0.1:{port}",
                              "allow_load_on_client_endpoint": True,
                              "config": {"max_num_seqs": 64}, "reported": {"ttft_p95_ms": 900}})
        run(str(path), "all", str(tmp_path))
        text = (tmp_path / "results/example_client/2026-12-sprint/reports/technical.md").read_text()
        assert "Client-reported vs measured" in text
        assert "could not be reproduced" in text
        assert server.poll() is None      # harness never stops a client's server
    finally:
        server.terminate()
