import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from test_harness import fast

from ioh import recipes
from ioh.trials import recipes as trial_recipes
from ioh.__main__ import run
from ioh.adapters import Endpoint, VllmServer
from ioh.config import Serving


def test_model_swap_reverts_to_base_model(tmp_path):
    s = VllmServer(Serving(), "base", tmp_path)
    assert s.command({"model": "int8"})[2] == "int8"
    assert s.command({"dtype": "float16"})[2] == "base" and s.model == "base"


def test_dead_engine_is_unhealthy():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(503 if self.path == "/health" else 200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    assert not Endpoint(url, "m").healthy()
    srv.shutdown()
    srv.server_close()
    assert not Endpoint(url, "m").healthy()


def test_changed_baseline_is_refused(tmp_path):
    path = fast(tmp_path)
    run(str(path), "baseline", str(tmp_path))
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 8}
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(RuntimeError, match="Baseline inputs changed"):
        run(str(path), "baseline", str(tmp_path))


def test_weight_change_detected():
    assert recipes.changes_weights({}, {"quantization": "awq"})
    assert not recipes.changes_weights({"max_num_seqs": 1}, {"max_num_seqs": 2})


def data(tmp_path, rel):
    return json.loads((tmp_path / "results/example_client/2026-12-sprint" / rel).read_text())["data"]


def tiny(tmp_path, **over):
    path = fast(tmp_path, **over)
    d = yaml.safe_load(path.read_text())
    d["workload"].update(concurrency_levels=[2], num_requests=10, runs=1, rates_rps=[10])
    path.write_text(yaml.safe_dump(d))
    return path


def test_chat_workload_completes(tmp_path):
    run(str(tiny(tmp_path)), "baseline", str(tmp_path))   # example trace uses "messages"
    assert data(tmp_path, "baseline/summary.json")["sweep"][0]["completed"] == 10


def test_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_API_KEY", "s3cret")
    path = tiny(tmp_path)
    with pytest.raises(RuntimeError):
        run(str(path), "baseline", str(tmp_path))
    d = yaml.safe_load(path.read_text())
    d["serving"]["api_key_env"] = "IOH_TEST_KEY"
    d["engagement_id"] = "with-key"
    path.write_text(yaml.safe_dump(d))
    monkeypatch.setenv("IOH_TEST_KEY", "s3cret")
    run(str(path), "baseline", str(tmp_path))
    summary = tmp_path / "results/example_client/with-key/baseline/summary.json"
    assert json.loads(summary.read_text())["data"]["sweep"][0]["completed"] == 10


def test_all_failed_baseline_is_not_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_FAIL_ALL", "1")
    with pytest.raises(RuntimeError, match="every baseline request failed"):
        run(str(tiny(tmp_path)), "baseline", str(tmp_path))
    assert not (tmp_path / "results/example_client/2026-12-sprint/baseline/summary.json").exists()


def test_model_swap_waits_for_human(tmp_path):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 1}
    d["slo"]["ttft_p95_ms"] = 150
    d["workload"]["num_requests"] = 30
    d["optimization"] = {"recipes_allowed": ["quantization_int8"], "force_recipes": True,
                         "eval_rate_rps": 60, "runs_per_trial": 1, "value_overrides": {
                             "quantization_int8": {"model": ["Qwen/Qwen2.5-7B-Instruct-INT8"]}}}
    path.write_text(yaml.safe_dump(d))
    # the fake server only gets faster with more slots, so give the candidate that advantage
    recipe = recipes.load_recipe("quantization_int8")
    recipe.trials[0].with_flags = {"max_num_seqs": 32}
    original = trial_recipes.load_recipe
    trial_recipes.load_recipe = lambda name, *a: recipe if name == recipe.name else original(name, *a)
    try:
        run(str(path), "baseline", str(tmp_path))
        run(str(path), "trials", str(tmp_path))
    finally:
        trial_recipes.load_recipe = original
    result = data(tmp_path, "trials/results.json")
    assert result["trials"][0]["status"] == "pending_human_review", result["trials"]
    assert result["final_config"] == {"max_num_seqs": 1}
