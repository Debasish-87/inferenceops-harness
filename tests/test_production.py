import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from test_fixes import data, tiny
from test_harness import ROOT, base_dict

from ioh.__main__ import main, run
from ioh.adapters import VllmServer
from ioh.config import Engagement, Serving, load_config
from ioh.core.evidence import verify
from ioh.production import observe, synth
from ioh.recipes import changes_weights
from ioh.trials import recipes as trial_recipes


def test_extra_flags_and_json_values(tmp_path):
    d = base_dict()
    d["baseline"]["config"] = {"speculative_config": {"method": "ngram"},
                               "extra_flags": {"numa-bind": True}}
    flags = Engagement.model_validate(d).baseline.config.flags()
    cmd = VllmServer(Serving(), "m", tmp_path).command(flags)
    assert "--numa-bind" in cmd and json.loads(cmd[cmd.index("--speculative-config") + 1])
    for bad in ({"port": 1}, {"max-num-seqs": 1}):
        d["baseline"]["config"] = {"extra_flags": bad}
        with pytest.raises(ValueError):
            Engagement.model_validate(d)
    assert changes_weights({}, flags)                       # speculation needs a human


def test_preflight_rejects_unsupported_flag(tmp_path):
    server = VllmServer(Serving(), "m", tmp_path)
    server.supported_flags = lambda: {"max-num-seqs", "dtype"}
    server.preflight({"max_num_seqs": 1, "model": "x"})
    with pytest.raises(RuntimeError, match="swap_space"):
        server.preflight({"swap_space": 4})


def snapshot(n):
    """n requests: TTFT in (0.5, 1.0], prompts in (500, 1000], outputs in (100, 200]."""
    lines = [f'vllm:request_success_total{{finished_reason="stop"}} {n}',
             f"vllm:num_requests_running 4\nvllm:num_requests_waiting 3"]
    for name, low, high in (("time_to_first_token_seconds", 0.5, 1.0),
                            ("request_prompt_tokens", 500, 1000),
                            ("request_generation_tokens", 100, 200)):
        for le, count in ((low, 0), (high, n), ("+Inf", n)):
            lines.append(f'vllm:{name}_bucket{{engine="0",le="{le}"}} {count}')
    return "\n".join(lines) + "\n"


def test_readonly_observe_then_synth(tmp_path):
    methods, hits = [], []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def handle_one_request(self):
            super().handle_one_request()
            if getattr(self, "command", None):
                methods.append(self.command)

        def do_GET(self):
            hits.append(1)
            body = snapshot(100 * len(hits)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = yaml.safe_load((ROOT / "configs/_template/production_readonly.yaml").read_text())
    d["production"] = {"metrics_urls": [f"http://127.0.0.1:{srv.server_port}/metrics"],
                       "duration_min": 0.05, "interval_s": 1}
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(d))
    main(["observe", "--config", str(path), "--base-dir", str(tmp_path)])
    srv.shutdown()
    root = tmp_path / "results/CLIENT_NAME/YYYY-MM-observe"
    profile = json.loads((root / "observe/profile.json").read_text())["data"]
    assert set(methods) == {"GET"} and verify(str(root)) == []
    assert 0.5 < profile["latency"]["ttft_s_p95"] <= 1.0 and profile["mean_rps"] > 0
    assert "queue_bottleneck" in [x["recipe"] for x in profile["diagnosis"]]
    out = tmp_path / "w.jsonl"
    synth.synth(profile, str(out), 20, 4096)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(500 <= len(r["prompt"].split()) <= 1000 and 100 <= r["max_tokens"] <= 200 for r in rows)


def test_counter_reset_is_refused():
    slo = load_config(str(ROOT / "configs/example_client/engagement.yaml")).slo
    with pytest.raises(ValueError, match="restarted"):
        observe.analyse([(0, snapshot(50)), (10, snapshot(5))], slo)


def test_quantize_approve_retune_export_capacity(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 1}
    d["slo"]["ttft_p95_ms"] = 150
    d["workload"].update(num_requests=30, rates_rps=[5, 60])
    d["cost"]["target_rps"] = 20
    d["optimization"] = {"recipes_allowed": ["quantization_int8"], "force_recipes": True,
                         "eval_rate_rps": 60, "runs_per_trial": 1, "value_overrides": {
                             "quantization_int8": {"model": ["org/model-INT8"]}}}
    path.write_text(yaml.safe_dump(d))
    original = trial_recipes.load_recipe
    int8 = original("quantization_int8")
    int8.trials[0].with_flags = {"max_num_seqs": 32}       # the fake server's only speed lever
    monkeypatch.setattr(trial_recipes, "load_recipe",
                        lambda n, *a: int8 if n == int8.name else original(n, *a))
    args = ["--config", str(path), "--base-dir", str(tmp_path)]
    root = tmp_path / "results/example_client/2026-12-sprint"
    run(str(path), "baseline", str(tmp_path))
    run(str(path), "trials", str(tmp_path))
    trial = data(tmp_path, "trials/results.json")["trials"][0]
    assert trial["status"] == "pending_human_review", trial
    sheet = root / trial["evidence"] / "blind_ab.csv"
    if sheet.exists():                                      # unfilled sheet blocks approval
        with pytest.raises(SystemExit):
            main(["approve", *args, "--trial", trial["evidence"], "--by", "tester"])
        rows = list(csv.reader(sheet.open()))
        with sheet.open("w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r[:-1] + ["same"] for r in rows[1:]])
    main(["approve", *args, "--trial", trial["evidence"], "--by", "tester"])

    d["optimization"].update(recipes_allowed=["queue_bottleneck"],
                             value_overrides={"queue_bottleneck": {"max_num_seqs": [64],
                                                                   "max_num_batched_tokens": [4096]}})
    path.write_text(yaml.safe_dump(d))
    run(str(path), "trials", str(tmp_path))
    second = data(tmp_path, "trials/results.json")
    assert second["started_from"] == trial["evidence"]
    assert second["final_config"]["model"] == "org/model-INT8"

    main(["export", *args])
    assert "org/model-INT8" in (root / "export/serve.sh").read_text()
    assert "INT8" not in (root / "export/rollback.sh").read_text()
    main(["capacity", *args])
    cap = data(tmp_path, "capacity/results.json")["configs"]
    assert set(cap) == {"baseline", "final"}
    assert cap["final"]["max_slo_rps"] == 60 and cap["final"]["servers"] == 1
    main(["approve", *args, "--by", "tester", "--revoke"])
    main(["export", *args])
    assert "INT8" not in (root / "export/serve.sh").read_text()
    run(str(path), "report", str(tmp_path))
    assert "Capacity and cost" in (root / "reports/technical.md").read_text()
    assert verify(str(root)) == []


def test_trials_work_with_extra_flags_and_speculation_needs_review(tmp_path):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 1, "extra_flags": {"numa-bind": True}}
    d["optimization"] = {"recipes_allowed": [], "eval_rate_rps": 60, "runs_per_trial": 1}
    path.write_text(yaml.safe_dump(d))
    run(str(path), "baseline", str(tmp_path))
    run(str(path), "trials", str(tmp_path))
    assert data(tmp_path, "trials/results.json")["final_config"]["numa_bind"] is True
    value = trial_recipes.load_recipe("speculative_ngram").trials[0].values[0]
    assert changes_weights({}, {"speculative_config": value})
