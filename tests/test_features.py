import json
import subprocess
import sys
import time

import pytest
import yaml
from test_fixes import data, tiny
from test_harness import ROOT, base_dict, fast, free_port, MOCK

from ioh import metrics, quality
from ioh.__main__ import main, run
from ioh.adapters import Endpoint, Pacer
from ioh.adapters.vllm import check_dtype
from ioh.config import Engagement, load_config
from ioh.core import timebox
from ioh.core.evidence import verify
from ioh.load import run_load
from ioh.trials import decision


def test_config_unknown_flag_and_dtype_rejected():
    for bad in ({"typo_flag": 1}, {"dtype": "int8"}):
        d = base_dict()
        d["baseline"]["config"].update(bad)
        with pytest.raises(ValueError):
            Engagement.model_validate(d)


def test_templates_validate():
    templates = sorted((ROOT / "configs/_template").glob("*.yaml"))
    assert [p.stem for p in templates] == ["audit", "production_readonly", "retainer", "sprint"]
    for p in templates:
        load_config(str(p))


def test_t4_refuses_bf16_and_auto():
    for flags in ({}, {"dtype": "auto"}, {"dtype": "bfloat16"}):
        with pytest.raises(RuntimeError, match="float16"):
            check_dtype(flags, ["Tesla T4", "Tesla T4"])
    check_dtype({"dtype": "float16"}, ["Tesla T4"])
    check_dtype({}, ["NVIDIA L4"])


def test_kernel_gate():
    class P:
        time_fraction, speedup = 0.04, 2.0
    assert decision.kernel_gate(None, False)[0] == "rejected"
    assert "too small" in decision.kernel_gate(P, True)[1]
    P.time_fraction = 0.3
    assert decision.kernel_gate(P, True)[0] == "manual"


def test_per_workload_slo():
    slo = load_config(str(ROOT / "configs/example_client/engagement.yaml")).slo
    loose = slo.model_copy(update={"ttft_p95_ms": 9000})
    row = {"ok": True, "output_tokens": 2, "ttft_ms": 5000, "tpot_ms": 1, "e2el_ms": 6000}
    records = [{**row, "workload": "long_in"}, {**row, "workload": "chat"}]
    s = metrics.summarize(records, 1.0, slo, {"long_in": loose})
    assert s["goodput_rps"] == 1 and s["slo_violations"] == ["chat ttft_ms p95 5000 over 1000"]


def test_misaligned_logprobs_skip_one_item():
    class R:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    class Ep:
        model = "m"

        def post(self, path, body, timeout):
            if path == "/tokenize":
                return R({"tokens": [1, 2, 3]})
            if "chat" in path:
                return R({"choices": [{"message": {"content": "x"}}]})
            good = [None] + [{str(t): {"logprob": -1.0, "rank": 1}} for t in body["prompt"][1:]]
            self.calls = getattr(self, "calls", 0) + 1
            return R({"choices": [{"prompt_logprobs": good if self.calls == 2 else good[:1]}]})

    res = quality.evaluate(Ep(), [{"id": "a", "prompt": "p"}, {"id": "b", "prompt": "p"}])
    assert res["skipped"] == ["a"] and [r["id"] for r in res["rows"]] == ["b"]
    full = {"rows": res["rows"] + [{**res["rows"][0], "id": "a"}], "skipped": []}
    limits = load_config(str(ROOT / "configs/example_client/engagement.yaml")).quality
    assert not quality.compare(full, res, limits)["passed"]


def test_default_eval_rate_is_below_knee(tmp_path):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["optimization"] = {"recipes_allowed": []}
    path.write_text(yaml.safe_dump(d))
    run(str(path), "baseline", str(tmp_path))
    run(str(path), "trials", str(tmp_path))
    knee = data(tmp_path, "baseline/summary.json")["knee_rate_rps"]
    assert data(tmp_path, "trials/results.json")["eval_rate_rps"] == round(0.9 * knee, 3) < knee


def test_rejection_log_and_evidence_verify(tmp_path):
    path = tiny(tmp_path)
    run(str(path), "baseline", str(tmp_path))
    d = yaml.safe_load(path.read_text())
    d["optimization"] = {"recipes_allowed": ["kernel_rmsnorm"], "eval_rate_rps": 500}
    path.write_text(yaml.safe_dump(d))
    run(str(path), "trials", str(tmp_path))
    run(str(path), "report", str(tmp_path))
    root = tmp_path / "results/example_client/2026-12-sprint"
    log = (root / "trials/rejection_log.md").read_text()
    assert "kernel_rmsnorm" in log or "no_headroom" in log
    assert verify(str(root)) == []
    with pytest.raises(SystemExit) as ok:
        main(["verify", "--evidence", str(root)])
    assert ok.value.code == 0
    doc = json.loads((root / "baseline/summary.json").read_text())
    doc["data"]["peak_throughput_rps"] = 999
    (root / "baseline/summary.json").write_text(json.dumps(doc))
    assert verify(str(root)) == ["baseline/summary.json: file hash mismatch"]


def test_timebox_stops_load(tmp_path):
    port = free_port()
    server = subprocess.Popen([sys.executable, MOCK, "m", "--host", "127.0.0.1", "--port", str(port)])
    try:
        ep = Endpoint(f"http://127.0.0.1:{port}", "m")
        for _ in range(100):
            if ep.healthy():
                break
            time.sleep(0.1)
        started = time.monotonic()
        with pytest.raises(timebox.TimeboxExceeded):
            with timebox.box(1.0):
                run_load(ep, [{"prompt": "hi"}], n=10_000, concurrency=2)
        assert time.monotonic() - started < 3
    finally:
        server.terminate()
        server.wait()
    assert not ep.healthy()                                  # killed server is unhealthy


def test_client_live_respects_rate_cap(tmp_path):
    port = free_port()
    server = subprocess.Popen([sys.executable, MOCK, "Qwen/Qwen2.5-7B-Instruct",
                               "--host", "127.0.0.1", "--port", str(port)])
    try:
        time.sleep(1.5)
        path = fast(tmp_path, engagement_type="audit", serving={"stack": "openai_compatible"},
                    quality={"enabled": False},
                    baseline={"mode": "client_live", "endpoint": f"http://127.0.0.1:{port}",
                              "allow_load_on_client_endpoint": True, "time_window_min": 5,
                              "max_rps": 5, "config": {"max_num_seqs": 64}})
        d = yaml.safe_load(path.read_text())
        d["workload"].update(num_requests=15, runs=1, warmup_requests=2, rates_rps=[100])
        path.write_text(yaml.safe_dump(d))
        started = time.monotonic()
        run(str(path), "all", str(tmp_path))
        assert time.monotonic() - started >= 16 / 5          # 17 requests, at least 16 gaps
        point = data(tmp_path, "baseline/summary.json")["sweep"][0]
        assert point["rate"] == 5 and point["completed"] == 15
    finally:
        server.terminate()
        server.wait()


def test_pacer_spacing():
    pacer, started = Pacer(20), time.monotonic()
    for _ in range(5):
        pacer.wait()
    assert time.monotonic() - started >= 0.2


def test_redact(tmp_path):
    src, out = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps({"data": {"client": "AcmeCorp", "note": "AcmeCorp at http://10.0.0.5:8000",
                                        "api_key": "abc", "key": "sk-abcdefgh12345678", "goodput": 3}}))
    main(["redact", "--in", str(src), "--out", str(out)])
    text = out.read_text()
    assert not any(x in text for x in ("AcmeCorp", "10.0.0.5", "abc\"", "sk-abc"))
    assert json.loads(text)["data"]["goodput"] == 3


def test_recipes_found_from_another_directory(tmp_path):
    code = "from ioh.recipes import load_recipe; print(load_recipe('queue_bottleneck').name)"
    out = subprocess.run([sys.executable, "-c", code], cwd="/tmp", capture_output=True, text=True,
                         env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin"})
    assert out.stdout.strip() == "queue_bottleneck", out.stderr


def test_total_engagement_timebox_is_hard(tmp_path):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["timeboxes"] = {"total_engagement_hours": 1}
    path.write_text(yaml.safe_dump(d))
    root = tmp_path / "results/example_client/2026-12-sprint"
    root.mkdir(parents=True)
    (root / "time_used.json").write_text("3600")
    with pytest.raises(timebox.TimeboxExceeded):
        run(str(path), "baseline", str(tmp_path))
