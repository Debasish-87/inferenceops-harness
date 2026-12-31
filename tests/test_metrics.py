import json

import pytest
from test_fixes import data, tiny
from test_harness import ROOT

from ioh import metrics
from ioh.__main__ import run
from ioh.config import load_config
from ioh.cost.cost import run_cost
from ioh.hardware.gpu_monitor import gpu_stats
from ioh.report.technical import composite

SLO = load_config(str(ROOT / "configs/example_client/engagement.yaml")).slo   # 1000/100/30000


def ok(ttft, tpot=10, e2el=2000, out=100, inp=50):
    return {"ok": True, "ttft_ms": ttft, "tpot_ms": tpot, "itl_ms": tpot, "e2el_ms": e2el,
            "output_tokens": out, "input_tokens": inp}


def bad(error):
    return {"ok": False, "error": error, "output_tokens": 0}


RECORDS = [ok(100), ok(200, inp=150), ok(1500), ok(300, tpot=200), bad("timeout"), bad("timeout"),
           bad("http_500"), bad("http_429"), bad("ConnectError"), bad("incomplete_stream")]


def test_every_group_from_known_records():
    s = metrics.summarize(RECORDS, 10.0, SLO)
    assert (s["requests_total"], s["requests_completed"], s["requests_failed"]) == (10, 4, 6)
    assert s["ttft_ms"]["min"] == 100 and s["ttft_ms"]["max"] == 1500 and s["ttft_ms"]["p50"] == 250
    assert s["ttft_ms"]["mean"] == 525 and s["ttft_p95_ms"] == s["ttft_ms"]["p95"]
    assert s["total_input_tokens"] == 300 and s["input_tokens_per_s"] == 30
    assert s["total_tokens_per_s"] == 70 and s["goodput_output_tokens_per_s"] == 20
    r = s["reliability"]
    assert r["error_types"]["timeout"] == 2 and r["error_types"]["connection"] == 1
    assert sum(r["error_types"].values()) == r["error_count"] == 6
    assert r["timeout_rate"] == 20 and r["http_5xx_rate"] == 10 and r["http_4xx_rate"] == 10
    c = s["slo_compliance"]
    assert c["slo_all_pass_count"] == 2 == s["goodput_rps"] * 10
    assert c["slo_ttft_pass_count"] == 3 and c["ttft_violation_avg_ms"] == 1500
    assert c["slo_tpot_pass_count"] == 3 and c["tpot_violation_avg_ms"] == 200
    assert c["slo_ttft_violation_pct"] == 70


def test_missing_prompt_usage_gives_none_not_a_guess():
    s = metrics.summarize([{**ok(1), "input_tokens": None}], 1.0, SLO)
    assert s["total_input_tokens"] is None and s["input_tokens_per_s"] is None


def test_aggregate_merges_nested_groups():
    runs = [metrics.summarize([ok(t)], 1.0, SLO) for t in (100, 200, 300)]
    a = metrics.aggregate(runs)
    assert a["ttft_ms"]["p95"] == 200 and a["reliability"]["error_types"]["timeout"] == 0
    assert a["ttft_p95_ms_std"] == 100 and a["runs"] == 3 and a["goodput_std"] == 0
    json.dumps(a)


def test_cost_formulas_and_old_keys():
    m = {"wall_s": 3600, "goodput_rps": 1 / 36, "output_tokens": 1_000_000, "completed": 200,
         "total_input_tokens": 500_000, "output_tokens_per_s": 280.0}
    c = run_cost(m, 0.70, gpu_count=2)
    assert c["cost_per_run_usd"] == pytest.approx(0.70) == c["usd_per_1m_output_tokens"]
    assert c["cost_per_1m_input_tokens"] == pytest.approx(1.4)
    assert c["cost_per_successful_request"] == pytest.approx(0.007)
    assert c["gpu_hours_per_1m_tokens"] == 2 and c["tokens_per_sec_per_gpu"] == 140
    assert run_cost(m, 0.70, 2, "gpu")["cost_per_run_usd"] == pytest.approx(1.40)


def test_signal_avg_and_max_keep_old_meaning():
    def snap(w, kv):
        return f"vllm:num_requests_waiting {w}\nvllm:kv_cache_usage_perc {kv}\n"
    s = metrics.signals([snap(0, .1), snap(2, .5), snap(6, .9), snap(0, .1)])
    assert s["num_requests_waiting"] == s["num_requests_waiting_avg"] == 4
    assert s["num_requests_waiting_max"] == 6 and s["kv_cache_usage_perc"] == .9
    assert s["kv_cache_usage_perc_avg"] == .4


def test_gpu_stats(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("ts,index,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,memory.total\n"
                 "a,0,50,1000,60,40,1,2000\na,1,100,2000,80,50,1,2000\na,1,[N/A],2000,80,50,1,2000\n")
    s = gpu_stats(p)
    assert s["utilization_pct_avg"] == 75 and s["memory_used_mb_max"] == 2000
    assert s["per_gpu"]["0"]["memory_utilization_pct"] == 50


def test_composite_is_none_when_quality_failed():
    m = {"gpu_count": 2, "cost_per_1m_output_tokens": 1.0, "goodput_rps": 4, "slo_attainment_pct": 90}
    assert composite(m, 0.0)["dollars_per_correct_answer"] is None
    assert composite(m, 1.0)["goodput_per_gpu"] == 2


def test_real_run_writes_all_groups(tmp_path):
    path = str(tiny(tmp_path))
    run(path, "baseline", str(tmp_path))
    run(path, "report", str(tmp_path))
    x = data(tmp_path, "baseline/summary.json")["sweep"][0]
    for group in ("ttft_ms", "queue", "kv_cache", "gpu", "reliability", "slo_compliance", "cost"):
        assert isinstance(x[group], dict), group
    assert x["avg_input_tokens"] == 7 and x["queue"]["num_requests_running_max"] == 2
