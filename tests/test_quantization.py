import json

import pytest
import yaml
from test_fixes import data, tiny
from test_harness import ROOT

from ioh import quality
from ioh.__main__ import main, run
from ioh.adapters import vllm as vllm_mod
from ioh.config import load_config
from ioh.quantization import check, matrix, resolver
from ioh.trials import recipes as trial_recipes


def test_matrix_follows_vllm_hardware_table():
    t4 = matrix.supported_methods(["Tesla T4"] * 2)
    assert "fp8" not in t4 and {"gptq_int8", "awq"} <= set(t4)
    assert "fp8" in matrix.supported_methods(["NVIDIA H100 80GB HBM3"])
    assert "fp8" not in matrix.supported_methods(["NVIDIA A100-SXM4-80GB"])   # Ampere
    assert "awq" not in matrix.supported_methods(["Tesla V100-SXM2-16GB"])     # Volta
    assert "fp8" not in matrix.supported_methods(["NVIDIA L4", "Tesla T4"])    # mixed
    for hw in ([], ["AMD MI300X"]):
        assert {x["status"] for x in matrix.support(hw)} == {"untested"}


def test_resolver():
    r = resolver.resolve_quantized_repo("Qwen/Qwen2.5-7B-Instruct", "gptq_int8")
    assert r["repo_id"] == "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8"
    with pytest.raises(ValueError, match="--repo"):
        resolver.resolve_quantized_repo("meta-llama/Llama-3.1-8B-Instruct", "awq")


def test_quantization_flag_conflict():
    with pytest.raises(RuntimeError, match="quant_method=awq"):
        check.check_quantization("gptq", "awq")
    assert "gptq" in check.check_quantization(None, "gptq")
    assert check.check_quantization("awq_marlin", "awq") is None


def test_preflight_runs_before_server_start(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "read_quant_method", lambda m: "awq")
    server = vllm_mod.VllmServer(load_config(str(ROOT / "configs/example_client/engagement.yaml")).serving,
                                 "m", tmp_path)
    server._supported = None
    with pytest.raises(RuntimeError, match="quant_method=awq"):
        server.start({"model": "x", "quantization": "gptq", "dtype": "float16"})
    assert server.proc is None


def rows(**correct):
    return {"rows": [{"id": k, "category": k, "correct": v, "nll_sum": 1.0, "positions": 2, "top1": [1, 2]}
                     for k, v in correct.items()]}


def test_critical_category_and_json_gates():
    q = load_config(str(ROOT / "configs/example_client/engagement.yaml")).quality
    q.per_category_worst_delta_max_pp = 100
    base, cand = rows(refund=True, chat=True), rows(refund=False, chat=True)
    assert quality.compare(base, cand, q)["passed"]
    q.quantization.critical_categories = ["refund"]
    assert not quality.compare(base, cand, q)["passed"]
    q.quantization.critical_categories, q.quantization.require_json_validity = [], True
    assert "required" in " ".join(quality.compare(base, base, q)["failures"])
    from ioh.quality.gate import refused, valid_json
    assert valid_json('```json\n{"a": 1}\n```', ["a"]) and not valid_json("nope", [])
    assert refused("I can’t help with that.") and not refused("Sure, here it is")


def test_quantize_prepare_prints_and_changes_nothing(capsys, monkeypatch):
    from ioh.hardware import inventory
    monkeypatch.setattr(inventory, "gpu_names", lambda: ["Tesla T4"])
    main(["quantize-prepare", "--model", "Qwen/Qwen2.5-7B-Instruct", "--method", "awq"])
    out = capsys.readouterr().out
    assert "Qwen/Qwen2.5-7B-Instruct-AWQ" in out and "value_overrides" in out and "supported" in out


def test_evaluate_then_trial_report_and_reject(tmp_path, monkeypatch, capsys):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 1}
    d["slo"]["ttft_p95_ms"] = 600
    d["workload"]["num_requests"] = 30
    d["optimization"] = {"recipes_allowed": ["quantization_int8"], "force_recipes": True,
                         "eval_rate_rps": 60, "runs_per_trial": 1}
    path.write_text(yaml.safe_dump(d))
    args = ["--config", str(path), "--base-dir", str(tmp_path)]
    main(["quantize-evaluate", *args, "--repo", "int8_w8a8=org/w8a8"])
    out = capsys.readouterr().out
    assert "| Method |" in out and "gptq_int8" in out

    run(str(path), "baseline", str(tmp_path))
    run(str(path), "trials", str(tmp_path))
    assert "quantize-prepare" in str(data(tmp_path, "trials/results.json")["trials"])
    d["optimization"]["value_overrides"] = {"quantization_int8": {"model": ["org/m-GPTQ-Int8"]}}
    path.write_text(yaml.safe_dump(d))
    original = trial_recipes.load_recipe
    int8 = original("quantization_int8")
    int8.trials[0].with_flags = {"max_num_seqs": 32}       # the fake server's only speed lever
    monkeypatch.setattr(trial_recipes, "load_recipe",
                        lambda n, *a: int8 if n == int8.name else original(n, *a))
    run(str(path), "trials", str(tmp_path))
    t = data(tmp_path, "trials/results.json")["trials"][0]
    assert t["status"] == "pending_human_review", t
    assert t["quantization_report"]["method"] == "gptq_int8"
    assert t["quantization_report"]["human_review_status"] == "pending"
    main(["approve", *args, "--trial", t["evidence"], "--by", "qa", "--reject"])
    t = data(tmp_path, "trials/results.json")["trials"][0]
    assert t["status"] == "rejected" and t["quantization_report"]["human_review_status"] == "rejected"
