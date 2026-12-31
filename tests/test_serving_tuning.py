import json

import yaml
from test_fixes import data, tiny
from test_harness import ROOT

from ioh.__main__ import main, run
from ioh.config import load_config
from ioh.serving import tuning
from ioh.trials import recipes

CFG = load_config(str(ROOT / "configs/example_client/engagement.yaml"))


def test_bundles_use_known_flags_and_recipes_load():
    assert not tuning.unknown_bundle_flags()
    for p in recipes.RECIPE_DIR.glob("*.yaml"):
        recipes.load_recipe(p.stem)
    for b in tuning.BUNDLES.values():
        assert all((recipes.RECIPE_DIR / f"{r}.yaml").exists() for r in b["recipes"])


def test_interaction_warnings():
    assert tuning.check_interactions({"max_num_seqs": 8}, {"max_num_seqs": 16})
    assert tuning.check_interactions({}, {"data_parallel_size": 2, "tensor_parallel_size": 2})
    assert not tuning.check_interactions({"max_num_seqs": 8}, {"max_num_seqs": 8, "stream_interval": 2})


def test_marginal_gains():
    trials = [{"status": "accepted", "lever": "x", "value": i, "goodput_gain_pct": g}
              for i, g in enumerate((10, 2, 0.5))]
    assert [g["marginal"] for g in tuning.marginal_gains(trials, 1.0)] == [False, False, True]


def test_plan_follows_signals():
    queue = tuning.plan({"signals": {"num_requests_waiting": 20, "ttft_slo_ratio": 1.4}}, CFG)
    assert "admission_control" in [x["bundle"] for x in queue]
    assert "recipes_allowed:" in tuning.plan_text(queue)
    decode = tuning.plan({"signals": {"tpot_slo_ratio": 1.2, "decode_time_share": 0.7}}, CFG)
    assert decode[0]["bundle"] == "decode_speed"


def test_admission_limit_needs_human_then_summary(tmp_path, monkeypatch, capsys):
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"] = {"max_num_seqs": 1}
    d["slo"]["ttft_p95_ms"] = 600
    d["quality"] = {"enabled": False}
    d["workload"]["num_requests"] = 30
    d["optimization"] = {"recipes_allowed": ["admission_control"], "force_recipes": True,
                         "eval_rate_rps": 60, "runs_per_trial": 1, "max_total_trials": 1}
    path.write_text(yaml.safe_dump(d))
    original = recipes.load_recipe
    adm = original("admission_control")
    adm.trials[0].with_flags = {"max_num_seqs": 32}        # give the fake server something to gain
    monkeypatch.setattr(recipes, "load_recipe", lambda n, *a: adm if n == adm.name else original(n, *a))
    args = ["--config", str(path), "--base-dir", str(tmp_path)]
    run(str(path), "baseline", str(tmp_path))
    main(["serving-plan", *args])
    run(str(path), "trials", str(tmp_path))
    results = data(tmp_path, "trials/results.json")
    assert results["trials"][0]["status"] == "pending_human_review", results["trials"]
    assert results["final_config"] == {"max_num_seqs": 1} and results["trials"][0]["changes"]
    capsys.readouterr()
    main(["trials-summary", *args])
    out = capsys.readouterr().out
    assert "ioh approve" in out and "Unexplored bundles" in out
    json.dumps(results)
