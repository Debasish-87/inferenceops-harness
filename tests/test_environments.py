import os
import subprocess

import pytest
import yaml
from test_fixes import tiny
from test_harness import ROOT

from ioh.__main__ import main, run
from ioh.adapters.vllm import check_dtype
from ioh.config import load_config
from ioh.environment import doctor, manage
from ioh.hardware import inventory

EXAMPLE = str(ROOT / "configs/example_client/engagement.yaml")


def test_every_environment_profile_loads():
    for p in (ROOT / "configs/envs").glob("*.yaml"):
        cfg = load_config(EXAMPLE, p.stem)
        assert cfg.slo == load_config(EXAMPLE).slo, p.stem
    assert load_config(EXAMPLE, "rented_gpu").cost.price_per == "gpu"


def test_overlay_cannot_change_slo_and_null_removes(tmp_path):
    f = tmp_path / "e.yaml"
    f.write_text("slo: {ttft_p95_ms: 9999}")
    with pytest.raises(ValueError, match="may not set"):
        load_config(EXAMPLE, str(f))
    f.write_text("baseline: {config: {dtype: null}}")
    assert load_config(EXAMPLE, str(f)).baseline.config.dtype is None
    with pytest.raises(ValueError, match="unknown environment"):
        load_config(EXAMPLE, "mars")


def test_platform_detection():
    assert doctor.detect_platform({"RUNPOD_POD_ID": "x"}) == "runpod"
    assert doctor.detect_platform({"KAGGLE_KERNEL_RUN_TYPE": "x"}) == "kaggle"


def test_doctor_reports_blockers(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, "smi", lambda q: [["Tesla T4", "15360", "580"]])
    cfg = load_config(EXAMPLE)
    cfg.baseline.config.dtype, cfg.baseline.config.tensor_parallel_size = None, 4
    cfg.workload.trace = "nope.jsonl"
    report = doctor.check(cfg, str(ROOT))
    failed = {i["check"] for i in report["items"] if i["level"] == "FAIL"}
    assert not report["ok"] and {"dtype", "gpu count", "workload"} <= failed


@pytest.mark.parametrize("gpu", ["Tesla V100-SXM2-16GB", "NVIDIA GeForce RTX 2080 Ti"])
def test_other_old_gpus_also_need_float16(gpu):
    with pytest.raises(RuntimeError, match="float16"):
        check_dtype({}, [gpu])


def test_init_and_status(tmp_path, capsys):
    main(["init", "--client", "acme", "--type", "sprint", "--model", "org/m", "--base-dir", str(tmp_path)])
    cfg = load_config(str(tmp_path / "configs/acme/engagement.yaml"))
    assert cfg.client == "acme" and cfg.model.name == "org/m"
    with pytest.raises(ValueError, match="already exists"):
        manage.init("acme", "sprint", base_dir=str(tmp_path))
    run(str(tiny(tmp_path)), "baseline", str(tmp_path))
    assert manage.status(str(tmp_path / "results"))[0]["done"] == ["baseline"]


def test_hardware_change_blocks_trials(tmp_path, monkeypatch):
    path = str(tiny(tmp_path))
    run(path, "baseline", str(tmp_path))
    from ioh import engine
    monkeypatch.setattr(engine, "gpu_names", lambda: ["NVIDIA A100"])
    with pytest.raises(RuntimeError, match="hardware changed"):
        run(path, "trials", str(tmp_path))


def test_remote_run_copies_runs_and_fetches(tmp_path):
    log = tmp_path / "calls"
    for name in ("ssh", "rsync"):
        f = tmp_path / name
        out = "echo results" if name == "ssh" else ":"
        f.write_text(f'#!/bin/sh\necho "{name} $*" >> {log}\n{out}\n')
        f.chmod(0o755)
    subprocess.run(["bash", str(ROOT / "scripts/remote_run.sh"), "me@box",
                    "configs/example_client/engagement.yaml", "rented_gpu", "baseline"], check=True,
                   cwd=tmp_path, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
                   capture_output=True)
    calls = log.read_text()
    assert "--exclude /configs/*" in calls and "--include /configs/example_client/***" in calls
    assert "--exclude results" in calls and "--stage baseline" in calls and "me@box:ioh-run/results/" in calls
    (ROOT / "results").exists() and not any((ROOT / "results").iterdir()) and (ROOT / "results").rmdir()


def test_missing_stage_gives_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the earlier stage first"):
        run(str(tiny(tmp_path)), "trials", str(tmp_path))
