"""Cross-environment flexibility tests.

Verify the harness handles: T4 / A100 / H100 / L4 / no GPU;
production config with dtype set vs test config without dtype;
mixed GPU environments.
"""
import pytest
import yaml

from ioh.adapters import vllm as vllm_mod
from ioh.adapters.vllm import check_dtype
from ioh.__main__ import run
from test_fixes import tiny
from test_harness import fast


# ---------- GPU detection behavior ----------

def test_conftest_mocks_gpu_names_for_tests():
    """Tests should not depend on host GPU (laptop, T4, A100 - same result)."""
    from ioh.adapters.vllm import gpu_names
    assert gpu_names() == []


def test_t4_requires_float16():
    """T4 has no BF16: missing dtype, auto, bfloat16 all rejected."""
    for flags in ({}, {"dtype": "auto"}, {"dtype": "bfloat16"}):
        with pytest.raises(RuntimeError, match="float16"):
            check_dtype(flags, ["Tesla T4", "Tesla T4"])


def test_t4_accepts_float16_or_half():
    check_dtype({"dtype": "float16"}, ["Tesla T4", "Tesla T4"])
    check_dtype({"dtype": "half"}, ["Tesla T4", "Tesla T4"])


def test_a100_accepts_bfloat16():
    check_dtype({"dtype": "bfloat16"}, ["NVIDIA A100-SXM4-80GB"])


def test_h100_accepts_bfloat16():
    check_dtype({"dtype": "bfloat16"}, ["NVIDIA H100 80GB HBM3"])


def test_l4_accepts_bfloat16():
    check_dtype({"dtype": "bfloat16"}, ["NVIDIA L4"])


def test_empty_gpu_list_allows_any_dtype():
    """No GPU visible -> check skipped (laptop, CI without GPU)."""
    check_dtype({}, [])
    check_dtype({"dtype": "auto"}, [])
    check_dtype({"dtype": "bfloat16"}, [])


def test_mixed_gpu_with_t4_triggers_check():
    """If ANY GPU is T4, the check applies (mixed environment)."""
    with pytest.raises(RuntimeError, match="float16"):
        check_dtype({}, ["NVIDIA A100", "Tesla T4"])


# ---------- Full pipeline behavior across environments ----------

def test_full_baseline_with_t4_gpu_and_float16_dtype(tmp_path, monkeypatch):
    """Simulate T4 host: real config has dtype: float16 -> full baseline passes."""
    monkeypatch.setattr(vllm_mod, "gpu_names", lambda: ["Tesla T4", "Tesla T4"])
    path = fast(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"]["dtype"] = "float16"
    path.write_text(yaml.safe_dump(d))
    run(str(path), "baseline", str(tmp_path))


def test_full_baseline_t4_without_dtype_fails(tmp_path, monkeypatch):
    """Simulate T4 host: config missing dtype -> clear error, not silent failure."""
    monkeypatch.setattr(vllm_mod, "gpu_names", lambda: ["Tesla T4", "Tesla T4"])
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"].pop("dtype", None)
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(RuntimeError, match="float16"):
        run(str(path), "baseline", str(tmp_path))


def test_full_baseline_a100_no_dtype_needed(tmp_path, monkeypatch):
    """Simulate A100 host: dtype not set -> no error (A100 supports BF16)."""
    monkeypatch.setattr(vllm_mod, "gpu_names", lambda: ["NVIDIA A100-SXM4-80GB"])
    path = tiny(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["baseline"]["config"].pop("dtype", None)
    path.write_text(yaml.safe_dump(d))
    run(str(path), "baseline", str(tmp_path))


def test_production_config_has_dtype_float16():
    """The shipped templates should set dtype - they target T4."""
    from ioh.config import load_config
    for tpl in ["audit", "sprint", "retainer", "production_readonly"]:
        cfg_path = f"configs/_template/{tpl}.yaml"
        cfg = load_config(cfg_path)
        assert cfg.baseline.config.dtype in ("float16", "half"), \
            f"{tpl}.yaml must set dtype for T4 compatibility"


def test_example_client_config_has_dtype_float16():
    from ioh.config import load_config
    cfg = load_config("configs/example_client/engagement.yaml")
    assert cfg.baseline.config.dtype in ("float16", "half")
