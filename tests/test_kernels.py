import gzip
import json

import pytest

from ioh.kernels.candidates import suggest_kernels
from ioh.kernels.profiler import merge, parse_profile
from ioh.trials import decision


def test_parse_torch_trace(tmp_path):
    events = [{"cat": "kernel", "name": "flash_attention", "dur": 40},
              {"cat": "kernel", "name": "rms_norm_fused", "dur": 6},
              {"cat": "kernel", "name": "other", "dur": 54}, {"cat": "cpu_op", "name": "x", "dur": 999}]
    f = tmp_path / "t.json.gz"
    f.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))
    p = parse_profile(str(f))
    assert p["ops"][0] == {"name": "other", "time_fraction": 0.54}
    assert merge([p, p])["ops"][0]["time_fraction"] == pytest.approx(0.54)


def test_no_profile_is_empty_not_a_crash(tmp_path):
    assert parse_profile(str(tmp_path / "missing.json")) == {}
    (tmp_path / "cpu.json").write_text('{"traceEvents": []}')
    assert parse_profile(str(tmp_path / "cpu.json")) == {} and suggest_kernels({}) == []


@pytest.mark.parametrize("name,op,f,ceiling", [("rmsnorm", "RMSNorm", 0.06, 1.064),
                                               ("attention", "flash_attn", 0.40, 1.667)])
def test_amdahl_ceiling(name, op, f, ceiling):
    s = suggest_kernels({"ops": [{"name": op, "time_fraction": f}]})[0]
    assert s["name"] == name and s["ceiling"] == pytest.approx(ceiling, abs=0.001)
    assert s["bound_assumed"] < s["ceiling"] and s["worth_it"]


def test_gate_rejects_small_fraction():
    class P:
        time_fraction, speedup = 0.04, 2.0
    assert decision.kernel_gate(P, True)[0] == "rejected"
