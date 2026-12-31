"""Known kernel targets. Expected speedups are rough planning assumptions, not measurements."""
import re

from ..trials.decision import MIN_KERNEL_FRACTION, amdahl

KERNEL_CANDIDATES = {
    "attention": {"op_pattern": r"attention|flash|attn|sdpa", "expected_speedup": 1.5, "method": "attention backend"},
    "gemm": {"op_pattern": r"gemm|matmul|linear|\bmm_", "expected_speedup": 1.2, "method": "cuBLAS/CUTLASS tuning"},
    "rmsnorm": {"op_pattern": r"rms_?norm", "expected_speedup": 1.5, "method": "fused kernel"},
    "rope": {"op_pattern": r"rotary|rope", "expected_speedup": 1.3, "method": "fused kernel"},
    "swiglu": {"op_pattern": r"silu|swiglu", "expected_speedup": 1.4, "method": "fused kernel"},
    "sampling": {"op_pattern": r"sampl|topk|topp|top_[kp]|multinomial", "expected_speedup": 2.0, "method": "fused sampling"},
}


def suggest_kernels(profile: dict, names: list[str] | None = None) -> list[dict]:
    out = []
    for name, c in KERNEL_CANDIDATES.items():
        if names and name not in names:
            continue
        f = min(1.0, sum(op["time_fraction"] for op in profile.get("ops", [])
                         if re.search(c["op_pattern"], op["name"], re.I)))
        if f:
            out.append({"name": name, "time_fraction": f, "method": c["method"],
                        "assumed_speedup": c["expected_speedup"],
                        "bound_assumed": amdahl(f, c["expected_speedup"]),
                        "ceiling": 1 / (1 - f) if f < 1 else None,     # op made infinitely fast
                        "worth_it": f >= MIN_KERNEL_FRACTION})
    return sorted(out, key=lambda x: -x["bound_assumed"])
