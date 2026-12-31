from .check import read_quant_method
from .matrix import METHODS
from .resolver import resolve_quantized_repo


def method_of(flags: dict, recipe: str) -> str | None:
    """Best label for thresholds and reports, from the model name or flags."""
    model = flags.get("model", "")
    for name, m in METHODS.items():
        if m["hf_suffix"] and model.upper().endswith(m["hf_suffix"].upper()):
            return name
    q = (flags.get("quantization") or (read_quant_method(model) if model else None) or "").lower()
    if "fp8" in q:
        return "fp8"
    if "awq" in q:
        return "awq"
    if "gptq" in q:
        return "gptq_int4" if "int4" in recipe else "gptq_int8"
    return None


def build(cfg, recipe: str, flags: dict, gate: dict | None, status: str) -> dict:
    method, gate = method_of(flags, recipe), gate or {}
    sizes = {}
    for key, repo in (("baseline", cfg.model.name), ("quantized", flags["model"])):
        try:
            gb = resolve_quantized_repo(cfg.model.name, "awq", repo=repo)["size_gb_estimate"]
        except ValueError:
            gb = None
        sizes[key] = gb * 1000 if gb else None
    base, new = sizes["baseline"], sizes["quantized"]
    return {
        "method": method, "baseline_model": cfg.model.name, "quantized_model": flags["model"],
        "model_size_mb_baseline": base, "model_size_mb_quantized": new,
        "size_reduction_pct": 100 * (base - new) / base if base and new else None,
        "vram_saved_gb": (base - new) / 1000 if base and new else None,      # weights only
        **{k: gate.get(k) for k in ("perplexity_delta_pct", "token_disagreement_pp",
                                    "worst_category_drop_pp", "json_validity_rate", "refusal_accuracy")},
        "blind_ab_worse_count": None, "quality_gate_passed": gate.get("passed"),
        "human_review_status": "pending" if status == "pending_human_review" else
                               "not_reached" if status == "rejected" else status,
    }
