"""Quality-only screening of the methods this GPU supports. Recommends; changes nothing."""
from .. import quality
from ..core import timebox
from ..core.evidence import now
from ..hardware.inventory import gpu_names
from .matrix import support
from .resolver import resolve_quantized_repo

RISK = {"low": 0, "medium": 1, "high": 2}


def evaluate(h, repos: dict, methods: list[str] | None = None) -> dict:
    """repos: {method: repo_id} overrides. Needs a harness-managed server."""
    if not h.cfg.quality.enabled:
        raise RuntimeError("quantize-evaluate needs quality.enabled: true")
    if not h.server:
        return {"status": "requires_server", "rows": []}
    base_flags = h.cfg.baseline.config.flags()
    candidates = [c for c in support(gpu_names()) if not methods or c["method"] in methods]

    def run_quality(flags, tag):
        try:
            h.server.apply_flags(flags)
            return h.quality_of(h.server, tag)
        finally:
            h.server.stop()

    base = run_quality(base_flags, "quantization_eval/baseline")
    if base is None:
        raise RuntimeError("baseline quality could not be measured")
    rows = []
    for c in candidates:
        row = {"method": c["method"], "bits": c["bits"], "quality_risk": c["quality_risk"],
               "speed_label": c["speed_gain"], "hardware": c["status"]}
        rows.append(row)
        try:
            flags = {k: v for k, v in base_flags.items() if k != "quantization"}
            if c["method"] == "fp8" and "fp8" not in repos:     # vLLM quantizes at load time
                flags["quantization"] = "fp8"
                row.update(repo=h.cfg.model.name, size_gb=None, on_the_fly=True)
            else:
                found = resolve_quantized_repo(h.cfg.model.name, c["method"], repo=repos.get(c["method"]))
                row.update(repo=found["repo_id"], size_gb=found["size_gb_estimate"])
                flags["model"] = found["repo_id"]
            timebox.check()
            q = run_quality(flags, f"quantization_eval/{c['method']}")
            if q is None:
                raise RuntimeError("quality could not be measured")
            gate = quality.compare(base, q, h.cfg.quality, method=c["method"])
            row.update({k: gate[k] for k in ("perplexity_delta_pct", "token_disagreement_pp",
                                             "worst_category_drop_pp", "failures")},
                       status="passed" if gate["passed"] else "failed_gate")
        except (ValueError, RuntimeError, quality.QualityUnavailable) as e:
            row.update(status="skipped", reason=str(e))
    passed = [r for r in rows if r["status"] == "passed" and r["hardware"] == "supported"]
    # lowest risk first, then the strongest compression
    best = min(passed, key=lambda r: (RISK[r["quality_risk"]], r["bits"]), default=None)
    out = {"status": "done", "at": now(), "rows": rows, "recommended": best and best["method"],
           "note": "quality screen only: speed labels are expectations, run trials to measure"}
    h.store.write("quantization_eval/results.json", out)
    return out


def table(result: dict) -> str:
    def f(v):
        return "n/a" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)

    lines = ["| Method | Size GB | PPL Δ% | Top-1 Δpp | Worst cat pp | Quality risk | Speed (expected) | Status |",
             "|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        lines.append("| " + " | ".join(f(x) for x in (
            r["method"], r.get("size_gb"), r.get("perplexity_delta_pct"), r.get("token_disagreement_pp"),
            r.get("worst_category_drop_pp"), r["quality_risk"], r["speed_label"],
            r["status"] + (f": {r['reason']}" if r.get("reason") else ""))) + " |")
    return "\n".join(lines)


def snippet(method: str, repo: str) -> str:
    recipe = "quantization_int8" if method in ("gptq_int8", "int8_w8a8", "fp8") else "quantization_int4"
    return (f"optimization:\n  recipes_allowed: [{recipe}]\n  value_overrides:\n"
            f"    {recipe}:\n      model: [\"{repo}\"]")
