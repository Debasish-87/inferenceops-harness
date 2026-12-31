"""SLO-gated goodput and the per-run metric set, from per-request client-side timings.

Units: `error_rate` is a fraction (as before); every `*_pct` and `*_rate` inside
`reliability` / `slo_compliance` is a percentage."""
import statistics

from .percentile import percentile

KEYS = ("ttft_ms", "tpot_ms", "e2el_ms")
LATENCIES = ("ttft_ms", "tpot_ms", "itl_ms", "e2el_ms")
PERCENTILES = (("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("p99_9", 99.9))
ERROR_TYPES = ("http_500", "http_429", "http_503", "http_other", "timeout", "connection",
               "incomplete_stream", "oom", "other")


def limits_for(record: dict, slo, by_workload: dict):
    return by_workload.get(record.get("workload"), slo)


def meets(record: dict, limit) -> bool:
    return record["ok"] and all(record[k] <= getattr(limit, k.replace("_ms", "_p95_ms")) for k in KEYS)


def error_type(error: str) -> str:
    """Exactly one category per failure, so the counts add up to `failed`."""
    e = (error or "").lower()
    if "oom" in e or e == "http_507":
        return "oom"
    if e in ("http_500", "http_429", "http_503", "incomplete_stream"):
        return e
    if e.startswith("http_"):
        return "http_other"
    if "timeout" in e and "connect" not in e:
        return "timeout"
    if "connect" in e or e in ("readerror", "writeerror", "remoteprotocolerror"):
        return "connection"
    return "other"


def distribution(values: list[float]) -> dict:
    out = {name: percentile(values, p) for name, p in PERCENTILES}
    out.update(mean=statistics.fmean(values) if values else None,
               std=statistics.pstdev(values) if values else None,
               min=min(values, default=None), max=max(values, default=None))
    return out


def summarize(records: list[dict], wall_s: float, slo, by_workload: dict | None = None) -> dict:
    by_workload = by_workload or {}
    ok = [r for r in records if r["ok"]]
    good = [r for r in ok if meets(r, limits_for(r, slo, by_workload))]
    n, failed = len(records), len(records) - len(ok)

    def per_s(v):
        return None if v is None else (v / wall_s if wall_s else 0)

    out = {
        "requests": n, "completed": len(ok), "failed": failed, "wall_s": wall_s,
        "requests_total": n, "requests_completed": len(ok), "requests_failed": failed,
        "wall_time_s": wall_s,
        "error_rate": failed / n if n else 1.0,
        "throughput_rps": per_s(len(ok)), "request_throughput_rps": per_s(len(ok)),
        "goodput_rps": per_s(len(good)),
        "slo_attainment_pct": 100 * len(good) / n if n else 0,
        "output_tokens": sum(r["output_tokens"] for r in ok),
    }
    out["output_tokens_per_s"] = per_s(out["output_tokens"])
    out["goodput_output_tokens_per_s"] = per_s(sum(r["output_tokens"] for r in good))

    # token statistics; input counts exist only if the server reports usage.prompt_tokens
    for side, field in (("input", "input_tokens"), ("output", "output_tokens")):
        vals = [r[field] for r in ok if r.get(field) is not None]
        complete = bool(vals) and len(vals) == len(ok)
        out[f"total_{side}_tokens"] = sum(vals) if complete else None
        out[f"avg_{side}_tokens"] = statistics.fmean(vals) if vals else None
        out[f"min_{side}_tokens"] = min(vals, default=None)
        out[f"max_{side}_tokens"] = max(vals, default=None)
    total_in = out["total_input_tokens"]
    out["input_tokens_per_s"] = per_s(total_in)
    out["total_tokens_per_s"] = per_s(None if total_in is None else total_in + out["output_tokens"])

    for key in LATENCIES:
        out[key] = distribution([r[key] for r in ok if r.get(key) is not None])
    for key in KEYS:
        for p in (50, 95, 99):
            out[f"{key[:-3]}_p{p}_ms"] = out[key][f"p{p}"]

    # p95 is checked per workload class against that class's own limit
    violations = [] if ok else ["no successful requests"]
    for name in sorted({r.get("workload") or "" for r in ok}):
        rows = [r for r in ok if (r.get("workload") or "") == name]
        limit = by_workload.get(name, slo)
        for key in KEYS:
            value, cap = percentile([r[key] for r in rows], 95), getattr(limit, key.replace("_ms", "_p95_ms"))
            if value > cap:
                violations.append(f"{name or 'all'} {key} p95 {value:.0f} over {cap:.0f}")
    out["slo_violations"] = violations

    types = dict.fromkeys(ERROR_TYPES, 0)
    for r in records:
        if not r["ok"]:
            types[error_type(r.get("error"))] += 1

    def pct(count):
        return 100 * count / n if n else 0.0

    codes = [r.get("error") or "" for r in records if not r["ok"]]
    out["reliability"] = {
        "error_rate": out["error_rate"], "error_count": failed, "error_types": types,
        "timeout_rate": pct(types["timeout"]),
        "http_4xx_rate": pct(sum(c.startswith("http_4") for c in codes)),
        "http_5xx_rate": pct(sum(c.startswith("http_5") for c in codes)),
        "oom_count": types["oom"],
    }

    compliance = {"slo_all_pass_count": len(good), "slo_violations": violations}
    for key in KEYS:
        short, field = key[:-3], key.replace("_ms", "_p95_ms")
        over = [r[key] for r in ok if r[key] > getattr(limits_for(r, slo, by_workload), field)]
        passed = len(ok) - len(over)
        compliance[f"slo_{short}_pass_count"] = passed
        compliance[f"slo_{short}_violation_pct"] = pct(n - passed)   # failed requests count
        if short != "e2el":
            compliance[f"{short}_violation_avg_ms"] = statistics.fmean(over) if over else None
    out["slo_compliance"] = compliance
    return out


def _merge(values: list):
    present = [v for v in values if v is not None]
    if not present:
        return None
    first = present[0]
    if isinstance(first, dict):
        return {k: _merge([v.get(k) for v in present]) for k in dict.fromkeys(k for v in present for k in v)}
    if isinstance(first, list):
        return sorted({x for v in present for x in v})
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return statistics.fmean(present)
    return first


def aggregate(runs: list[dict]) -> dict:
    """Mean over repeat runs (nested groups too), plus `<name>_std` for top-level numbers."""
    out = _merge(runs)
    for key in runs[0]:
        vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
        out.setdefault(key, None)
        if vals:
            out[f"{key}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    out.setdefault("goodput_std", out.get("goodput_rps_std", 0.0))
    out["goodput_std"] = out.get("goodput_rps_std", 0.0)
    out["runs"] = len(runs)
    return out


def shared_prefix_fraction(rows: list[dict], head: int = 200) -> float:
    """Share of requests whose first `head` characters repeat in the workload."""
    heads = [str(r.get("prompt") or r.get("messages"))[:head] for r in rows]
    counts = {}
    for h in heads:
        counts[h] = counts.get(h, 0) + 1
    return sum(c for c in counts.values() if c > 1) / len(heads)
