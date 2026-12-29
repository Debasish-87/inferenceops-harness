"""SLO-gated goodput from per-request client-side timings."""
import statistics

from .percentile import percentile

KEYS = ("ttft_ms", "tpot_ms", "e2el_ms")


def limits_for(record: dict, slo, by_workload: dict):
    return by_workload.get(record.get("workload"), slo)


def meets(record: dict, limit) -> bool:
    return record["ok"] and all(record[k] <= getattr(limit, k.replace("_ms", "_p95_ms")) for k in KEYS)


def summarize(records: list[dict], wall_s: float, slo, by_workload: dict | None = None) -> dict:
    by_workload = by_workload or {}
    ok = [r for r in records if r["ok"]]
    good = [r for r in ok if meets(r, limits_for(r, slo, by_workload))]
    n = len(records)
    out = {
        "requests": n, "completed": len(ok), "failed": n - len(ok), "wall_s": wall_s,
        "error_rate": (n - len(ok)) / n if n else 1.0,
        "throughput_rps": len(ok) / wall_s if wall_s else 0,
        "goodput_rps": len(good) / wall_s if wall_s else 0,
        "slo_attainment_pct": 100 * len(good) / n if n else 0,
        "output_tokens": sum(r["output_tokens"] for r in ok),
    }
    out["output_tokens_per_s"] = out["output_tokens"] / wall_s if wall_s else 0
    for key in KEYS:
        for p in (50, 95, 99):
            out[f"{key[:-3]}_p{p}_ms"] = percentile([r[key] for r in ok], p)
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
    return out


def aggregate(runs: list[dict]) -> dict:
    """Mean of each numeric field over repeat runs, plus the goodput spread."""
    out = {}
    for key in runs[0]:
        if key == "slo_violations":
            out[key] = sorted({v for r in runs for v in r[key]})
            continue
        vals = [r[key] for r in runs if isinstance(r[key], (int, float))]
        out[key] = statistics.fmean(vals) if vals else None
    goodputs = [r["goodput_rps"] for r in runs]
    out["goodput_std"] = statistics.stdev(goodputs) if len(goodputs) > 1 else 0.0
    out["runs"] = len(runs)
    return out


def shared_prefix_fraction(rows: list[dict], head: int = 200) -> float:
    """Share of requests whose first `head` characters repeat in the workload."""
    heads = [str(r.get("prompt") or r.get("messages"))[:head] for r in rows]
    counts = {}
    for h in heads:
        counts[h] = counts.get(h, 0) + 1
    return sum(c for c in counts.values() if c > 1) / len(heads)
