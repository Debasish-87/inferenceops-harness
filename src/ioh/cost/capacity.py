"""Highest SLO-passing request rate per server, then servers and monthly cost for a target."""
import math

from ..core import timebox

HOURS_PER_MONTH = 730


def size(rate, cfg) -> dict:
    cost = cfg.cost
    if not (rate and cost.target_rps):
        return {"max_slo_rps": rate, "servers": None, "usd_per_month": None}
    servers = math.ceil(cost.target_rps / (rate * cost.target_utilisation))
    return {"max_slo_rps": rate, "servers": servers,
            "usd_per_month": servers * cost.gpu_hourly_usd * HOURS_PER_MONTH}


def run_capacity(h, flags_by_name: dict) -> dict:
    base = h.store.read("baseline/summary.json")
    knee = base["knee_rate_rps"] or h.cfg.optimization.eval_rate_rps
    rates = sorted(h.cfg.workload.rates_rps) or ([round(knee * f, 3) for f in (0.75, 1, 1.25, 1.5, 2)]
                                                 if knee else [])
    if not rates:
        raise RuntimeError("set workload.rates_rps: no knee to derive rates from")
    out = {"rates": rates, "target_rps": h.cfg.cost.target_rps, "configs": {}}
    for name, flags in flags_by_name.items():
        best, stopped = None, False
        try:
            h.server.apply_flags(flags)
            for rate in rates:
                m, _ = h.measure(h.server, f"capacity/{name}/rate_{rate}", rate=rate,
                                 runs=h.cfg.optimization.runs_per_trial)
                if not h.passes(m):
                    break
                best = rate
        except timebox.TimeboxExceeded:
            stopped = True
        finally:
            h.server.stop()
        out["configs"][name] = {"flags": flags, **size(best, h.cfg), "incomplete": stopped,
                                "lower_bound": best == rates[-1]}
    h.store.write("capacity/results.json", out)
    return out
