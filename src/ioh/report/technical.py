"""Reproducible appendix."""
import json

from .common import fmt, limitations, limitations_section, load_point, optional, table


def composite(m: dict, pass_rate) -> dict:
    """Report-time economics. Undefined (None) without a quality verdict or when it failed."""
    gpus = m.get("gpu_count") or 1
    usd, wh = m.get("cost_per_1m_output_tokens"), (m.get("gpu") or {}).get("energy_wh_per_1k_tokens")
    return {"dollars_per_correct_answer": usd / pass_rate if usd is not None and pass_rate else None,
            "joules_per_correct_answer": wh * 3600 / pass_rate if wh and pass_rate else None,
            "goodput_per_gpu": m["goodput_rps"] / gpus,
            "slo_attainment_per_gpu": m["slo_attainment_pct"] / gpus}


def composite_section(cfg, base, trials) -> list[str]:
    measured = [(load_point(x), x) for x in base["sweep"]]
    if trials:
        measured += [("trials: baseline replica", trials["baseline_replica"]),
                     ("trials: final", trials["final"])]
    rows = []
    for name, m in measured:
        d = composite(m, 1.0 if cfg.quality.enabled and base.get("quality_measured") else None)
        r = m.get("reliability") or {}
        c = m.get("slo_compliance") or {}
        rows.append([name, fmt(d["goodput_per_gpu"], 3), fmt(d["dollars_per_correct_answer"], 3),
                     fmt(d["joules_per_correct_answer"], 1), fmt(r.get("timeout_rate"), 2),
                     fmt(c.get("slo_ttft_violation_pct"), 1), fmt(c.get("slo_tpot_violation_pct"), 1),
                     fmt(c.get("slo_e2el_violation_pct"), 1)])
    return ["", "## Economics and SLO breakdown", "",
            table(["Measurement", "Goodput/GPU", "USD per 1M (quality-passed)", "Joules per 1k (quality-passed)",
                   "Timeout %", "TTFT viol %", "TPOT viol %", "E2E viol %"], rows),
            "", "All per-run metrics are in each `seed*.json`."]


def render(store, cfg, base, trials) -> str:
    rel = optional(store, "reliability/results.json")
    L = [f"# {cfg.client}: technical appendix ({cfg.engagement_id})", "",
         f"Config hash: `{store.config_hash}`", f"Version pins: `{store.pins}`", "",
         "## Declared baseline config", "", "```json",
         json.dumps(base["declared_config"], indent=2), "```", "", "## Baseline sweep", "",
         table(["Load", "Goodput rps", "SLO %", "TTFT p95", "TPOT p95", "E2E p95", "Errors", "Evidence"],
               [[load_point(x), fmt(x["goodput_rps"]), fmt(x["slo_attainment_pct"], 1),
                 fmt(x["ttft_p95_ms"], 0), fmt(x["tpot_p95_ms"], 1), fmt(x["e2el_p95_ms"], 0),
                 fmt(x["error_rate"], 4), f"`{x['evidence']}`"] for x in base["sweep"]])]
    if base["open_loop"]:
        L += ["", "## Open-loop (Poisson)", "",
              table(["Rate rps", "Goodput rps", "SLO %", "Evidence"],
                    [[x["rate"], fmt(x["goodput_rps"]), fmt(x["slo_attainment_pct"], 1),
                      f"`{x['evidence']}`"] for x in base["open_loop"]])]
    if base["client_check"]["rows"]:
        L += ["", "## Client-reported vs measured", ""]
        if base["client_check"]["reproduced"] is False:
            L += ["**Client numbers could not be reproduced.**", ""]
        L.append(table(["Metric", "Reported", "Measured", "Delta %", "Reproduced"],
                       [[r["metric"], r["reported"], fmt(r["measured"]), fmt(r["delta_pct"], 1),
                         "yes" if r["reproduced"] else "no"] for r in base["client_check"]["rows"]]))
    L += ["", "## Diagnosis", ""]
    L += [f"- **{d['recipe']}**: {d['diagnosis']} ({'; '.join(d['evidence'])})"
          for d in base["diagnosis"]] or ["- No recipe trigger fired."]
    if trials:
        L += ["", "## Trials", "",
              table(["Recipe", "Lever", "Value", "Result", "Reason", "Evidence"],
                    [[t["recipe"], t.get("lever", ""), t.get("value", ""), t["status"],
                      "; ".join(t.get("reasons", [])), t.get("evidence", "")] for t in trials["trials"]]),
              "", "Full history: `trials/rejection_log.md`.", "", "Final config:", "```json",
              json.dumps(trials["final_config"], indent=2), "```"]
    if rel:
        L += ["", "## Reliability (`reliability/results.json`)", ""]
        L += [f"- {k}: HTTP {v['status']}, {'pass' if v['passed'] else 'FAIL'}"
              for k, v in rel.get("errors", {}).items()]
        if "cancel" in rel:
            L.append(f"- cancel: {'pass' if rel['cancel']['passed'] else 'FAIL'}")
        L += [f"- overload {o['multiplier']}x: error rate {fmt(o['error_rate'], 4)}, goodput "
              f"{fmt(o['goodput_rps'])} rps, alive: {o['server_alive_after']}" for o in rel.get("overload", [])]
        if "soak" in rel:
            L.append(f"- soak {fmt(rel['soak']['minutes'], 1)} min: error rate {fmt(rel['soak']['error_rate'], 4)}")
        if "recovery" in rel:
            L.append(f"- restart recovery: {fmt(rel['recovery']['seconds'], 1)} s")
    if cap := optional(store, "capacity/results.json"):
        L += ["", "## Capacity and cost (`capacity/results.json`)", "",
              table(["Config", "Max SLO req/s", "Servers for target", "USD per month", "Note"],
                    [[n, fmt(v["max_slo_rps"]), fmt(v["servers"]), fmt(v["usd_per_month"], 0),
                      "incomplete" if v["incomplete"] else "at least this" if v["lower_bound"] else ""]
                     for n, v in cap["configs"].items()])]
    L += composite_section(cfg, base, trials)
    L += limitations_section(limitations(store, cfg, base))
    L += ["", "## Evidence index", "",
          table(["File", "sha256 (first 16)"],
                [[f"`{f}`", h[:16]] for f, h in sorted(store.indexed().items())
                 if not f.startswith("reports/")]),
          "", "Check with `ioh verify --evidence <results folder>`."]
    return "\n".join(L) + "\n"
