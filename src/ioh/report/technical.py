"""Reproducible appendix."""
import json

from .common import fmt, limitations, limitations_section, load_point, optional, table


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
    L += limitations_section(limitations(store, cfg, base))
    L += ["", "## Evidence index", "",
          table(["File", "sha256 (first 16)"],
                [[f"`{f}`", h[:16]] for f, h in sorted(store.indexed().items())
                 if not f.startswith("reports/")]),
          "", "Check with `ioh verify --evidence <results folder>`."]
    return "\n".join(L) + "\n"
