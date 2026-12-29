"""One page for the person who pays."""
from .common import fmt, limitations, limitations_section, load_point


def render(store, cfg, base, trials) -> str:
    L = [f"# {cfg.client}: executive summary ({cfg.engagement_type}, {cfg.engagement_id})", ""]
    ok = [x for x in base["sweep"] if x["slo_attainment_pct"] >= cfg.slo.goodput_min_pct
          and x["error_rate"] <= cfg.slo.error_rate_max]
    L.append(f"- Baseline peak throughput: {fmt(base['peak_throughput_rps'])} req/s "
             "(`baseline/summary.json`).")
    L.append(f"- Highest tested load meeting the SLO: {load_point(ok[-1])} (`{ok[-1]['evidence']}`)."
             if ok else "- No tested load point met the SLO (`baseline/summary.json`).")
    if base["client_check"]["reproduced"] is False:
        L.append("- **Client numbers could not be reproduced** (details in `technical.md`).")
    if trials:
        a, b = trials["baseline_replica"], trials["final"]
        won = sum(t["status"] == "accepted" for t in trials["trials"])
        L.append(f"- Goodput at {trials['eval_rate_rps']} req/s offered: {fmt(a['goodput_rps'], 3)} to "
                 f"{fmt(b['goodput_rps'], 3)} req/s with {won} accepted change(s) (`trials/results.json`).")
        L.append(f"- Cost per 1M output tokens: ${fmt(a['usd_per_1m_output_tokens'], 3)} to "
                 f"${fmt(b['usd_per_1m_output_tokens'], 3)} (`trials/results.json`).")
        if trials.get("started_from"):
            L.append(f"- Includes the human-approved change from `{trials['started_from']}`.")
        if pending := sum(t["status"] == "pending_human_review" for t in trials["trials"]):
            L.append(f"- {pending} change(s) await blind A/B review and are NOT included.")
    else:
        top = base["diagnosis"][0]["diagnosis"] if base["diagnosis"] else "no recipe trigger fired"
        L.append(f"- Main finding: {top} (`baseline/summary.json`).")
    L += limitations_section(limitations(store, cfg, base))
    L += ["", "Details: `technical.md`, `comparison.md`."]
    return "\n".join(L) + "\n"
