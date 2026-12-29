"""Before/after table and a dependency-free SVG bar chart."""
from .common import fmt, table

METRICS = [("goodput_rps", "Goodput rps"), ("slo_attainment_pct", "SLO attainment %"),
           ("ttft_p95_ms", "TTFT p95 ms"), ("tpot_p95_ms", "TPOT p95 ms"),
           ("usd_per_1m_output_tokens", "USD per 1M output tokens")]


def chart(before: dict, after: dict) -> str:
    rows, y = [], 10
    for key, label in METRICS:
        a, b = before.get(key) or 0, after.get(key) or 0
        top = max(a, b) or 1
        rows.append(f'<text x="0" y="{y + 10}">{label}</text>')
        for name, value, colour in (("before", a, "#888"), ("after", b, "#2a7")):
            y += 16
            width = 300 * value / top
            rows.append(f'<rect x="0" y="{y}" width="{width:.1f}" height="12" fill="{colour}"/>'
                        f'<text x="{width + 6:.1f}" y="{y + 10}">{name} {value:.3g}</text>')
        y += 28
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="440" height="{y}" '
            f'font-family="sans-serif" font-size="11" style="background:#fff">' + "".join(rows) + "</svg>\n")


def render(store, cfg, base, trials) -> str:
    L = [f"# {cfg.client}: before / after ({cfg.engagement_id})", ""]
    if not trials:
        return "\n".join(L + ["No optimization trials were run, so there is nothing to compare."]) + "\n"
    a, b = trials["baseline_replica"], trials["final"]
    store.text("reports/comparison.svg", chart(a, b))
    L += [table(["Metric", "Baseline replica", "Final config"],
                [[label, fmt(a.get(k), 3), fmt(b.get(k), 3)] for k, label in METRICS]),
          "", "![before and after](comparison.svg)", "",
          f"Offered load {trials['eval_rate_rps']} req/s. Evidence: `trials/results.json`."]
    return "\n".join(L) + "\n"
