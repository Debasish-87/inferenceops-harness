def fmt(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out)


def optional(store, rel):
    return store.read(rel) if (store.root / rel).exists() else None


def load_point(x: dict) -> str:
    return f"{x['concurrency']} users" if x["concurrency"] else f"{x['rate']} req/s"


def limitations(store, cfg, base) -> list[str]:
    hw = optional(store, "environment/hardware.json") or {}
    gpus = [g[0] for g in hw.get("gpus", [])]
    w = cfg.workload
    env = ("Environment: Kaggle shared VM with session and quota limits; noisy neighbours affect timings."
           if hw.get("kaggle") else
           "Environment: results hold for this host, software versions and config only.")
    measurement = (f"Measurement: {w.num_requests} requests x {w.runs} run(s) per load point "
                   f"({'screening size; use 3000 for final claims' if w.num_requests < 3000 else 'final size'}).")
    data = {"synthetic": "Data: the workload is synthetic, not client traffic.",
            "client_logs": "Data: the workload comes from client logs for one period and may not cover peaks.",
            "unspecified": "Data: workload origin not declared (set workload.source)."}[w.source]
    if any("T4" in g.split() for g in gpus):
        hardware = "Hardware: NVIDIA T4 has no BF16, FP8 hardware or FlashAttention-2 support."
    elif gpus:
        hardware = f"Hardware: measured on {', '.join(sorted(set(gpus)))} only."
    else:
        hardware = "Hardware: no local GPU was detected, so GPU and energy data are absent."
    out = [env, measurement, data, hardware,
           f"Cost: {cfg.cost.note} ({cfg.cost.provider}, {cfg.cost.rate_date}).",
           "Latency is measured at the load generator and includes network time."]
    if base:
        if w.num_requests * cfg.slo.error_rate_max < 1:
            out.append("Sample is too small to resolve the error-rate limit: one failure breaches it.")
        if not base.get("quality_measured"):
            out.append("Quality was NOT measured on the baseline.")
        if base["mode"] != "self":
            out.append("Client config is as declared by the engineer, not read from the server.")
        if base.get("stopped"):
            out.append(base["stopped"])
    if (store.root / "baseline/quality.json").exists():
        if skipped := store.read("baseline/quality.json").get("skipped"):
            out.append(f"{len(skipped)} eval item(s) could not be scored.")
    if not (store.root / "reliability/results.json").exists():
        out.append("Reliability tests were not run.")
    elif store.read("reliability/results.json")["timebox_hit"]:
        out.append("Reliability tests stopped at the timebox and are incomplete.")
    return out


def limitations_section(items: list[str]) -> list[str]:
    if not items:
        raise ValueError("a report needs a non-empty Limitations section")
    return ["", "## Limitations", ""] + [f"- {x}" for x in items]
