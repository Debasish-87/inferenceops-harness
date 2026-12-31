"""One lever at a time, compared with a replica of the baseline on our own hardware."""
import json
from types import SimpleNamespace

import httpx

from .. import quality
from ..quantization import report as quant_report
from ..core import timebox
from ..core.config import ServerConfig
from ..core.flags import FLAGS
from ..core.evidence import now
from ..hardware.inventory import gpu_names
from ..kernels.candidates import suggest_kernels
from ..quantization.matrix import arch_of
from ..serving import tuning
from . import approval, decision, recipes

LOG = "trials/rejection_log.md"
HEADER = ("# Rejection log\n\n| trial_id | recipe | lever | values_tried | decision | reason "
          "| evidence_path | timestamp |\n|---|---|---|---|---|---|---|---|\n")


def eval_rate(cfg, base: dict) -> float:
    """Offered load for trials: your value, else 0.9 x the measured knee."""
    if cfg.optimization.eval_rate_rps:
        return cfg.optimization.eval_rate_rps
    if not base["knee_rate_rps"]:
        raise RuntimeError("no open-loop rate met the SLO, so there is no knee: "
                           "set optimization.eval_rate_rps")
    return round(0.9 * base["knee_rate_rps"], 3)


def record(store, trial_id: str, entry: dict):
    """Append every non-accepted outcome. Earlier rows are never removed."""
    path = store.root / LOG
    old = path.read_text() if path.exists() else HEADER
    cells = [trial_id, entry["recipe"], entry.get("lever", ""), entry.get("value", ""),
             entry["status"], "; ".join(entry.get("reasons", [])), entry.get("evidence", ""), now()]
    store.text(LOG, old + "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ")
                                            for c in cells) + " |\n")


def kernel_entry(h, name: str) -> dict:
    """Manual kernel work: gate it on a measured time share. Never applied by the harness."""
    o = h.cfg.optimization
    profile, exists, suggestions = o.kernel_profile, False, []
    if profile:
        exists = h.path(profile.profile_file).is_file()
    elif o.kernel_profile_path and h.path(o.kernel_profile_path).is_file():
        data = json.loads(h.path(o.kernel_profile_path).read_text())
        suggestions = suggest_kernels(data, o.kernel_candidates or None)
        wanted = [s for s in suggestions if s["name"] in name]     # never borrow another op's share
        if wanted:
            profile, exists = SimpleNamespace(time_fraction=wanted[0]["time_fraction"],
                                              speedup=wanted[0]["assumed_speedup"]), True
    status, reason = decision.kernel_gate(profile, exists)
    if status == "rejected" and not exists:
        reason += " (run `ioh kernel-profile` to create one)"
    return {"recipe": name, "status": status, "reasons": [reason],
            "kernel_optimization_report": {
                "time_fraction": profile and profile.time_fraction, "suggestions": suggestions,
                "human_review_required": True,
                "next_step": "apply outside the harness, then measure under a new engagement_id"}}


def run_trials(h) -> dict:
    c, o, store = h.cfg, h.cfg.optimization, h.store
    base = store.read("baseline/summary.json")
    if base["inputs_hash"] != h.inputs_hash():
        raise RuntimeError("model/baseline/SLO/workload/quality changed: use a new engagement_id")
    if not h.server:
        raise RuntimeError("trials need a vLLM server the harness can restart "
                           "(a staging copy, never the client's production)")
    rate = eval_rate(c, base)
    attempt = 1 + len(list((store.root / "trials").glob("attempt_*")))
    folder = f"trials/attempt_{attempt:02d}"
    (store.root / folder).mkdir(parents=True, exist_ok=True)
    current = c.baseline.config.flags()
    log, done = [], 0

    def add(entry, trial_id="-"):
        log.append(entry)
        if entry["status"] != "accepted":
            record(store, f"a{attempt:02d}-{trial_id}", entry)
        store.log("trial", **{k: entry.get(k) for k in ("recipe", "lever", "value", "status", "reasons")})

    def evaluate(flags, tag):
        # flags the client already runs through extra_flags are allowed; new unknown names are not
        extras = set(c.baseline.config.flags()) - set(FLAGS)
        ServerConfig.model_validate({k: v for k, v in flags.items() if k != "model" and k not in extras})
        try:
            h.server.apply_flags(flags)
            m, _ = h.measure(h.server, tag, rate=rate, runs=o.runs_per_trial)
            return {**m, **h.cost(m)}, h.quality_of(h.server, tag)
        finally:
            h.server.stop()

    def save():
        result = {"eval_rate_rps": rate, "attempt": attempt, "baseline_replica": replica,
                  "started_from": approved and approved["trial"],
                  "final": prev, "final_config": current, "trials": log}
        store.write(f"{folder}/results.json", result)
        store.write("trials/results.json", result)
        return result

    approved = approval.current(store, h.inputs_hash())
    with timebox.box(c.timeboxes.per_trial_hours * 3600):
        prev, base_q = evaluate(current, f"{folder}/000_baseline_replica")
    replica = dict(prev)
    if approved:      # e.g. the approved quantized model: now tune serving on top of it
        current = dict(approved["flags"])
        with timebox.box(c.timeboxes.per_trial_hours * 3600):
            prev, _ = evaluate(current, f"{folder}/000_approved_start")
    if h.passes(prev) and prev["slo_attainment_pct"] >= 100 - o.min_gain_pct:
        add({"recipe": "-", "status": "no_headroom", "reasons": [
            f"baseline already meets the SLO at {rate} req/s, so no change can show a "
            f"{o.min_gain_pct}% goodput gain; set optimization.eval_rate_rps higher"]})
        return save()

    arches = {arch_of(g) for g in gpu_names()}
    for name in tuning.expand_recipes(c):
        recipe = recipes.load_recipe(name)
        if recipe.kind == "manual":
            entry = kernel_entry(h, name)
            add(entry)
            continue
        # after an approval the baseline signals are stale: your recipes_allowed decides
        if not (approved or o.force_recipes or recipes.matched(recipe, base["signals"])):
            add({"recipe": name, "status": "skipped", "reasons": ["trigger not met"]})
            continue
        used = 0
        for lever in recipe.trials:
            values = o.value_overrides.get(name, {}).get(lever.lever, lever.values)
            if not values:
                add({"recipe": name, "lever": lever.lever, "status": "skipped",
                     "reasons": ["no values: set optimization.value_overrides" + (
                         f".{name}.model (run `ioh quantize-prepare`)" if lever.lever == "model" else "")]})
            for value in values:
                if current.get(lever.lever) == value:
                    continue
                if done >= o.max_total_trials or used >= o.max_trials_per_recipe or timebox.left() <= 0:
                    add({"recipe": name, "lever": lever.lever, "value": value, "status": "not_run",
                         "reasons": ["trial/time limit reached"]})
                    continue
                done, used = done + 1, used + 1
                flags = {**current, **lever.with_flags, lever.lever: value}
                tag = f"{folder}/{done:03d}_{name}_{lever.lever}"
                warnings = tuning.check_interactions(current, flags, arches) if o.flag_interaction_checks else []
                entry = {"recipe": name, "lever": lever.lever, "value": value, "warnings": warnings,
                         "changes": tuning.flag_diff(current, flags),
                         "previous": current.get(lever.lever, "not set"), "evidence": tag, "flags": flags}
                try:
                    with timebox.box(c.timeboxes.per_trial_hours * 3600):
                        m, q = evaluate(flags, tag)
                    gate = None
                    if c.quality.enabled:
                        if q is None or base_q is None:
                            gate = {"passed": False, "reason": "quality could not be measured"}
                        else:
                            gate = quality.compare(base_q, q, c.quality, method=quant_report.method_of(flags, name))
                    d = decision.decide(prev, m, c.slo, gate, o.min_gain_pct)
                    status = "accepted" if d["accept"] else "rejected"
                    if d["accept"] and (recipe.changes_model or decision.changes_weights(current, flags)):
                        n = quality.write_blind_ab(base_q, q, store.root / tag) if q and base_q else 0
                        status = "pending_human_review"
                        d["reasons"].append(f"blind A/B review required ({n} long outputs)")
                    elif d["accept"] and decision.narrows_service(current, flags):
                        status = "pending_human_review"
                        d["reasons"].append("limits what requests the service accepts: needs `ioh approve`")
                    entry.update(status=status, reasons=d["reasons"], metrics=m, quality=gate,
                                 goodput_gain_pct=d["goodput_gain_pct"])
                    if recipe.changes_model and lever.lever == "model":
                        entry["quantization_report"] = quant_report.build(
                            c, name, flags, gate, status)
                    if status == "accepted":
                        current, prev = flags, m
                except (RuntimeError, ValueError, httpx.HTTPError) as e:
                    entry.update(status="failed", reasons=[str(e)])
                add(entry, f"{done:03d}")
                save()
    return save()
