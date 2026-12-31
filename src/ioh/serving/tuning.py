"""Which flags interact, which bundle fits which signal, and whether each accepted change still pays."""
from ..core.flags import FLAGS
from ..trials import recipes


def bundle(flags, signals, note, *recipe_names, impact=1):
    return {"flags": flags, "applicable_signals": signals, "interaction_notes": note,
            "recipes": list(recipe_names), "impact": impact}


BUNDLES = {
    "memory_pressure": bundle(
        ["gpu_memory_utilization", "max_num_seqs", "max_num_batched_tokens", "kv_cache_memory_bytes"],
        {"kv_cache_usage_perc": 0.85, "num_preemptions_total": 0},
        "All four decide how much KV cache each running sequence gets.",
        "memory_pressure_resolution", "kv_cache_pressure", impact=5),
    "admission_control": bundle(
        ["max_num_queued_reqs", "max_num_queued_tokens", "max_num_seqs"], {"num_requests_waiting": 5},
        "Bounding the queue trades waiting time for rejected requests (503).",
        "admission_control", "queue_bottleneck", impact=4),
    "prefill_fairness": bundle(
        ["long_prefill_token_threshold", "enable_chunked_prefill", "max_num_batched_tokens"],
        {"prefill_time_share": 0.1, "ttft_slo_ratio": 0.8},
        "Prefill and decode share one token budget per step.",
        "chunked_prefill_tuning", "long_prefill_fairness", "prefill_heavy", impact=4),
    "decode_speed": bundle(
        ["enforce_eager", "optimization_level", "max_cudagraph_capture_size", "async_scheduling"],
        {"tpot_slo_ratio": 0.8, "decode_time_share": 0.5},
        "Graph capture and scheduling overlap set the per-step overhead.",
        "cuda_graph_tuning", "async_scheduling", "decode_slow", impact=3),
    "cache_locality": bundle(
        ["enable_prefix_caching", "block_size", "prefix_caching_hash_algo"],
        {"shared_prefix_fraction": 0.3}, "Reuse depends on shared prefixes and block granularity.",
        "prefix_reuse", impact=3),
    "latency_sensitivity": bundle(
        ["scheduling_policy", "max_num_queued_reqs", "max_num_queued_tokens"],
        {"queue_time_share": 0.2},
        "priority scheduling does nothing unless the client sends request priorities.",
        "priority_scheduling", impact=2),
    "parallelism": bundle(
        ["tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size", "enable_expert_parallel"],
        {"num_requests_waiting": 1}, "The product of the three sizes must fit the GPU count.",
        "multi_gpu_replicas", impact=2),
}

FLAG_INTERACTIONS = {
    "max_num_seqs": "raising it may need more gpu_memory_utilization (KV cache headroom)",
    "enable_chunked_prefill": "tune together with max_num_batched_tokens (affects ITL)",
    "gpu_memory_utilization": "raising it together with max_model_len removes OOM headroom",
    "speculative_config": "a draft model needs spare VRAM",
    "data_parallel_size": "more than 1 replica needs tensor_parallel_size to fit the model per replica",
    "kv_cache_dtype": "fp8 KV cache needs Ampere or newer",
    "enforce_eager": "true disables CUDA graphs (slower decode)",
}


def check_interactions(before: dict, after: dict, arches: set | None = None) -> list[str]:
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}

    def raised(key):
        return key in changed and (after.get(key) or 0) > (before.get(key) or 0)

    out = []
    if raised("max_num_seqs") and "gpu_memory_utilization" not in changed:
        out.append(f"max_num_seqs: {FLAG_INTERACTIONS['max_num_seqs']}")
    if "enable_chunked_prefill" in changed and "max_num_batched_tokens" not in changed:
        out.append(f"enable_chunked_prefill: {FLAG_INTERACTIONS['enable_chunked_prefill']}")
    if raised("gpu_memory_utilization") and raised("max_model_len"):
        out.append(f"gpu_memory_utilization: {FLAG_INTERACTIONS['gpu_memory_utilization']}")
    if "speculative_config" in changed and after.get("speculative_config"):
        out.append(f"speculative_config: {FLAG_INTERACTIONS['speculative_config']}")
    if (after.get("data_parallel_size") or 1) > 1 and (after.get("tensor_parallel_size") or 1) > 1:
        out.append("data_parallel_size > 1 with tensor_parallel_size > 1 needs "
                   "data_parallel_size x tensor_parallel_size GPUs")
    if after.get("kv_cache_dtype", "") and "fp8" in str(after["kv_cache_dtype"]) \
            and arches and arches & {"turing", "volta", "pascal"}:
        out.append(f"kv_cache_dtype: {FLAG_INTERACTIONS['kv_cache_dtype']}")
    if "enforce_eager" in changed and after.get("enforce_eager"):
        out.append(f"enforce_eager: {FLAG_INTERACTIONS['enforce_eager']}")
    return out


def flag_diff(before: dict, after: dict) -> list[str]:
    return [f"{k}: {before.get(k, 'default')} -> {after.get(k, 'default')}"
            for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]


def marginal_gains(trials: list[dict], threshold_pct: float = 1.0) -> list[dict]:
    """Each accepted trial's gain over the accepted state before it."""
    return [{"evidence": t.get("evidence"), "change": f"{t['lever']}={t['value']}",
             "gain_pct": t["goodput_gain_pct"],
             "marginal": (t["goodput_gain_pct"] or 0) < threshold_pct}
            for t in trials if t.get("status") == "accepted"]


def plan(base: dict, cfg) -> list[dict]:
    signals, allowed = base["signals"], cfg.optimization.bundles_allowed
    out = []
    for name, b in BUNDLES.items():
        hits = [f"{k}={signals[k]:.3g} > {v}" for k, v in b["applicable_signals"].items()
                if signals.get(k) is not None and signals[k] > v]
        matched = [r for r in b["recipes"] if recipes.matched(recipes.load_recipe(r), signals)]
        if (hits or matched) and (not allowed or name in allowed):
            out.append({"bundle": name, "flags": b["flags"], "why": hits or ["recipe trigger fired"],
                        "recipes": matched or b["recipes"][:1], "note": b["interaction_notes"],
                        "warnings": [f"{f}: {FLAG_INTERACTIONS[f]}" for f in b["flags"]
                                     if f in FLAG_INTERACTIONS],
                        "score": b["impact"] * max(len(hits), 1)})
    return sorted(out, key=lambda x: -x["score"])


def plan_text(items: list[dict]) -> str:
    if not items:
        return "No bundle matches the baseline signals. Measure at a higher load before tuning."
    lines = []
    for i, x in enumerate(items, 1):
        lines += [f"{i}. {x['bundle']}  ({', '.join(x['flags'])})", f"   why: {'; '.join(x['why'])}",
                  f"   recipes: {', '.join(x['recipes'])}", f"   note: {x['note']}"]
        lines += [f"   warning: {w}" for w in x["warnings"]]
    names = list(dict.fromkeys(r for x in items for r in x["recipes"]))
    lines += ["", "Ranking is a fixed heuristic, not a predicted gain.", "optimization:",
              f"  recipes_allowed: [{', '.join(names)}]"]
    return "\n".join(lines)


def expand_recipes(cfg) -> list[str]:
    """recipes_allowed first, then the first recipe of each allowed bundle."""
    names = list(cfg.optimization.recipes_allowed)
    for b in cfg.optimization.bundles_allowed:
        if b not in BUNDLES:
            raise ValueError(f"unknown bundle {b!r}; choose from {', '.join(BUNDLES)}")
        names += [BUNDLES[b]["recipes"][0]]
    return list(dict.fromkeys(names))


def summary_text(results: dict, base_flags: dict, cfg) -> str:
    lines = ["Trials:"]
    for t in results["trials"]:
        lines.append(f"  {t['status']:22} {t['recipe']} "
                     + (f"{t['lever']}={t.get('value', '')}" if t.get("lever") else "(no change applied)"))
    gains = marginal_gains(results["trials"], cfg.optimization.marginal_gain_threshold_pct)
    lines += ["", "Marginal gain of accepted changes:"]
    lines += [f"  {g['change']}: {g['gain_pct']:+.2f}%" + ("  MARGINAL - consider reverting" if g["marginal"] else "")
              for g in gains] or ["  none"]
    a, b = results["baseline_replica"]["goodput_rps"], results["final"]["goodput_rps"]
    lines += ["", f"Cumulative goodput: {a:.3f} -> {b:.3f} rps" + (f" ({100 * (b - a) / a:+.1f}%)" if a else ""),
              "", "Config changes:"]
    lines += [f"  {d}" for d in flag_diff(base_flags, results["final_config"])] or ["  none"]
    tried = {t["recipe"] for t in results["trials"]}
    todo = [n for n, x in BUNDLES.items() if not tried & set(x["recipes"])]
    lines += ["", "Unexplored bundles: " + (", ".join(todo) or "none")]
    warnings = check_interactions(base_flags, results["final_config"])
    lines += [f"Warning: {w}" for w in warnings]
    lines.append("Next: review pending items, then run reliability." if not any(
        t["status"] == "pending_human_review" for t in results["trials"])
        else "Next: fill blind_ab.csv and run `ioh approve` for the pending trial.")
    return "\n".join(lines)


def unknown_bundle_flags() -> set[str]:
    return {f for b in BUNDLES.values() for f in b["flags"]} - set(FLAGS)
