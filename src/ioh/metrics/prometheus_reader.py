"""Server /metrics, used only for diagnosis."""
import re
import statistics

LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{.*\})?\s+([-+\d.eEinfNa]+)(?:\s+\d+)?$")


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every series of the same name across label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
            except ValueError:
                pass
    return out


def gauge_max(text: str, name: str):
    """Highest value across label sets (e.g. one KV cache per engine)."""
    vals = [float(m.group(2)) for line in text.splitlines()
            if (m := LINE.match(line.strip())) and m.group(1) == name]
    return max(vals) if vals else None


def signals(samples: list[str]) -> dict:
    """samples = /metrics snapshots taken before, during and after a load run."""
    samples = [s for s in samples if s]
    if len(samples) < 2:
        return {}
    first, last = parse_prometheus(samples[0]), parse_prometheus(samples[-1])

    def delta(name):
        if name not in last:
            return None
        return last[name] - first.get(name, 0.0)

    out = {}
    kv = [v for s in samples for n in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
          if (v := gauge_max(s, n)) is not None]
    if kv:
        out["kv_cache_usage_perc"] = out["kv_cache_usage_perc_max"] = max(kv)
        out["kv_cache_usage_perc_avg"] = statistics.fmean(kv)
    during = samples[1:-1] or samples      # idle snapshots would dilute the mean
    waiting = [p["vllm:num_requests_waiting"] for s in during
               if "vllm:num_requests_waiting" in (p := parse_prometheus(s))]
    if waiting:        # the unsuffixed key stays the mean: recipe triggers depend on it
        out["num_requests_waiting"] = out["num_requests_waiting_avg"] = statistics.fmean(waiting)
        out["num_requests_waiting_max"] = max(waiting)
    running = [p["vllm:num_requests_running"] for s in during
               if "vllm:num_requests_running" in (p := parse_prometheus(s))]
    if running:
        out["num_requests_running_avg"] = statistics.fmean(running)
        out["num_requests_running_max"] = max(running)
    if (d := delta("vllm:num_preemptions_total")) is not None:
        out["num_preemptions_total"] = d
    parts = {k: delta(f"vllm:request_{k}_time_seconds_sum") for k in ("queue", "prefill", "decode")}
    total = sum(v for v in parts.values() if v)
    if total:
        for k, v in parts.items():
            if v is not None:
                out[f"{k}_time_share"] = v / total
    q, h = delta("vllm:prefix_cache_queries_total"), delta("vllm:prefix_cache_hits_total")
    if q is not None:
        out["prefix_cache_queries"], out["prefix_cache_hits"] = q, h or 0
    if q:
        out["prefix_cache_hit_rate"] = (h or 0) / q
    return out
