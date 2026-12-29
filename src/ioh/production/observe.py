"""Read-only production observation from vLLM /metrics. Only HTTP GET; no inference requests."""
import os
import re
import time
from pathlib import Path

import httpx

from .. import metrics
from ..trials import recipes

SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)")
LABEL_LE = re.compile(r'(?:^|,)le="([^"]+)"')
HISTOGRAMS = {
    "ttft_s": "vllm:time_to_first_token_seconds",
    "inter_token_s": "vllm:inter_token_latency_seconds",
    "e2e_s": "vllm:e2e_request_latency_seconds",
    "queue_s": "vllm:request_queue_time_seconds",
    "prompt_tokens": "vllm:request_prompt_tokens",
    "output_tokens": "vllm:request_generation_tokens",
}


def buckets(text: str, name: str) -> dict[float, float]:
    out: dict[float, float] = {}
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if m and m.group(1) == name + "_bucket" and (le := LABEL_LE.search(m.group(2) or "")):
            bound = float(le.group(1))
            out[bound] = out.get(bound, 0.0) + float(m.group(3))
    return out


def window(first: str, last: str, name: str) -> list[tuple[float, float, float]]:
    """(low, high, count) per bucket for events between two snapshots."""
    a, b = buckets(first, name), buckets(last, name)
    out, low, seen = [], 0.0, 0.0
    for high in sorted(b):
        total = max(0.0, b[high] - a.get(high, 0.0))
        out.append((low, high, max(0.0, total - seen)))
        low, seen = high, max(seen, total)
    return out


def quantile(win: list[tuple], q: float):
    """Linear interpolation inside the bucket, like Prometheus histogram_quantile."""
    total = sum(c for _, _, c in win)
    if not total:
        return None
    need, run = q * total, 0.0
    for low, high, count in win:
        if count and run + count >= need:
            return low if high == float("inf") else low + (high - low) * (need - run) / count
        run += count
    return win[-1][0]


def analyse(snapshots: list[tuple[float, str]], slo) -> dict:
    """snapshots = [(unix_time, metrics_text)], oldest first."""
    if len(snapshots) < 2:
        raise ValueError("need at least two metrics snapshots")
    (t0, first), (t1, last) = snapshots[0], snapshots[-1]
    a, b = metrics.parse_prometheus(first), metrics.parse_prometheus(last)
    if b.get("vllm:request_success_total", 0) < a.get("vllm:request_success_total", 0):
        raise ValueError("counters went backwards (server restarted): observe again")
    seconds = max(t1 - t0, 1e-9)
    done = b.get("vllm:request_success_total", 0) - a.get("vllm:request_success_total", 0)
    peak = max(((metrics.parse_prometheus(y).get("vllm:request_success_total", 0)
                 - metrics.parse_prometheus(x).get("vllm:request_success_total", 0)) / max(ty - tx, 1e-9)
                for (tx, x), (ty, y) in zip(snapshots, snapshots[1:])), default=0)
    wins = {k: window(first, last, v) for k, v in HISTOGRAMS.items()}
    latency = {f"{k}_p{int(q * 100)}": quantile(w, q) for k, w in wins.items() for q in (0.5, 0.95, 0.99)}
    signals = metrics.signals([s for _, s in snapshots])
    signals.setdefault("shared_prefix_fraction", signals.get("prefix_cache_hit_rate", 0.0))
    for ours, key, limit in (("ttft_slo_ratio", "ttft_s_p95", slo.ttft_p95_ms),
                             ("tpot_slo_ratio", "inter_token_s_p95", slo.tpot_p95_ms)):
        if latency[key] is not None:
            signals[ours] = latency[key] * 1000 / limit
    running = [v for _, s in snapshots
               if (v := metrics.parse_prometheus(s).get("vllm:num_requests_running")) is not None]
    diagnosis = []
    for path in sorted(recipes.RECIPE_DIR.glob("*.yaml")):
        r = recipes.load_recipe(path.stem)
        if hits := recipes.matched(r, signals):
            diagnosis.append({"recipe": r.name, "diagnosis": r.diagnosis, "evidence": hits})
    warnings = []
    if done < 200:
        warnings.append(f"only {done:.0f} finished requests: percentiles are weak, observe longer")
    if not any(sum(c for *_, c in w) for w in wins.values()):
        warnings.append("no latency histograms found: check the URL and the vLLM version")
    return {"window_s": seconds, "requests": done, "mean_rps": done / seconds, "peak_rps": peak,
            "latency": latency, "signals": signals,
            "max_running": max(running, default=None),
            "preemptions": signals.get("num_preemptions_total"),
            "histograms": {k: [[lo, "inf" if hi == float("inf") else hi, c] for lo, hi, c in wins[k]]
                           for k in ("prompt_tokens", "output_tokens")},
            "diagnosis": diagnosis, "warnings": warnings}


def collect(cfg_prod, store) -> list[tuple[float, str]]:
    key = os.environ.get(cfg_prod.auth_env) if cfg_prod.auth_env else None
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    end, snaps = time.monotonic() + cfg_prod.duration_min * 60, []
    run = int(time.time())
    while True:
        texts = []
        for url in cfg_prod.metrics_urls:
            try:
                r = httpx.get(url, headers=headers, timeout=10)
                r.raise_for_status()
                texts.append(r.text)
            except httpx.HTTPError as e:
                store.log("scrape_failed", url=url, error=type(e).__name__)
        if len(texts) == len(cfg_prod.metrics_urls):      # never mix partial replica sets
            now, text = time.time(), "\n".join(texts)
            snaps.append((now, text))
            store.text(f"observe/{run}/{now:.3f}.prom", text)
        if time.monotonic() >= end:
            return snaps
        time.sleep(min(cfg_prod.interval_s, max(0.0, end - time.monotonic())))


def load_snapshots(folder: str) -> list[tuple[float, str]]:
    """Files named <unix_time>.prom, e.g. exported by the client's own cron job."""
    files = sorted(Path(folder).glob("*.prom"), key=lambda p: float(p.stem))
    return [(float(p.stem), p.read_text()) for p in files]
