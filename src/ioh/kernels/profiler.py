"""Op time shares from a torch profiler trace, using vLLM's /start_profile and /stop_profile.

Fractions are shares of GPU kernel time (or of the listed ops), not of request wall time,
so Amdahl bounds from them are optimistic."""
import gzip
import json
import time
from pathlib import Path

from ..loadgen import run_load


def parse_profile(path: str, top: int = 25) -> dict:
    """Accepts a Chrome/torch trace (.json or .json.gz) or {"ops": [{"name", "time_us"}]}."""
    p = Path(path)
    try:
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError):
        return {}
    if isinstance(doc, dict) and "ops" in doc:
        events = [(o["name"], o.get("time_us", o.get("time_fraction", 0))) for o in doc["ops"]]
    else:
        items = doc.get("traceEvents", []) if isinstance(doc, dict) else doc
        events = [(e["name"], e.get("dur", 0)) for e in items
                  if e.get("cat", "").lower() in ("kernel", "gpu_memcpy")]
    totals: dict[str, float] = {}
    for name, t in events:
        totals[name] = totals.get(name, 0) + t
    whole = sum(totals.values())
    if not whole:
        return {}
    ops = sorted(totals.items(), key=lambda x: -x[1])[:top]
    return {"ops": [{"name": n, "time_fraction": t / whole} for n, t in ops], "source": str(p)}


def merge(profiles: list[dict]) -> dict:
    """Average op shares over several trace files (one per worker)."""
    profiles = [p for p in profiles if p]
    totals: dict[str, float] = {}
    for p in profiles:
        for op in p["ops"]:
            totals[op["name"]] = totals.get(op["name"], 0) + op["time_fraction"] / len(profiles)
    return {"ops": [{"name": n, "time_fraction": f} for n, f in sorted(totals.items(), key=lambda x: -x[1])]} \
        if totals else {}


def capture(h, seconds: float, trace_dir: Path) -> dict:
    """Restart the managed server with profiling on, send load for `seconds`, parse the traces."""
    trace_dir = (Path(trace_dir) / str(int(time.time()))).resolve()     # never mix in old traces
    trace_dir.mkdir(parents=True, exist_ok=True)
    flags = {**h.cfg.baseline.config.flags(),
             "profiler_config": {"profiler": "torch", "torch_profiler_dir": str(trace_dir)}}
    ep = h.server
    try:
        ep.apply_flags(flags)
        if ep.post("/start_profile", {}, 60).status_code != 200:
            return {}
        run_load(ep, h.rows, duration_s=seconds, concurrency=4, timeout=h.cfg.workload.request_timeout_s)
        ep.post("/stop_profile", {}, 600)
    finally:
        ep.stop()
    return merge([parse_profile(str(f)) for f in trace_dir.rglob("*.json*")])
