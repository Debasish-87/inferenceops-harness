"""Bad input, cancellation, overload, soak, restart. Only on a harness-managed server."""
import asyncio
import time

import httpx

from .. import metrics
from ..core import timebox
from ..loadgen import one, run_load
from ..production.export import final_flags


def cancel_test(h, ep) -> dict:
    async def go():
        async with httpx.AsyncClient(base_url=ep.url, headers=ep.headers) as client:
            task = asyncio.create_task(one(client, ep.model, h.rows[0], 30))
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(go())
    records, _, _ = run_load(ep, h.rows, n=2)
    return {"passed": len(records) == 2 and all(x["ok"] for x in records)}


def bad_input(ep, oversized_tokens: int) -> dict:
    cases = {"empty_messages": {"model": ep.model, "messages": []},
             "wrong_model": {"model": "no-such-model", "prompt": "hi"},
             "oversized": {"model": ep.model, "prompt": "word " * oversized_tokens, "max_tokens": 16}}
    out = {}
    for name, body in cases.items():
        timebox.check()
        path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
        try:
            code = ep.post(path, body, min(30, timebox.left())).status_code
        except httpx.HTTPError as e:
            code = type(e).__name__
        alive = ep.healthy()
        out[name] = {"status": code, "server_alive_after": alive,
                     "passed": isinstance(code, int) and 400 <= code < 500 and alive}
    return out


def run_reliability(h) -> dict:
    c, r, store = h.cfg, h.cfg.reliability, h.store
    if not h.server:
        raise RuntimeError("reliability tests run only on a harness-managed server")
    base = store.read("baseline/summary.json")
    if base["inputs_hash"] != h.inputs_hash():
        raise RuntimeError("config changed since the baseline: use a new engagement_id")
    if (store.root / "trials/results.json").exists():
        rate = store.read("trials/results.json")["eval_rate_rps"]
    else:
        rate = None
    flags, _ = final_flags(h)
    knee = base["knee_rate_rps"] or rate or base["peak_throughput_rps"]
    ep, out = h.server, {"flags": flags, "knee_rate_rps": knee, "timebox_hit": False}
    timeout = c.workload.request_timeout_s

    def summary(records, wall):
        return {"server_alive_after": ep.healthy(),
                **metrics.summarize(records, wall, c.slo, c.slo_by_workload)}

    try:
        ep.apply_flags(flags)
        out["errors"] = bad_input(ep, r.oversized_prompt_tokens)
        out["cancel"] = cancel_test(h, ep)
        out["overload"] = []
        for mult in r.overload_multipliers:
            records, wall, _ = run_load(ep, h.rows, n=r.overload_requests, rate=knee * mult,
                                        timeout=timeout)
            out["overload"].append({"multiplier": mult, **summary(records, wall)})
        if r.soak_duration_min:
            duration = min(r.soak_duration_min * 60, timebox.left() * 0.8)
            records, wall, _ = run_load(ep, h.rows, rate=max(knee * 0.8, 0.1),
                                        duration_s=duration, timeout=timeout)
            out["soak"] = {"minutes": wall / 60, **summary(records, wall)}
        if r.recovery:
            t0 = time.monotonic()
            ep.apply_flags(flags)
            records, _, _ = run_load(ep, h.rows, n=3, concurrency=1)
            out["recovery"] = {"seconds": time.monotonic() - t0,
                               "passed": len(records) == 3 and all(x["ok"] for x in records)}
    except timebox.TimeboxExceeded:
        out["timebox_hit"] = True
        store.log("timebox_reached", stage="reliability")
    finally:
        ep.stop()
    store.write("reliability/results.json", out)
    return out
