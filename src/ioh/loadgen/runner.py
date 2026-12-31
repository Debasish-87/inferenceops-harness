"""Streaming load generator: closed loop, Poisson open loop, bursts, timed soak."""
import asyncio
import json
import random
import time

import httpx

from ..core import timebox


def request_body(model: str, row: dict) -> tuple[str, dict]:
    body = {"model": model, "max_tokens": row.get("max_tokens", 128), "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if "ignore_eos" in row:          # synthetic traces force the observed output length
        body["ignore_eos"] = row["ignore_eos"]
    if "messages" in row:
        return "/v1/chat/completions", {**body, "messages": row["messages"]}
    return "/v1/completions", {**body, "prompt": row["prompt"]}


async def one(client: httpx.AsyncClient, model: str, row: dict, timeout: float) -> dict:
    path, body = request_body(model, row)
    start = time.perf_counter()
    first = last = None
    chunks, usage, error, done = 0, None, None, False
    gaps = []

    async def stream():
        nonlocal first, last, chunks, usage, error, done
        async with client.stream("POST", path, json=body) as r:
            if r.status_code != 200:
                error = f"http_{r.status_code}"
                return
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                msg = json.loads(payload)
                usage = msg.get("usage") or usage
                if msg.get("error"):
                    error = "stream_error"
                for c in msg.get("choices", []):
                    delta = c.get("delta") or {}
                    if c.get("text") or delta.get("content") or delta.get("reasoning_content"):
                        tick = time.perf_counter()
                        if last is not None:
                            gaps.append((tick - last) * 1000)
                        last = tick
                        first = first or last
                        chunks += 1

    try:
        await asyncio.wait_for(stream(), timeout)
    except asyncio.TimeoutError:
        error = "timeout"
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        error = type(e).__name__
    if not error and (first is None or not done):
        error = "incomplete_stream"
    if error:
        return {"ok": False, "error": error, "output_tokens": 0}
    tokens = (usage or {}).get("completion_tokens") or chunks
    return {"ok": True, "output_tokens": tokens,
            "input_tokens": (usage or {}).get("prompt_tokens"),
            "itl_ms": sum(gaps) / len(gaps) if gaps else None,
            "ttft_ms": (first - start) * 1000,
            "tpot_ms": (last - first) * 1000 / max(tokens - 1, 1),
            "e2el_ms": (last - start) * 1000}


async def _run(endpoint, rows, n, timeout, concurrency, rate, burst, duration_s, seed, sample):
    rng = random.Random(seed)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100)
    async with httpx.AsyncClient(base_url=endpoint.url, headers=endpoint.headers,
                                 limits=limits, timeout=timeout) as client:
        records, snapshots = [], [endpoint.get_metrics()] if sample else []
        stop = asyncio.Event()

        async def sampler():
            while not stop.is_set():
                try:
                    r = await client.get("/metrics", timeout=5)
                    if r.status_code == 200:
                        snapshots.append(r.text)
                except httpx.HTTPError:
                    pass
                try:
                    await asyncio.wait_for(stop.wait(), 5 if endpoint.pacer else 0.5)
                except asyncio.TimeoutError:
                    pass

        gate = asyncio.Semaphore(endpoint.max_inflight) if endpoint.max_inflight else None

        async def send(row):
            if endpoint.pacer:
                await endpoint.pacer.async_wait()
            left = timebox.left()
            if left <= 0:
                return
            rec = await one(client, endpoint.model, row, min(timeout, left))
            if timebox.left() > 0:          # a request cut by the deadline is not a result
                records.append({**rec, "workload": row.get("workload")})

        async def fire(i):
            row = rows[i % len(rows)]
            if gate:
                async with gate:
                    await send(row)
            else:
                await send(row)

        sampling = asyncio.create_task(sampler()) if sample else None
        start = time.perf_counter()

        def more(i):
            return time.perf_counter() - start < duration_s if duration_s else i < n

        if rate:  # open loop: arrivals do not wait for the server
            tasks, i, due = [], 0, 0.0
            while more(i):
                await asyncio.sleep(max(0, min(start + due - time.perf_counter(), timebox.left())))
                for _ in range(burst):
                    if not duration_s and i >= n:
                        break
                    tasks.append(asyncio.create_task(fire(i)))
                    i += 1
                due += rng.expovariate(rate / burst)
            await asyncio.gather(*tasks)
        else:     # closed loop: a fixed number of users
            counter = 0

            async def user():
                nonlocal counter
                while more(counter):
                    i = counter
                    counter += 1
                    await fire(i)

            await asyncio.gather(*(user() for _ in range(concurrency)))
        wall = time.perf_counter() - start
        stop.set()
        if sampling:
            await sampling
            snapshots.append(endpoint.get_metrics())
        return records, wall, snapshots


def run_load(endpoint, rows, *, n=0, timeout=120, concurrency=1, rate=None, burst=1,
             duration_s=None, seed=1, warmup=0, sample=False):
    """Warmup requests are sent first and never counted."""
    timebox.check()
    if warmup:
        asyncio.run(_run(endpoint, rows, warmup, timeout, min(4, concurrency), None, 1,
                         None, seed, False))
    result = asyncio.run(_run(endpoint, rows, n, timeout, concurrency, rate, burst,
                              duration_s, seed, sample))
    timebox.check()          # partial runs are discarded, never summarised
    return result
