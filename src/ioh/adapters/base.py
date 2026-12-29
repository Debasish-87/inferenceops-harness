"""Serving adapter contract. To add a stack: subclass ServingAdapter, implement the abstract
methods, set `managed = True` only if start/stop really control the server process, then
add the stack name to core.config.Serving.stack and build it in engine.Harness."""
import asyncio
import os
import time
from abc import ABC, abstractmethod

import httpx


class Pacer:
    """Hard minimum spacing between requests (client_live rate cap)."""

    def __init__(self, max_rps: float):
        self.gap, self.next = 1 / max_rps, 0.0

    def _reserve(self) -> float:
        t = time.monotonic()
        slot = max(t, self.next)
        self.next = slot + self.gap
        return slot - t

    def wait(self):
        time.sleep(self._reserve())

    async def async_wait(self):
        await asyncio.sleep(self._reserve())


class ServingAdapter(ABC):
    managed = False

    def __init__(self, url: str, model: str, api_key_env: str | None = None):
        self.url, self.model = url.rstrip("/"), model
        key = os.environ.get(api_key_env) if api_key_env else None
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.pacer, self.max_inflight = None, None

    @abstractmethod
    def start(self, flags: dict): ...

    @abstractmethod
    def stop(self): ...

    @abstractmethod
    def health(self) -> bool: ...

    @abstractmethod
    def apply_flags(self, flags: dict):
        """(Re)start the server with exactly these flags."""

    @abstractmethod
    def get_metrics(self) -> str: ...

    def endpoint(self) -> str:
        return self.url

    def healthy(self) -> bool:
        return self.health()

    def get(self, path: str, timeout: float = 10) -> httpx.Response:
        return httpx.get(self.url + path, headers=self.headers, timeout=timeout)

    def post(self, path: str, body: dict, timeout: float = 120) -> httpx.Response:
        if self.pacer:
            self.pacer.wait()
        return httpx.post(self.url + path, json=body, headers=self.headers, timeout=timeout)
