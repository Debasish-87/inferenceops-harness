import httpx

from .base import ServingAdapter


class Endpoint(ServingAdapter):
    """Connect-only: used for a client's existing system. Never restarts anything."""

    def start(self, flags: dict):
        raise RuntimeError("connect-only endpoint: the harness never starts it")

    def apply_flags(self, flags: dict):
        raise RuntimeError("connect-only endpoint: the harness never reconfigures it")

    def stop(self):
        pass

    def health(self) -> bool:
        try:
            code = self.get("/health", 3).status_code
            if code == 404:
                code = self.get("/v1/models", 3).status_code
            return code == 200
        except httpx.HTTPError:
            return False

    def get_metrics(self) -> str:
        try:
            r = self.get("/metrics", 5)
            return r.text if r.status_code == 200 else ""
        except httpx.HTTPError:
            return ""
