"""Placeholder: the harness cannot start TGI. To measure a running TGI server, use
serving.stack: openai_compatible. A managed adapter would launch text-generation-launcher,
map flags, and translate its metric names in metrics/prometheus_reader.py."""
from .base import ServingAdapter


class TgiServer(ServingAdapter):
    def _unsupported(self, *args):
        raise NotImplementedError("managed TGI is not supported; use openai_compatible")

    start = stop = health = apply_flags = get_metrics = _unsupported
