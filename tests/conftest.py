"""Tests use mock vLLM server; they should not depend on the host GPU."""
import pytest
from ioh.adapters import vllm


@pytest.fixture(autouse=True)
def _hide_real_gpus(monkeypatch):
    """The T4 BF16 refusal is tested directly in test_t4_refuses_bf16_and_auto.
    Other tests use the mock server and should behave identically on any host."""
    monkeypatch.setattr(vllm, "gpu_names", lambda: [])


@pytest.fixture(autouse=True)
def _no_hub_lookups(monkeypatch):
    """Tests never touch the network."""
    from ioh.quantization import check, resolver
    monkeypatch.setattr(check, "read_quant_method", lambda model: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
