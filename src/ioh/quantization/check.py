"""Catch a --quantization flag that contradicts the checkpoint's config.json before a slow start."""
import json
import os
from pathlib import Path


def read_quant_method(model: str) -> str | None:
    """quant_method from a local folder or the HF cache/hub (config.json only). None if unknown."""
    try:
        local = Path(model) / "config.json"
        if not local.is_file():
            from huggingface_hub import hf_hub_download
            local = Path(hf_hub_download(model, "config.json", token=os.environ.get("HF_TOKEN")))
        return (json.loads(local.read_text()).get("quantization_config") or {}).get("quant_method")
    except Exception:                        # noqa: BLE001 - optional check, vLLM validates anyway
        return None


def normalise(name: str) -> str:
    return name.lower().replace("-", "_").removesuffix("_marlin")


def check_quantization(flag: str | None, quant_method: str | None) -> str | None:
    """Raise on a contradiction; return a note when vLLM will auto-detect."""
    if not quant_method:
        return None
    if flag is None:
        return f"Auto-detected quantization from config.json: {quant_method}"
    if normalise(flag) != normalise(quant_method):
        raise RuntimeError(
            f"Model config.json says quant_method={quant_method} but --quantization={flag} was passed. "
            "Either omit --quantization (vLLM auto-detects from config.json) or match the checkpoint.")
    return None
