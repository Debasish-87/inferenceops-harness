"""Pre-quantized checkpoint lookup. Only repos that were checked to exist are mapped."""
import shutil
import subprocess

from .matrix import METHODS

KNOWN = {
    "Qwen/Qwen2.5-7B-Instruct": {m: f"Qwen/Qwen2.5-7B-Instruct{METHODS[m]['hf_suffix']}"
                                 for m in ("gptq_int8", "awq", "gptq_int4")},
}


def resolve_quantized_repo(model_name: str, method: str, hf_token: str | None = None,
                           repo: str | None = None) -> dict:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    repo_id = repo or KNOWN.get(model_name, {}).get(method)
    if not repo_id:
        raise ValueError(f"no verified {method} checkpoint is mapped for {model_name}: "
                         "pass --repo <org/name> (check the publisher and licence yourself)")
    out = {"repo_id": repo_id, "exists_on_hf": None, "size_gb_estimate": None}
    try:                                     # optional dependency and network
        from huggingface_hub import HfApi
        info = HfApi(token=hf_token).model_info(repo_id, files_metadata=True)
        size = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith((".safetensors", ".bin")))
        out.update(exists_on_hf=True, size_gb_estimate=round(size / 1e9, 2) or None)
    except ImportError:
        pass
    except Exception as e:                   # noqa: BLE001 - offline, gated or missing repo
        out["exists_on_hf"] = False if type(e).__name__ == "RepositoryNotFoundError" else None
    return out


def download(repo_id: str, hf_token: str | None = None):
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id, token=hf_token)
    except ImportError:
        cli = shutil.which("hf") or shutil.which("huggingface-cli")
        if not cli:
            raise RuntimeError("install huggingface_hub to use --download") from None
        subprocess.run([cli, "download", repo_id], check=True)
