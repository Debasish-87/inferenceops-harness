import os
import platform
import re
import shutil
import subprocess
from importlib import metadata


def smi(query: str) -> list[list[str]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return [[c.strip() for c in row.split(",")] for row in out.splitlines() if row.strip()]


def gpu_names() -> list[str]:
    return [row[0] for row in smi("name")]


def cuda_version():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


def inventory() -> dict:
    info = {"os": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "gpus": smi("name,memory.total,driver_version"), "cuda_driver": cuda_version(),
            "kaggle": "KAGGLE_KERNEL_RUN_TYPE" in os.environ}
    for pkg in ("vllm", "torch", "transformers"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    return info
