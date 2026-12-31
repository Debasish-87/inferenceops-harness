"""Pre-engagement checks for whatever box you landed on. Reads only; changes nothing."""
import os
import platform as _platform
import shutil
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

from ..hardware import inventory
from ..quantization.matrix import arch_of, supported_methods

NO_BF16 = {"turing", "volta", "pascal"}


def detect_platform(env: dict | None = None) -> str:
    env = os.environ if env is None else env
    for name, keys in (("kaggle", ["KAGGLE_KERNEL_RUN_TYPE"]), ("colab", ["COLAB_RELEASE_TAG"]),
                       ("runpod", ["RUNPOD_POD_ID"]), ("vast", ["VAST_CONTAINERLABEL"]),
                       ("kubernetes", ["KUBERNETES_SERVICE_HOST"]), ("slurm", ["SLURM_JOB_ID"])):
        if any(k in env for k in keys):
            return name
    try:
        vendor = Path("/sys/class/dmi/id/sys_vendor").read_text()
        for needle, name in (("Amazon", "aws"), ("Google", "gcp"), ("Microsoft", "azure_or_hyperv")):
            if needle in vendor:
                return name
    except OSError:
        pass
    return "docker" if Path("/.dockerenv").exists() else "local"


def port_free(url: str) -> bool:
    u = urlparse(url)
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((u.hostname, u.port or 8000)) != 0


def check(cfg=None, base_dir: str = ".") -> dict:
    items = []

    def add(level, name, detail):
        items.append({"level": level, "check": name, "detail": detail})

    add("OK", "platform", f"{detect_platform()} ({_platform.system()} {_platform.machine()})")
    add("OK" if sys.version_info >= (3, 10) else "FAIL", "python", _platform.python_version())
    gpus = inventory.smi("name,memory.total,driver_version")
    names = [g[0] for g in gpus]
    if not gpus:
        add("WARN", "gpu", "no NVIDIA GPU visible: only observe, client modes and tests will work here")
    else:
        add("OK", "gpu", "; ".join(f"{g[0]} {g[1]} MiB, driver {g[2]}" for g in gpus))
        add("OK", "quantization", f"vLLM methods for this GPU: {', '.join(supported_methods(names))}")
    needs_server = not cfg or (cfg.serving.stack == "vllm")
    if needs_server:
        cmd = cfg.serving.command[0] if cfg else "vllm"
        found = shutil.which(cmd)
        add("OK" if found else "FAIL" if cfg else "WARN", "server command",
            found or f"`{cmd}` not found on PATH")
    hf = Path(os.environ.get("HF_HOME") or (cfg.serving.env.get("HF_HOME") if cfg else None)
              or Path.home() / ".cache/huggingface")
    where = next((p for p in (hf, *hf.parents) if p.exists()), Path("/"))
    free = shutil.disk_usage(where).free / 1e9
    add("OK" if free >= 30 else "WARN", "disk", f"{free:.0f} GB free for model downloads ({where})")
    if len(gpus) > 1 and Path("/dev/shm").exists():
        shm = shutil.disk_usage("/dev/shm").total / 1e9
        add("OK" if shm >= 1 else "FAIL", "shared memory",
            f"/dev/shm {shm:.1f} GB" + ("" if shm >= 1 else " (multi-GPU needs more: docker --ipc host)"))
    if cfg:
        flags = cfg.baseline.config.flags()
        if any(arch_of(g) in NO_BF16 for g in names) and flags.get("dtype") not in ("float16", "half"):
            add("FAIL", "dtype", "this GPU has no BF16: set baseline.config.dtype: float16")
        need = (flags.get("tensor_parallel_size", 1) * flags.get("data_parallel_size", 1)
                * flags.get("pipeline_parallel_size", 1))
        if gpus and need > len(gpus):
            add("FAIL", "gpu count", f"config needs {need} GPUs, {len(gpus)} visible")
        for label, rel in (("workload", cfg.workload.trace), ("eval set", cfg.quality.eval_set)):
            if rel:
                ok = (Path(base_dir) / rel).is_file()
                add("OK" if ok else "FAIL", label, rel if ok else f"{rel} is missing")
        if cfg.serving.api_key_env and not os.environ.get(cfg.serving.api_key_env):
            add("FAIL", "api key", f"env var {cfg.serving.api_key_env} is not set")
        if needs_server and cfg.baseline.mode == "self":
            free_port = port_free(cfg.serving.endpoint)
            add("OK" if free_port else "FAIL", "port",
                f"{cfg.serving.endpoint} {'is free' if free_port else 'is already in use'}")
    return {"ok": not any(i["level"] == "FAIL" for i in items), "items": items}


def text(report: dict) -> str:
    return "\n".join(f"{i['level']:4}  {i['check']:15} {i['detail']}" for i in report["items"])
