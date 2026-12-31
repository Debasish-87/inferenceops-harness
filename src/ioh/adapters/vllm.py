import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..core import timebox
from ..hardware.inventory import gpu_names
from ..quantization import check
from ..quantization.matrix import arch_of
from .openai_compatible import Endpoint


def check_dtype(flags: dict, gpus: list[str]):
    """Turing/Volta/Pascal have no BF16; a missing dtype means "auto", which may pick it."""
    old = [g for g in gpus if arch_of(g) in ("turing", "volta", "pascal")]
    if old and flags.get("dtype") not in ("float16", "half"):
        name = "T4" if "T4" in old[0].split() else old[0]
        raise RuntimeError(f"{name} does not support BF16, use float16 (set baseline.config.dtype)")


class VllmServer(Endpoint):
    """A local vLLM process that the harness owns."""
    managed = True

    def __init__(self, serving, model: str, log_dir: Path):
        super().__init__(serving.endpoint, model, serving.api_key_env)
        self.base_model = model
        self.serving, self.log_dir = serving, Path(log_dir)
        self.proc = None
        self.current_flags, self.log_path = None, None

    def kv_capacity_tokens(self):
        """From the server's own startup log; None when this version does not print it."""
        if not self.log_path or not self.log_path.exists():
            return None
        found = re.findall(r"KV cache (?:size|capacity)[^:\n]*:\s*([\d,]+)\s*tokens",
                           self.log_path.read_text(errors="replace"))
        return int(found[-1].replace(",", "")) if found else None

    def command(self, flags: dict) -> list[str]:
        """Turn {max_num_seqs: 16, enable_prefix_caching: False} into CLI flags."""
        flags = dict(flags)
        model = flags.pop("model", self.base_model)
        self.model = model
        url = urlparse(self.url)
        cmd = list(self.serving.command) + [model, "--host", url.hostname,
                                            "--port", str(url.port or 8000)]
        for key, value in flags.items():
            name = key.replace("_", "-")
            if isinstance(value, (dict, list)):
                value = json.dumps(value)
            if value is None:
                continue
            if value is True:
                cmd.append(f"--{name}")
            elif value is False:
                cmd.append(f"--no-{name}")
            else:
                cmd += [f"--{name}", str(value)]
        return cmd

    def supported_flags(self) -> set[str] | None:
        """Flag names of the installed vLLM, or None when its help cannot be read."""
        try:
            r = subprocess.run(list(self.serving.command) + ["--help=all"], capture_output=True,
                               text=True, timeout=180, env={**os.environ, **self.serving.env})
        except (OSError, subprocess.SubprocessError):
            return None
        found = set(re.findall(r"--([a-z0-9][a-z0-9-]+)", r.stdout))
        return found if r.returncode == 0 and "max-num-seqs" in found else None

    def preflight(self, flags: dict):
        if not hasattr(self, "_supported"):
            self._supported = self.supported_flags()
        if self._supported is None:
            return
        unknown = [k for k in flags if k != "model" and k.replace("_", "-") not in self._supported]
        if unknown:
            raise RuntimeError(f"this vLLM version does not support: {', '.join(sorted(unknown))}")

    def start(self, flags: dict):
        check_dtype(flags, gpu_names())
        self.preflight(flags)
        if "model" in flags or "quantization" in flags:
            model = flags.get("model", self.base_model)
            if note := check.check_quantization(flags.get("quantization"), check.read_quant_method(model)):
                print(note, file=sys.stderr)
        self.stop()
        if self.serving.stop_command:          # leftover container from a crashed run
            subprocess.run(self.serving.stop_command, capture_output=True, timeout=120)
        if self.healthy():
            raise RuntimeError(f"Something is already serving at {self.url}; stop it first, "
                               "otherwise the harness would measure the wrong server")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.command(flags)
        self.current_flags = dict(flags)
        log = self.log_dir / f"server_{int(time.time() * 1000)}.log"
        env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1", **self.serving.env}
        self.log_path = log
        with log.open("w") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            self.proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                         start_new_session=True)
        deadline = time.time() + min(self.serving.startup_timeout_s, timebox.left())
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server exited during startup, see {log}")
            if self.healthy():
                return
            time.sleep(0.5)
        self.stop()
        timebox.check()
        raise RuntimeError(f"Server not healthy in time, see {log}")

    def stop(self):
        if not self.proc:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=60)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.proc = None
        if self.serving.stop_command:
            subprocess.run(self.serving.stop_command, capture_output=True, timeout=120)
        for _ in range(60):
            if not self.healthy():
                break
            time.sleep(0.5)

    def reset_prefix_cache(self) -> bool:
        try:
            return self.post("/reset_prefix_cache", {}, 10).status_code == 200
        except httpx.HTTPError:
            return False

    def apply_flags(self, flags: dict):
        self.start(flags)
