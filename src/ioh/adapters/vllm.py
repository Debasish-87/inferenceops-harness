import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..core import timebox
from ..hardware.inventory import gpu_names
from .openai_compatible import Endpoint


def check_dtype(flags: dict, gpus: list[str]):
    """T4 (compute capability 7.5) has no BF16; a missing dtype means "auto", which may pick it."""
    if any("T4" in g.split() for g in gpus) and flags.get("dtype") not in ("float16", "half"):
        raise RuntimeError("T4 does not support BF16, use float16 (set baseline.config.dtype)")


class VllmServer(Endpoint):
    """A local vLLM process that the harness owns."""
    managed = True

    def __init__(self, serving, model: str, log_dir: Path):
        super().__init__(serving.endpoint, model, serving.api_key_env)
        self.base_model = model
        self.serving, self.log_dir = serving, Path(log_dir)
        self.proc = None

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
        self.stop()
        if self.healthy():
            raise RuntimeError(f"Something is already serving at {self.url}; stop it first, "
                               "otherwise the harness would measure the wrong server")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.command(flags)
        log = self.log_dir / f"server_{int(time.time() * 1000)}.log"
        env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1", **self.serving.env}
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
