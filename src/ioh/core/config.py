"""engagement.yaml schema. Unknown keys are rejected; SLO is mandatory."""
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from .flags import FLAGS, RESERVED

REPORTABLE = {"throughput_rps", "output_tokens_per_s"} | {
    f"{m}_p{p}_ms" for m in ("ttft", "tpot", "e2el") for p in (50, 95, 99)}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ServerBase(Strict):
    extra_flags: dict[str, Any] = {}           # anything else your vLLM version supports

    @model_validator(mode="after")
    def _extra(self):
        keys = {k.replace("-", "_").lstrip("_") for k in self.extra_flags}
        if bad := keys & (RESERVED | set(FLAGS)):
            raise ValueError(f"extra_flags may not contain {sorted(bad)}: use the typed field")
        return self

    def flags(self) -> dict:
        out = self.model_dump(exclude_none=True, exclude={"extra_flags"})
        return {**out, **{k.replace("-", "_").lstrip("_"): v for k, v in self.extra_flags.items()}}


ServerConfig = create_model("ServerConfig", __base__=_ServerBase,
                            **{k: (Optional[v[0]], None) for k, v in FLAGS.items()})


class Model(Strict):
    name: str
    precision: Literal["fp16", "int8", "int4"] = "fp16"


class Serving(Strict):
    stack: Literal["vllm", "openai_compatible"] = "vllm"
    endpoint: str = "http://127.0.0.1:8000"
    command: list[str] = ["vllm", "serve"]
    env: dict[str, str] = {}
    startup_timeout_s: int = 900
    api_key_env: Optional[str] = None          # name of env var, never the key itself
    stop_command: list[str] = []               # extra cleanup, e.g. docker rm -f <name>


class Baseline(Strict):
    mode: Literal["self", "client", "client_live"]
    config: ServerConfig
    endpoint: Optional[str] = None
    description: str = ""
    reported: dict[str, float] = {}
    reproduction_tolerance_pct: float = Field(10, gt=0)
    allow_load_on_client_endpoint: bool = False
    max_client_concurrency: int = Field(8, ge=1)
    time_window_min: Optional[float] = Field(None, gt=0)   # client_live: total minutes of load
    max_rps: Optional[float] = Field(None, gt=0)           # client_live: hard request-rate cap


class LatencySLO(Strict):
    ttft_p95_ms: float = Field(gt=0)
    tpot_p95_ms: float = Field(gt=0)
    e2el_p95_ms: float = Field(gt=0)


class SLO(LatencySLO):
    error_rate_max: float = Field(ge=0, le=1)
    goodput_min_pct: float = Field(gt=0, le=100)


class Workload(Strict):
    trace: str
    source: Literal["synthetic", "client_logs", "unspecified"] = "unspecified"
    mode: Literal["open_loop", "closed_loop", "burst"] = "open_loop"
    concurrency_levels: list[int] = [1, 4, 8, 16, 32]
    rates_rps: list[float] = []
    num_requests: int = Field(300, ge=1)
    runs: int = Field(3, ge=1)
    warmup_requests: int = Field(20, ge=0)
    request_timeout_s: float = Field(120, gt=0)
    seed: int = 1


class QuantizationGate(Strict):
    perplexity_delta_max_pct_by_method: dict[str, float] = {}
    critical_categories: list[str] = []                    # any drop over 2pp fails
    require_json_validity: bool = False
    require_refusal_accuracy: bool = False


class Quality(Strict):
    quantization: QuantizationGate = QuantizationGate()
    enabled: bool = True
    eval_set: str = ""
    perplexity_delta_max_pct: float = 3.0
    token_accuracy_delta_max_pp: float = 1.0
    per_category_worst_delta_max_pp: float = 2.0
    long_output_blind_ab_max_worse: int = 5


class Cost(Strict):
    gpu_hourly_usd: float = Field(ge=0)
    provider: str
    rate_date: str
    note: str = "reference rate, not actual billed cost"
    price_per: Literal["server", "gpu"] = "server"         # rented GPUs are often priced per GPU
    target_rps: Optional[float] = Field(None, gt=0)        # client's peak traffic, for `ioh capacity`
    target_utilisation: float = Field(0.7, gt=0, le=1)     # headroom per server


class KernelProfile(Strict):
    time_fraction: float = Field(ge=0, le=1)   # share of total time spent in the op
    speedup: float = Field(gt=1)
    profile_file: str                          # the profiler output that shows it


class Optimization(Strict):
    recipes_allowed: list[str] = []
    value_overrides: dict[str, dict[str, list[Any]]] = {}
    kernel_profile: Optional[KernelProfile] = None
    max_trials_per_recipe: int = 3
    max_total_trials: int = 6
    runs_per_trial: int = Field(3, ge=1)
    min_gain_pct: float = Field(2.0, ge=0)
    eval_rate_rps: Optional[float] = Field(None, gt=0)
    force_recipes: bool = False
    bundles_allowed: list[str] = []
    kernel_candidates: list[str] = []
    kernel_profile_path: Optional[str] = None          # written by `ioh kernel-profile`
    marginal_gain_threshold_pct: float = Field(1.0, ge=0)
    flag_interaction_checks: bool = True


class Reliability(Strict):
    enabled: bool = True
    overload_multipliers: list[float] = [1.5, 2.0]
    overload_requests: int = 200
    soak_duration_min: float = 30
    oversized_prompt_tokens: int = 6000
    recovery: bool = True


class Timeboxes(Strict):
    baseline_hours: float = Field(8, gt=0)
    per_trial_hours: float = Field(6, gt=0)
    reliability_hours: float = Field(4, gt=0)
    total_engagement_hours: float = Field(40, gt=0)


class Production(Strict):
    """Read-only observation: the harness only sends GET to these URLs."""
    metrics_urls: list[str]
    auth_env: Optional[str] = None
    duration_min: float = Field(30, gt=0)
    interval_s: float = Field(15, ge=1)


class Engagement(Strict):
    client: str
    engagement_type: Literal["audit", "sprint", "retainer"]
    engagement_id: str
    start_date: Any
    model: Model
    serving: Serving = Serving()
    baseline: Baseline
    slo: SLO
    slo_by_workload: dict[str, LatencySLO] = {}
    workload: Workload
    quality: Quality = Quality()
    cost: Cost
    optimization: Optimization = Optimization()
    reliability: Reliability = Reliability()
    timeboxes: Timeboxes = Timeboxes()
    results_dir: str = "results"
    production: Optional[Production] = None

    @model_validator(mode="after")
    def _check(self):
        for name in (self.client, self.engagement_id):
            if not name or name.startswith(".") or "/" in name or "\\" in name:
                raise ValueError("client and engagement_id must be plain folder names")
        b = self.baseline
        if not b.config.flags():
            raise ValueError("baseline.config is empty: write the baseline flags explicitly")
        if b.mode != "self":
            if not b.endpoint:
                raise ValueError("client modes need baseline.endpoint")
            if not b.allow_load_on_client_endpoint:
                raise ValueError("Set baseline.allow_load_on_client_endpoint: true only after the "
                                 "client has approved load on that endpoint")
        if b.mode == "client_live" and not (b.time_window_min and b.max_rps):
            raise ValueError("client_live needs baseline.time_window_min and baseline.max_rps")
        if unknown := set(b.reported) - REPORTABLE:
            raise ValueError(f"unknown baseline.reported keys: {sorted(unknown)}")
        if self.quality.enabled and not self.quality.eval_set:
            raise ValueError("quality.eval_set is required when quality is enabled")
        return self


def digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


ENV_DIR = Path(__file__).resolve().parents[3] / "configs" / "envs"
OVERLAY_KEYS = {"serving", "cost", "baseline", "workload", "timeboxes", "reliability", "results_dir"}


def merge(base: dict, over: dict) -> dict:
    """Deep merge; a null in the overlay removes the key."""
    out = dict(base)
    for key, value in over.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str, env: Optional[str] = None) -> Engagement:
    """env (or $IOH_ENV): a name in configs/envs/ or a YAML path. The merged result is what gets
    hashed, so switching environment after a baseline needs a new engagement_id."""
    data = yaml.safe_load(Path(path).read_text())
    env = env or os.environ.get("IOH_ENV")
    if env:
        file = Path(env) if env.endswith((".yaml", ".yml")) else ENV_DIR / f"{env}.yaml"
        if not file.is_file():
            names = ", ".join(sorted(p.stem for p in ENV_DIR.glob("*.yaml")))
            raise ValueError(f"unknown environment {env!r}; choose from {names}")
        over = yaml.safe_load(file.read_text()) or {}
        if bad := set(over) - OVERLAY_KEYS:
            raise ValueError(f"an environment file may not set {sorted(bad)}: SLO and quality belong to the client")
        data = merge(data, over)
    return Engagement.model_validate(data)


def read_jsonl(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows
