"""Stage orchestration and the baseline. Trials and reliability live in their own modules."""
import json
import time
from contextlib import contextmanager
from pathlib import Path

from . import metrics, quality
from .adapters import Endpoint, Pacer, VllmServer
from .core import timebox
from .core.config import Engagement, digest, read_jsonl
from .core.evidence import Store
from .cost.cost import run_cost
from .hardware.gpu_monitor import GpuMonitor
from .hardware.inventory import inventory
from .loadgen import run_load
from .metrics.client_report import verify_client_report
from .reliability.checks import run_reliability
from .trials import recipes
from .trials.runner import run_trials

SUMMARY = "baseline/summary.json"


class Harness:
    def __init__(self, cfg: Engagement, base_dir: Path):
        self.cfg, self.base = cfg, Path(base_dir)
        root = self.base / cfg.results_dir / cfg.client / cfg.engagement_id
        self.store = Store(root, cfg.model_dump())
        self.rows = read_jsonl(self.path(cfg.workload.trace))
        self.items = read_jsonl(self.path(cfg.quality.eval_set)) if cfg.quality.enabled else []
        if unused := set(cfg.slo_by_workload) - {r.get("workload") for r in self.rows}:
            raise ValueError(f"slo_by_workload names not found in the trace: {sorted(unused)}")
        self.server = None
        if cfg.serving.stack == "vllm":
            self.server = VllmServer(cfg.serving, cfg.model.name, root / "environment")
        elif cfg.baseline.mode == "self":
            raise ValueError("self mode needs serving.stack: vllm")
        self.freeze_slo()

    @staticmethod
    def server_for(cfg: Engagement) -> VllmServer:
        return VllmServer(cfg.serving, cfg.model.name, Path("."))

    def path(self, p: str) -> Path:
        return self.base / p

    def freeze_slo(self):
        lock = self.store.root / "slo.lock"
        current = digest([self.cfg.slo.model_dump(),
                          {k: v.model_dump() for k, v in self.cfg.slo_by_workload.items()}])
        if lock.exists() and lock.read_text() != current:
            raise RuntimeError("SLO changed after the engagement started. Use a new engagement_id.")
        lock.write_text(current)

    def inputs_hash(self) -> str:
        """Everything that must stay the same for baseline and trials to be comparable."""
        c = self.cfg
        return digest([c.model.model_dump(), c.baseline.model_dump(), c.slo.model_dump(),
                       {k: v.model_dump() for k, v in c.slo_by_workload.items()},
                       c.workload.model_dump(), c.serving.model_dump(), c.quality.model_dump(),
                       c.optimization.min_gain_pct, self.rows, self.items])

    @contextmanager
    def stage(self, hours: float):
        """Hard limit for one stage, inside the cumulative engagement budget."""
        used_file = self.store.root / "time_used.json"
        used = json.loads(used_file.read_text()) if used_file.exists() else 0.0
        remaining = self.cfg.timeboxes.total_engagement_hours * 3600 - used
        if remaining <= 0:
            raise timebox.TimeboxExceeded("total_engagement_hours is used up")
        started = time.monotonic()
        try:
            with timebox.box(min(hours * 3600, remaining)):
                yield
        finally:
            used_file.write_text(json.dumps(used + time.monotonic() - started))
            self.store.seal()

    # ---------------------------------------------------------------- measuring
    def measure(self, ep, tag: str, *, runs: int, concurrency=1, rate=None, sample=False):
        w = self.cfg.workload
        results, snaps = [], []
        for i in range(runs):
            if ep.managed:
                ep.reset_prefix_cache()
            seed = w.seed + i
            monitor = GpuMonitor(self.store.root / f"{tag}/gpu_seed{seed}.csv") if ep.managed else None
            if monitor:
                monitor.__enter__()
            try:
                records, wall, s = run_load(
                    ep, self.rows, n=w.num_requests, timeout=w.request_timeout_s,
                    concurrency=concurrency, rate=rate, burst=8 if w.mode == "burst" else 1,
                    seed=seed, warmup=w.warmup_requests, sample=sample)
            finally:
                if monitor:
                    monitor.__exit__(None, None, None)
                    self.store.index(f"{tag}/gpu_seed{seed}.csv")
            summary = metrics.summarize(records, wall, self.cfg.slo, self.cfg.slo_by_workload)
            summary["energy_wh"] = monitor.energy if monitor else None
            self.store.write(f"{tag}/seed{seed}.json", {"summary": summary, "records": records,
                                                        "concurrency": concurrency, "rate": rate})
            if s:
                self.store.text(f"{tag}/metrics_seed{seed}.txt", s[-1])
                snaps.append(s)
            results.append(summary)
        agg = metrics.aggregate(results)
        agg["evidence"] = f"{tag}/seed{w.seed}.json"
        return agg, snaps

    def passes(self, m: dict) -> bool:
        return (m["slo_attainment_pct"] >= self.cfg.slo.goodput_min_pct
                and m["error_rate"] <= self.cfg.slo.error_rate_max)

    def cost(self, m: dict) -> dict:
        return run_cost(m, self.cfg.cost.gpu_hourly_usd)

    def quality_of(self, ep, tag: str):
        if not self.cfg.quality.enabled:
            return None
        try:
            res = quality.evaluate(ep, self.items)
        except quality.QualityUnavailable as e:
            self.store.log("quality_unavailable", tag=tag, reason=str(e))
            return None
        self.store.write(f"{tag}/quality.json", res)
        return res

    # ---------------------------------------------------------------- stages
    def baseline(self) -> dict:
        frozen = None
        if (self.store.root / SUMMARY).exists():
            frozen = self.store.read(SUMMARY)
            if frozen["inputs_hash"] != self.inputs_hash():
                raise RuntimeError("Baseline inputs changed. Use a new engagement_id.")
            if frozen["quality_measured"] or not self.cfg.quality.enabled:
                self.store.log("baseline_frozen", note="reusing the measured baseline")
                return frozen
        b = self.cfg.baseline
        hours = self.cfg.timeboxes.baseline_hours
        if b.mode == "client_live":
            hours = min(hours, b.time_window_min / 60)
        with self.stage(hours):
            if b.mode == "self":
                ep = self.server
                ep.apply_flags(b.config.flags())
            else:
                ep = Endpoint(b.endpoint, self.cfg.model.name, self.cfg.serving.api_key_env)
                if b.mode == "client_live":
                    ep.pacer, ep.max_inflight = Pacer(b.max_rps), b.max_client_concurrency
                if not ep.healthy():
                    raise RuntimeError(f"client endpoint {ep.url} not reachable")
            try:
                # a frozen baseline without quality only gets the missing quality run
                summary = frozen or self.measure_baseline(ep)
                try:
                    summary["quality_measured"] = self.quality_of(ep, "baseline") is not None
                except timebox.TimeboxExceeded:
                    self.store.log("timebox_reached", stage="baseline quality")
                self.store.write(SUMMARY, summary)
                return summary
            finally:
                ep.stop()

    def measure_baseline(self, ep) -> dict:
        c, b, w = self.cfg, self.cfg.baseline, self.cfg.workload
        self.store.write("environment/hardware.json", inventory())
        if b.mode == "client_live":       # open loop only, never above max_rps
            points = [("rate", r) for r in sorted(w.rates_rps) if r <= b.max_rps] or [("rate", b.max_rps)]
        else:
            levels = sorted(w.concurrency_levels)
            if b.mode == "client":
                levels = [x for x in levels if x <= b.max_client_concurrency]
            points = [("concurrency", x) for x in levels]
        if not points:
            raise ValueError("no concurrency level is within max_client_concurrency")
        sweep, open_runs, snaps, stopped = [], [], [], None
        try:
            for kind, x in points:
                m, s = self.measure(ep, f"baseline/{kind}_{x}", runs=w.runs, sample=True, **{kind: x})
                sweep.append({"concurrency": x if kind == "concurrency" else None,
                              "rate": x if kind == "rate" else None, **m, **self.cost(m)})
                snaps += s
                self.store.log("baseline_level", **{kind: x}, goodput=m["goodput_rps"],
                               attainment=m["slo_attainment_pct"])
            if not sweep or all(x["completed"] == 0 for x in sweep):
                raise RuntimeError("Baseline failed: zero successful requests "
                                   "(every baseline request failed; check model, endpoint, API key)")
            peak = max(x["throughput_rps"] for x in sweep)
            if b.mode == "self" and w.mode != "closed_loop":
                rates = w.rates_rps or [round(peak * f, 3) for f in (0.5, 0.75, 0.9, 1.1)]
                for rate in rates:
                    m, _ = self.measure(ep, f"baseline/rate_{rate}", rate=rate, runs=w.runs)
                    open_runs.append({"rate": rate, **m, **self.cost(m)})
        except timebox.TimeboxExceeded:
            stopped = "baseline timebox reached: partial run discarded"
            self.store.log("timebox_reached", stage="baseline")
        if not sweep or all(x["completed"] == 0 for x in sweep):
            raise RuntimeError("Baseline failed: zero successful requests before the timebox")
        peak = max(x["throughput_rps"] for x in sweep)
        observed = {}
        for s in snaps:
            for k, v in metrics.signals(s).items():
                observed[k] = max(observed.get(k, v), v)
        observed["shared_prefix_fraction"] = metrics.shared_prefix_fraction(self.rows)
        top = sweep[-1]
        observed["ttft_slo_ratio"] = (top["ttft_p95_ms"] or 0) / c.slo.ttft_p95_ms
        observed["tpot_slo_ratio"] = (top["tpot_p95_ms"] or 0) / c.slo.tpot_p95_ms
        rate_points = open_runs + [x for x in sweep if x["rate"]]
        return {
            "inputs_hash": self.inputs_hash(), "mode": b.mode,
            "declared_config": b.config.flags(), "reported_by_client": b.reported,
            "client_check": verify_client_report(sweep[0], b.reported, b.reproduction_tolerance_pct),
            "sweep": sweep, "open_loop": open_runs, "peak_throughput_rps": peak,
            "knee_concurrency": max((x["concurrency"] for x in sweep
                                     if x["concurrency"] and self.passes(x)), default=None),
            "knee_rate_rps": max((x["rate"] for x in rate_points if self.passes(x)), default=None),
            "signals": observed, "stopped": stopped, "diagnosis": self.diagnose(observed),
            "quality_measured": False,
        }

    def diagnose(self, observed: dict) -> list[dict]:
        found = []
        for path in sorted(recipes.RECIPE_DIR.glob("*.yaml")):
            r = recipes.load_recipe(path.stem)
            if hits := recipes.matched(r, observed):
                found.append({"recipe": r.name, "diagnosis": r.diagnosis, "evidence": hits})
        return sorted(found, key=lambda x: -len(x["evidence"]))

    def trials(self) -> dict:
        with self.stage(self.cfg.timeboxes.total_engagement_hours):
            return run_trials(self)

    def reliability(self) -> dict:
        with self.stage(self.cfg.timeboxes.reliability_hours):
            return run_reliability(self)
