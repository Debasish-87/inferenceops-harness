"""CLI for environments, quantization, serving plans and kernel profiling."""
import json
import os
import sys
from pathlib import Path

from .core.config import ENV_DIR, load_config
from .engine import Harness
from .environment import doctor, manage
from .hardware import inventory
from .kernels import candidates, profiler
from .quantization import evaluate, resolver
from .quantization.matrix import METHODS, support
from .serving import tuning


def register(sub):
    def add(name, help_, config=True, **kw):
        x = sub.add_parser(name, help=help_)
        if config:
            x.add_argument("--config", required=True, **kw)
            x.add_argument("--base-dir", default=".")
        return x

    d = sub.add_parser("doctor", help="check this machine (and a config) before spending GPU hours")
    d.add_argument("--config")
    d.add_argument("--base-dir", default=".")
    i = sub.add_parser("init", help="create configs/<client>/engagement.yaml")
    i.add_argument("--client", required=True)
    i.add_argument("--type", required=True, choices=["audit", "sprint", "retainer"])
    i.add_argument("--model")
    i.add_argument("--id")
    i.add_argument("--base-dir", default=".")
    s = sub.add_parser("status", help="every engagement under a results folder")
    s.add_argument("--results", default="results")
    sub.add_parser("envs", help="list environment profiles")
    q = sub.add_parser("quantize-prepare", help="resolve (and download) a pre-quantized checkpoint")
    q.add_argument("--model", required=True)
    q.add_argument("--method", required=True, choices=list(METHODS))
    q.add_argument("--repo")
    q.add_argument("--download", action="store_true")
    e = add("quantize-evaluate", "quality screen of the methods this GPU supports")
    e.add_argument("--repo", action="append", default=[], metavar="METHOD=ORG/NAME")
    e.add_argument("--method", action="append", choices=list(METHODS))
    add("serving-plan", "propose flag bundles from the baseline signals")
    add("trials-summary", "marginal gains, config diff and next steps")
    k = add("kernel-profile", "profile the server and print Amdahl bounds")
    k.add_argument("--duration", type=float, default=30)
    k.add_argument("--output")
    k.add_argument("--trace", help="parse an existing trace file instead of profiling")


def handle(a) -> bool:
    cmd = a.cmd
    if cmd == "doctor":
        report = doctor.check(load_config(a.config, a.env) if a.config else None, a.base_dir)
        print(doctor.text(report))
        if not report["ok"]:
            sys.exit(1)
    elif cmd == "init":
        path = manage.init(a.client, a.type, a.model, a.id, a.base_dir)
        folder = path.parent
        print(f"created {path}\nnext: add {folder}/workload.jsonl and {folder}/golden_eval.jsonl, "
              f"edit SLO and price, then `ioh doctor --config {path} --env <name>`")
    elif cmd == "status":
        rows = manage.status(a.results)
        for r in rows:
            print(f"{r['client']:20} {r['engagement']:24} {','.join(r['done']) or '-'}  (last: {r['last_event']})")
        if not rows:
            print(f"no engagements under {a.results}")
    elif cmd == "envs":
        for p in sorted(ENV_DIR.glob("*.yaml")):
            print(f"{p.stem:12} {p.read_text().splitlines()[0].lstrip('# ')}")
    elif cmd == "quantize-prepare":
        found = resolver.resolve_quantized_repo(a.model, a.method, os.environ.get("HF_TOKEN"), a.repo)
        names = inventory.gpu_names()
        state = next((x["status"] for x in support(names) if x["method"] == a.method), "NOT supported")
        print(f"repo: {found['repo_id']}  exists: {found['exists_on_hf']}  size GB: {found['size_gb_estimate']}")
        print(f"GPU {', '.join(sorted(set(names))) or 'not detected'}: {a.method} is {state}")
        print(evaluate.snippet(a.method, found["repo_id"]))
        if a.download:
            resolver.download(found["repo_id"], os.environ.get("HF_TOKEN"))
            print("downloaded")
    elif cmd == "quantize-evaluate":
        if bad := [x for x in a.repo if "=" not in x]:
            sys.exit(f"error: --repo must be METHOD=ORG/NAME, got {bad}")
        h = Harness(load_config(a.config, a.env), Path(a.base_dir))
        with h.stage(h.cfg.timeboxes.total_engagement_hours):
            result = evaluate.evaluate(h, dict(x.split("=", 1) for x in a.repo), a.method)
        if result["status"] == "requires_server":
            print("requires_server: run this where the harness can start vLLM (serving.stack: vllm)")
            return True
        print(evaluate.table(result))
        best = result["recommended"]
        if best:
            row = next(r for r in result["rows"] if r["method"] == best)
            how = (f'on-the-fly: use optimization '
                   f'recipes_allowed: [quantization_fp8_online]' if row.get("on_the_fly") else evaluate.snippet(best, row["repo"]))
            print(f"\nrecommended to try next (quality screen only): {best}\n{how}")
        else:
            print("\nno method passed on known-supported hardware")
    elif cmd in ("serving-plan", "trials-summary"):
        h = Harness(load_config(a.config, a.env), Path(a.base_dir))
        if cmd == "serving-plan":
            items = tuning.plan(h.store.read("baseline/summary.json"), h.cfg)
            print(tuning.plan_text(items))
        else:
            print(tuning.summary_text(h.store.read("trials/results.json"),
                                      h.cfg.baseline.config.flags(), h.cfg))
    elif cmd == "kernel-profile":
        h = Harness(load_config(a.config, a.env), Path(a.base_dir))
        if a.trace:
            data = profiler.parse_profile(a.trace)
        elif h.server:
            with h.stage(h.cfg.timeboxes.total_engagement_hours):
                data = profiler.capture(h, a.duration, h.store.root / "kernel_profile/traces")
        else:
            data = {}
        if not data:
            print("no profile data: kernel recipes stay rejected")
            return True
        out = Path(a.output) if a.output else h.store.root / "kernel_profile/profile.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2))
        print(f"profile: {out}\nshares are of GPU kernel time, so bounds are optimistic")
        for s in candidates.suggest_kernels(data, h.cfg.optimization.kernel_candidates or None):
            print(f"  {s['name']:10} {100 * s['time_fraction']:5.1f}%  bound at {s['assumed_speedup']}x: "
                  f"{s['bound_assumed']:.3f}x  ceiling: {s['ceiling'] or float('inf'):.3f}x  "
                  f"{'worth a look' if s['worth_it'] else 'below the 5% gate'}")
        print(f"set optimization.kernel_profile_path: {out}")
    else:
        return False
    return True
