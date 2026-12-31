"""CLI: ioh flags|observe|synth|validate|run|approve|capacity|export|verify|redact (see control.md)"""
import argparse
import json
import sys
from pathlib import Path

from . import quality, report
from .core.config import load_config
from .core.evidence import verify
from .engine import Harness
from .core import flags as flag_registry
from .core.evidence import Store
from .cost.capacity import run_capacity
from .production import export, observe, synth
from .report.redact import redact_file, terms_from_config
from .trials import approval
from . import commands

STAGES = {"audit": ["baseline", "report"],
          "sprint": ["baseline", "trials", "reliability", "report"],
          "retainer": ["baseline", "report"]}


def run(config: str, stage: str, base_dir: str, env: str | None = None):
    cfg = load_config(config, env)
    h = Harness(cfg, Path(base_dir))
    stages = STAGES[cfg.engagement_type] if stage == "all" else [stage]
    for s in stages:
        if s == "report" and h.store.read("baseline/summary.json")["inputs_hash"] != h.inputs_hash():
            raise RuntimeError("config changed since the baseline: use a new engagement_id")
        if s == "reliability" and not cfg.reliability.enabled:
            continue
        h.store.log("stage_start", stage=s)
        try:
            report.build(h.store, cfg) if s == "report" else getattr(h, s)()
        except Exception as e:
            h.store.log("stage_failed", stage=s, reason=str(e))
            raise
    print(f"Results: {h.store.root}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ioh")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--stage", default="all",
                   choices=["all", "baseline", "trials", "reliability", "report"])
    r.add_argument("--base-dir", default=".")
    v = sub.add_parser("validate")
    v.add_argument("--config", required=True)
    e = sub.add_parser("verify")
    e.add_argument("results", nargs="?")
    e.add_argument("--evidence")
    s = sub.add_parser("score-ab")
    s.add_argument("sheet")
    s.add_argument("key")
    s.add_argument("--max-worse", type=int, default=5)
    d = sub.add_parser("redact")
    d.add_argument("--in", dest="src", required=True)
    d.add_argument("--out", dest="dst", required=True)
    d.add_argument("--config", help="engagement.yaml: redact its client name and hosts")
    d.add_argument("--term", action="append", default=[])
    fl = sub.add_parser("flags", help="list tunable vLLM flags")
    fl.add_argument("--config", help="also check which ones the installed vLLM supports")
    ob = sub.add_parser("observe", help="read-only production metrics profile")
    ob.add_argument("--config", required=True)
    ob.add_argument("--snapshots", help="folder of <unixtime>.prom files instead of live scraping")
    ob.add_argument("--base-dir", default=".")
    sy = sub.add_parser("synth", help="synthetic trace from an observe profile")
    sy.add_argument("--profile", required=True)
    sy.add_argument("--out", required=True)
    sy.add_argument("-n", type=int, default=1000)
    sy.add_argument("--max-model-len", type=int, default=4096)
    for name in ("approve", "capacity", "export"):
        x = sub.add_parser(name)
        x.add_argument("--config", required=True)
        x.add_argument("--base-dir", default=".")
        if name == "approve":
            x.add_argument("--trial", help="evidence path, e.g. trials/attempt_01/001_...")
            x.add_argument("--by", required=True)
            x.add_argument("--note", default="")
            x.add_argument("--revoke", action="store_true")
            x.add_argument("--reject", action="store_true", help="reject a pending trial")
    commands.register(sub)
    for name, parser in sub.choices.items():
        if any(x.dest == "config" for x in parser._actions):
            parser.add_argument("--env", help="environment overlay (configs/envs/<name>.yaml or a path)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "run":
            run(a.config, a.stage, a.base_dir, a.env)
        elif a.cmd == "validate":
            load_config(a.config, a.env)
            print("config OK")
        elif a.cmd == "verify":
            target = a.evidence or a.results
            if not target:
                sys.exit("error: give the results folder (ioh verify --evidence <path>)")
            bad = verify(target)
            print("VALID" if not bad else "INVALID: " + "; ".join(bad))
            sys.exit(1 if bad else 0)
        elif a.cmd == "flags":
            supported = None
            if a.config:
                cfg = load_config(a.config, a.env)
                server = Harness.server_for(cfg)
                supported = server.supported_flags()
                if supported is None:
                    print("could not read the installed vLLM help; support is unknown")
            for key, (_, group, risk, what, _when) in flag_registry.FLAGS.items():
                mark = "" if supported is None else ("yes " if key.replace("_", "-") in supported else "NO  ")
                print(f"{mark}{flag_registry.cli_name(key):36} {group:10} {risk:9} {what}")
        elif a.cmd == "observe":
            cfg = load_config(a.config, a.env)
            store = Store(Path(a.base_dir) / cfg.results_dir / cfg.client / cfg.engagement_id,
                          cfg.model_dump())
            if a.snapshots:
                snaps = observe.load_snapshots(a.snapshots)
            elif cfg.production:
                snaps = observe.collect(cfg.production, store)
            else:
                sys.exit("error: add a production section to the config, or use --snapshots")
            profile = observe.analyse(snaps, cfg.slo)
            store.write("observe/profile.json", profile)
            print(f"requests {profile['requests']:.0f}, mean {profile['mean_rps']:.2f} rps, "
                  f"peak {profile['peak_rps']:.2f} rps")
            for d in profile["diagnosis"]:
                print(f"  {d['recipe']}: {d['diagnosis']} ({'; '.join(d['evidence'])})")
            for w in profile["warnings"]:
                print("  WARNING:", w)
            print(f"profile: {store.root / 'observe/profile.json'}")
        elif a.cmd == "synth":
            doc = json.loads(Path(a.profile).read_text())
            synth.synth(doc["data"], a.out, a.n, a.max_model_len)
            print(f"{a.n} synthetic rows: {a.out} (peak rps {doc['data']['peak_rps']:.2f})")
        elif a.cmd in ("approve", "capacity", "export"):
            h = Harness(load_config(a.config, a.env), Path(a.base_dir))
            if a.cmd == "approve":
                if a.reject:
                    approval.reject(h.store, a.trial or "", a.by, a.note)
                    print(f"rejected {a.trial}")
                elif a.revoke:
                    approval.revoke(h.store, a.by)
                    print("approval revoked: trials start from the baseline again")
                else:
                    d = approval.approve(h.store, h.cfg, h.inputs_hash(), a.trial or "", a.by, a.note)
                    print(f"approved {d['trial']}: {d['flags']}")
            elif a.cmd == "export":
                source = export.export(h)
                print(f"{source}: {h.store.root / 'export'}")
            else:
                if not h.server:
                    sys.exit("error: capacity needs a vLLM server the harness can start")
                h.check_same_hardware()
                flags, _ = export.final_flags(h)
                names = {"baseline": h.cfg.baseline.config.flags()}
                if flags != names["baseline"]:
                    names["final"] = flags
                with h.stage(h.cfg.timeboxes.total_engagement_hours):
                    out = run_capacity(h, names)
                for n, v in out["configs"].items():
                    print(n, {k: v[k] for k in ("max_slo_rps", "servers", "usd_per_month", "lower_bound")})
        elif commands.handle(a):
            pass
        elif a.cmd == "redact":
            terms = a.term + (terms_from_config(a.config) if a.config else [])
            redact_file(a.src, a.dst, terms)
            print(f"redacted copy: {a.dst} (review it before sharing)")
        else:
            print(json.dumps(quality.score_blind_ab(a.sheet, a.key, a.max_worse)))
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
