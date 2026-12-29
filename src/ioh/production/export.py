"""Turn the approved/accepted config into files the client's DevOps applies themselves."""
import shlex

import yaml

from ..adapters.vllm import VllmServer
from ..trials import approval


def final_flags(h) -> tuple[dict, str]:
    """A config built on top of an approval is valid only while that approval stands."""
    approved = approval.current(h.store, h.inputs_hash())
    path = h.store.root / "trials/results.json"
    results = h.store.read("trials/results.json") if path.exists() else None
    started = results and results.get("started_from")
    if approved and (not results or started != approved["trial"]):
        return approved["flags"], f"approved {approved['trial']}"
    if results and (not started or approved):
        return results["final_config"], f"trial attempt {results['attempt']}"
    return h.cfg.baseline.config.flags(), "baseline (no accepted change)"


def command(h, flags: dict) -> list[str]:
    server = VllmServer(h.cfg.serving, h.cfg.model.name, h.store.root / "environment")
    cmd = server.command(flags)
    i = cmd.index("--host")          # deployment decides the bind address
    return ["vllm", "serve", cmd[i - 1]] + cmd[i + 2:]


def export(h) -> str:
    flags, source = final_flags(h)
    new, old = command(h, flags), command(h, h.cfg.baseline.config.flags())
    for name, cmd in (("serve.sh", new), ("rollback.sh", old)):
        note = source if name == "serve.sh" else "baseline config"
        h.store.text(f"export/{name}", f"#!/usr/bin/env bash\n# {note}. Test on staging first.\n"
                                       f"exec {shlex.join(cmd)}\n")
    h.store.text("export/k8s-args.yaml", yaml.safe_dump({"args": new[2:]}, sort_keys=False))
    return source
