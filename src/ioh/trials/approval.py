"""A named human promotes one trial's config. Later trials and `export` start from it."""
from .. import quality
from ..core.evidence import now

CURRENT = "approvals/current.json"


def current(store, inputs_hash: str):
    if not (store.root / CURRENT).exists():
        return None
    data = store.read(CURRENT)
    return data if data.get("flags") is not None and data["inputs_hash"] == inputs_hash else None


def approve(store, cfg, inputs_hash: str, trial: str, by: str, note: str = "") -> dict:
    results = store.read("trials/results.json")
    entry = next((t for t in results["trials"] if t.get("evidence") == trial.rstrip("/")), None)
    if not entry or entry["status"] not in ("accepted", "pending_human_review"):
        choices = [t["evidence"] for t in results["trials"]
                   if t["status"] in ("accepted", "pending_human_review")]
        raise ValueError(f"not an approvable trial. Choose from: {choices}")
    if not by.strip():
        raise ValueError("--by needs the approver's name")
    blind = None
    if entry["status"] == "pending_human_review":
        if cfg.quality.enabled and not (entry.get("quality") or {}).get("passed"):
            raise ValueError("the automatic quality gate did not pass")
        sheet = store.root / trial / "blind_ab.csv"
        if sheet.exists():
            blind = quality.score_blind_ab(str(sheet), str(sheet.with_name("blind_ab_key.csv")),
                                           cfg.quality.long_output_blind_ab_max_worse)
            if not blind["passed"]:
                raise ValueError(f"blind A/B failed: {blind}")
            store.index(f"{trial.rstrip('/')}/blind_ab.csv")      # the filled sheet
    data = {"trial": entry["evidence"], "flags": entry["flags"], "by": by, "note": note,
            "approved_at": now(), "inputs_hash": inputs_hash, "blind_ab": blind}
    number = len(list((store.root / "approvals").glob("[0-9]*.json"))) + 1
    store.write(f"approvals/{number:03d}.json", data)
    store.write(CURRENT, data)
    return data


def revoke(store, by: str):
    store.write(CURRENT, {"flags": None, "inputs_hash": "", "revoked_by": by, "at": now()})
