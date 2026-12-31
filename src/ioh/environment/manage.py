"""Scaffold a client engagement and list where every engagement stands."""
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def init(client: str, kind: str, model: str | None = None, engagement_id: str | None = None,
         base_dir: str = ".") -> Path:
    if not client or client.startswith((".", "_")) or "/" in client or "\\" in client:
        raise ValueError("client must be a plain folder name")
    target = Path(base_dir) / "configs" / client / "engagement.yaml"
    if target.exists():
        raise ValueError(f"{target} already exists")
    text = (ROOT / "configs/_template" / f"{kind}.yaml").read_text()
    today = date.today()
    text = (text.replace("CLIENT_NAME", client)
            .replace(f"YYYY-MM-{kind}", engagement_id or f"{today:%Y-%m}-{kind}")
            .replace("start_date: YYYY-MM-DD", f"start_date: {today.isoformat()}"))
    if model:
        text = text.replace("Qwen/Qwen2.5-7B-Instruct", model)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def status(results_dir: str) -> list[dict]:
    out = []
    for events in sorted(Path(results_dir).glob("*/*/events.jsonl")):
        root = events.parent
        lines = events.read_text().splitlines()
        last = json.loads(lines[-1]) if lines else {}
        done = [name for name, rel in (
            ("observe", "observe/profile.json"), ("baseline", "baseline/summary.json"),
            ("trials", "trials/results.json"), ("approved", "approvals/current.json"),
            ("reliability", "reliability/results.json"), ("capacity", "capacity/results.json"),
            ("report", "reports/executive.md")) if (root / rel).exists()]
        out.append({"client": root.parent.name, "engagement": root.name, "done": done,
                    "last_event": last.get("event"), "at": last.get("ts")})
    return out
