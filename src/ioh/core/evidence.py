"""Evidence store: every file is hashed and tied to a config snapshot and package pins."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import digest


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Store:
    def __init__(self, root: Path, config: dict):
        self.root = Path(root)
        (self.root / "environment").mkdir(parents=True, exist_ok=True)
        self.config_hash = digest(config)
        pins = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}"
                                for d in metadata.distributions())) + "\n"
        sha = hashlib.sha256(pins.encode()).hexdigest()
        self.pins = f"environment/requirements_{sha[:12]}.lock@sha256:{sha}"
        self._once(f"environment/requirements_{sha[:12]}.lock", pins)
        self._once(f"environment/config_{self.config_hash[:12]}.json",
                   json.dumps(config, indent=2, sort_keys=True, default=str))

    def _once(self, rel: str, content: str):
        if not (self.root / rel).exists():
            self.text(rel, content)

    def log(self, event: str, **fields):
        line = json.dumps({"ts": now(), "event": event, **fields}, default=str)
        print(line, file=sys.stderr, flush=True)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(line + "\n")

    def write(self, rel: str, data) -> str:
        doc = {"config_hash": self.config_hash, "version_pins": self.pins,
               "evidence_file": rel, "timestamp": now(), "data": data}
        return self.text(rel, json.dumps(doc, indent=2, default=str))

    def text(self, rel: str, content: str) -> str:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.index(rel)
        return rel

    def index(self, rel: str):
        entry = {"file": rel, "sha256": file_sha(self.root / rel), "ts": now(),
                 "config_hash": self.config_hash, "version_pins": getattr(self, "pins", None)}
        with (self.root / "evidence_index.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def indexed(self) -> dict:
        path = self.root / "evidence_index.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return {e["file"]: e["sha256"] for e in map(json.loads, lines)}

    def seal(self):
        """Index files written by others (GPU CSVs, server logs). Never re-hashes known files."""
        known = self.indexed()
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root).as_posix()
            if p.is_file() and rel not in known and rel not in (
                    "evidence_index.jsonl", "events.jsonl", "time_used.json"):
                self.index(rel)

    def read(self, rel: str):
        if not (self.root / rel).exists():
            raise FileNotFoundError(f"{rel} not found in {self.root}: run the earlier stage first, "
                                    "with the same --config and --env")
        return json.loads((self.root / rel).read_text())["data"]


def verify(root: str) -> list[str]:
    """Return problems; empty means valid. Detects edits, not a forger who rewrites the index."""
    root = Path(root)
    index = root / "evidence_index.jsonl"
    if not index.exists():
        return ["evidence_index.jsonl is missing"]
    latest = {}
    for line in index.read_text().splitlines():
        e = json.loads(line)
        latest[e["file"]] = e["sha256"]
    bad = []
    for rel, sha in latest.items():
        path = root / rel
        if not path.exists():
            bad.append(f"{rel}: missing")
            continue
        if file_sha(path) != sha:
            bad.append(f"{rel}: file hash mismatch")
            continue
        if path.suffix != ".json" or rel.startswith("environment/config_"):
            continue
        doc = json.loads(path.read_text())
        if "config_hash" not in doc:
            continue
        snapshot = root / f"environment/config_{doc['config_hash'][:12]}.json"
        if not snapshot.exists() or digest(json.loads(snapshot.read_text())) != doc["config_hash"]:
            bad.append(f"{rel}: config_hash does not match a stored config")
        lock, _, pin_sha = doc["version_pins"].partition("@sha256:")
        if not (root / lock).exists() or file_sha(root / lock) != pin_sha:
            bad.append(f"{rel}: version pins do not match")
    return bad
