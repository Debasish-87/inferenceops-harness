"""Best-effort removal of secrets and identities before sharing. Review the output yourself."""
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import yaml

SECRET_KEYS = {"api_key", "api_key_env", "authorization", "token", "password", "secret",
               "client", "endpoint", "host", "hostname"}
PATTERNS = [(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "[SECRET]"),
            (r"\b(sk|hf|ghp)[-_][A-Za-z0-9_\-]{8,}", "[SECRET]"),
            (r"https?://[^\s\"'`|)]+", "[URL]"),
            (r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]"),
            (r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "[HOST]")]


def terms_from_config(path: str) -> list[str]:
    """Client name and endpoint hosts, read from an engagement.yaml."""
    d = yaml.safe_load(Path(path).read_text())
    urls = [(d.get(k) or {}).get("endpoint") for k in ("serving", "baseline")]
    return [d.get("client", "")] + [urlparse(u).hostname for u in urls if u]


def redact_text(text: str, terms: list[str]) -> str:
    for pattern, tag in PATTERNS:
        text = re.sub(pattern, tag, text)
    for term in sorted(filter(None, terms), key=len, reverse=True):
        text = re.sub(re.escape(term), "[REDACTED]", text, flags=re.I)
    return text


def redact_obj(obj, terms):
    if isinstance(obj, dict):
        return {redact_text(k, terms): "[REDACTED]" if k.lower() in SECRET_KEYS and v else redact_obj(v, terms)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(x, terms) for x in obj]
    return redact_text(obj, terms) if isinstance(obj, str) else obj


def redact_file(src: str, dst: str, terms: list[str]):
    text = Path(src).read_text()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and (client := (data.get("data") or data).get("client")
                                       if isinstance(data.get("data") or data, dict) else None):
            terms = terms + [client]
        out = json.dumps(redact_obj(data, terms), indent=2)
    except json.JSONDecodeError:
        out = redact_text(text, terms)
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("--out must differ from --in (keep the original evidence)")
    Path(dst).write_text(out + ("" if out.endswith("\n") else "\n"))
