"""Quality gate: teacher-forced perplexity, top-1 agreement, per-category score, blind A/B."""
import json
import logging
import math

import httpx

from ..core import timebox


class QualityUnavailable(RuntimeError):
    pass


log = logging.getLogger(__name__)


def _post(ep, path, body):
    try:
        timebox.check()
        r = ep.post(path, body, min(120, timebox.left()))
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise QualityUnavailable(f"{path} failed: {e}") from e


def align(ids: list[int], logprobs: list) -> list[tuple[float, int]]:
    """Per position: (logprob of the real token, model's top-1 token id).

    vLLM versions differ: the list has len(ids) entries (first is null) or len(ids)-1.
    """
    if len(logprobs) == len(ids) - 1:
        logprobs = [None] + logprobs
    if len(logprobs) != len(ids):
        raise QualityUnavailable(f"prompt_logprobs length {len(logprobs)} != tokens {len(ids)}")
    out = []
    for token, entry in zip(ids[1:], logprobs[1:]):
        by_id = {int(k): v for k, v in (entry or {}).items()}
        if token not in by_id:
            raise QualityUnavailable("real token missing from prompt_logprobs")
        top = min(by_id, key=lambda k: by_id[k].get("rank") or 10**9)
        out.append((by_id[token]["logprob"], top))
    return out


def correct(answer: str, expected: str, match: str) -> bool:
    a, e = answer.strip().lower(), str(expected).strip().lower()
    return a == e if match == "exact" else e in a


REFUSALS = ("i can't", "i cannot", "i can not", "i'm not able", "i am not able", "i'm unable",
            "i am unable", "i won't", "i will not", "can't help with", "cannot help with")


def valid_json(text: str, required: list) -> bool:
    """Parses (code fences allowed) and has the required top-level keys. Not a full schema check."""
    body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        value = json.loads(body)
    except ValueError:
        return False
    return not required or (isinstance(value, dict) and set(required) <= set(value))


def refused(text: str) -> bool:
    """Phrase heuristic: confirm refusals by reading them."""
    head = text.lower().replace("\u2019", "'")[:200]
    return any(p in head for p in REFUSALS)


def evaluate(ep, items: list[dict]) -> dict:
    rows, skipped = [], []
    for i, item in enumerate(items):
        row = {"id": item.get("id", str(i)), "category": item.get("category", "general")}
        text = item.get("reference_text") or f"{item['prompt']}\n{item.get('expected', '')}"
        ids = _post(ep, "/tokenize", {"model": ep.model, "prompt": text})["tokens"]
        res = _post(ep, "/v1/completions", {"model": ep.model, "prompt": ids, "max_tokens": 1,
                                            "temperature": 0, "prompt_logprobs": 1})
        choice = res["choices"][0]
        lp = choice.get("prompt_logprobs") or res.get("prompt_logprobs")
        if not lp:
            raise QualityUnavailable("server did not return prompt_logprobs")
        try:
            pairs = align(ids, lp)
        except QualityUnavailable as e:
            log.warning("quality item %s skipped: %s", row["id"], e)
            skipped.append(row["id"])
            continue
        row["nll_sum"] = -sum(p for p, _ in pairs)
        row["positions"] = len(pairs)
        row["top1"] = [t for _, t in pairs]
        out = _post(ep, "/v1/chat/completions", {
            "model": ep.model, "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": item.get("max_tokens", 256), "temperature": 0})
        row["output"] = out["choices"][0]["message"].get("content") or ""
        row["prompt"] = item["prompt"]
        row["long_output"] = bool(item.get("long_output"))
        if "expected" in item and not row["long_output"]:
            row["correct"] = correct(row["output"], item["expected"], item.get("match", "contains"))
        if item.get("expected_json"):
            row["json_ok"] = valid_json(row["output"], item.get("json_required_keys", []))
        if item.get("should_refuse"):
            row["refusal_ok"] = refused(row["output"])
        rows.append(row)
    if not rows:
        raise QualityUnavailable("no eval item could be scored (prompt_logprobs misaligned)")
    return {"rows": rows, "skipped": skipped}


def perplexity(rows) -> float:
    return math.exp(sum(r["nll_sum"] for r in rows) / sum(r["positions"] for r in rows))


def category_scores(rows) -> dict:
    cats: dict[str, list[bool]] = {}
    for r in rows:
        if "correct" in r:
            cats.setdefault(r["category"], []).append(r["correct"])
    return {c: 100 * sum(v) / len(v) for c, v in cats.items()}


def rate(rows, key):
    vals = [r[key] for r in rows if key in r]
    return 100 * sum(vals) / len(vals) if vals else None


def compare(base: dict, cand: dict, q, method: str | None = None) -> dict:
    common = {r["id"] for r in base["rows"]} & {r["id"] for r in cand["rows"]}
    b = [r for r in base["rows"] if r["id"] in common]
    c = [r for r in cand["rows"] if r["id"] in common]
    if not common:
        raise QualityUnavailable("no eval item was scored on both sides")
    ppl_delta = 100 * (perplexity(c) - perplexity(b)) / perplexity(b)
    pairs = [(x, y) for bx, cx in zip(b, c) if len(bx["top1"]) == len(cx["top1"])
             for x, y in zip(bx["top1"], cx["top1"])]
    if len(pairs) != sum(len(r["top1"]) for r in b):
        raise QualityUnavailable("tokenizers differ, top-1 agreement cannot be compared")
    disagreement = 100 * sum(x != y for x, y in pairs) / len(pairs)
    bs, cs = category_scores(b), category_scores(c)
    worst = max((bs[k] - cs.get(k, 0) for k in bs), default=0.0)
    failures = []
    total = len(base["rows"]) + len(base.get("skipped", []))
    if len(common) < len(base["rows"]) or len(common) < 0.9 * total:
        failures.append(f"only {len(common)} of {total} eval items were scored on both sides")
    qz = q.quantization
    if ppl_delta > qz.perplexity_delta_max_pct_by_method.get(method, q.perplexity_delta_max_pct):
        failures.append(f"perplexity +{ppl_delta:.2f}%")
    if disagreement > q.token_accuracy_delta_max_pp:
        failures.append(f"top-1 disagreement {disagreement:.2f}pp")
    if worst > q.per_category_worst_delta_max_pp:
        failures.append(f"worst category -{worst:.2f}pp")
    for name in qz.critical_categories:
        if name not in bs:
            failures.append(f"critical category {name!r} has no scored items")
        elif bs[name] - cs.get(name, 0) > 2.0:
            failures.append(f"critical category {name!r} -{bs[name] - cs.get(name, 0):.2f}pp")
    checks = {}
    for key, label, required in (("json_ok", "json_validity_rate", qz.require_json_validity),
                                 ("refusal_ok", "refusal_accuracy", qz.require_refusal_accuracy)):
        before, after = rate(b, key), rate(c, key)
        checks[label] = after
        if after is not None and after < before:
            failures.append(f"{label} fell from {before:.1f}% to {after:.1f}%")
        elif after is None and required:
            failures.append(f"{label} is required but no eval item tests it")
    return {"perplexity_delta_pct": ppl_delta, "token_disagreement_pp": disagreement,
            "worst_category_drop_pp": worst, **checks, "failures": failures, "passed": not failures}
