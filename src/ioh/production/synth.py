"""Build a synthetic trace with production's token-length shape. No client text is used."""
import json
import random
from pathlib import Path

WORDS = "time year people way day man thing woman life child world school state family".split()


def sample(hist: list, rng: random.Random) -> int:
    weights = [c for *_, c in hist]
    low, high, _ = rng.choices(hist, weights=weights)[0]
    return max(1, int(low if high == "inf" else rng.uniform(low, high)))


def synth(profile: dict, out: str, n: int, max_model_len: int, seed: int = 1) -> int:
    hist = profile["histograms"]
    if not all(sum(c for *_, c in hist[k]) for k in ("prompt_tokens", "output_tokens")):
        raise ValueError("the profile has no token-length histograms")
    rng = random.Random(seed)
    hit = profile["signals"].get("prefix_cache_hit_rate", 0.0)
    shared = [rng.choice(WORDS) for _ in range(max_model_len)]
    with Path(out).open("w") as f:
        for _ in range(n):
            out_len = min(sample(hist["output_tokens"], rng), max_model_len // 2)
            in_len = min(sample(hist["prompt_tokens"], rng), max_model_len - out_len - 64)
            keep = int(in_len * hit)          # about one token per common word
            words = shared[:keep] + [rng.choice(WORDS) for _ in range(in_len - keep)]
            f.write(json.dumps({"prompt": " ".join(words), "max_tokens": out_len,
                                "ignore_eos": True}) + "\n")
    return n
