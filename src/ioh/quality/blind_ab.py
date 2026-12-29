"""Blind A/B sheet with a separate shuffled key, scored by a human."""
import csv
import random
from pathlib import Path


def write_blind_ab(base: dict, cand: dict, folder: Path, seed: int = 1) -> int:
    """blind_ab.csv hides which side is which; blind_ab_key.csv is for scoring later."""
    rng = random.Random(seed)
    cand_rows = {r["id"]: r for r in cand["rows"]}
    pairs = [(r, cand_rows[r["id"]]) for r in base["rows"] if r["long_output"]]
    if not pairs:
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "blind_ab.csv").open("w", newline="") as f, \
         (folder / "blind_ab_key.csv").open("w", newline="") as k:
        sheet, key = csv.writer(f), csv.writer(k)
        sheet.writerow(["id", "prompt", "answer_A", "answer_B", "worse (A/B/same)"])
        key.writerow(["id", "candidate_side"])
        for b, c in pairs:
            side = rng.choice("AB")
            a, bb = (c, b) if side == "A" else (b, c)
            sheet.writerow([b["id"], b["prompt"], a["output"], bb["output"], ""])
            key.writerow([b["id"], side])
    return len(pairs)


def score_blind_ab(sheet: str, key: str, max_worse: int) -> dict:
    with open(key, newline="") as f:
        sides = {r["id"]: r["candidate_side"] for r in csv.DictReader(f)}
    with open(sheet, newline="") as f:
        votes = {r["id"]: r["worse (A/B/same)"].strip().upper() for r in csv.DictReader(f)}
    if any(votes.get(i) not in ("A", "B", "SAME") for i in sides):
        raise ValueError("fill every row with A, B or same")
    worse = sum(votes[i] == side for i, side in sides.items())
    return {"rated": len(sides), "candidate_worse": worse, "passed": worse <= max_worse}
