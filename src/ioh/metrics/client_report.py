def verify_client_report(measured: dict, reported: dict, tolerance_pct: float) -> dict:
    """Compare the client's stated numbers with ours at the lowest load point."""
    rows = []
    for key, claimed in reported.items():
        if not claimed:
            continue
        got = measured.get(key)
        delta = None if got is None else 100 * (got - claimed) / claimed
        rows.append({"metric": key, "reported": claimed, "measured": got, "delta_pct": delta,
                     "reproduced": delta is not None and abs(delta) <= tolerance_pct})
    return {"rows": rows, "tolerance_pct": tolerance_pct,
            "reproduced": all(r["reproduced"] for r in rows) if rows else None}
