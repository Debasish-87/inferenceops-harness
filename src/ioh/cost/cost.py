def run_cost(m: dict, gpu_hourly_usd: float) -> dict:
    usd = gpu_hourly_usd * m["wall_s"] / 3600
    good = m["goodput_rps"] * m["wall_s"]
    wh, tok = m.get("energy_wh"), m["output_tokens"]
    return {"usd_per_1m_output_tokens": usd / tok * 1e6 if tok else None,
            "usd_per_successful_request": usd / good if good else None,
            "wh_per_1k_tokens": wh / tok * 1000 if wh and tok else None}
