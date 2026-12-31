def run_cost(m: dict, gpu_hourly_usd: float, gpu_count: int = 1, price_per: str = "server") -> dict:
    """price_per="server": the hourly price covers the whole machine. "gpu": it is per GPU."""
    wall = m["wall_s"]
    usd = gpu_hourly_usd * wall / 3600 * (gpu_count if price_per == "gpu" else 1)
    good = m["goodput_rps"] * wall
    wh, tok = m.get("energy_wh"), m["output_tokens"]
    tok_in, done = m.get("total_input_tokens"), m.get("completed")
    per_m = usd / tok * 1e6 if tok else None
    per_good = usd / good if good else None
    tps = m.get("output_tokens_per_s")
    return {
        "usd_per_1m_output_tokens": per_m, "usd_per_successful_request": per_good,
        "wh_per_1k_tokens": wh / tok * 1000 if wh and tok else None,
        "gpu_hourly_usd": gpu_hourly_usd, "gpu_count": gpu_count, "price_per": price_per,
        "cost_per_run_usd": usd, "cost_per_1m_output_tokens": per_m,
        "cost_per_1m_input_tokens": usd / tok_in * 1e6 if tok_in else None,
        "cost_per_successful_request": per_good,
        "cost_per_request": usd / done if done else None,
        "tokens_per_sec_per_gpu": tps / gpu_count if tps is not None else None,
        "gpu_hours_per_1m_tokens": gpu_count * wall / 3600 / tok * 1e6 if tok else None,
    }
