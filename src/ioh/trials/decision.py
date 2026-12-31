"""Mechanical accept/reject. Weight changes are never accepted without a human."""
from ..core.flags import CAPACITY_FLAGS, REVIEW_FLAGS

MIN_KERNEL_FRACTION = 0.05


def changes_weights(before: dict, after: dict) -> bool:
    return any(before.get(k) != after.get(k) for k in REVIEW_FLAGS)


def narrows_service(before: dict, after: dict) -> bool:
    """Admission limits and context caps change what the client's users can send."""
    return any(before.get(k) != after.get(k) for k in CAPACITY_FLAGS)


def amdahl(fraction: float, speedup: float) -> float:
    return 1 / ((1 - fraction) + fraction / speedup)


def kernel_gate(profile, profile_exists: bool) -> tuple[str, str]:
    if profile is None or not profile_exists:
        return "rejected", "no profile: set optimization.kernel_profile with an existing profile_file"
    if profile.time_fraction < MIN_KERNEL_FRACTION:
        return "rejected", (f"fraction too small for kernel optimization "
                            f"({profile.time_fraction:.3f} < {MIN_KERNEL_FRACTION})")
    bound = amdahl(profile.time_fraction, profile.speedup)
    return "manual", f"manual kernel work allowed; end-to-end speedup is at most {bound:.3f}x"


def decide(prev: dict, trial: dict, slo, quality: dict | None, min_gain_pct: float) -> dict:
    """Accept only if goodput gain beats noise AND every gate passes."""
    reasons = []
    delta = trial["goodput_rps"] - prev["goodput_rps"]
    noise = 2 * max(prev["goodput_std"], trial["goodput_std"])
    floor = max(noise, prev["goodput_rps"] * min_gain_pct / 100)
    if delta <= floor:
        reasons.append(f"goodput delta {delta:+.3f} rps not above noise floor {floor:.3f}")
    reasons += trial["slo_violations"]
    if trial["error_rate"] > slo.error_rate_max:
        reasons.append(f"error rate {trial['error_rate']:.4f} over {slo.error_rate_max}")
    if quality is not None and not quality["passed"]:
        reasons += quality.get("failures") or [quality.get("reason", "quality not verified")]
    gain = 100 * delta / prev["goodput_rps"] if prev["goodput_rps"] else None
    return {"accept": not reasons, "reasons": reasons, "goodput_delta_rps": delta,
            "goodput_gain_pct": gain}
