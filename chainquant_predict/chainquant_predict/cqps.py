"""ChainQuant Predictability Score.

    CQPS = 100 * P_dir * uncertainty_q * liquidity_q * data_q * stability_q

Each quality factor is constrained to [0, 1]. The score measures RELIABILITY,
not bullishness — direction is a separate field. Any gate at/near zero drives the
score down and flips the signal to 'Insufficient Edge'.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Prediction:
    direction: str                 # 'up' | 'down' | 'neutral'
    calibrated_probability: float  # P of the predicted direction, in [0,1]
    expected_net_return: float
    uncertainty_quality: float     # 1 - normalized ensemble dispersion, [0,1]
    liquidity_quality: float       # [0,1]
    data_quality: float            # [0,1]
    stability_quality: float       # [0,1] (feature-importance / drift stability)
    horizon: str
    model_version: str
    generated_at: str
    expires_at: str


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_cqps(p: Prediction, *, cost: float, safety_margin: float = 0.0005,
                 min_liquidity_q: float = 0.3, min_data_q: float = 0.5,
                 max_uncertainty: float = 0.7) -> dict:
    q = (_clip01(p.calibrated_probability) * _clip01(p.uncertainty_quality) *
         _clip01(p.liquidity_quality) * _clip01(p.data_quality) *
         _clip01(p.stability_quality))
    score = round(100 * q, 1)

    suppressed, reasons = False, []
    if p.expected_net_return <= cost + safety_margin and p.direction != "neutral":
        suppressed = True; reasons.append("edge_below_cost")
    if p.liquidity_quality < min_liquidity_q:
        suppressed = True; reasons.append("insufficient_liquidity")
    if p.data_quality < min_data_q:
        suppressed = True; reasons.append("poor_data_quality")
    if (1 - p.uncertainty_quality) > max_uncertainty:
        suppressed = True; reasons.append("excessive_uncertainty")

    return {
        "predictability_score": 0.0 if suppressed else score,
        "direction": "neutral" if suppressed else p.direction,
        "label": "Insufficient Edge" if suppressed else p.direction.upper(),
        "calibrated_probability": round(p.calibrated_probability, 4),
        "expected_net_return": round(p.expected_net_return, 6),
        "liquidity_quality": round(p.liquidity_quality, 3),
        "data_quality": round(p.data_quality, 3),
        "horizon": p.horizon,
        "model_version": p.model_version,
        "generated_at": p.generated_at,
        "expires_at": p.expires_at,
        "suppressed_reasons": reasons,
    }
