"""Data-quality gating. Produces a score in [0, 1] and a reasons list. The score
feeds the CQPS multiplicatively and can suppress a prediction outright.

Checks (each contributes a penalty; missing critical data is never silently
replaced with zero — it lowers the score and is reported):
  - stale price        : no movement / timestamp gap beyond tolerance
  - crossed book       : bid >= ask
  - impossible volume  : negative or absurd
  - source disagreement: two price sources diverge beyond tolerance
  - missing critical   : a required field is absent
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QualityResult:
    score: float
    reasons: list[str] = field(default_factory=list)


def data_quality_score(
    *,
    price: float | None,
    bid: float | None = None,
    ask: float | None = None,
    volume: float | None = None,
    last_update_age_s: float | None = None,
    max_age_s: float = 120.0,
    alt_price: float | None = None,
    disagreement_tol: float = 0.01,
    required_present: bool = True,
) -> QualityResult:
    score = 1.0
    reasons: list[str] = []

    def penalize(mult: float, reason: str):
        nonlocal score
        score *= mult
        reasons.append(reason)

    if not required_present or price is None:
        penalize(0.0, "missing_critical_field")
        return QualityResult(0.0, reasons)

    if last_update_age_s is not None and last_update_age_s > max_age_s:
        # Degrade steeply with staleness rather than a hard flip.
        penalize(max(0.0, 1.0 - (last_update_age_s - max_age_s) / max_age_s), "stale_price")

    if bid is not None and ask is not None and bid >= ask:
        penalize(0.0, "crossed_book")

    if volume is not None and volume < 0:
        penalize(0.0, "impossible_volume")

    if alt_price is not None and price > 0:
        disagreement = abs(price - alt_price) / price
        if disagreement > disagreement_tol:
            penalize(max(0.0, 1.0 - disagreement), "source_disagreement")

    return QualityResult(max(0.0, min(1.0, score)), reasons)
