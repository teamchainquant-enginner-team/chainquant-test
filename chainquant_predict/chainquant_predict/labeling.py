"""Cost-aware triple-barrier labeling.

Label at event time t uses ONLY prices in the window (t, t+h]. Nothing after
t+h can affect a label — this is the property the leakage tests assert.

Three classes, volatility-scaled, cost-aware:
    +1  actionable-up    (an upper barrier > cost was hit first)
     0  no edge          (neither cost-clearing barrier hit before the horizon)
    -1  actionable-down  (a lower barrier > cost was hit first)

Events that do not yet have a full horizon of future data return label = NaN.
We never fabricate a label we cannot compute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(
    prices: pd.Series,
    horizon: int,
    volatility: pd.Series,
    cost: float = 0.002,
    k: float = 1.5,
    safety_margin: float = 0.0005,
) -> pd.DataFrame:
    """Label every point in `prices` (indexed 0..N-1 or by time).

    Args:
        prices: close prices, ascending time order.
        horizon: vertical barrier, in bars.
        volatility: per-bar volatility estimate (e.g. rolling realized vol),
            aligned to `prices`, backward-looking only.
        cost: round-trip transaction cost as a fraction (fees+spread+slippage).
        k: barrier width in volatility units.
        safety_margin: extra return required above cost for a barrier to count.

    Returns:
        DataFrame with columns: label, barrier, touched_at, gross_return.
        `label` is NaN where the full horizon is not available.
    """
    p = prices.to_numpy(dtype=float)
    vol = volatility.to_numpy(dtype=float)
    n = len(p)
    logp = np.log(p)

    # A barrier only "counts" if it clears cost + margin. Scale with vol but floor
    # at the cost-clearing level so we never label noise as edge.
    floor = cost + safety_margin
    thr = np.maximum(k * vol, floor)

    labels = np.full(n, np.nan)
    barriers = np.full(n, np.nan)
    touched = np.full(n, np.nan)
    gross = np.full(n, np.nan)

    for t in range(n):
        end = t + horizon
        if end >= n or not np.isfinite(thr[t]):
            continue  # no full horizon yet, or no vol estimate -> leave NaN

        up = thr[t]
        dn = -thr[t]
        label = 0
        hit_at = end
        # Walk the path (t, t+h]; first barrier touched wins.
        for j in range(t + 1, end + 1):
            r = logp[j] - logp[t]
            if r >= up:
                label, hit_at = 1, j
                break
            if r <= dn:
                label, hit_at = -1, j
                break

        labels[t] = label
        barriers[t] = up
        touched[t] = hit_at
        gross[t] = logp[hit_at] - logp[t]

    return pd.DataFrame(
        {"label": labels, "barrier": barriers, "touched_at": touched, "gross_return": gross},
        index=prices.index,
    )


def net_return(gross: float, cost: float) -> float:
    """Return after round-trip cost. A positive label is only economically real
    if this exceeds zero — enforced by construction since barrier > cost."""
    return gross - cost if gross > 0 else gross + cost
