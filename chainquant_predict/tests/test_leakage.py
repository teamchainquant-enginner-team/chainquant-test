"""Leakage tests — the acceptance gate. If any of these fail, no result the model
produces is trustworthy. Run: pytest -q  (or python -m pytest)
"""
import numpy as np
import pandas as pd

from chainquant_predict.labeling import triple_barrier_labels
from chainquant_predict.features import build_feature_frame, vol_adjusted_momentum, realized_vol
from chainquant_predict.splits import walk_forward_splits


def _synth_prices(n=500, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(steps))
    idx = pd.RangeIndex(n)
    return pd.DataFrame(
        {"open": close, "high": close * 1.003, "low": close * 0.997,
         "close": close, "volume": rng.uniform(1e5, 1e6, n)},
        index=idx,
    )


# ── LABELER: nothing after t+h may change a label ──────────────────────
def test_label_ignores_future_beyond_horizon():
    df = _synth_prices()
    close = df["close"]
    vol = realized_vol(close, 24)
    horizon = 24

    full = triple_barrier_labels(close, horizon, vol, cost=0.002, k=1.5)

    # For a set of events, truncate the series right at t+h. The label MUST be
    # identical — proving no information beyond the horizon leaked in.
    for t in [50, 120, 240, 300]:
        end = t + horizon
        trunc_close = close.iloc[: end + 1]
        trunc_vol = vol.iloc[: end + 1]
        trunc = triple_barrier_labels(trunc_close, horizon, trunc_vol, cost=0.002, k=1.5)
        assert full["label"].iloc[t] == trunc["label"].iloc[t], f"future leaked at t={t}"


def test_incomplete_horizon_is_nan_not_fabricated():
    df = _synth_prices(n=100)
    close = df["close"]
    vol = realized_vol(close, 24)
    out = triple_barrier_labels(close, horizon=24, volatility=vol)
    # Last `horizon` rows cannot be labeled yet.
    assert out["label"].iloc[-24:].isna().all()


def test_barrier_exceeds_cost():
    df = _synth_prices()
    vol = realized_vol(df["close"], 24)
    out = triple_barrier_labels(df["close"], 24, vol, cost=0.002, k=1.5, safety_margin=0.0005)
    valid = out["barrier"].dropna()
    assert (valid >= 0.0025 - 1e-12).all(), "a barrier was allowed inside the cost band"


# ── FEATURES: computed at t must not use any row after t ───────────────
def test_features_are_point_in_time():
    df = _synth_prices()
    full = build_feature_frame(df)
    for i in [200, 300, 400]:
        trunc = build_feature_frame(df.iloc[: i + 1])
        for col in full.columns:
            a, b = full[col].iloc[i], trunc[col].iloc[i]
            if pd.isna(a) and pd.isna(b):
                continue
            assert abs(a - b) < 1e-9, f"{col} at {i} depends on future rows"


# ── SPLITS: purge overlaps, honor embargo, train precedes test ─────────
def test_walk_forward_purge_and_embargo():
    n, horizon, embargo = 300, 24, 10
    event_times = np.arange(n)
    label_end = event_times + horizon

    splits = walk_forward_splits(event_times, label_end, n_splits=5, embargo=embargo)
    assert len(splits) >= 2

    for sp in splits:
        tr_end = label_end[sp.train_idx]
        # PURGE + EMBARGO: every train label must resolve before test_start - embargo.
        assert (tr_end <= sp.test_start - embargo).all(), "train label window leaked into test"
        # Train strictly precedes test.
        assert event_times[sp.train_idx].max() < sp.test_start


if __name__ == "__main__":
    import sys, traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
