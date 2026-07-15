"""Baseline model + honest economic backtest.

On the thin data you'll start with, a regularized/gradient-boosted model is the
expected champion — the neural nets in the spec overfit until history is deep.
So this ships a HistGradientBoosting 3-class model with isotonic calibration,
evaluated with the leakage-safe walk-forward splitter, after costs, against the
baselines the spec requires (majority class, simple momentum, buy & hold).

NOTHING here fabricates numbers: every metric is computed from the data you pass.
Run it on synthetic data and you get ~chance — which is the correct, honest
result for noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss

from .splits import walk_forward_splits


def _economic(returns: np.ndarray) -> dict:
    if len(returns) == 0:
        return {"net_cum_return_pct": 0.0, "sharpe_like": 0.0, "hit_rate": 0.0, "max_dd_pct": 0.0}
    eq = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(eq)
    mdd = float((eq / peak - 1).min())
    sd = returns.std() or 1e-9
    return {
        "net_cum_return_pct": round(float(eq[-1] - 1) * 100, 3),
        "sharpe_like": round(float(returns.mean() / sd) * np.sqrt(len(returns)), 3),
        "hit_rate": round(float((returns > 0).mean()), 3),
        "max_dd_pct": round(mdd * 100, 3),
    }


def walk_forward_evaluate(
    features: pd.DataFrame,
    labels: pd.Series,            # in {-1,0,1}, NaN where unlabeled
    forward_returns: pd.Series,   # realized net-of-nothing return over the horizon (costs applied below)
    horizon: int,
    cost: float = 0.002,
    n_splits: int = 5,
    embargo: int = 24,
    model_version: str = "baseline-hgb-v0",
) -> dict:
    df = features.copy()
    df["_label"] = labels
    df["_fwd"] = forward_returns
    df = df.dropna(subset=["_label"])
    df = df.dropna()  # models need complete feature rows here; impute in production
    if len(df) < n_splits * 20:
        return {"error": "insufficient labeled rows for a defensible walk-forward", "rows": int(len(df))}

    pos = np.arange(len(df))
    label_end = pos + horizon
    splits = walk_forward_splits(pos, label_end, n_splits=n_splits, embargo=embargo)

    X = df.drop(columns=["_label", "_fwd"]).to_numpy()
    y = df["_label"].to_numpy().astype(int)
    fwd = df["_fwd"].to_numpy()

    model_ret, bh_ret, mom_ret, maj_ret = [], [], [], []
    baccs, llosses = [], []

    for sp in splits:
        tr, te = sp.train_idx, sp.test_idx
        if len(np.unique(y[tr])) < 2:
            continue

        base = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                              max_depth=3, l2_regularization=1.0,
                                              random_state=0)
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
        clf.fit(X[tr], y[tr])

        proba = clf.predict_proba(X[te])
        classes = list(clf.classes_)
        pred = clf.classes_[np.argmax(proba, axis=1)]

        # Statistical metrics use ALL test rows. Economic returns must use only
        # NON-OVERLAPPING events (stride by horizon), else overlapping label
        # windows compound the same move many times and fabricate return.
        stride = np.arange(0, len(te), horizon)
        te_ne = te[stride]
        pred_ne = pred[stride]

        acted = pred_ne != 0
        r_model = np.where(acted, np.sign(pred_ne) * fwd[te_ne] - cost, 0.0)
        model_ret.extend(r_model.tolist())

        # Baselines on the same non-overlapping events, same costs where they trade:
        bh_ret.extend(fwd[te_ne].tolist())                               # buy & hold
        col = df.columns.get_loc("vamom_24") if "vamom_24" in df.columns else 0
        mom_sig = np.sign(X[te_ne][:, col])
        mom_ret.extend((mom_sig * fwd[te_ne] - cost).tolist())          # simple momentum
        maj = np.sign(np.bincount((y[tr] + 1)).argmax() - 1)            # majority class direction
        maj_ret.extend((np.where(maj != 0, maj * fwd[te_ne] - cost, 0.0)).tolist())

        try:
            baccs.append(balanced_accuracy_score(y[te], pred))
            llosses.append(log_loss(y[te], proba, labels=classes))
        except Exception:
            pass

    return {
        "model_version": model_version,
        "splits_evaluated": len(model_ret) and len(splits),
        "statistical": {
            "balanced_accuracy": round(float(np.mean(baccs)), 4) if baccs else None,
            "log_loss": round(float(np.mean(llosses)), 4) if llosses else None,
        },
        "economic_after_cost": {
            "champion": _economic(np.array(model_ret)),
            "buy_and_hold": _economic(np.array(bh_ret)),
            "simple_momentum": _economic(np.array(mom_ret)),
            "majority_class": _economic(np.array(maj_ret)),
        },
        "note": "Metrics computed from supplied data only. Beat ALL baselines "
                "out-of-sample after cost before considering deployment.",
    }
