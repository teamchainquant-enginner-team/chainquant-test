"""Point-in-time feature families computable from FREE data (OHLCV + funding +
Fear&Greed + DEX liquidity). Every feature at index t uses only data at or
before t. The leakage test asserts: feature(series)[i] == feature(series[:i+1])[i].

Feature families gated on PAID data (whale/on-chain flows, order-book L2, social
velocity, derivatives term structure) are intentionally NOT here — they can't be
computed leakage-free until you record them forward. See the API list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    return np.log(close / close.shift(window))


def realized_vol(close: pd.Series, window: int = 24) -> pd.Series:
    r = log_return(close, 1)
    return r.rolling(window).std()


def vol_adjusted_momentum(close: pd.Series, window: int = 24) -> pd.Series:
    mom = log_return(close, window)
    vol = realized_vol(close, window)
    return mom / vol.replace(0, np.nan)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window).mean()


def relative_volume(volume: pd.Series, window: int = 24) -> pd.Series:
    return volume / volume.rolling(window).mean().replace(0, np.nan)


def price_acceleration(close: pd.Series, window: int = 12) -> pd.Series:
    r = log_return(close, 1)
    return r.rolling(window).mean() - r.rolling(window * 2).mean()


def drawdown(close: pd.Series, window: int = 168) -> pd.Series:
    roll_max = close.rolling(window, min_periods=1).max()
    return close / roll_max - 1.0


def trend_consistency(close: pd.Series, window: int = 24) -> pd.Series:
    up = (log_return(close, 1) > 0).astype(float)
    return up.rolling(window).mean()  # fraction of up-bars


def funding_zscore(funding: pd.Series, window: int = 72) -> pd.Series:
    m = funding.rolling(window).mean()
    s = funding.rolling(window).std().replace(0, np.nan)
    return (funding - m) / s


def cross_sectional_rank(values_by_asset: pd.DataFrame) -> pd.DataFrame:
    """Rank each asset against the universe at each timestamp. Rows = time,
    columns = asset. Percentile in [0, 1]. This is per-timestamp and therefore
    point-in-time safe (no future rows used)."""
    return values_by_asset.rank(axis=1, pct=True)


def build_feature_frame(ohlcv: pd.DataFrame, funding: pd.Series | None = None) -> pd.DataFrame:
    """ohlcv columns: open, high, low, close, volume (ascending time index)."""
    c, h, l, v = ohlcv["close"], ohlcv["high"], ohlcv["low"], ohlcv["volume"]
    feats = pd.DataFrame(index=ohlcv.index)
    feats["ret_1"] = log_return(c, 1)
    feats["ret_24"] = log_return(c, 24)
    feats["rvol_24"] = realized_vol(c, 24)
    feats["vamom_24"] = vol_adjusted_momentum(c, 24)
    feats["atr_14"] = atr(h, l, c, 14)
    feats["relvol_24"] = relative_volume(v, 24)
    feats["accel_12"] = price_acceleration(c, 12)
    feats["dd_168"] = drawdown(c, 168)
    feats["trend_24"] = trend_consistency(c, 24)
    if funding is not None:
        feats["funding_z"] = funding_zscore(funding, 72)
    return feats
