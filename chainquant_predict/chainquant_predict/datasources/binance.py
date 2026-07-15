"""Binance public market data — FREE, no API key.

This is your one genuine source of clean, unrevised HISTORICAL price/volume, so
it's what bootstraps labels and the market/momentum feature families before any
paid data lands. Funding is here too (USDT-perp).

Endpoints (public):
  klines   : https://api.binance.com/api/v3/klines
  funding  : https://fapi.binance.com/fapi/v1/fundingRate
Coverage: assets listed on Binance spot/perp only. Long-tail alts won't be here
— those wait for the paid on-chain/DEX stack.
"""
from __future__ import annotations

import pandas as pd

from .base import get_json

SPOT = "https://api.binance.com/api/v3/klines"
PERP_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"


def klines(symbol: str, interval: str = "1h", limit: int = 1000) -> pd.DataFrame | None:
    """OHLCV. `symbol` like 'BTCUSDT'. Index = kline OPEN time (UTC, ms→ts).

    We index by open time and treat the bar as usable only AT/AFTER its close —
    the feature/label code shifts accordingly so an in-progress bar never enters
    a prediction.
    """
    f = get_json(SPOT, "binance_klines", params={"symbol": symbol, "interval": interval, "limit": limit})
    if not f.ok or not f.data:
        return None
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "qv", "trades", "tbav", "tbqv", "ignore"]
    df = pd.DataFrame(f.data, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df[["open", "high", "low", "close", "volume", "close_time"]]


def funding(symbol: str, limit: int = 1000) -> pd.Series | None:
    """USDT-perp funding rate series. `symbol` like 'BTCUSDT'."""
    f = get_json(PERP_FUNDING, "binance_funding", params={"symbol": symbol, "limit": limit})
    if not f.ok or not f.data:
        return None
    df = pd.DataFrame(f.data)
    df["fundingRate"] = df["fundingRate"].astype(float)
    df.index = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    return df["fundingRate"]
