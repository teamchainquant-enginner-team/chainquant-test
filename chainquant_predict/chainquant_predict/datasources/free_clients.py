"""Free / keyless clients. IMPORTANT point-in-time caveat: these mostly return
"now", not clean history (or they return revised history). So they are RECORDED
FORWARD by recorder.py — you cannot backfill leakage-free training data from
them. They power live features and the data-quality gate, not historical labels.

  CoinGecko (demo/keyless) : price, market cap, volume. Rate-limited.
  DexScreener              : DEX pair liquidity + a spread proxy for long-tail alts.
  DefiLlama                : stablecoin supply / chain TVL (macro flow proxy).
  Fear & Greed (alt.me)    : market regime scalar.
"""
from __future__ import annotations

from .base import Fetch, get_json

COINGECKO = "https://api.coingecko.com/api/v3"
DEXSCREENER = "https://api.dexscreener.com/latest/dex"
DEFILLAMA = "https://stablecoins.llama.fi"
FEAR_GREED = "https://api.alternative.me/fng/"


def coingecko_markets(ids: list[str], vs: str = "usd") -> Fetch:
    return get_json(f"{COINGECKO}/coins/markets", "coingecko",
                    params={"vs_currency": vs, "ids": ",".join(ids)})


def dexscreener_pair(chain: str, pair_address: str) -> Fetch:
    """Liquidity + price for a DEX pair. Use to derive a live spread/liquidity
    proxy for assets not on Binance."""
    return get_json(f"{DEXSCREENER}/pairs/{chain}/{pair_address}", "dexscreener")


def defillama_stablecoins() -> Fetch:
    """Aggregate stablecoin circulating supply — a coarse risk-on/off flow proxy."""
    return get_json(f"{DEFILLAMA}/stablecoins", "defillama", params={"includePrices": "false"})


def fear_greed() -> Fetch:
    return get_json(FEAR_GREED, "fear_greed", params={"limit": 1})
