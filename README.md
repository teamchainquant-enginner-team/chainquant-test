# ChainQuant Predictability Model — foundation build

Built on the honest critical path: the leakage-safe core is implemented **and
tested here**; the data clients and model harness are real code that runs in
**your** environment (this sandbox can't reach market endpoints).

## Status

**Tested here (5/5 leakage tests pass on synthetic data):**
- `labeling.py`   — cost-aware triple-barrier labeler. Provably ignores data past the horizon; unlabeled tail is NaN, never fabricated.
- `features.py`   — point-in-time price/volume/funding features. Provably use no future row.
- `splits.py`     — walk-forward with label purging + embargo. Provably no train/test overlap.
- `data_quality.py` / `cqps.py` — quality gate + reliability score with suppression.
- `model.py`      — calibrated 3-class HGB + economic backtest vs required baselines. Runs end-to-end; on noise it returns noise.

**Runs in your environment (needs live/historical endpoints):**
- `datasources/binance.py`     — FREE historical OHLCV + funding (your training bootstrap).
- `datasources/free_clients.py`— CoinGecko/DexScreener/DefiLlama/Fear&Greed (snapshot-only; record forward).
- `recorder.py`                — the forward point-in-time logger. **Start this now** so leakage-free history accumulates.

## Install
    pip install -r requirements.txt

## Run order
1. `python -m pytest tests/ -q`            # confirm leakage gates pass
2. Start `recorder.py` on a schedule (cron/QStash) logging the free snapshot sources.
3. Pull Binance history via `datasources/binance.py`, build labels + features.
4. `walk_forward_evaluate(...)` on the 24h horizon, few assets, vs baselines.
5. Only expand horizons / add modalities once #4 beats baselines out-of-sample after cost.

## What is NOT here (blocked on data, by design)
Whale/on-chain flow, L2 order-book microstructure, real social velocity, and
derivatives term-structure features. They cannot be built leakage-free until the
paid sources are recorded forward. See the API list.
