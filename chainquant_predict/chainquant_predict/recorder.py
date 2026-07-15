"""Point-in-time recorder.

This is the piece that has to start running NOW. Snapshot-only free sources
(and every paid flow/social source later) cannot be backfilled without leakage,
so we log them forward with an ingestion timestamp and a data-quality score. In
a few weeks/months this becomes the leakage-free training panel for the features
that Binance history can't give you.

Storage here is append-only JSONL for zero-dependency portability. Swap for
Postgres/Parquet in production; the schema is the contract.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .data_quality import data_quality_score


@dataclass
class Snapshot:
    asset: str
    field: str
    value: float | None
    source: str
    raw_timestamp: str | None      # source's own timestamp, if any
    ingested_at: str               # when WE observed it (earliest we could act)
    quality: float
    reasons: str                   # comma-joined quality reasons


def record(path: str | Path, *, asset: str, field: str, value: float | None,
           source: str, raw_timestamp: str | None = None,
           last_update_age_s: float | None = None, alt_price: float | None = None) -> Snapshot:
    q = data_quality_score(price=value if field == "price" else (value if value is not None else None),
                           last_update_age_s=last_update_age_s, alt_price=alt_price,
                           required_present=value is not None)
    snap = Snapshot(
        asset=asset, field=field, value=value, source=source,
        raw_timestamp=raw_timestamp,
        ingested_at=datetime.now(timezone.utc).isoformat(),
        quality=round(q.score, 4), reasons=",".join(q.reasons),
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps(asdict(snap)) + "\n")
    return snap
