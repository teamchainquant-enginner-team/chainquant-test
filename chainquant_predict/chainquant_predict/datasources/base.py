"""Base HTTP client. Every response is stamped with fetch time so the recorder
can enforce point-in-time integrity. Failures are explicit — a caller gets None
and a logged reason, never a fabricated value or a silent zero.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

log = logging.getLogger("chainquant.datasources")


@dataclass
class Fetch:
    ok: bool
    data: Any
    fetched_at: str            # ISO8601 UTC — ingestion timestamp
    source: str
    reason: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_json(url: str, source: str, *, params: dict | None = None,
             headers: dict | None = None, retries: int = 3, timeout: float = 8.0,
             backoff: float = 0.75) -> Fetch:
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 429:  # rate limited — back off and retry
                time.sleep(backoff * (2 ** attempt))
                last = "rate_limited"
                continue
            r.raise_for_status()
            return Fetch(True, r.json(), _now(), source)
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(backoff * (2 ** attempt))
    log.warning("fetch failed source=%s url=%s reason=%s", source, url, last)
    return Fetch(False, None, _now(), source, reason=last)
