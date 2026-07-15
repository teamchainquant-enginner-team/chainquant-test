"""Leakage-resistant walk-forward splitting.

Never random shuffled CV. Train always precedes test in time. Two protections
against the label-overlap leak that ruins crypto backtests:

  purge   : drop any train event whose label window [t, t+h] overlaps the test
            window. Overlapping labels share future information.
  embargo : drop train events in a gap immediately before the test window, so a
            feature computed near the boundary can't peek across.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start: int
    test_end: int


def walk_forward_splits(
    event_times: np.ndarray,      # prediction time t for each event (sorted asc)
    label_end_times: np.ndarray,  # t + horizon for each event (when its label resolves)
    n_splits: int = 5,
    embargo: int = 0,             # gap (in the same units as event_times) before each test block
) -> list[Split]:
    """Anchored walk-forward: expanding train, sequential test blocks."""
    event_times = np.asarray(event_times)
    label_end_times = np.asarray(label_end_times)
    n = len(event_times)
    if n == 0 or n_splits < 2:
        return []

    order = np.argsort(event_times)
    et = event_times[order]
    le = label_end_times[order]

    # Sequential test blocks over the ordered positions.
    bounds = np.linspace(0, n, n_splits + 1, dtype=int)
    splits: list[Split] = []

    for s in range(1, n_splits):
        test_pos = np.arange(bounds[s], bounds[s + 1])
        if len(test_pos) == 0:
            continue
        test_start = et[test_pos[0]]
        test_end = le[test_pos].max()  # label windows of test events extend to here

        train_mask = np.zeros(n, dtype=bool)
        for i in range(bounds[s]):
            # Train event i is valid only if its ENTIRE label window resolves
            # before the test window starts, minus the embargo (purge + embargo).
            if le[i] <= test_start - embargo:
                train_mask[i] = True

        train_pos = np.where(train_mask)[0]
        if len(train_pos) == 0:
            continue

        splits.append(
            Split(
                train_idx=order[train_pos],
                test_idx=order[test_pos],
                test_start=int(test_start),
                test_end=int(test_end),
            )
        )
    return splits
