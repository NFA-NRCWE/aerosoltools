"""Per-sample durations and time-weighted means for unevenly sampled series.

Shared by activity marking (which time each sample covers), the GUI's
zoom-dependent legend means and the decay tab's background-from-activity lock,
so every place answers "how long does this sample count for?" the same way.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

#: A step longer than this many typical (median) sampling intervals is a gap.
GAP_FACTOR = 5.0


def sample_durations(index, gap_factor: float = GAP_FACTOR) -> np.ndarray:
    """Return the time, in seconds, that each sample represents.

    Each sample counts until the next one. Two exceptions keep a single sample
    from standing in for a long stretch it never measured:

    - The sample just before a gap (a step longer than ``gap_factor`` times the
      median step) counts for the step *before* it instead.
    - The last sample, which has no next one, also counts for the step before
      it.

    A sample whose previous step is itself a gap (an isolated sample between
    two gaps) counts for the median step.

    Args:
        index: Sorted timestamps (anything :class:`pandas.DatetimeIndex` accepts).
        gap_factor: How many median steps make a gap. Defaults to
            :data:`GAP_FACTOR`.

    Returns:
        numpy.ndarray: One duration (seconds, ``>= 0``) per sample. A single
        sample gets ``0``; an empty index gives an empty array.
    """
    t = pd.DatetimeIndex(index)
    n = len(t)
    if n < 2:
        return np.zeros(n)
    steps = np.asarray((t[1:] - t[:-1]).total_seconds(), dtype=float)
    positive = steps[steps > 0]
    median = float(np.median(positive)) if positive.size else 0.0

    following = np.append(steps, np.nan)  # step after each sample
    preceding = np.insert(steps, 0, steps[0])  # step before each sample
    durations = following.copy()
    durations[-1] = preceding[-1]
    if median > 0:
        limit = gap_factor * median
        gap = following > limit
        durations[gap] = preceding[gap]
        durations[durations > limit] = median
    return np.clip(durations, 0.0, None)


def time_weighted_mean(
    series: pd.Series,
    start=None,
    end=None,
    mask=None,
    durations: Optional[np.ndarray] = None,
) -> float:
    """Time-weighted mean of a series, optionally over a window and a mask.

    Each sample is weighted by :func:`sample_durations` (computed over the whole
    series, so a sample's weight does not depend on the window). Samples that
    are NaN, outside ``[start, end]`` or where ``mask`` is False are left out.

    Args:
        series: Values indexed by time.
        start: Earliest timestamp to include, or None for no lower bound.
        end: Latest timestamp to include, or None for no upper bound.
        mask: Optional boolean array/Series aligned with ``series``.
        durations: Precomputed :func:`sample_durations` of ``series.index``,
            to avoid recomputing them for many calls on the same index.

    Returns:
        float: The weighted mean, the plain mean when every selected sample has
        zero weight, or NaN when nothing is selected.
    """
    values = np.asarray(series, dtype=float)
    if durations is None:
        durations = sample_durations(series.index)
    keep = np.isfinite(values)
    index = pd.DatetimeIndex(series.index)
    if start is not None:
        keep &= np.asarray(index >= pd.Timestamp(start))
    if end is not None:
        keep &= np.asarray(index <= pd.Timestamp(end))
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    if not keep.any():
        return float("nan")
    weights = durations[keep]
    total = float(weights.sum())
    if total <= 0:
        return float(np.mean(values[keep]))
    return float(np.sum(values[keep] * weights) / total)
