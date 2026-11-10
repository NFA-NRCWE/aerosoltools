"""Legend means that follow the visible time window (GitHub #42).

The PM bands and Deposition panes label each curve with its mean. Those means
are time-weighted (so an episode logged more densely does not count for more)
and recomputed whenever the x-axis changes, so a zoom or pan reports the mean of
what is on screen. While zoomed, the legend title names the window.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..._core._sampling import sample_durations, time_weighted_mean


def window_title(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Legend title for a zoomed window, with dates only when it spans days."""
    if start.normalize() == end.normalize():
        return f"Means for {start:%H:%M}–{end:%H:%M}"
    return f"Means for {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M}"


class LegendMeans:
    """Keep the "(mean …)" in an axis' legend labels in step with its x-limits.

    Register each labelled curve with :meth:`add` (in legend order), draw the
    legend, then call :meth:`attach`. The tab must keep a reference to this
    object: Matplotlib holds bound-method callbacks weakly.
    """

    def __init__(self, ax, index, mask=None):
        """Prepare the means for curves sampled on ``index``.

        Args:
            ax: The axis whose legend and x-limits are tracked.
            index: The full time index of the curves (before any activity
                filter), so each sample's duration is its real one.
            mask: Optional boolean array/Series aligned with ``index``: the
                selected activity. Samples outside it never count.
        """
        self.ax = ax
        self.index = pd.DatetimeIndex(index)
        self.mask = (
            np.ones(len(self.index), dtype=bool)
            if mask is None
            else np.asarray(mask, dtype=bool)
        )
        self.durations = sample_durations(self.index)
        self.entries: list = []
        shown = self.index[self.mask]
        self.span = (shown.min(), shown.max()) if len(shown) else None

    def add(self, prefix: str, series: pd.Series, unit: str, fmt: str) -> str:
        """Register one legend entry; return its label for the full span."""
        values = pd.Series(
            np.asarray(series.reindex(self.index), dtype=float), index=self.index
        )
        self.entries.append((prefix, values, unit, fmt))
        return self.label(len(self.entries) - 1)

    def mean(self, series: pd.Series, start=None, end=None) -> float:
        """Time-weighted mean of a full-index series within the activity."""
        values = pd.Series(
            np.asarray(series.reindex(self.index), dtype=float), index=self.index
        )
        return time_weighted_mean(
            values, start, end, mask=self.mask, durations=self.durations
        )

    def label(self, i: int, start=None, end=None) -> str:
        """Label of entry ``i`` with its mean over ``[start, end]``."""
        prefix, values, unit, fmt = self.entries[i]
        value = time_weighted_mean(
            values, start, end, mask=self.mask, durations=self.durations
        )
        text = format(value, fmt) if np.isfinite(value) else "n/a"
        return f"{prefix} (mean {text} {unit})" if unit else f"{prefix} (mean {text})"

    def window(self):
        """``(start, end)`` of the data on screen, or None when all of it is."""
        if self.span is None:
            return None
        lo, hi = self.ax.get_xlim()
        start = pd.Timestamp(mdates.num2date(lo)).tz_localize(None)
        end = pd.Timestamp(mdates.num2date(hi)).tz_localize(None)
        if start <= self.span[0] and end >= self.span[1]:
            return None
        return max(start, self.span[0]), min(end, self.span[1])

    def attach(self) -> None:
        """Follow the axis' x-limits from now on, and label the current view."""
        self.ax.callbacks.connect("xlim_changed", self.update)
        self.update()

    def update(self, *_args) -> None:
        """Rewrite the legend labels (and title) for the visible window."""
        legend = self.ax.get_legend()
        if legend is None:
            return
        win = self.window()
        start, end = win if win else (None, None)
        texts = legend.get_texts()
        for i in range(min(len(texts), len(self.entries))):
            texts[i].set_text(self.label(i, start, end))
        legend.set_title(window_title(*win) if win else "")
