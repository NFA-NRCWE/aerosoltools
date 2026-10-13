"""Shared activity-period shading for the plotting mixins and the GUI.

The 1D and 2D plotting methods and the GUI both shade activity periods as
translucent vertical spans with one consistent colour per activity (assigned
from the ``gist_ncar`` colormap over *all* activities, so a given activity keeps
the same colour across every plot). This module holds that logic once so the
three call sites cannot drift apart.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

#: Colormap activities used to be coloured from. Kept for reference only —
#: see :func:`activity_colors` for why it was replaced.
ACTIVITY_CMAP = "gist_ncar"

#: Span transparency. Kept here so every shaded plot (library or GUI) matches.
ACTIVITY_ALPHA = 0.3


def _default_palette() -> List:
    """Twenty reasonably distinct colours: ``tab10`` then ``tab20``'s pale half.

    The saturated ten come first, so a project with a handful of activities
    never reaches the pale ones.
    """
    dark = list(plt.colormaps["tab10"].colors)
    pale = list(plt.colormaps["tab20"].colors)[1::2]
    return dark + pale


#: Colours new activities are given, in order. Replaces the old colormap, which
#: spread *all* activities over its full range — so adding one recoloured every
#: other activity (GitHub #37).
ACTIVITY_PALETTE = _default_palette()


def resolve_activities(
    activity_periods: Dict, mark, include_all_data: bool = False
) -> List[str]:
    """Resolve a ``mark`` spec to the list of activity names to shade.

    Args:
        activity_periods: Mapping of activity name -> list of ``(start, end)``.
        mark: ``True`` shades every activity (optionally including ``"All data"``);
            a sequence of names shades only those; anything falsy shades none.
        include_all_data: Whether ``"All data"`` is included when ``mark`` is ``True``.

    Returns:
        Activity names to shade, in the stable (sorted) colour order.
    """
    all_names = sorted(activity_periods.keys())
    if mark is True:
        return [a for a in all_names if include_all_data or a != "All data"]
    if isinstance(mark, (list, tuple, set)):
        return [a for a in all_names if a in mark]
    return []


def activity_colors(activity_periods: Dict, overrides: Dict | None = None) -> Dict:
    """Map each activity to a colour, taken in turn from :data:`ACTIVITY_PALETTE`.

    Colours are handed out in the order the activities appear in
    ``activity_periods`` — i.e. the order they were created — so a new activity
    takes the next free colour and leaves the existing ones alone. (They used to
    be spread over a colormap's full range, which recoloured every activity
    whenever one was added; GitHub #37.)

    Args:
        activity_periods: Mapping of activity name -> list of ``(start, end)``.
        overrides: Explicit ``{name: colour}`` entries, which win over the
            palette. Anything Matplotlib accepts as a colour.

    Returns:
        ``{activity name: colour}`` for every activity in ``activity_periods``.
    """
    overrides = dict(overrides or {})
    palette = ACTIVITY_PALETTE
    colors = {}
    taken = 0
    for name in activity_periods:
        if name in overrides:
            colors[name] = overrides[name]
            continue
        colors[name] = palette[taken % len(palette)]
        taken += 1
    return colors


def shade_activities(
    ax,
    activity_periods: Dict,
    selected: Sequence[str],
    *,
    alpha: float = ACTIVITY_ALPHA,
    zorder: int = 2,
    legend: bool = True,
    legend_kw: dict | None = None,
    colors: Dict | None = None,
) -> bool:
    """Shade ``selected`` activities on ``ax`` as translucent vertical spans.

    Each activity's occurrences share one colour and a single legend entry.

    Args:
        ax: Axis to draw on.
        activity_periods: Mapping of activity name -> list of ``(start, end)``.
        selected: Activities to shade (see :func:`resolve_activities`).
        alpha: Span transparency.
        zorder: Draw order for the spans.
        legend: Whether to (re)draw the legend when anything was shaded.
        legend_kw: Extra keyword arguments forwarded to ``ax.legend``.
        colors: Explicit ``{name: colour}`` overrides; the rest come from
            :data:`ACTIVITY_PALETTE`.

    Returns:
        ``True`` if at least one span was drawn.
    """
    colors = activity_colors(activity_periods, colors)
    drew = False
    for name in selected:
        first = True
        for start, end in activity_periods.get(name, []):
            ax.axvspan(
                mdates.date2num(pd.Timestamp(start)),
                mdates.date2num(pd.Timestamp(end)),
                color=colors.get(name, "black"),
                alpha=alpha,
                label=name if first else None,
                zorder=zorder,
            )
            first = False
            drew = True
    if drew and legend:
        ax.legend(**(legend_kw or {}))
    return drew
