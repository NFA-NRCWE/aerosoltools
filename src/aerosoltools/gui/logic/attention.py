"""Decisions and checks a dataset still needs from the user (GitHub #45).

The sidebar flags a dataset with a yellow "!" while any item here is open.
Each item names what to look at and where (``goto``: the tab, or the time-shift
row). An item drops off once it has been addressed -- the correction applied,
the shift applied, the density set -- or when the user dismisses it; dismissals
are kept per dataset (``Dataset.dismissed``) and saved with the project.

Qt-free, so it is testable without a GUI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from ..._core._sampling import GAP_FACTOR
from . import helpers

#: Where an item's "Go to" button leads: a tab title, or the time-shift row.
GOTO_METADATA = "Metadata"
GOTO_TIME_SERIES = "Time series"
GOTO_TIME_SHIFT = "Time shift"


@dataclass(frozen=True)
class AttentionItem:
    """One open decision or check on a dataset.

    Attributes:
        key: Stable identifier, used to remember a dismissal.
        text: What the user should look at, as shown in the sidebar.
        goto: Where it is addressed (one of the ``GOTO_*`` constants).
    """

    key: str
    text: str
    goto: str


def _fmt_seconds(seconds: float) -> str:
    """``H:MM:SS`` for a duration in seconds."""
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _gap_item(obj):
    """An item for gaps in the time series (missing timestamps or values)."""
    t = pd.DatetimeIndex(getattr(obj, "time", []))
    if len(t) < 3:
        return None
    steps = np.asarray((t[1:] - t[:-1]).total_seconds(), dtype=float)
    positive = steps[steps > 0]
    if not positive.size:
        return None
    median = float(np.median(positive))
    long_steps = steps[steps > GAP_FACTOR * median]
    gaps = list(long_steps)
    # A time rebin turns a gap into a run of empty rows on a regular grid, so
    # long runs of missing values count as gaps too.
    try:
        primary = np.asarray(obj._primary, dtype=float)
    except Exception:
        primary = None
    if primary is not None and primary.size == len(t):
        missing = ~np.isfinite(primary)
        run = 0
        for flag in np.append(missing, False):
            if flag:
                run += 1
            else:
                if run >= GAP_FACTOR:
                    gaps.append(run * median)
                run = 0
    if not gaps:
        return None
    n = len(gaps)
    return AttentionItem(
        "gaps",
        f"The time series has {n} gap{'s' if n > 1 else ''} longer than "
        f"{GAP_FACTOR:g} sampling intervals (longest {_fmt_seconds(max(gaps))}) "
        "— check whether the instrument stopped",
        GOTO_TIME_SERIES,
    )


def _has_wind_direction(obj) -> bool:
    """True for data with a wind direction that can be compass-corrected."""
    cols = getattr(getattr(obj, "data", None), "columns", [])
    return hasattr(obj, "set_compass_correction") and (
        "W_direction" in cols or "W_direc" in cols
    )


def computed_items(ds) -> List[AttentionItem]:
    """Every item that applies to ``ds``, before dismissals are taken off."""
    obj = ds.obj
    meta = getattr(obj, "metadata", None) or {}
    items: List[AttentionItem] = []
    is2d = helpers.is_2d(obj)

    if is2d and not meta.get("diffusion_loss_corrected"):
        items.append(
            AttentionItem(
                "diffusion",
                "Apply diffusion loss correction if relevant",
                GOTO_METADATA,
            )
        )
    density = float(getattr(obj, "density", np.nan)) if is2d else np.nan
    if is2d and not helpers.is_elpi(obj) and np.isclose(density, 1.0):
        items.append(
            AttentionItem(
                "density",
                "Set particle density if mass or PM results are used "
                "(currently 1.0 g/cm³)",
                GOTO_METADATA,
            )
        )
    original = meta.get("density_original")
    if (
        helpers.is_elpi(obj)
        and original is not None
        and not np.isclose(float(original), density)
    ):
        items.append(
            AttentionItem(
                "elpi_density",
                f"ELPI density changed in aerosoltools ({float(original):g} → "
                f"{density:g} g/cm³), not by the ELPI software",
                GOTO_METADATA,
            )
        )
    if _has_wind_direction(obj) and not float(
        meta.get("compass_correction", 0.0) or 0.0
    ):
        items.append(
            AttentionItem(
                "compass",
                "Check the wind direction's compass alignment (no compass "
                "correction applied); dismiss if the station points true north",
                GOTO_METADATA,
            )
        )
    if float(meta.get("time_shift_s", 0.0) or 0.0) == 0.0:
        items.append(
            AttentionItem("time_shift", "Ensure time shift is correct", GOTO_TIME_SHIFT)
        )
    gap = _gap_item(obj)
    if gap is not None:
        items.append(gap)
    for text in getattr(ds, "load_warnings", []):
        items.append(
            AttentionItem(
                f"load:{text}", f"Loaded with a warning: {text}", GOTO_METADATA
            )
        )
    for text in getattr(ds, "notes", []):
        items.append(AttentionItem(f"note:{text}", text, GOTO_METADATA))
    return items


def open_items(ds) -> List[AttentionItem]:
    """The items still open on ``ds``: computed ones not yet dismissed."""
    dismissed = getattr(ds, "dismissed", set())
    return [item for item in computed_items(ds) if item.key not in dismissed]


def join_notes(datasets) -> List[str]:
    """Notes for joining recordings whose settings differ (GitHub #45).

    Joining is allowed across them -- the join dialog only warns -- but the
    joined dataset then mixes settings, which is worth a second look.
    """

    def distinct(values) -> list:
        out = []
        for v in values:
            if v not in out:
                out.append(v)
        return out

    notes = []
    objs = [d.obj for d in datasets]
    serials = distinct(str(getattr(o, "serial_number", "") or "?") for o in objs)
    if len(serials) > 1:
        notes.append(
            "Joined recordings with different serial numbers: " + ", ".join(serials)
        )
    if all(helpers.is_2d(o) for o in objs):
        densities = distinct(
            round(float(getattr(o, "density", np.nan)), 4) for o in objs
        )
        if len(densities) > 1:
            what = (
                "ELPI densities (so different sizes)"
                if all(helpers.is_elpi(o) for o in objs)
                else "particle densities"
            )
            notes.append(
                f"Joined recordings with different {what}: "
                + ", ".join(f"{d:g}" for d in densities)
                + " g/cm³"
            )
        corrected = distinct(
            bool((o.metadata or {}).get("diffusion_loss_corrected")) for o in objs
        )
        if len(corrected) > 1:
            notes.append(
                "Joined recordings of which only some were diffusion-corrected"
            )
    if all(_has_wind_direction(o) for o in objs):
        compass = distinct(
            float((o.metadata or {}).get("compass_correction", 0.0) or 0.0)
            for o in objs
        )
        if len(compass) > 1:
            notes.append(
                "Joined recordings with different compass corrections: "
                + ", ".join(f"{c:+g}°" for c in compass)
            )
    shifts = distinct(
        float((o.metadata or {}).get("time_shift_s", 0.0) or 0.0) for o in objs
    )
    if len(shifts) > 1:
        notes.append(
            "Joined recordings with different time shifts: "
            + ", ".join(f"{s:g} s" for s in shifts)
        )
    return notes


def inherit(new_ds, sources) -> None:
    """Carry the sources' open items onto a dataset made from them.

    An item stays open on the result if it is open on *any* source, so a
    dismissal carries over only when every source had dismissed it. Load
    warnings and notes are carried over from all sources.
    """
    sources = list(sources)
    if not sources:
        return
    dismissed = set.intersection(
        *(set(getattr(s, "dismissed", set())) for s in sources)
    )
    new_ds.dismissed = set(new_ds.dismissed) | dismissed
    for attr in ("load_warnings", "notes"):
        merged = list(getattr(new_ds, attr, []))
        for s in sources:
            for text in getattr(s, attr, []):
                if text not in merged:
                    merged.append(text)
        setattr(new_ds, attr, merged)
