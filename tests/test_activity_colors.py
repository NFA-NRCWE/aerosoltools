"""Activity colours: stable on insert, and overridable (GitHub #37)."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402

from aerosoltools import load_ops_file  # noqa: E402
from aerosoltools._core._shading import (  # noqa: E402
    ACTIVITY_PALETTE,
    activity_colors,
)

_DATA = os.path.join(os.path.dirname(__file__), "data")


def test_adding_an_activity_does_not_recolour_the_others():
    # The old colormap spread *all* activities over its range, so every colour
    # moved whenever one was added.
    two = {"Sanding": [], "Welding": []}
    three = {"Sanding": [], "Welding": [], "Cleaning": []}

    before, after = activity_colors(two), activity_colors(three)
    assert all(before[name] == after[name] for name in before)
    assert after["Cleaning"] == ACTIVITY_PALETTE[2]


def test_colours_are_handed_out_in_order():
    names = {f"a{i}": [] for i in range(5)}
    assert list(activity_colors(names).values()) == list(ACTIVITY_PALETTE[:5])


def test_palette_wraps_without_running_out():
    names = {f"a{i}": [] for i in range(len(ACTIVITY_PALETTE) + 3)}
    colors = activity_colors(names)
    assert len(colors) == len(names)
    assert colors[f"a{len(ACTIVITY_PALETTE)}"] == ACTIVITY_PALETTE[0]


def test_overrides_win_and_do_not_consume_a_palette_slot():
    names = {"Sanding": [], "Welding": []}
    colors = activity_colors(names, {"Sanding": "#ff0000"})
    assert colors["Sanding"] == "#ff0000"
    assert colors["Welding"] == ACTIVITY_PALETTE[0]


def test_plot_total_conc_takes_the_override():
    data = load_ops_file(os.path.join(_DATA, "Sample_OPS.csv"))
    t = data.time
    span = (t.min(), t.min() + (t.max() - t.min()) / 4)
    data.mark_activities({"Sanding": [(str(span[0]), str(span[1]))]})

    _, ax = data.plot_total_conc(
        mark_activities=True, activity_colors={"Sanding": "#ff0000"}
    )
    shaded = [
        p
        for p in ax.patches
        if mcolors.to_hex(p.get_facecolor()[:3]) == mcolors.to_hex("#ff0000")
    ]
    assert shaded, [mcolors.to_hex(p.get_facecolor()[:3]) for p in ax.patches]
