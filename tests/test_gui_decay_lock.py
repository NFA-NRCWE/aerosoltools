"""Decay tab follow-ups from JesBL's 16 Oct testing (GitHub #30).

1. In a size bin's view the handles showed the *total's* values, so every
   adjustment appeared to snap back.
2. A background lock: held fixed while the rest is fitted, either at a value or
   at the time-weighted mean over an activity (per size bin, its own mean).
3. The curve rose before the green line: it was drawn from the dragged region
   start instead of the first sample, and on a grid that missed the onset.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import aerosoltools as at  # noqa: E402
from aerosoltools._core._sampling import time_weighted_mean  # noqa: E402

_DATA = os.path.join(os.path.dirname(__file__), "data")
# Starts 37 s before a sample (samples fall on :03 every ~62 s).
_WINDOW = (pd.Timestamp("2023-09-11 14:46:26"), pd.Timestamp("2023-09-11 15:25:00"))
_QUIET = (pd.Timestamp("2023-09-11 14:10"), pd.Timestamp("2023-09-11 14:40"))


@pytest.fixture(scope="module")
def app():
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def tab(app):
    from aerosoltools.gui.app.main_window import MainWindow

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_NS.csv"), "NanoScan (NS)")
    stack = win.tabs.stack
    tab = next(
        stack.widget(i)
        for i in range(stack.count())
        if type(stack.widget(i)).__name__ == "DecayTab"
    )
    tab.refresh()
    tab._specs().append(
        {
            "window": _WINDOW,
            "metric": tab._build_metric(),
            "model": "first_order",
            "optimized": True,
            "overrides": tab._new_overrides(),
        }
    )
    tab._sel = 0
    tab._recompute_all()
    tab._draw()
    return tab


def _curve(tab):
    """The selected fit's solid curve (x as Timestamps, y)."""
    line = next(
        ln
        for ln in tab.ax.get_lines()
        if ln.get_linewidth() == 2.0 and len(ln.get_xdata()) > 50
    )
    x = pd.DatetimeIndex(
        mdates.num2date(mdates.date2num(line.get_xdata()))
    ).tz_localize(None)
    return x, np.asarray(line.get_ydata(), dtype=float)


# -- core ---------------------------------------------------------------------
def test_fix_background_holds_p0_and_fits_the_rest():
    data = at.load_file(os.path.join(_DATA, "Sample_NS.csv"))
    with contextlib.redirect_stdout(io.StringIO()):
        res = data.fit_decay(_WINDOW, background=40000.0, fix_background=True)
    assert res["background"] == pytest.approx(40000.0)
    assert res["decay_rate_per_hour"] > 0
    with pytest.raises(ValueError):
        data.fit_decay(_WINDOW, fix_background=True)


# -- point 3: alignment ------------------------------------------------------
def test_curve_starts_at_the_first_sample_and_bends_at_the_lines(tab):
    res = tab._results[0]
    x, y = _curve(tab)
    assert x[0] == res["window_start"]  # not the dragged region start
    assert res["window_start"] > _WINDOW[0]
    t0 = res["window_start"] + pd.to_timedelta(res["emission_start_s"], unit="s")
    assert t0 in set(x)  # the kink is a drawn point
    assert res["peak_time"] in set(x)
    # Flat until the green line, rising after it.
    before = y[x < t0]
    assert np.allclose(before, before[0])
    assert y[x > t0][0] > before[-1]


# -- point 1: size-bin view -------------------------------------------------
def test_bin_view_draws_the_bins_own_handles(tab):
    tab.per_bin.setChecked(True)
    header = tab.obj._sizebin_headers[6]
    tab.bin_pick.setCurrentIndex(tab.bin_pick.findData(header))
    tab._draw()

    bin_res = tab._active_result(tab._specs()[0])
    assert tab._bg_line.get_ydata()[0] == pytest.approx(bin_res["background"])
    assert tab._peak_marker.get_ydata()[0] == pytest.approx(
        bin_res["peak_concentration"]
    )
    assert tab._results[0]["background"] != pytest.approx(bin_res["background"])
    # Timing is the total's: shown, not editable.
    assert tab.t0_edit.isReadOnly() and tab.tp_edit.isReadOnly()


def test_bins_do_not_inherit_the_totals_levels(tab):
    tab.per_bin.setChecked(True)
    spec = tab._specs()[0]
    before = [r["background"] for _m, r, _x in tab._fit_bins(spec) if r]
    spec["overrides"]["background"] = 5.0e6  # a total's level, absurd for a bin
    after = [r["background"] for _m, r, _x in tab._fit_bins(spec) if r]
    assert after == pytest.approx(before)


def test_typed_values_in_bin_view_go_to_that_bin(tab):
    tab.per_bin.setChecked(True)
    header = tab.obj._sizebin_headers[6]
    tab.bin_pick.setCurrentIndex(tab.bin_pick.findData(header))
    tab._draw()
    tab.bg_edit.setText("123")
    tab.bg_edit.setModified(True)
    tab._apply_guess_fields()
    spec = tab._specs()[0]
    assert spec["bin_overrides"][header]["background"] == 123.0
    assert spec["overrides"]["background"] is None


# -- point 2: the lock ------------------------------------------------------
def test_lock_at_value_holds_the_total_only(tab):
    tab.per_bin.setChecked(True)
    tab.bg_edit.setText("40000")
    tab.bg_edit.setModified(True)
    tab._apply_guess_fields()
    tab.bg_lock.setChecked(True)  # source "at this value"

    spec = tab._specs()[0]
    assert spec["overrides"]["_lock_bg"] is True
    assert spec["optimized"] is True  # the rest is fitted
    assert tab._results[0]["background"] == pytest.approx(40000.0)
    # The size bins keep their own fits.
    bins = [r["background"] for _m, r, _x in tab._bin_results[0] if r]
    assert sum(bins) != pytest.approx(40000.0)


def test_lock_from_activity_uses_each_series_own_mean(tab):
    project = tab.main.project
    project.add_activity("Background", *_QUIET)
    tab.per_bin.setChecked(True)
    tab._draw()
    tab.bg_source.setCurrentIndex(tab.bg_source.findData("Background"))
    tab.bg_lock.setChecked(True)

    obj = tab.obj
    mask = obj.data["Background"].to_numpy()
    expected_total = time_weighted_mean(obj.total_concentration, mask=mask)
    assert tab._results[0]["background"] == pytest.approx(expected_total)
    for header, (_mid, res, _x) in zip(obj._sizebin_headers, tab._bin_results[0]):
        if res is None:
            continue
        mean = time_weighted_mean(obj.data[header], mask=mask)
        assert res["background"] == pytest.approx(max(mean, 0.0), abs=1e-9)
    assert tab.bg_edit.isReadOnly()

    # Renaming the activity keeps the lock; deleting it releases it.
    project.rename_activity("Background", "Quiet")
    assert tab._specs()[0]["bg_activity"] == "Quiet"
    project.delete_activity("Quiet")
    assert tab._specs()[0]["bg_activity"] is None


def test_the_lock_and_bin_adjustments_are_saved(tab):
    from aerosoltools.gui.state.fit_specs import DecayFitSpec

    spec = tab._specs()[0]
    spec["overrides"]["background"] = 40000.0
    spec["overrides"]["_lock_bg"] = True
    spec["bg_activity"] = "Background"
    spec["bin_overrides"] = {"86.6": dict(tab._new_overrides(), rate=1e-3)}

    live = DecayFitSpec.from_dict(DecayFitSpec.from_live(spec).to_dict()).to_live()
    assert live["overrides"]["_lock_bg"] is True
    assert live["bg_activity"] == "Background"
    assert live["bin_overrides"]["86.6"]["rate"] == pytest.approx(1e-3)


# -- follow-up: bins fitted on the chosen metric, y-axis follows the target ---
def test_bins_are_fitted_on_the_metric_of_the_total(tab):
    tab.metric_kind.setCurrentIndex(tab.metric_kind.findData("MASS"))
    tab.per_bin.setChecked(True)
    total = tab._results[0]
    bins = [r for _m, r, _x in tab._bin_results[0] if r is not None]

    assert total["unit"] == "µg/m³"
    assert {r["unit"] for r in bins} == {"µg/m³"}  # was number (cm⁻³)
    # The per-bin series add up to the fitted total, so the bins' peaks do too
    # (to within what the separate fits allow), not to a number concentration.
    frame, _unit = tab._bin_frame()
    measured = tab.obj._get_metric_series("MASS")[0]
    assert np.allclose(frame.sum(axis=1, min_count=1), measured, equal_nan=True)
    peak_sum = sum(r["peak_concentration"] for r in bins)
    assert 0.5 < peak_sum / total["peak_concentration"] < 2.0


def test_y_axis_follows_the_switch_between_total_and_a_bin(tab):
    tab.per_bin.setChecked(True)
    tab.ax.set_xlim(mdates.date2num(_WINDOW[0]), mdates.date2num(_WINDOW[1]))
    tab._draw()
    total_top = tab.ax.get_ylim()[1]

    header = tab.obj._sizebin_headers[1]  # a small, low-count bin
    tab.bin_pick.setCurrentIndex(tab.bin_pick.findData(header))
    xlim = tab.ax.get_xlim()
    bin_top = tab.ax.get_ylim()[1]
    assert bin_top < total_top / 5  # rescaled to the bin, not the total
    assert xlim == pytest.approx(
        (mdates.date2num(_WINDOW[0]), mdates.date2num(_WINDOW[1]))
    )  # the time zoom is kept

    tab.bin_pick.setCurrentIndex(0)  # back to Total
    assert tab.ax.get_ylim()[1] == pytest.approx(total_top, rel=0.05)
