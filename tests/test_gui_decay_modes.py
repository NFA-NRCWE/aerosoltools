"""The Decay tab's three modes of working, and the draggable level handles.

Follow-up to the #30 rework, from maintainer testing:

1. A value typed into P0 came back changed -- it was silently clipped to the
   window's lowest post-peak sample.
2. The start-level line could not be dragged, only typed.
3. It was not visible which numbers came from the algorithm, which from the
   user, and whether they were current.

The three intended modes: mark a region and press Fit (algorithm picks its own
starting values); set values by hand and press Fit (algorithm optimises from
them); or set values by hand and stop there (the values are used as-is, with
parameters and R2 still computed for the drawn curve).
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PyQt5")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_DATA = os.path.join(os.path.dirname(__file__), "data")
_WINDOW = (pd.Timestamp("2023-09-11 14:45:00"), pd.Timestamp("2023-09-11 15:35:00"))


@pytest.fixture(scope="module")
def app():
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def tab(app):
    """A Decay tab with one fit over the documented NanoScan decay window."""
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


class _Event:
    """Minimal stand-in for a Matplotlib mouse event."""

    def __init__(self, **kw):
        self.x = self.y = self.xdata = self.ydata = None
        self.inaxes = None
        self.__dict__.update(kw)


def _set_field(tab, edit, text):
    edit.setText(text)
    edit.setModified(True)
    tab._apply_guess_fields()


# -- 1. a typed level is not clipped -----------------------------------------


def test_typed_background_is_used_verbatim(tab):
    """It used to come back clipped to the window's lowest post-peak sample."""
    _set_field(tab, tab.bg_edit, "8000")
    assert tab._results[0]["background"] == pytest.approx(8000.0, abs=1e-6)


def test_typed_background_survives_the_redraw_into_the_field(tab):
    """The field is refilled from the result, so a clipped value showed up there."""
    _set_field(tab, tab.bg_edit, "8000")
    tab._draw()
    assert tab._to_float(tab.bg_edit.text(), None) == pytest.approx(8000.0, rel=1e-3)


def test_a_background_above_the_window_minimum_is_allowed(tab):
    """A separately measured background may sit above the noisy window floor."""
    values = tab.obj.total_concentration
    mask = (tab.obj.time >= _WINDOW[0]) & (tab.obj.time <= _WINDOW[1])
    floor = float(np.nanmin(values[mask]))

    above = round(floor * 1.2)
    _set_field(tab, tab.bg_edit, str(above))
    assert above > floor
    assert tab._results[0]["background"] == pytest.approx(above, abs=1e-6)


# -- 2. the start level is draggable -----------------------------------------


def test_start_level_line_is_drawn_and_grabbable(tab):
    line = tab._start_line
    assert line is not None, "no start-level handle drawn for the selected fit"

    xs = line.get_xdata()
    event = _Event(
        x=tab._x_pixels(xs[0]) + 5, y=tab._line_y_pixels(line), inaxes=tab.ax
    )
    assert tab._grab_handle(event) is True
    assert tab._dragging == "start"


def test_dragging_the_start_level_sets_it(tab):
    line = tab._start_line
    xs = line.get_xdata()
    tab._grab_handle(
        _Event(x=tab._x_pixels(xs[0]) + 5, y=tab._line_y_pixels(line), inaxes=tab.ax)
    )

    target = float(line.get_ydata()[0]) * 1.35
    move = _Event(inaxes=tab.ax, ydata=target)
    tab._on_motion(move)
    tab._on_release(move)

    assert tab._results[0]["start_concentration"] == pytest.approx(target, abs=1e-6)
    assert tab._selected_spec()["overrides"]["start"] == pytest.approx(target)


def test_background_line_still_grabbable_beside_the_start_segment(tab):
    """The start segment must not swallow the background line's grab zone."""
    xs = tab._start_line.get_xdata()
    event = _Event(
        x=tab._x_pixels(xs[-1]) + 200,
        y=tab._line_y_pixels(tab._bg_line),
        inaxes=tab.ax,
    )
    assert tab._grab_handle(event) is True
    assert tab._dragging == "bg"


def test_start_segment_stays_long_enough_to_grab(tab):
    """It spans the pre-emission part, floored so it never collapses to a point."""
    xs = tab._start_line.get_xdata()
    region = (_WINDOW[1] - _WINDOW[0]).total_seconds()
    span = (pd.Timestamp(xs[-1]) - pd.Timestamp(xs[0])).total_seconds()
    assert span >= 0.2 * region


# -- 3. the mode is visible ---------------------------------------------------


def test_mode_is_auto_before_anything_is_touched(tab):
    assert tab._fit_mode(tab._selected_spec()) == "auto"


def test_mode_becomes_manual_when_a_value_is_set(tab):
    _set_field(tab, tab.bg_edit, "8000")
    assert tab._fit_mode(tab._selected_spec()) == "manual"


def test_mode_becomes_guided_after_pressing_fit(tab):
    _set_field(tab, tab.bg_edit, "8000")
    tab._on_fit()
    assert tab._fit_mode(tab._selected_spec()) == "guided"
    # The guess seeded the fit rather than surviving it.
    assert tab._results[0]["background"] != pytest.approx(8000.0, rel=1e-3)


def test_reset_returns_the_fit_to_auto(tab):
    _set_field(tab, tab.bg_edit, "8000")
    tab._on_reset()
    assert tab._fit_mode(tab._selected_spec()) == "auto"


def test_mode_is_reported_in_the_results_table(tab):
    rows, unit = tab._table_rows()
    assert ("Mode", "mode") in tab._table_columns(unit)
    assert rows[0]["mode"] == "auto fit"

    _set_field(tab, tab.bg_edit, "8000")
    rows, _ = tab._table_rows()
    assert rows[0]["mode"] == "your values (not fitted)"


def test_manual_values_still_get_parameters_and_r_squared(tab):
    """Mode 3: no Fit pressed, but the table must not go stale or blank."""
    before = tab._results[0]["r_squared"]
    _set_field(tab, tab.bg_edit, "8000")
    res = tab._results[0]

    assert np.isfinite(res["r_squared"])
    assert res["r_squared"] != pytest.approx(before, rel=1e-6)
    assert np.isfinite(res["decay_rate_per_hour"])
    rows, _ = tab._table_rows()
    assert rows[0]["r2"] not in ("", "n/a")
    assert rows[0]["rate"] not in ("", "n/a")


def test_every_edit_path_recomputes_the_table(tab):
    """Dragging, typing and Fit must all refresh the displayed numbers."""
    seen = []
    for action in (
        lambda: _set_field(tab, tab.bg_edit, "9000"),
        lambda: _set_field(tab, tab.start_edit, "60000"),
        lambda: tab._on_fit(),
    ):
        action()
        rows, _ = tab._table_rows()
        seen.append(rows[0]["r2"])
        assert tab._results[0] is tab._selected_spec()["_result"]
    assert len(set(seen)) > 1, "the table never changed across three edits"


# -- the two levels are independent in the GUI too ---------------------------


def test_a_start_dragged_below_the_background_is_clamped(tab):
    """An excess is an excess: the start cannot go under the background (#30).

    The background must still stay where the decay puts it — it used to follow
    the start down, because its seed was capped at the start level.
    """
    background = tab._results[0]["background"]
    line = tab._start_line
    xs = line.get_xdata()
    tab._grab_handle(
        _Event(x=tab._x_pixels(xs[0]) + 5, y=tab._line_y_pixels(line), inaxes=tab.ax)
    )

    move = _Event(inaxes=tab.ax, ydata=background * 0.4)
    tab._on_motion(move)
    tab._on_release(move)

    res = tab._results[0]
    assert res["initial_excess"] == 0.0
    assert res["start_concentration"] == pytest.approx(background, rel=1e-6)
    assert res["background"] == pytest.approx(background, rel=1e-6)
    assert res["start_at_bound"] is True


def test_a_start_typed_below_the_background_is_clamped(tab):
    background = tab._results[0]["background"]
    _set_field(tab, tab.start_edit, f"{background * 0.4:.0f}")

    res = tab._results[0]
    assert res["start_concentration"] == pytest.approx(background, rel=1e-6)
    assert res["background"] == pytest.approx(background, rel=1e-6)
    assert res["start_at_bound"] is True


def test_the_table_and_status_line_say_the_fit_is_at_its_bound(tab):
    background = tab._results[0]["background"]
    _set_field(tab, tab.start_edit, f"{background * 0.4:.0f}")

    rows, unit = tab._table_rows()
    assert ("Initial excess [%s]" % (unit or "conc"), "xi") in tab._table_columns(unit)
    # Clamped, not negative...
    assert not rows[0]["xi"].lstrip().startswith("-")
    # ... and the Mode cell says why, so a zero is never mistaken for a
    # measurement.
    assert "start at bound" in rows[0]["mode"]
    assert "below the background" in tab.result_label.text()


def test_an_ordinary_fit_is_not_marked_at_its_bound(tab):
    background = tab._results[0]["background"]
    _set_field(tab, tab.start_edit, f"{background * 1.6:.0f}")

    rows, _unit = tab._table_rows()
    assert "start at bound" not in rows[0]["mode"]
    assert tab._results[0]["start_at_bound"] is False


def test_the_region_edges_are_draggable(tab):
    """Region start and end are handles too (GitHub #30)."""
    start, end = tab._selected_spec()["window"]
    assert tab._rstart_line is not None and tab._rend_line is not None

    # Grab the end edge away from the start-level segment, which owns the left.
    tab._grab_handle(
        _Event(
            x=tab._x_pixels(end), y=tab._line_y_pixels(tab._bg_line) - 60, inaxes=tab.ax
        )
    )
    assert tab._dragging == "rend"

    moved = end - (end - start) * 0.25
    ev = _Event(inaxes=tab.ax, xdata=mdates.date2num(moved))
    tab._on_motion(ev)
    tab._on_release(ev)

    new_start, new_end = tab._selected_spec()["window"]
    assert new_start == start
    assert new_end < end
    assert tab._results[0] is not None  # refitted on the new window


def test_a_region_edge_cannot_be_dragged_past_its_partner(tab):
    start, end = tab._selected_spec()["window"]
    tab._grab_handle(
        _Event(
            x=tab._x_pixels(end), y=tab._line_y_pixels(tab._bg_line) - 60, inaxes=tab.ax
        )
    )
    ev = _Event(inaxes=tab.ax, xdata=mdates.date2num(start))
    tab._on_motion(ev)
    tab._on_release(ev)

    # Too short to fit: the window is left as it was.
    assert tab._selected_spec()["window"] == (start, end)


def test_the_start_level_still_wins_at_the_region_start(tab):
    """The edge handle must not steal clicks meant for the level segment."""
    line = tab._start_line
    tab._grab_handle(
        _Event(
            x=tab._x_pixels(line.get_xdata()[0]) + 5,
            y=tab._line_y_pixels(line),
            inaxes=tab.ax,
        )
    )
    assert tab._dragging == "start"


def test_per_bin_adds_a_sum_row_with_no_rate_columns(tab):
    """The sum of the bin fits gets its own row (GitHub #30)."""
    tab.per_bin.setChecked(True)
    tab._recompute_all()
    rows, _unit = tab._table_rows()

    bin_rows = [r for r in rows if r["fit"].endswith("·bin")]
    sums = [r for r in rows if r["fit"].endswith("·sum")]
    assert bin_rows and len(sums) == 1
    row = sums[0]

    # Filled: the quantities that survive summing.
    for key in ("metric", "rstart", "rend", "t0", "tp", "n", "r2", "dr2"):
        assert row[key], key
    for key in ("bg", "start", "xi", "peak", "emis"):
        assert row[key], key
    # Blank: every loss-kinetics quantity, since the sum of exponentials with
    # different rate constants is not itself an exponential.
    for key in ("rate", "loss", "half", "zeroth", "second", "wall"):
        assert row[key] == "", key

    tab.per_bin.setChecked(False)
    tab._recompute_all()


def test_the_sum_rows_r2_is_measured_against_the_total(tab):
    tab.per_bin.setChecked(True)
    tab._recompute_all()

    spec = tab._specs()[0]
    summary = tab._bin_sum_result(0, spec)
    included = tab._included_bins(0)
    assert len(included) > 1

    series = tab._window_series(spec)
    t_s = (series.index - spec["window"][0]).total_seconds().to_numpy(dtype=float)
    modelled = tab._sum_bin_curves(included, t_s)
    assert summary["r_squared"] == pytest.approx(
        _r2_check(series.to_numpy(dtype=float), modelled), rel=1e-9
    )
    # It is its own number, not the total_conc fit's.
    assert summary["r_squared"] != pytest.approx(tab._results[0]["r_squared"])

    tab.per_bin.setChecked(False)
    tab._recompute_all()


def _r2_check(measured, modelled):
    ok = np.isfinite(measured) & np.isfinite(modelled)
    resid = measured[ok] - modelled[ok]
    total = measured[ok] - np.nanmean(measured[ok])
    return 1.0 - np.sum(resid**2) / np.sum(total**2)


def test_per_bin_draws_the_summed_curve(tab):
    tab.per_bin.setChecked(True)
    tab._recompute_all()
    tab._draw()

    labels = [ln.get_label() for ln in tab.ax.get_lines()]
    assert "sum of bin fits" in labels
    assert "total_conc fit" in labels  # kept for comparison

    tab.per_bin.setChecked(False)
    tab._recompute_all()
    tab._draw()
    assert "sum of bin fits" not in [ln.get_label() for ln in tab.ax.get_lines()]


def test_per_bin_fits_inherit_the_totals_timing(tab):
    """One emission event starts and stops once, whatever size it made."""
    tab.per_bin.setChecked(True)
    tab._recompute_all()

    total = tab._results[0]
    for res in tab._included_bins(0):
        assert res["emission_start_s"] == pytest.approx(total["emission_start_s"])
        assert res["peak_time_s"] == pytest.approx(total["peak_time_s"])

    tab.per_bin.setChecked(False)
    tab._recompute_all()


def test_a_bin_can_be_picked_and_adjusted_without_moving_the_others(tab):
    """Per-bin manual adjustment at the metric handle (GitHub #30)."""
    tab.per_bin.setChecked(True)
    tab._recompute_all()
    assert tab.bin_pick.isEnabled()
    assert tab.bin_pick.itemText(0) == "Total"
    assert tab.bin_pick.count() > 2

    spec = tab._specs()[0]
    assert tab._active_bin() is None
    assert tab._result_selected() is spec["_result"]  # Total by default

    tab.bin_pick.setCurrentIndex(3)
    header = tab._active_bin()
    assert header is not None
    bin_res = tab._active_result(spec)
    assert bin_res is not None and bin_res is not spec["_result"]

    before = [r["background"] for _m, r, _e in tab._bin_results[0] if r]
    wanted = bin_res["background"] * 1.5
    tab._active_overrides(spec)["background"] = wanted
    tab._set_optimized(spec, False)
    tab._recompute_one(0)

    # The picked bin takes the typed value exactly...
    assert tab._active_result(spec)["background"] == pytest.approx(wanted, rel=1e-6)
    # ... and it is the only one that moved.
    after = [r["background"] for _m, r, _e in tab._bin_results[0] if r]
    moved = sum(1 for a, b in zip(before, after) if not np.isclose(a, b))
    assert moved == 1
    # The total fit is untouched and still optimised.
    assert spec["optimized"] is True

    tab.bin_pick.setCurrentIndex(0)
    tab.per_bin.setChecked(False)
    tab._recompute_all()


def test_the_picked_bins_own_trace_is_plotted(tab):
    tab.per_bin.setChecked(True)
    tab._recompute_all()
    tab.bin_pick.setCurrentIndex(2)
    tab._draw()

    header = tab._active_bin()
    labels = [ln.get_label() for ln in tab.ax.get_lines()]
    assert f"{header} nm" in labels
    # A summed curve over a single-bin trace would be meaningless.
    assert "sum of bin fits" not in labels

    tab.bin_pick.setCurrentIndex(0)
    tab.per_bin.setChecked(False)
    tab._recompute_all()
    tab._draw()
