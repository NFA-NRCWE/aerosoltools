"""GUI test: the APS Aero x Optical 3-D panel (GitHub #29).

Covers the three things JBL asked for: diameter axes that do not move when a
new time step is selected, a choice of what the colour scale is tied to, and a
top-down view that gives the user's own rotation back when it is unticked.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

_DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def tab(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs.aero_optical import AeroOpticalTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_APS_correlated.txt"), instrument="APS")
    tab = win.findChildren(AeroOpticalTab)[0]
    tab.refresh()
    return tab


def _extremes(tab) -> tuple[int, int]:
    """Indices of the busiest and the quietest time step."""
    peaks = [np.nanmax(tab._disp[i]) for i in range(len(tab._times))]
    return int(np.nanargmax(peaks)), int(np.nanargmin(peaks))


def _show(tab, index: int) -> None:
    tab._sel = index
    tab._draw_bottom()


def test_diameter_axes_do_not_move_between_time_steps(tab):
    # bar3d autoscales to the bars that happen to be populated, which made the
    # axes jump to whole decades and change as the cursor moved.
    peak, quiet = _extremes(tab)
    tab.scale_mode.setCurrentIndex(tab.scale_mode.findData("series"))

    _show(tab, peak)
    at_peak = (tab.ax_bot.get_xlim(), tab.ax_bot.get_ylim(), tab.ax_bot.get_zlim())
    _show(tab, quiet)
    at_quiet = (tab.ax_bot.get_xlim(), tab.ax_bot.get_ylim(), tab.ax_bot.get_zlim())

    assert at_peak == at_quiet
    # ... and they span the full bin range, not just the populated bars.
    # Aerodynamic is x, optical is y -- the same way round in both views.
    assert at_peak[0] == pytest.approx(
        (np.log10(tab._aero_edges[0]), np.log10(tab._aero_edges[-1]))
    )
    assert at_peak[1] == pytest.approx(
        (np.log10(tab._opt_edges[0]), np.log10(tab._opt_edges[-1]))
    )
    assert tab.ax_bot.get_xlabel().startswith("Aerodynamic")
    assert tab.ax_bot.get_ylabel().startswith("Optical")


def test_top_down_does_not_transpose_the_data(tab):
    # Ticking Top-down moves the camera and nothing else, so a feature stays
    # where it was rather than mirroring across the diagonal.
    tab.topdown.setChecked(False)
    tab._draw_bottom()
    before = (tab.ax_bot.get_xlim(), tab.ax_bot.get_ylim())
    labels_before = (tab.ax_bot.get_xlabel(), tab.ax_bot.get_ylabel())

    tab.topdown.setChecked(True)
    assert (tab.ax_bot.get_xlim(), tab.ax_bot.get_ylim()) == before
    assert (tab.ax_bot.get_xlabel(), tab.ax_bot.get_ylabel()) == labels_before
    tab.topdown.setChecked(False)


def test_scale_modes(tab):
    peak, quiet = _extremes(tab)
    _show(tab, quiet)
    series_max = float(np.nanmax(tab._disp))
    step_max = float(np.nanmax(tab._disp[quiet]))
    assert step_max < series_max  # otherwise the modes cannot be told apart

    tab.scale_mode.setCurrentIndex(tab.scale_mode.findData("series"))
    assert tab._norm.vmax == pytest.approx(series_max)
    assert not tab.scale_min.isEnabled()

    tab.scale_mode.setCurrentIndex(tab.scale_mode.findData("step"))
    assert tab._norm.vmax == pytest.approx(step_max)
    # The colourbar has to follow, or it labels the wrong numbers.
    assert tab._sm.norm.vmax == pytest.approx(step_max)
    # Moving the cursor rescales in this mode, and only in this mode.
    _show(tab, peak)
    assert tab._norm.vmax == pytest.approx(float(np.nanmax(tab._disp[peak])))

    tab.scale_mode.setCurrentIndex(tab.scale_mode.findData("manual"))
    assert tab.scale_min.isEnabled() and tab.scale_max.isEnabled()
    tab.scale_min.setText("1")
    tab.scale_max.setText("7")
    tab._on_scale_limits()
    assert (tab._norm.vmin, tab._norm.vmax) == pytest.approx((1.0, 7.0))
    assert tab.ax_bot.get_zlim() == pytest.approx((1.0, 7.0))

    # An unusable pair falls back to the series range instead of drawing nothing.
    tab.scale_max.setText("0")
    tab._on_scale_limits()
    assert tab._norm.vmax == pytest.approx(series_max)

    tab.scale_min.clear()
    tab.scale_max.clear()
    tab.scale_mode.setCurrentIndex(tab.scale_mode.findData("series"))


def test_topdown_gives_the_rotation_back(tab):
    ax = tab.ax_bot
    ax.view_init(elev=17.0, azim=-123.0)
    tab._draw_bottom()

    tab.topdown.setChecked(True)
    assert (ax.elev, ax.azim) == (90, -90)
    assert list(ax.get_zticks()) == []

    tab.topdown.setChecked(False)
    assert (ax.elev, ax.azim) == pytest.approx((17.0, -123.0))

    # Toggling repeatedly must not drift, and a cursor move must keep the view.
    tab.topdown.setChecked(True)
    tab.topdown.setChecked(False)
    _show(tab, _extremes(tab)[0])
    assert (ax.elev, ax.azim) == pytest.approx((17.0, -123.0))
