"""GUI test: the lung-deposition timeseries tab (GitHub #26)."""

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


@pytest.fixture
def tab(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs.deposition import DepositionTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_OPS.csv"), instrument="OPS")
    tab = win.findChildren(DepositionTab)[0]
    tab.refresh()
    return tab


def _curves(tab) -> dict:
    """Curve label (up to the bracket) -> its y-values."""
    return {
        line.get_label().split(" (")[0]: np.asarray(line.get_ydata(), dtype=float)
        for line in tab.ax.get_lines()
    }


def test_the_tab_exists_only_for_size_resolved_data(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs.deposition import DepositionTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_CPC_Direct.txt"), instrument="CPC")
    assert win.findChildren(DepositionTab) == []  # a CPC has no size distribution


def test_one_curve_per_ticked_region(tab):
    assert set(_curves(tab)) == {"Head airways", "Tracheobronchial", "Alveolar"}

    tab.region_boxes["tb"].setChecked(False)
    assert "Tracheobronchial" not in _curves(tab)

    tab.region_boxes["total"].setChecked(True)
    assert "Total" in _curves(tab)


def test_untcking_everything_does_not_crash(tab):
    for box in tab.region_boxes.values():
        box.setChecked(False)
    tab.refresh()  # shows a message instead of plotting


@pytest.mark.parametrize("basis", ["dN", "dM", "dS", "dV"])
def test_deposited_never_exceeds_the_ambient_concentration(tab, basis):
    tab.region_boxes["total"].setChecked(True)
    tab.ambient.setChecked(True)
    tab.dtype.setCurrentText(basis)
    tab.refresh()

    curves = _curves(tab)
    ambient = curves.pop("Ambient")
    assert curves  # the regions themselves
    for name, values in curves.items():
        assert np.nanmax(values) <= np.nanmax(ambient) * (1 + 1e-9), name
    assert tab.ax.get_ylabel().startswith(f"Deposited {basis},")


def test_regions_roughly_add_up_to_the_total(tab):
    # ICRP 66 parameterises the total separately, so the three regions sum to
    # it only to within the accuracy of the fits (~3 %).
    tab.region_boxes["total"].setChecked(True)
    tab.ambient.setChecked(False)
    tab.dtype.setCurrentText("dN")
    tab.refresh()

    curves = _curves(tab)
    parts = sum(
        np.nanmean(curves[name])
        for name in ("Head airways", "Tracheobronchial", "Alveolar")
    )
    assert np.nanmean(curves["Total"]) == pytest.approx(parts, rel=0.03)
