"""GUI test: the Correlation tab picks a parameter per axis (GitHub #41)."""

from __future__ import annotations

import os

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
    from aerosoltools.gui.tabs.correlation import CorrelationTab

    win = MainWindow()
    win.load_file(
        os.path.join(_DATA, "Combine_example_NS.csv"), instrument="NanoScan (NS)"
    )
    win.load_file(
        os.path.join(_DATA, "Correlation_example_NS2.csv"), instrument="NanoScan (NS)"
    )
    tab = win.findChildren(CorrelationTab)[0]
    tab.refresh()
    tab.match.setCurrentText("nearest")
    tab.tolerance.setText("30s")
    return tab


def _items(combo) -> list:
    return [combo.itemText(i) for i in range(combo.count())]


def test_each_axis_lists_its_own_dataset_parameters(tab):
    # Not the intersection of the two: an axis may hold a quantity the other
    # dataset does not have at all.
    assert _items(tab.param_x) == tab._parameters(
        tab._dataset(tab.x_combo.currentData())
    )
    assert _items(tab.param_y) == tab._parameters(
        tab._dataset(tab.y_combo.currentData())
    )
    assert tab.param_x.currentText() == "Total_conc"
    assert tab.param_y.currentText() == "Total_conc"


def test_size_bins_are_listed_in_numeric_order(tab):
    bins = [p for p in _items(tab.param_x) if p.replace(".", "", 1).isdigit()]
    assert bins == sorted(bins, key=float)
    assert len(bins) > 2  # otherwise the ordering claim is vacuous


def test_axes_can_use_different_parameters(tab):
    bins = [p for p in _items(tab.param_y) if p.replace(".", "", 1).isdigit()]
    tab.param_x.setCurrentText("Total_conc")
    tab.param_y.setCurrentText(bins[0])

    tab.figure.clear()
    ax = tab.figure.add_subplot(111)
    tab._draw_on(ax)

    assert ax.get_xlabel().endswith("Total_conc")
    assert ax.get_ylabel().endswith(bins[0])


def test_bland_altman_takes_the_pair_too(tab):
    bins = [p for p in _items(tab.param_y) if p.replace(".", "", 1).isdigit()]
    tab.analysis.setCurrentText("Bland–Altman")
    tab.param_x.setCurrentText("Total_conc")
    tab.param_y.setCurrentText(bins[0])

    tab.figure.clear()
    ax = tab.figure.add_subplot(111)
    tab._draw_on(ax)  # must not raise
    assert ax.get_xlabel()

    tab.analysis.setCurrentText("Correlation")
