"""GUI test: the Overlay tab is built up one variable at a time (GitHub #39)."""

from __future__ import annotations

import os
import tempfile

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
    from aerosoltools.gui.tabs.overlay import OverlayTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_OPS.csv"), instrument="OPS")
    tab = win.findChildren(OverlayTab)[0]
    tab.refresh()
    return tab


def _add(tab, ds, metric):
    """Append a series the way the Add dialog does, with auto axis assignment."""
    spec = {"ds_id": ds.id, "metric": metric, "axis": 1, "on": True}
    spec["axis"] = tab._auto_axis(spec)
    tab.series.append(spec)
    tab._sync_table()
    tab._draw()
    return spec


def test_it_starts_empty(tab):
    assert tab.series == []
    assert tab.ax.get_lines() == []


def test_a_dataset_offers_its_own_bins_and_totals(tab):
    ds = tab.main.project.datasets[0]
    standard, groups = tab._variable_options(ds)

    assert "Number concentration" in standard
    assert "Mass concentration" in standard
    headers = dict(groups)
    assert "Size bins (nm)" in headers
    assert len(headers["Size bins (nm)"]) > 5  # individual bins, as asked


def test_axes_are_assigned_by_unit_then_renumbered_on_removal(tab):
    ds = tab.main.project.datasets[0]
    bins = dict(tab._variable_options(ds)[1])["Size bins (nm)"]

    first = _add(tab, ds, bins[0])
    assert first["axis"] == 1  # the first series takes M1

    mass = _add(tab, ds, "Mass concentration")
    assert mass["axis"] == 2  # µg/m³ cannot share an axis with cm⁻³

    number = _add(tab, ds, "Number concentration")
    assert number["axis"] == 1  # same unit as the bin, so it joins that axis

    # Removing the bin leaves axis 1 still in use (number is on it).
    tab.series.remove(first)
    tab._renumber_axes()
    assert [sp["axis"] for sp in tab.series] == [2, 1]

    # Removing the number empties axis 1, so mass moves up from 2 to 1.
    tab.series.remove(number)
    tab._renumber_axes()
    assert [sp["axis"] for sp in tab.series] == [1]


def test_each_series_gets_its_own_row_under_its_dataset(tab):
    ds = tab.main.project.datasets[0]
    _add(tab, ds, "Number concentration")
    _add(tab, ds, "Mass concentration")

    assert tab.table.topLevelItemCount() == 1
    parent = tab.table.topLevelItem(0)
    assert parent.text(1) == ds.label
    assert parent.childCount() == 2
    assert {parent.child(i).text(1) for i in range(2)} == {
        "Number concentration",
        "Mass concentration",
    }


def test_unticking_a_series_hides_it_without_removing_it(tab):
    from aerosoltools.gui.qt import QtCore

    ds = tab.main.project.datasets[0]
    _add(tab, ds, "Number concentration")
    _add(tab, ds, "Mass concentration")
    drawn = len(tab.ax.get_lines()) + sum(len(a.get_lines()) for a in tab._extra_axes)

    child = tab.table.topLevelItem(0).child(0)
    child.setCheckState(0, QtCore.Qt.Unchecked)

    assert len(tab.series) == 2  # still listed
    after = len(tab.ax.get_lines()) + sum(len(a.get_lines()) for a in tab._extra_axes)
    assert after < drawn


def test_series_survive_a_save_and_reload(tab):
    from aerosoltools.gui.state import projectio

    ds = tab.main.project.datasets[0]
    _add(tab, ds, "Number concentration")
    _add(tab, ds, "Mass concentration")

    folder = os.path.join(tempfile.mkdtemp(), "proj")
    projectio.save_project(tab.main.project, folder)
    restored, _theme = projectio.load_project(folder)

    assert [sp["metric"] for sp in restored.overlay_series] == [
        "Number concentration",
        "Mass concentration",
    ]
    assert [sp["axis"] for sp in restored.overlay_series] == [1, 2]
    assert restored.overlay_series[0]["ds_id"] == restored.datasets[0].id


def test_removing_a_dataset_drops_its_series(tab):
    ds = tab.main.project.datasets[0]
    _add(tab, ds, "Number concentration")

    tab.main.project.remove_dataset(ds.id)
    assert tab.main.project.overlay_series == []
