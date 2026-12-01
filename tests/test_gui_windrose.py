"""Weather-station tabs: compass correction and the Wind rose pane.

Uses the DevLabs sample (``tests/data/Devlabs``: one station, 4-7 June 2026)
and the OPS files measured alongside it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aerosoltools as at

DEVLABS = Path(__file__).parent / "data" / "Devlabs"
OPS_FILE = DEVLABS / "2026_06_05-06_35_21-TEST_002.csv"


# -- core: compass correction -------------------------------------------------
def test_compass_correction_replaces_rather_than_adds():
    w = at.load_devlabs_file(DEVLABS)
    measured = w.wind_direction.copy()
    assert w.compass_correction == 0.0
    w.set_compass_correction(10)
    pd.testing.assert_series_equal(w.wind_direction, (measured + 10) % 360)
    w.set_compass_correction(-20)  # the total, not on top of the +10
    pd.testing.assert_series_equal(w.wind_direction, (measured - 20) % 360)
    assert w.metadata["compass_correction"] == -20.0
    w.set_compass_correction(0)
    np.testing.assert_allclose(w.wind_direction, measured, atol=1e-9)


def test_compass_correction_needs_a_wind_direction():
    fourtec = at.load_file(Path(__file__).parent / "data" / "Sample_Fourtec.xlsx")
    with pytest.raises(AttributeError, match="W_direction"):
        fourtec.set_compass_correction(5)


def test_wind_rose_all_data_works_across_datasets():
    """Each dataset's "All data" is its own span: not a conflict."""
    import matplotlib.pyplot as plt

    w = at.load_devlabs_file(DEVLABS)
    ops = at.load_file(OPS_FILE)
    fig, ax = at.wind_rose(w, ops, rebin_freq="5min", activity="All data")
    plt.close(fig)
    fig, ax = at.wind_rose_inv(w, ops, rebin_freq="5min", activity="All data")
    plt.close(fig)


# -- GUI ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    from aerosoltools.gui.app.main_window import MainWindow

    win = MainWindow()
    win.load_files(
        [str(OPS_FILE), str(DEVLABS / "timeseries_line_chart_carbon_monoxide(0).csv")]
    )
    return win


def _titles(win, row):
    bar = win.tabs.bars[row]
    return [bar.tabText(i) for i in range(bar.count())]


def _weather(win):
    return next(d for d in win.project.datasets if d.instrument_key == "DevLabs")


def _rose_tab(win):
    from aerosoltools.gui.tabs.windrose import WindRoseTab

    tab = win.findChildren(WindRoseTab)[0]
    tab.refresh()
    return tab


def _rose_axes(tab):
    return next(a for a in tab.figure.axes if a.name == "polar")


def test_weather_tabs_and_the_wind_rose_pane(app):
    from aerosoltools.gui.app.main_window import MainWindow

    win = MainWindow()
    win.load_file(str(OPS_FILE))
    assert "Wind rose" not in _titles(win, 1)  # no wind loaded yet
    assert "Decay / Source" in _titles(win, 0)
    win.load_file(str(DEVLABS / "timeseries_line_chart_carbon_monoxide(0).csv"))
    assert _titles(win, 0) == ["Raw data", "Metadata", "Time series"]
    assert _titles(win, 1)[-1] == "Wind rose"
    ops = next(d for d in win.project.datasets if d.instrument_key == "OPS")
    win.set_active_dataset(ops.id)
    assert "Decay / Source" in _titles(win, 0)
    assert "Wind rose" in _titles(win, 1)  # still there: the project has wind


def test_rose_defaults_to_the_particle_data_and_station_step(win):
    tab = _rose_tab(win)
    assert tab.wind_combo.currentText() == "DevLabs DG-0001A"
    assert tab.data_combo.currentText() == OPS_FILE.stem
    assert tab.param_combo.currentText() == "Number concentration"
    assert tab.activity.currentText() == "All data"
    assert tab.step.currentText() == "5min"
    ax = _rose_axes(tab)
    mesh = next(c for c in ax.collections if hasattr(c, "get_array"))
    assert np.ma.masked_invalid(mesh.get_array()).count() > 0


def test_inverse_rose_radius_is_travel_distance(win):
    tab = _rose_tab(win)
    tab.mode.setCurrentIndex(1)
    assert tab.travel.isVisible() or not tab.isVisible()
    tab.travel.setValue(600)
    tab.travel.editingFinished.emit()
    ax = _rose_axes(tab)
    speed = _weather(win).obj.timerebin("5min", inplace=False).data["W_speed"].max()
    assert ax.get_rmax() <= 600 * speed * (1 + 1e-6)
    assert ax.get_rmax() > 0


def test_rose_of_a_weather_channel_and_an_activity(win):
    tab = _rose_tab(win)
    tab.data_combo.setCurrentIndex(tab.data_combo.findText("DevLabs DG-0001A"))
    assert tab.param_combo.currentText() == "PM2.5"
    labels = [a.get_ylabel() for a in tab.figure.axes]
    assert any(lbl.startswith("PM2.5") for lbl in labels), labels

    w = _weather(win).obj
    win.project.add_activity("Morning", w.time[10], w.time[60])
    tab.refresh()
    tab.activity.setCurrentText("Morning")
    assert any(a.name == "polar" for a in tab.figure.axes)


def test_metadata_compass_row_only_for_wind_data(win):
    from aerosoltools.gui.tabs.metadata import MetadataTab

    weather = _weather(win)
    win.set_active_dataset(weather.id)
    meta = win.findChildren(MetadataTab)[0]
    meta.refresh()
    assert not meta.compass_row.isHidden()
    measured = weather.obj.wind_direction.copy()
    meta.compass_spin.setValue(15)
    meta._apply_compass()
    pd.testing.assert_series_equal(weather.obj.wind_direction, (measured + 15) % 360)
    assert "+15.0" in meta.compass_state.text()

    ops = next(d for d in win.project.datasets if d.instrument_key == "OPS")
    win.set_active_dataset(ops.id)
    meta = win.findChildren(MetadataTab)[0]
    meta.refresh()
    assert meta.compass_row.isHidden()


def test_wind_rose_opens_in_the_save_preview(win):
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog, axes_kind

    tab = _rose_tab(win)
    dlg = ExportPreviewDialog(None, tab.figure, default_stem="rose")
    dlg._render()
    assert dlg.save_btn.isEnabled()
    assert axes_kind(_rose_axes(tab)) == "polar"
    assert not dlg.xlim.isEnabled()  # no x/y ranges on a polar rose


def test_size_resolved_data_offers_every_basis(win):
    tab = _rose_tab(win)
    params = [tab.param_combo.itemText(i) for i in range(tab.param_combo.count())]
    assert params[:4] == [
        "Number concentration",
        "Mass concentration",
        "Surface area concentration",
        "Volume concentration",
    ]
    assert "Total_conc" not in params

    def cbar_label():
        rose = _rose_axes(tab)
        return next(a.get_ylabel() for a in tab.figure.axes if a is not rose)

    number = cbar_label()
    tab.param_combo.setCurrentText("Mass concentration")
    mass = cbar_label()
    assert number.startswith("dN") and mass.startswith("dM"), (number, mass)
    assert "µg/m³" in mass
    ops = next(d for d in win.project.datasets if d.instrument_key == "OPS")
    assert ops.obj.dtype == "dN"  # the dataset itself is not converted


def test_weather_channels_are_offered_as_they_are(win):
    tab = _rose_tab(win)
    tab.data_combo.setCurrentIndex(tab.data_combo.findText("DevLabs DG-0001A"))
    params = [tab.param_combo.itemText(i) for i in range(tab.param_combo.count())]
    assert "Mass concentration" not in params
    assert {"PM2.5", "Temperature", "W_speed"} <= set(params)
    assert "W_direction" not in params
