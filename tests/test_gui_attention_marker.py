"""GUI test: the sidebar's attention marker (GitHub #45)."""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import pytest

_DATA = os.path.join(os.path.dirname(__file__), "data")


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
    win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    return win


def _keys(win, ds=None):
    ds = ds or win.project.active
    return {item.key for item in win.sidebar.attention_items(ds.id)}


def _metadata_tab(win):
    from aerosoltools.gui.tabs.metadata import MetadataTab

    tab = win.findChildren(MetadataTab)[0]
    tab.refresh()
    return tab


def test_a_new_ops_shows_its_open_items(win):
    assert _keys(win) == {"diffusion", "density", "time_shift"}


def test_items_clear_once_addressed(win, monkeypatch):
    from aerosoltools.gui.qt import QtWidgets

    monkeypatch.setattr(
        QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes
    )
    _metadata_tab(win)._apply_diffusion()  # no tubing -> marked corrected
    assert "diffusion" not in _keys(win)

    win.apply_density(1.6)
    assert "density" not in _keys(win)

    win.adjust_box.shift_value.setValue(30)
    win.adjust_box.shift_unit.setCurrentText("seconds")
    win.adjust_box._apply_timeshift()
    assert "time_shift" not in _keys(win)
    assert _keys(win) == set()  # nothing left: no marker


def test_dismiss_hides_an_item_and_is_saved(win):
    ds = win.project.active
    win.sidebar.attention_dismiss.emit(ds.id, "time_shift")
    assert "time_shift" not in _keys(win)
    assert ds.dismissed == {"time_shift"}

    from aerosoltools.gui.state.projectio import load_project, save_project

    with tempfile.TemporaryDirectory() as folder:
        save_project(win.project, folder)
        project, _theme = load_project(folder)
    assert project.datasets[0].dismissed == {"time_shift"}


def test_go_to_opens_the_right_place(win):
    from aerosoltools.gui.logic import attention

    ds = win.project.active
    win._attention_goto(ds.id, attention.GOTO_METADATA)
    assert win.tabs.current_text() == "Metadata"
    win._attention_goto(ds.id, attention.GOTO_TIME_SHIFT)
    assert win.tabs.current_text() == "Time series"


def test_elpi_load_warning_and_density_change_are_items(app, monkeypatch):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.qt import QtWidgets

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_ELPI.txt"), instrument="ELPI")
    ds = win.project.active
    assert any(w.startswith("ELPI density is not 1.0") for w in ds.load_warnings)
    assert any(k.startswith("load:ELPI density") for k in _keys(win))
    assert "density" not in _keys(win)  # an ELPI's density is not a default

    ds.obj._meta["source_quantity"] = "raw_current_fA"
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes
    )
    tab = _metadata_tab(win)
    tab.density_spin.setValue(1.6)
    tab._apply_density()
    assert "elpi_density" in _keys(win)


def test_gaps_are_flagged_even_after_a_rebin(win):
    ds = win.project.active
    ds.obj.timecrop(start="2018-02-02 09:00", end="2018-02-02 09:20", focus=False)
    win.refresh_all()
    gap = [i for i in win.sidebar.attention_items(ds.id) if i.key == "gaps"]
    assert gap and "1 gap " in gap[0].text

    ds.obj.timerebin(freq="1min")
    win.refresh_all()
    assert "gaps" in _keys(win)  # now a run of empty rows


def test_derived_datasets_inherit_open_items(win):
    from aerosoltools.gui.logic import attention

    a = win.project.active
    win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    b = win.project.active
    a.dismissed = {"time_shift", "density"}
    b.dismissed = {"time_shift"}
    b.obj.set_density(1.6)
    a.load_warnings = ["warning A"]

    notes = attention.join_notes([a, b])
    assert any("different particle densities" in n for n in notes)

    win.copy_window(
        a.id,
        pd.Timestamp("2018-02-02 08:00"),
        pd.Timestamp("2018-02-02 09:00"),
        "piece",
    )
    piece = win.project.active
    assert piece.dismissed == {"time_shift", "density"}
    assert piece.load_warnings == ["warning A"]

    from aerosoltools.gui.state.project import Dataset

    joined = Dataset(a.obj, None, "OPS")
    attention.inherit(joined, [a, b])
    assert joined.dismissed == {"time_shift"}  # only what both had dismissed


def test_an_older_project_starts_with_the_time_shift_check_dismissed():
    from aerosoltools.gui.state.projectio import _migrate_manifest

    manifest = {"format": "aerosoltools-project", "version": 2, "datasets": [{}]}
    entry = _migrate_manifest(manifest)["datasets"][0]
    assert entry["dismissed"] == ["time_shift"]
    assert entry["load_warnings"] == [] and entry["notes"] == []


_DEVLABS = os.path.join(_DATA, "Devlabs", "timeseries_line_chart_temperature(0).csv")


def test_weather_station_asks_for_the_compass_alignment(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.logic import attention

    win = MainWindow()
    win.load_file(_DEVLABS)
    ds = win.project.active
    assert "compass" in _keys(win)
    item = next(i for i in win.sidebar.attention_items(ds.id) if i.key == "compass")
    assert item.goto == attention.GOTO_METADATA
    assert "diffusion" not in _keys(win) and "density" not in _keys(win)

    meta = _metadata_tab(win)
    meta.compass_spin.setValue(12)
    meta._apply_compass()
    assert "compass" not in _keys(win)  # addressed by applying a correction
    meta.compass_spin.setValue(0)
    meta._apply_compass()
    assert "compass" in _keys(win)  # back to uncorrected

    win.sidebar.attention_dismiss.emit(ds.id, "compass")  # station is aligned
    assert "compass" not in _keys(win)


def test_particle_data_has_no_compass_item(win):
    assert "compass" not in _keys(win)


def test_joining_stations_with_different_compass_corrections_is_noted():
    import aerosoltools as at
    from aerosoltools.gui.logic import attention
    from aerosoltools.gui.state.project import Dataset

    a = at.load_devlabs_file(_DEVLABS)
    b = at.load_devlabs_file(_DEVLABS)
    b.set_compass_correction(8)
    datasets = [
        Dataset(obj=o, source_path=_DEVLABS, instrument_key="DevLabs") for o in (a, b)
    ]
    notes = attention.join_notes(datasets)
    assert any("compass corrections: +0°, +8°" in n for n in notes), notes
