"""GUI quality-of-life changes (GitHub #44)."""

from __future__ import annotations

import os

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
    for name, instr in (
        ("Sample_OPS2.txt", "OPS"),
        ("Sample_CPC_AIM.txt", "CPC"),
        ("Sample_NS.csv", "NanoScan (NS)"),
    ):
        win.load_file(os.path.join(_DATA, name), instrument=instr)
    return win


def _tab(win, name):
    stack = win.tabs.stack
    return next(
        stack.widget(i)
        for i in range(stack.count())
        if type(stack.widget(i)).__name__ == name
    )


# -- dragging datasets into a new order -----------------------------------
def test_dragging_reorders_the_project_everywhere(win):
    from aerosoltools.gui.state.projectio import _manifest

    a, b, c = (ds.id for ds in win.project.datasets)
    win.sidebar.order_changed.emit([c, a, b])
    assert [ds.id for ds in win.project.datasets] == [c, a, b]
    labels = [ds.label for ds in win.project.datasets]
    assert [d["label"] for d in _manifest(win.project, "dark")["datasets"]] == labels


def test_reorder_never_drops_a_dataset(win):
    a, b, c = (ds.id for ds in win.project.datasets)
    win.project.reorder([b, 999])
    assert [ds.id for ds in win.project.datasets] == [b, a, c]


# -- decimal point ------------------------------------------------------------
def test_number_boxes_use_a_decimal_point(win):
    from aerosoltools.gui.qt import QtCore, QtWidgets

    assert QtCore.QLocale().decimalPoint() == "."
    spin = QtWidgets.QDoubleSpinBox()
    spin.setDecimals(2)
    assert spin.textFromValue(1.5) == "1.50"


def test_single_number_fields_accept_a_decimal_comma():
    from aerosoltools.gui.view.numbers import parse_number

    assert parse_number("0,5") == 0.5
    assert parse_number(" 2.5 ") == 2.5
    assert parse_number("", 7.0) == 7.0
    assert parse_number("abc") is None


# -- Shift to mark several regions ----------------------------------------
def test_shift_marks_several_regions_for_one_task(win, monkeypatch):
    import matplotlib.dates as mdates

    from aerosoltools.gui.qt import QtWidgets

    win.set_active_dataset(win.project.datasets[0].id)  # OPS2
    tab = _tab(win, "TimeSeriesTab")
    tab.mark_mode.setChecked(True)
    num = mdates.date2num
    t = pd.Timestamp

    monkeypatch.setattr(type(tab), "_shift_down", staticmethod(lambda: True))
    tab._on_span(num(t("2018-02-02 08:00")), num(t("2018-02-02 08:10")))
    tab._on_span(num(t("2018-02-02 08:05")), num(t("2018-02-02 08:20")))
    tab._on_span(num(t("2018-02-02 09:00")), num(t("2018-02-02 09:10")))
    assert len(tab._pending_spans) == 3
    assert "Batch" not in win.project.activities  # nothing named yet

    asked = []
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getItem",
        lambda *a, **k: (asked.append(a[2]) or ("Batch", True)),
    )
    monkeypatch.setattr(type(tab), "_shift_down", staticmethod(lambda: False))
    tab._poll_shift()  # Shift released: one dialog for all three

    assert len(asked) == 1 and "these 3 regions" in asked[0]
    assert win.project.activities["Batch"] == [
        (t("2018-02-02 08:00"), t("2018-02-02 08:20")),  # the overlap merged
        (t("2018-02-02 09:00"), t("2018-02-02 09:10")),
    ]
    assert tab._pending_spans == []


def test_esc_discards_pending_regions(win, monkeypatch):
    import matplotlib.dates as mdates

    tab = _tab(win, "TimeSeriesTab")
    tab.mark_mode.setChecked(True)
    monkeypatch.setattr(type(tab), "_shift_down", staticmethod(lambda: True))
    tab._on_span(
        mdates.date2num(pd.Timestamp("2018-02-02 08:00")),
        mdates.date2num(pd.Timestamp("2018-02-02 08:10")),
    )

    class _Key:
        key = "escape"

    tab._on_key(_Key())
    assert tab._pending_spans == [] and tab._pending_patches == []


# -- dates in the Decay tab ----------------------------------------------
def test_decay_table_shows_dates_and_a_typed_time_takes_the_regions_date(win):
    from aerosoltools.gui.tabs.decay import DecayTab

    win.set_active_dataset(win.project.datasets[2].id)  # NanoScan
    tab = _tab(win, "DecayTab")
    tab.refresh()
    window = (pd.Timestamp("2023-09-11 14:45"), pd.Timestamp("2023-09-11 15:35"))
    tab._specs().append(
        {
            "window": window,
            "metric": tab._build_metric(),
            "model": "first_order",
            "optimized": True,
            "overrides": tab._new_overrides(),
        }
    )
    tab._recompute_all()
    rows, _unit = tab._table_rows()
    assert rows[0]["rstart"] == "2023-09-11 14:45:00"
    assert rows[0]["t0"].startswith("2023-09-11 ")
    assert DecayTab._parse_time("14:55:00", window[0]) == pd.Timestamp(
        "2023-09-11 14:55:00"
    )  # not today's date


# -- save before closing ----------------------------------------------------
def test_unsaved_changes_are_tracked_and_closing_asks(win, monkeypatch):
    from aerosoltools.gui.qt import QtGui, QtWidgets

    assert win._has_unsaved_changes()  # three files loaded, never saved
    win._update_title()
    assert win.isWindowModified()

    answers = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", lambda box: answers.pop(0))
    answers.append(QtWidgets.QMessageBox.Cancel)
    event = QtGui.QCloseEvent()
    win.closeEvent(event)
    assert not event.isAccepted()

    answers.append(QtWidgets.QMessageBox.Discard)
    event = QtGui.QCloseEvent()
    win.closeEvent(event)
    assert event.isAccepted()

    win._mark_saved()
    assert not win._has_unsaved_changes()
    win.project.datasets[0].label = "renamed"
    assert win._has_unsaved_changes()
    win._mark_saved()
    win.set_active_dataset(win.project.datasets[1].id)  # selecting is no edit
    assert not win._has_unsaved_changes()
