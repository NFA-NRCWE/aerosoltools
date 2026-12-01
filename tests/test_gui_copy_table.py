"""GUI test: "Copy to clipboard" next to every table export button."""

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
    win.load_file(os.path.join(_DATA, "Sample_CPC_AIM.txt"), instrument="CPC")
    return win


def _clipboard_rows():
    from aerosoltools.gui.qt import QtWidgets

    text = QtWidgets.QApplication.clipboard().text()
    return [line.split("\t") for line in text.strip("\n").split("\n")]


def test_clipboard_text_uses_the_given_decimal_separator(app):
    from aerosoltools.gui.tabs._base import _table_clipboard_text

    df = pd.DataFrame({"a": [1.5, 2.25], "b": ["x", "y"]})
    assert _table_clipboard_text(df, False, ",") == "a\tb\n1,5\tx\n2,25\ty\n"
    assert _table_clipboard_text(df, False, ".").splitlines()[1] == "1.5\tx"


def test_raw_data_copy_keeps_the_timestamps(win):
    from aerosoltools.gui.tabs.raw import RawDataTab

    tab = win.findChildren(RawDataTab)[0]
    tab.refresh()
    assert tab.copy_btn.text() == "Copy to clipboard"
    tab.copy_btn.click()
    rows = _clipboard_rows()
    assert len(rows) == len(win.obj.data) + 1  # header + every row
    assert rows[0][1:] == [str(c) for c in win.obj.data.columns]
    assert rows[1][0].startswith(str(win.obj.data.index[0].date()))
    assert "Copied the table" in win.statusBar().currentMessage()


def test_summary_copy_matches_the_table(win):
    from aerosoltools.gui.tabs.summary import SummaryTab

    tab = win.findChildren(SummaryTab)[0]
    tab.refresh()
    tab._compute()
    df = tab.model.dataframe
    assert not df.empty
    tab.copy_btn.click()
    rows = _clipboard_rows()
    assert rows[0] == [str(c) for c in df.columns]
    assert len(rows) == len(df) + 1


def test_empty_table_says_so_instead_of_copying(win, monkeypatch):
    from aerosoltools.gui.qt import QtWidgets
    from aerosoltools.gui.tabs.decay import DecayTab

    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *a, **k: shown.append(a[1])),
    )
    QtWidgets.QApplication.clipboard().setText("untouched")
    tab = win.findChildren(DecayTab)[0]
    tab.copy_btn.click()  # no fits yet
    assert shown == ["Nothing to copy"]
    assert QtWidgets.QApplication.clipboard().text() == "untouched"
