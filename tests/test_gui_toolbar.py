"""GUI test: plots are saved through "Save plot…" only (no toolbar Save)."""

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


def test_toolbar_has_no_save_button(app):
    from aerosoltools.gui.qt import Figure, FigureCanvas, NavigationToolbar

    toolbar = NavigationToolbar(FigureCanvas(Figure()), None)
    names = [a.text() for a in toolbar.actions() if a.text()]
    assert "Save" not in names
    assert names[-1] == "Customize"  # no dangling separator either


def test_save_key_opens_the_pane_preview(app, monkeypatch):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs._base import _PlotTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_CPC_AIM.txt"), instrument="CPC")
    tab = next(t for t in win.findChildren(_PlotTab))
    opened = []
    monkeypatch.setattr(tab, "save_figure", lambda: opened.append(True))
    tab.toolbar.save_figure()
    assert opened == [True]
