"""GUI test: diffusion correction with no tubing values (GitHub #45)."""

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


@pytest.fixture
def tab(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs.metadata import MetadataTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    tab = win.findChildren(MetadataTab)[0]
    tab.refresh()
    return tab


def _answer(monkeypatch, yes: bool):
    from aerosoltools.gui.qt import QtWidgets

    asked = []

    def question(*args, **kwargs):
        asked.append(args[2] if len(args) > 2 else "")
        return QtWidgets.QMessageBox.Yes if yes else QtWidgets.QMessageBox.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    return asked


def test_empty_fields_ask_and_mark_as_corrected(tab, monkeypatch):
    asked = _answer(monkeypatch, yes=True)
    ds = tab.main.project.active
    generation = ds.generation

    tab._apply_diffusion()

    assert asked == ["No tubing values were provided, mark the data as corrected?"]
    meta = ds.obj.metadata
    assert meta["diffusion_loss_corrected"] is True
    assert meta["diffusion_tubing"] is None
    assert set(meta["diffusion_efficiency"]) == {1.0}
    assert ds.generation > generation  # other tabs see the change


def test_answering_no_leaves_the_data_alone(tab, monkeypatch):
    _answer(monkeypatch, yes=False)
    tab._apply_diffusion()
    assert not tab.main.project.active.obj.metadata.get("diffusion_loss_corrected")


def test_a_zero_length_counts_as_no_tubing(tab, monkeypatch):
    asked = _answer(monkeypatch, yes=True)
    tab.diff_length.setText("0")
    tab.diff_diam.setText("4")
    tab.diff_flow.setText("2.8")
    tab._apply_diffusion()
    assert len(asked) == 1
    assert tab.main.project.active.obj.metadata["diffusion_tubing"] is None
