"""GUI layout: the window fits the screen and panes never force a wider window."""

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


def _flow_with(app, n=6, width=90):
    from aerosoltools.gui.qt import QtWidgets
    from aerosoltools.gui.view.flow import ControlsFlow

    host = QtWidgets.QWidget()
    flow = ControlsFlow(host)
    buttons = []
    for i in range(n):
        b = QtWidgets.QPushButton(f"b{i}")
        b.setFixedWidth(width)
        flow.addWidget(b)
        buttons.append(b)
    return host, flow, buttons


def test_controls_wrap_instead_of_widening(app):
    from aerosoltools.gui.qt import QtCore

    host, flow, buttons = _flow_with(app)
    assert flow.minimumSize().width() < 2 * 90  # as wide as one control
    one_line = flow.heightForWidth(2000)
    three_lines = flow.heightForWidth(200)  # two 90-px buttons per line
    assert three_lines > 2 * one_line
    flow.setGeometry(QtCore.QRect(0, 0, 200, three_lines))
    tops = sorted({b.geometry().top() for b in buttons})
    assert len(tops) == 3


def test_a_field_label_stays_with_its_field(app):
    from aerosoltools.gui.qt import QtWidgets
    from aerosoltools.gui.view.flow import ControlsFlow

    host = QtWidgets.QWidget()
    flow = ControlsFlow(host)
    label, combo = QtWidgets.QLabel("Activity:"), QtWidgets.QComboBox()
    note = QtWidgets.QLabel("no colon")
    flow.addWidget(label)
    flow.addWidget(combo)
    flow.addWidget(note)
    assert flow.count() == 2  # "Activity:" + combo in one box, then the note
    assert label.parentWidget() is combo.parentWidget() is not host
    assert note.parentWidget() is host


def test_stretch_pushes_the_rest_to_the_right(app):
    from aerosoltools.gui.qt import QtCore, QtWidgets
    from aerosoltools.gui.view.flow import ControlsFlow

    host = QtWidgets.QWidget()
    flow = ControlsFlow(host)
    left, right = QtWidgets.QPushButton("left"), QtWidgets.QPushButton("Save")
    for b in (left, right):
        b.setFixedWidth(80)
    flow.addWidget(left)
    flow.addStretch(1)
    flow.addWidget(right)
    flow.setGeometry(QtCore.QRect(0, 0, 600, 40))
    assert left.geometry().left() == 0
    assert right.geometry().right() == 599


def test_no_pane_forces_the_window_wider(app):
    """Only the shown pane sizes the tab area, and a controls row is only as
    wide as its widest control (pixel widths depend on the platform's fonts,
    so the rule is tested rather than a width)."""
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs._base import _PlotTab

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    stack = win.tabs.stack
    for k in range(stack.count()):
        stack.setCurrentIndex(k)
        pane = stack.widget(k)
        assert stack.minimumSizeHint() == pane.minimumSizeHint()
        if isinstance(pane, _PlotTab):
            row = pane.controls
            widest = max(
                row.itemAt(i).minimumSize().width() for i in range(row.count())
            )
            assert row.minimumSize().width() == widest, type(pane).__name__


def test_window_opens_fitted_to_the_screen(app):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.qt import QtWidgets

    free = QtWidgets.QApplication.primaryScreen().availableGeometry()
    win = MainWindow()
    assert win.width() == int(free.width() * MainWindow.SCREEN_SHARE)
    assert win.height() == int(free.height() * MainWindow.SCREEN_SHARE)
    assert free.contains(win.frameGeometry().center())


def test_window_size_is_remembered(app, tmp_path):
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.qt import QtCore

    settings = QtCore.QSettings(str(tmp_path / "gui.ini"), QtCore.QSettings.IniFormat)
    first = MainWindow()
    assert not first.restore_window_state(settings)  # nothing saved yet
    first.resize(640, 480)
    first.save_window_state(settings)
    settings.sync()
    again = MainWindow()
    assert again.restore_window_state(settings)
    assert (again.width(), again.height()) == (640, 480)


def test_dataset_buttons_sit_two_by_two(app):
    from aerosoltools.gui.app.main_window import MainWindow

    side = MainWindow().sidebar
    side.show()
    side.adjustSize()
    rename, remove = side.rename_btn.geometry(), side.remove_btn.geometry()
    reload_, colour = side.reload_btn.geometry(), side.color_btn.geometry()
    assert rename.top() == remove.top() and reload_.top() == colour.top()
    assert reload_.top() > rename.top()
