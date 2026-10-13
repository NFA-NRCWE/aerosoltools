"""GUI: combining activities, and pinning their colours (GitHub #37)."""

from __future__ import annotations

import os
import tempfile

import matplotlib.colors as mcolors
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
    win.load_file(os.path.join(_DATA, "Sample_OPS.csv"), instrument="OPS")
    obj = win.project.datasets[0].obj
    t0, t1 = obj.time.min(), obj.time.max()
    q = (t1 - t0) / 4
    win.project.add_activity("Sanding", t0 + q, t0 + 2 * q)
    win.project.add_activity("Extraction off", t0 + 1.5 * q, t0 + 3 * q)
    return win


def test_union_merges_overlapping_periods(win):
    proj = win.project
    periods = proj.combine_activities(["Sanding", "Extraction off"], "Both", "union")

    assert len(periods) == 1  # the two overlap, so they merge into one span
    assert periods[0][0] == min(p[0] for p in proj.activities["Sanding"])
    assert periods[0][1] == max(p[1] for p in proj.activities["Extraction off"])
    # The originals are kept -- deleting them is the user's call.
    assert {"Sanding", "Extraction off"} <= set(proj.user_activities())
    # ... and the combined task is projected onto the dataset like any other.
    assert "Both" in proj.datasets[0].obj.activities


def test_intersection_keeps_only_the_overlap(win):
    proj = win.project
    periods = proj.combine_activities(
        ["Sanding", "Extraction off"], "Both", "intersection"
    )
    assert len(periods) == 1
    assert periods[0][0] == proj.activities["Extraction off"][0][0]
    assert periods[0][1] == proj.activities["Sanding"][0][1]


def test_non_overlapping_intersection_is_empty_not_an_error(win):
    proj = win.project
    obj = proj.datasets[0].obj
    t0, t1 = obj.time.min(), obj.time.max()
    proj.add_activity("Late", t1 - (t1 - t0) / 10, t1)

    assert proj.combine_activities(["Sanding", "Late"], "Never", "intersection") == []
    assert "Never" in proj.user_activities()  # created, so it can be seen and deleted


def test_the_dialog_can_delete_the_sources(win):
    from aerosoltools.gui.qt import QtCore
    from aerosoltools.gui.tabs.timeseries import CombineActivitiesDialog

    proj = win.project
    dlg = CombineActivitiesDialog(None, proj.user_activities())
    assert not dlg.delete_sources.isChecked()  # kept, unless asked

    for row in range(dlg.list.count()):
        dlg.list.item(row).setCheckState(QtCore.Qt.Checked)
    assert set(dlg.selected()) == {"Sanding", "Extraction off"}

    proj.combine_activities(dlg.selected(), "Both", "union")
    for name in dlg.selected():
        proj.delete_activity(name)

    assert proj.user_activities() == ["Both"]
    assert "Sanding" not in proj.datasets[0].obj.activities


def test_combine_rejects_bad_input(win):
    proj = win.project
    with pytest.raises(ValueError):
        proj.combine_activities(["Sanding"], "X", "union")  # needs two
    with pytest.raises(ValueError):
        proj.combine_activities(["Sanding", "Extraction off"], "Sanding", "union")
    with pytest.raises(ValueError):
        proj.combine_activities(["Sanding", "Extraction off"], "X", "nonsense")


def test_pinned_colour_is_used_renamed_deleted_and_saved(win):
    from aerosoltools.gui.state import projectio
    from aerosoltools.gui.tabs.timeseries import TimeSeriesTab

    proj = win.project
    proj.set_activity_color("Sanding", "#ff0000")

    tab = win.findChildren(TimeSeriesTab)[0]
    tab.refresh()
    drawn = [mcolors.to_hex(p.get_facecolor()[:3]) for p in tab.ax.patches]
    assert "#ff0000" in drawn

    folder = os.path.join(tempfile.mkdtemp(), "proj")
    projectio.save_project(proj, folder)
    restored, _theme = projectio.load_project(folder)
    assert restored.activity_colors == {"Sanding": "#ff0000"}

    restored.rename_activity("Sanding", "Grinding")
    assert restored.activity_colors == {"Grinding": "#ff0000"}
    restored.delete_activity("Grinding")
    assert restored.activity_colors == {}
