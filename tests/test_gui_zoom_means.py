"""GUI test: PM bands and Deposition legend means follow the zoom (GitHub #42)."""

from __future__ import annotations

import os

import matplotlib.dates as mdates
import pandas as pd
import pytest

_DATA = os.path.join(os.path.dirname(__file__), "data")
W0, W1 = pd.Timestamp("2018-02-02 08:45"), pd.Timestamp("2018-02-02 09:35")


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


def _tab(win, cls_name):
    from aerosoltools.gui.tabs import deposition, pmbands

    cls = {"pm": pmbands.PMBandsTab, "dep": deposition.DepositionTab}[cls_name]
    tab = win.findChildren(cls)[0]
    tab.refresh()
    return tab


def _texts(ax):
    legend = ax.get_legend()
    return [t.get_text() for t in legend.get_texts()], legend.get_title().get_text()


def _zoom(ax):
    ax.set_xlim(mdates.date2num(W0), mdates.date2num(W1))


def test_pm_band_means_follow_the_zoom(win):
    tab = _tab(win, "pm")
    full, title = _texts(tab.ax)
    assert title == ""
    assert all("(mean " in t for t in full)

    _zoom(tab.ax)
    zoomed, title = _texts(tab.ax)
    assert title == "Means for 08:45–09:35"
    assert zoomed != full
    # The window's own time-weighted mean, not the full-range one.
    means = tab._legend_means
    expected = means.label(0, W0, W1)
    assert zoomed[0] == expected

    tab.ax.set_xlim(*tab.ax.dataLim.intervalx)  # back to everything
    assert _texts(tab.ax) == (full, "")


def test_cumulative_labels_carry_their_means(win):
    tab = _tab(win, "pm")
    tab.cumulative.setChecked(True)
    labels, _ = _texts(tab.ax)
    assert [t.split(" (")[0] for t in labels] == ["PM0.5", "PM2.5", "PM10"]
    assert all("(mean " in t for t in labels)


def test_band_order_does_not_change_on_zoom(win):
    tab = _tab(win, "pm")
    order = [t.split(" (")[0] for t in _texts(tab.ax)[0]]
    _zoom(tab.ax)
    assert [t.split(" (")[0] for t in _texts(tab.ax)[0]] == order


def test_deposition_ambient_gets_a_mean_and_follows_the_zoom(win):
    tab = _tab(win, "dep")
    tab.ambient.setChecked(True)
    full, _ = _texts(tab.ax)
    assert full[-1].startswith("Ambient (dN) (mean ")

    _zoom(tab.ax)
    zoomed, title = _texts(tab.ax)
    assert title == "Means for 08:45–09:35"
    assert zoomed[-1] != full[-1]


def test_legend_lists_the_smallest_band_first_in_both_modes(win):
    tab = _tab(win, "pm")
    differential = [t.split(" (")[0] for t in _texts(tab.ax)[0]]
    assert differential == ["PM0.5", "PM0.5–PM2.5", "PM2.5–PM10"]  # not "0–PM0.5"

    tab.cumulative.setChecked(True)
    cumulative = [t.split(" (")[0] for t in _texts(tab.ax)[0]]
    assert cumulative == ["PM0.5", "PM2.5", "PM10"]


def test_reordered_legend_still_follows_the_zoom(win):
    tab = _tab(win, "pm")
    _zoom(tab.ax)
    texts, _title = _texts(tab.ax)
    means = tab._legend_means
    assert texts == [means.label(i, W0, W1) for i in range(len(texts))]


@pytest.mark.parametrize("cls_name", ["pm", "dep"])
def test_show_activities_shades_and_keeps_the_means(win, cls_name):
    win.project.add_activity("Sanding", W0, W1)
    tab = _tab(win, cls_name)
    labels, _ = _texts(tab.ax)
    assert labels[-1] == "Sanding"  # listed after the curves
    assert all("(mean " in t for t in labels[:-1])

    _zoom(tab.ax)
    zoomed, title = _texts(tab.ax)
    assert title == "Means for 08:45–09:35"
    assert zoomed[0] == tab._legend_means.label(0, W0, W1)
    assert zoomed[-1] == "Sanding"

    tab.show_acts.setChecked(False)
    labels, _ = _texts(tab.ax)
    assert "Sanding" not in labels
    assert not tab.ax.patches


@pytest.mark.parametrize("cls_name", ["pm", "dep"])
def test_activities_are_drawn_behind_the_data(win, cls_name):
    win.project.add_activity("Sanding", W0, W1)
    tab = _tab(win, cls_name)
    spans = [p.get_zorder() for p in tab.ax.patches]
    data = [a.get_zorder() for a in (*tab.ax.collections, *tab.ax.lines)]
    assert spans and data
    assert max(spans) < min(data)
