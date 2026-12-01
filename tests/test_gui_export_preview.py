"""Save-plot preview and adjustment (GitHub #46)."""

from __future__ import annotations

import os

import numpy as np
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
def live_fig(app):
    """A two-panel, shared-x time-series figure with a legend, like the tabs."""
    from aerosoltools.gui.qt import Figure

    fig = Figure(figsize=(9.3, 4.1), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    t = pd.date_range("2024-02-15 08:00", periods=60, freq="1min")
    ax1.plot(t, np.linspace(1, 100, 60), label="CPC")
    ax1.plot(t, np.linspace(5, 50, 60), label="OPS")
    ax1.legend(loc="upper left")
    ax1.set_ylabel("Number conc. (cm⁻³)")
    ax2.plot(t, np.linspace(0.1, 3, 60))
    ax2.set_ylabel("Mass (µg/m³)")
    return fig


def _settings(**kw):
    from aerosoltools.gui.tabs._export_preview import ExportSettings

    s = ExportSettings.defaults()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# -- building the export figure (no dialog) ----------------------------------
def test_defaults_match_the_previous_export_sizes(live_fig):
    from aerosoltools.gui.tabs._export_preview import build_export_figure, snapshot
    from aerosoltools.gui.view import theme

    fig = build_export_figure(snapshot(live_fig), _settings())
    rc = theme.export_rc()
    ax = fig.axes[0]
    assert ax.yaxis.label.get_fontsize() == rc["axes.labelsize"]
    assert ax.get_legend().get_texts()[0].get_fontsize() == rc["legend.fontsize"]
    assert tuple(fig.get_size_inches()) == pytest.approx((8.0, 5.0))


def test_the_live_figure_is_never_changed(live_fig):
    from aerosoltools.gui.tabs._export_preview import (
        AxesSettings,
        build_export_figure,
        snapshot,
    )

    before = (tuple(live_fig.get_size_inches()), live_fig.axes[0].get_ylabel())
    s = _settings(width_cm=10, height_cm=10)
    s.axes[0] = AxesSettings(ylabel="changed", yscale="log", legend_visible=False)
    build_export_figure(snapshot(live_fig), s)
    after = (tuple(live_fig.get_size_inches()), live_fig.axes[0].get_ylabel())
    assert after == before
    assert live_fig.axes[0].get_legend().get_visible()


def test_overrides_are_applied(live_fig):
    from aerosoltools.gui.tabs._export_preview import (
        AxesSettings,
        build_export_figure,
        snapshot,
    )

    s = _settings(width_cm=17.0, height_cm=8.5, label_size=11)
    s.axes[0] = AxesSettings(
        title="Campaign A",
        ylabel="N (cm⁻³)",
        yscale="log",
        ylim=(1.0, 1000.0),
        legend_loc="outside right",
    )
    s.axes[1] = AxesSettings(legend_visible=False)  # no legend there: ignored
    fig = build_export_figure(snapshot(live_fig), s)
    ax = fig.axes[0]
    assert tuple(fig.get_size_inches()) == pytest.approx((17 / 2.54, 8.5 / 2.54))
    assert ax.get_title() == "Campaign A"
    assert ax.title.get_fontsize() == s.title_size
    assert ax.get_ylabel() == "N (cm⁻³)"
    assert ax.yaxis.label.get_fontsize() == 11
    assert ax.get_yscale() == "log"
    assert ax.get_ylim() == pytest.approx((1.0, 1000.0))
    assert ax.get_legend().get_bbox_to_anchor() is not None


def test_log_scale_ignores_a_non_positive_range(live_fig):
    from aerosoltools.gui.tabs._export_preview import (
        AxesSettings,
        build_export_figure,
        snapshot,
    )

    s = _settings()
    s.axes[1] = AxesSettings(yscale="log", ylim=(-1.0, 5.0))
    ax = build_export_figure(snapshot(live_fig), s).axes[1]
    assert ax.get_yscale() == "log"
    assert ax.get_ylim()[0] > 0


def test_axes_are_described_and_grouped(live_fig):
    from aerosoltools.gui.tabs._export_preview import (
        describe_axes,
        is_date_axis,
        shared_x_groups,
    )

    labels = [label for _, label in describe_axes(live_fig)]
    assert labels[0].startswith("Panel 1") and labels[1].startswith("Panel 2")
    assert shared_x_groups(live_fig)[0] == [0, 1]
    assert is_date_axis(live_fig.axes[0].xaxis)
    assert not is_date_axis(live_fig.axes[0].yaxis)


def test_colour_bar_is_label_only(app):
    from aerosoltools.gui.qt import Figure
    from aerosoltools.gui.tabs._export_preview import axes_kind, describe_axes

    fig = Figure(layout="constrained")
    ax = fig.subplots()
    mesh = ax.pcolormesh(np.random.rand(4, 5))
    fig.colorbar(mesh, ax=ax, label="dN/dlogDp")
    assert axes_kind(fig.axes[1]) == "colorbar"
    assert describe_axes(fig)[1][1] == "Colour bar: dN/dlogDp"


# -- the dialog ------------------------------------------------------------------
def test_dialog_saves_the_adjusted_figure(live_fig, tmp_path, monkeypatch):
    from PIL import Image

    from aerosoltools.gui.qt import QtWidgets
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    out = tmp_path / "plot.png"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(out), "")),
    )
    dlg = ExportPreviewDialog(None, live_fig, default_stem="plot")
    dlg.aspect_combo.setCurrentIndex(0)  # free
    dlg.width_spin.setValue(10.0)
    dlg.height_spin.setValue(5.0)
    dlg.ylabel_edit.setText("Edited")
    dlg.ylabel_edit.editingFinished.emit()
    dlg._render()  # what the timer would do
    assert dlg.preview.pixmap() is not None
    dlg._save()
    assert dlg.saved_path == str(out)
    w, h = Image.open(out).size
    assert (w, h) == pytest.approx((10 / 2.54 * 300, 5 / 2.54 * 300), abs=2)
    assert live_fig.axes[0].get_ylabel() == "Number conc. (cm⁻³)"
    assert dlg.settings.size_cm == (10.0, 5.0)


def test_default_size_is_the_on_screen_size(live_fig):
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    dlg = ExportPreviewDialog(None, live_fig, default_stem="plot")
    assert dlg.width_spin.value() == pytest.approx(9.3 * 2.54, abs=0.05)
    assert dlg.height_spin.value() == pytest.approx(4.1 * 2.54, abs=0.05)


def test_only_the_size_is_remembered(live_fig):
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    dlg = ExportPreviewDialog(
        None, live_fig, default_stem="plot", remembered_size=(12.0, 9.0)
    )
    assert (dlg.width_spin.value(), dlg.height_spin.value()) == (12.0, 9.0)
    assert dlg.ylabel_edit.text() == "Number conc. (cm⁻³)"  # from the live plot
    assert dlg.settings.axes == {}
    dlg._reset_all()  # reset goes back to the on-screen size
    assert dlg.width_spin.value() == pytest.approx(9.3 * 2.54, abs=0.05)


def test_line_width_is_per_axes_and_keeps_the_ratio(live_fig):
    from aerosoltools.gui.tabs._export_preview import (
        AxesSettings,
        build_export_figure,
        snapshot,
    )

    live_fig.axes[0].get_lines()[1].set_linewidth(6.0)  # an emphasised line
    snap = snapshot(live_fig)

    def widths(fig, i):
        return [ln.get_linewidth() for ln in fig.axes[i].get_lines()]

    std = build_export_figure(snap, _settings())
    s = _settings()
    s.axes[0] = AxesSettings(line_scale=0.5)
    thin = build_export_figure(snap, s)
    assert widths(thin, 0) == pytest.approx([w * 0.5 for w in widths(std, 0)])
    assert widths(thin, 1) == pytest.approx(widths(std, 1))  # other panel kept
    assert widths(std, 0)[1] > widths(std, 0)[0]
    leg_std = [ln.get_linewidth() for ln in std.axes[0].get_legend().get_lines()]
    leg = [ln.get_linewidth() for ln in thin.axes[0].get_legend().get_lines()]
    assert leg == pytest.approx([w * 0.5 for w in leg_std])


def test_legend_key_follows_its_line_on_a_twin_axis(app):
    """Overlay-style: one legend on the left axes lists a right-axis line."""
    from matplotlib.lines import Line2D

    from aerosoltools.gui.qt import Figure
    from aerosoltools.gui.tabs._export_preview import (
        AxesSettings,
        build_export_figure,
        describe_axes,
        snapshot,
    )

    fig = Figure(layout="constrained")
    ax = fig.subplots()
    right = ax.twinx()
    right2 = ax.twinx()
    ax.plot([0, 1], [0, 1], color="C0", ls="-")
    right.plot([0, 1], [1, 0], color="C1", ls="--")
    handles = [
        Line2D([], [], color="C0", ls="-", lw=1.4),
        Line2D([], [], color="C1", ls="--", lw=1.4),
    ]
    ax.legend(handles, ["left", "right"])
    labels = [label for _, label in describe_axes(fig)]
    assert labels[1].startswith("Panel 1, right axis")
    assert labels[2].startswith("Panel 1, 2nd right axis")
    assert right2 in fig.axes

    snap = snapshot(fig)
    std = build_export_figure(snap, _settings()).axes[0].get_legend().get_lines()
    s = _settings()
    s.axes[1] = AxesSettings(line_scale=2.0)  # only the right axis
    out = build_export_figure(snap, s)
    keys = out.axes[0].get_legend().get_lines()
    assert keys[0].get_linewidth() == pytest.approx(std[0].get_linewidth())
    assert keys[1].get_linewidth() == pytest.approx(2 * std[1].get_linewidth())


def test_dark_style_and_transparent_background(live_fig):
    import io

    from PIL import Image

    from aerosoltools.gui.tabs._export_preview import (
        build_export_figure,
        render_png,
        snapshot,
    )
    from aerosoltools.gui.view import theme

    snap = snapshot(live_fig)
    dark = build_export_figure(snap, _settings(style="dark"))
    rc = theme.export_rc("dark")
    assert mcolors_equal(dark.get_facecolor(), rc["figure.facecolor"])
    assert mcolors_equal(dark.axes[0].yaxis.label.get_color(), rc["text.color"])
    light = build_export_figure(snap, _settings())
    assert mcolors_equal(light.get_facecolor(), "white")

    corner = Image.open(io.BytesIO(render_png(light, 50, transparent=True)))
    assert corner.convert("RGBA").getpixel((0, 0))[3] == 0
    opaque = Image.open(io.BytesIO(render_png(light, 50)))
    assert opaque.convert("RGBA").getpixel((0, 0))[3] == 255


def mcolors_equal(a, b) -> bool:
    import matplotlib.colors as mcolors

    return mcolors.to_hex(a) == mcolors.to_hex(b)


def test_dialog_line_width_follows_the_chosen_axes(live_fig):
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    dlg = ExportPreviewDialog(None, live_fig, default_stem="plot")
    dlg.axes_combo.setCurrentIndex(1)
    dlg.line_spin.setValue(200)
    assert dlg.settings.axes[1].line_scale == pytest.approx(2.0)
    assert dlg.settings.axes.get(0) is None or dlg.settings.axes[0].line_scale is None
    dlg.axes_combo.setCurrentIndex(0)
    assert dlg.line_spin.value() == 100
    dlg._line_all()
    assert dlg.settings.axes[0].line_scale is None  # 100 % = standard
    dlg.axes_combo.setCurrentIndex(1)
    dlg.line_spin.setValue(150)
    dlg._line_all()
    assert [dlg.settings.axes[i].line_scale for i in (0, 1)] == [1.5, 1.5]
    dlg.style_combo.setCurrentIndex(1)
    dlg.transparent_check.setChecked(True)
    assert (dlg.settings.style, dlg.settings.transparent) == ("dark", True)
    dlg._reset_all()
    assert (dlg.settings.style, dlg.settings.transparent) == ("light", False)
    assert dlg.settings.axes == {}


def test_copy_puts_the_export_on_the_clipboard(live_fig):
    from aerosoltools.gui.qt import QtWidgets
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    dlg = ExportPreviewDialog(
        None, live_fig, default_stem="plot", remembered_size=(10.0, 5.0)
    )
    dlg._copy()
    image = QtWidgets.QApplication.clipboard().image()
    assert (image.width(), image.height()) == pytest.approx(
        (10 / 2.54 * 300, 5 / 2.54 * 300), abs=2
    )


def test_x_range_reaches_every_panel_of_a_shared_stack(live_fig):
    import matplotlib.dates as mdates

    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    dlg = ExportPreviewDialog(None, live_fig, default_stem="plot")
    lo = mdates.date2num(pd.Timestamp("2024-02-15 08:10"))
    hi = mdates.date2num(pd.Timestamp("2024-02-15 08:20"))
    dlg.xlim.set_values(lo, hi)
    dlg._limits_changed("x")
    assert dlg.settings.axes[0].xlim == pytest.approx((lo, hi))
    assert dlg.settings.axes[1].xlim == pytest.approx((lo, hi))


def test_every_plot_tab_opens_the_preview(app, monkeypatch):
    """Smoke: each tab's live figure snapshots and renders in the dialog."""
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.tabs._base import _PlotTab
    from aerosoltools.gui.tabs._export_preview import ExportPreviewDialog

    win = MainWindow()
    win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    stack = win.tabs.stack
    for k in range(stack.count()):
        tab = stack.widget(k)
        if not isinstance(tab, _PlotTab):
            continue
        tab.refresh()
        dlg = ExportPreviewDialog(None, tab.figure, default_stem="x")
        dlg._render()
        assert dlg.save_btn.isEnabled(), type(tab).__name__
