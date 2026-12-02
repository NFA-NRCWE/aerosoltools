"""Decay / source-strength fitting tab.

Fits a single-zone emission + decay peak model (see
:mod:`aerosoltools._core.decay`) to windows of a chosen metric on the active
dataset. **Several** decays can be fitted on one plot: each marked window is a
persistent fit (saved with the project), shown as a shaded region plus its fit
curve. The background P₀ (the level the decay relaxes to) and the start level
(where the window opened, which may be higher if an earlier event was still
decaying) are separate, and both are fitted; the values typed or dragged in the
Adjust row seed the fit rather than pinning it.

In **Adjust** mode a fit is selected by clicking inside its region — its
draggable handles appear and its parameters load into the fields above the plot
— and deselected by clicking outside it (or pressing Esc); with Adjust off the
mouse zooms/pans the plot. A results table below the canvas lists every fit's
parameters (and, optionally, a per-size-bin breakdown) and can be exported.
"""

from __future__ import annotations

import contextlib
import io
import traceback

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.widgets import SpanSelector

from ..._core import decay as _decay
from ..._core._sampling import time_weighted_mean
from ..logic import helpers
from ..qt import QtCore, QtWidgets
from ..view.flow import ControlsFlow
from ..view.numbers import parse_number
from . import _autoscale
from ._base import _copy_button, _copy_table, _export_table, _PlotTab

#: Fraction metrics that need a cut-off diameter alongside the kind.
_FRACTION_KINDS = ("PM", "PN", "PS", "PV")

#: Internal metric key -> canonical label shown to the user (so the picker never
#: exposes raw "PNC"/"MASS" tokens). Keys not listed here (instrument channel
#: names like "Cl₂"/"LDSA") are shown verbatim.
_KIND_LABELS = {
    "PNC": "Number concentration",
    "MASS": "Mass concentration",
    "PM": "PM (mass fraction)",
    "PN": "PN (number fraction)",
    "PS": "PS (surface fraction)",
    "PV": "PV (volume fraction)",
}

#: Model label shown in the selector -> value passed to ``fit_decay``.
_MODEL_CHOICES = [
    ("Auto (best fit)", "auto"),
    ("Zeroth order (constant removal)", "zeroth_order"),
    ("First order (air exchange + wall loss)", "first_order"),
    ("Second order (coagulation)", "second_order"),
    ("Combined (first + second order)", "combined"),
]

#: Map digits and a sign to Unicode superscripts for exponent rendering.
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")

#: Colours for the draggable emission-start / source-off markers.
_T0_COLOR = "#2e8b57"
_PEAK_COLOR = "#d1495b"
#: Colour of the draggable background (P0) line.
_BG_COLOR = "#7f7f7f"
#: The three ways a fit's numbers can have been arrived at. Every one of them
#: produces a full result -- parameters, R2, source strength -- for the curve
#: currently drawn, recomputed on every change, so no displayed value is ever
#: stale. The label only says *how* the curve was arrived at:
#:
#: * ``auto``   -- the algorithm estimated its own starting values and optimised.
#: * ``guided`` -- the algorithm optimised, starting from values you set.
#: * ``manual`` -- your values, used as-is; nothing was optimised.
_FIT_MODES = {
    "auto": "auto fit",
    "guided": "fit from your guess",
    "manual": "your values (not fitted)",
}

#: Columns a per-bin *sum* row leaves empty: every loss-kinetics quantity. The
#: sum of exponentials with different rate constants is not itself an
#: exponential, so none of them describes the summed curve.
_SUM_ROW_BLANK = ("rate", "loss", "half", "zeroth", "second", "wall")

#: Appended to the Mode cell when the fit wanted a negative initial excess and
#: was pinned at zero (see ``DecayResult.start_at_bound``).
_START_AT_BOUND_NOTE = "start at bound"


def _with_bound_note(mode: str, res) -> str:
    """Mark a fit that was pinned at the initial-excess bound."""
    if res and res.get("start_at_bound"):
        return f"{mode} — {_START_AT_BOUND_NOTE}"
    return mode


def _r2(measured, modelled) -> float:
    """Coefficient of determination, NaN-safe and empty-safe."""
    measured = np.asarray(measured, dtype=float)
    modelled = np.asarray(modelled, dtype=float)
    ok = np.isfinite(measured) & np.isfinite(modelled)
    if ok.sum() < 2:
        return float("nan")
    resid = measured[ok] - modelled[ok]
    total = measured[ok] - np.nanmean(measured[ok])
    denom = float(np.sum(total**2))
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum(resid**2) / denom)


def _sum_optional(results: list, key: str):
    """Sum a field that some models leave as None; None when none have it."""
    vals = [r.get(key) for r in results if r.get(key) is not None]
    return float(sum(vals)) if vals else None


#: Colour of the draggable region-edge lines.
_REGION_EDGE_COLOR = "#5b8def"
#: Shortest fit region a dragged edge may produce.
_MIN_REGION = pd.Timedelta(seconds=10)

#: Colour of the draggable start-level line (where the window opened).
_START_COLOR = "#8c6bb1"
#: Minimum length of the draggable start-level segment, as a fraction of the
#: fit region, so it stays grabbable when the emission starts almost at once.
_START_SEGMENT_MIN_FRACTION = 0.25
#: Curve colour for a manual guess preview (vs the optimised fit).
_GUESS_COLOR = "#e08214"
#: Fill colour of a fit's marked region (selected brighter than the rest).
_REGION_COLOR = "#4c72b0"

#: Factor a single scroll notch multiplies/divides the decay rate by.
_SCROLL_RATE_STEP = 1.15

#: Per-bin fits below this R² are flagged as too poor and excluded.
_MIN_BIN_R2 = 0.5


def _fmt(value, sig: int = 4) -> str:
    """Format a number, rendering scientific notation as ``m×10ⁿ``."""
    if value is None or not np.isfinite(value):
        return "n/a"
    text = f"{value:.{sig}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        power = str(int(exponent))
        return f"{mantissa}×10{power.translate(_SUPERSCRIPT)}"
    return text


def _fmt_pm(value, err, conv: float = 1.0) -> str:
    """Format ``value`` with an optional ``± err`` (both scaled by ``conv``)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    text = _fmt(value * conv)
    if err is not None and np.isfinite(err) and err > 0:
        text += f" ± {_fmt(err * conv, 2)}"
    return text


def _fmt_time(ts, fmt: str = "%H:%M:%S") -> str:
    """Render a timestamp as ``HH:MM:SS`` (the compact form of the fields)."""
    if ts is None:
        return ""
    try:
        return pd.Timestamp(ts).strftime(fmt)
    except (ValueError, TypeError):
        return ""


def _fmt_datetime(ts) -> str:
    """Render a timestamp with its date, for the results table and its export.

    A table row must say *which* day an emission started: regions on different
    days are otherwise indistinguishable (GitHub #44).
    """
    return _fmt_time(ts, "%Y-%m-%d %H:%M:%S")


class DecayTab(_PlotTab):
    """Fit one or more emission + decay peaks; report source strength/loss rates."""

    export_tag = "decay"

    def __init__(self, main):
        """Build the metric/model/parameter controls, plot and results table."""
        super().__init__(main, nrows=1)

        self.controls.addWidget(QtWidgets.QLabel("Metric:"))
        self.metric_kind = QtWidgets.QComboBox()
        self.metric_kind.currentTextChanged.connect(self._on_metric_kind_change)
        self.controls.addWidget(self.metric_kind)
        self.metric_cut = QtWidgets.QComboBox()
        self.metric_cut.setEditable(True)
        self.metric_cut.setFixedWidth(64)
        self.metric_cut.currentIndexChanged.connect(self._on_metric_cut_change)
        self.metric_cut.lineEdit().editingFinished.connect(self._on_metric_cut_change)
        self.controls.addWidget(self.metric_cut)
        self.metric_cut_label = QtWidgets.QLabel("µm")
        self.controls.addWidget(self.metric_cut_label)

        self.controls.addWidget(QtWidgets.QLabel("Model:"))
        self.model = QtWidgets.QComboBox()
        for label, value in _MODEL_CHOICES:
            self.model.addItem(label, value)
        self.model.setToolTip(
            "Loss model to fit:\n"
            "• Zeroth order — constant removal (losses independent of conc.).\n"
            "• First order — losses ∝ concentration (air exchange + deposition).\n"
            "• Second order — losses ∝ concentration² (coagulation).\n"
            "• Combined — first + second order together.\n"
            "• Auto — fit all and pick the best (favouring the simpler)."
        )
        self.model.currentIndexChanged.connect(self._recompute_selected)
        self.controls.addWidget(self.model)

        self.controls.addWidget(QtWidgets.QLabel("Volume (m³):"))
        self.volume = QtWidgets.QLineEdit()
        self.volume.setPlaceholderText("optional")
        self.volume.setFixedWidth(60)
        self.volume.setToolTip(
            "Chamber/room volume in m³. Converts the fitted emission rate into a "
            "source strength (emission rate × volume) and a total emitted amount."
        )
        self.volume.editingFinished.connect(self._recompute_all_and_draw)
        self.controls.addWidget(self.volume)

        self.controls.addWidget(QtWidgets.QLabel("ACH (1/h):"))
        self.ach = QtWidgets.QLineEdit()
        self.ach.setPlaceholderText("optional")
        self.ach.setFixedWidth(52)
        self.ach.setToolTip(
            "An independently known air exchange rate (1/h). When given, the "
            "wall-loss/deposition rate is estimated as the fitted first-order "
            "loss minus this value."
        )
        self.ach.editingFinished.connect(self._recompute_all_and_draw)
        self.controls.addWidget(self.ach)

        self.log_y = QtWidgets.QCheckBox("Log Y")
        self.log_y.setToolTip("Log-scale the concentration (y) axis.")
        self.log_y.stateChanged.connect(self._on_logy)
        self.controls.addWidget(self.log_y)

        self.per_bin = QtWidgets.QCheckBox("Per size bin")
        self.per_bin.setToolTip(
            "Also fit each size bin separately over every marked region (same "
            "window and timing), adding a row per bin to the table. Bins with "
            "R² < 0.5 are flagged as poorly fit and excluded."
        )
        self.per_bin.stateChanged.connect(self._on_per_bin_toggled)
        self.controls.addWidget(self.per_bin)

        self.bin_pick = QtWidgets.QComboBox()
        self.bin_pick.setMinimumWidth(110)
        self.bin_pick.setToolTip(
            "Which fit the handles and fields adjust. 'Total' is the "
            "total-concentration fit; pick a size bin to inspect and adjust that "
            "bin's own fit, with its trace shown instead of the total. A bin you "
            "adjust keeps your values when the others are re-fitted."
        )
        self.bin_pick.setEnabled(False)
        self.bin_pick.currentIndexChanged.connect(self._on_bin_pick)
        self.controls.addWidget(self.bin_pick)

        # Mark-new: arm a one-shot drag that creates a new fitting region.
        self.mark_btn = QtWidgets.QPushButton("Mark new fitting area")
        self.mark_btn.setObjectName("toggle")
        self.mark_btn.setCheckable(True)
        self.mark_btn.setToolTip(
            "Toggle on, then drag across the plot to add a new decay fit over "
            "that window. It becomes the selected fit."
        )
        self.mark_btn.toggled.connect(self._toggle_mark)
        self.controls.addWidget(self.mark_btn)

        # Adjust: while on, clicks/handles/wheel edit the selected fit and the
        # view is locked; while off, the mouse zooms/pans the plot.
        self.adjust_btn = QtWidgets.QPushButton("Adjust")
        self.adjust_btn.setObjectName("toggle")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setToolTip(
            "Toggle on to edit fits: click inside a region to select it (its "
            "handles appear and its parameters load), drag the handles or scroll "
            "to change the decay rate, click outside (or press Esc) to deselect. "
            "Toggle off to zoom/pan the plot."
        )
        self.adjust_btn.toggled.connect(self._toggle_adjust)
        self.controls.addWidget(self.adjust_btn)

        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        # Second controls row: selected-fit actions + guess parameters.
        self._layout.insertLayout(1, self._build_guess_row())

        self.ax = self.figure.add_subplot(111)

        self.result_label = QtWidgets.QLabel(
            "Click 'Mark new fitting area', then drag on the plot to select a "
            "window spanning the rise, peak and decay. Turn on 'Adjust' to shape "
            "a fit (click inside its region to select it); turn it off to "
            "zoom/pan. Scroll to zoom, right-drag to pan."
        )
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        # Put the plot (toolbar + canvas + status) above the results table in a
        # draggable vertical splitter, so the user can trade figure height for
        # table height (e.g. a short, wide figure with a tall table).
        self._layout.removeWidget(self.toolbar)
        self._layout.removeWidget(self.canvas)
        plot_area = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(plot_area)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(self.toolbar)
        pv.addWidget(self.canvas, stretch=1)
        pv.addWidget(self.result_label)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        splitter.addWidget(plot_area)
        splitter.addWidget(self._build_table_panel())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([460, 180])
        self._layout.addWidget(splitter, stretch=1)

        # -- fit state --------------------------------------------------------
        self._cols_obj = None
        self._sel = None  # index of the selected fit in the dataset's decay_fits
        self._results: list = []  # cached result dict (or None) per fit
        self._bin_results: list = []  # per-fit list of (bin_mid, result, excluded)
        # Drawn-handle artists for the selected fit + drag bookkeeping.
        self._t0_line = self._peak_line = self._bg_line = self._peak_marker = None
        self._start_line = None
        self._rstart_line = self._rend_line = None
        self._region_patches: list = []
        # "t0" | "peak" | "bg" | "start" | "peakval" while dragging
        self._dragging = None

        # ``interactive=False``: the drag rectangle is transient (it vanishes on
        # release). Each fit's region is drawn by us as an ``axvspan`` instead, so
        # an interactive/persistent selection would otherwise linger over the
        # last-marked window and survive deleting that fit.
        self.span = SpanSelector(
            self.ax,
            self._on_span,
            "horizontal",
            useblit=True,
            interactive=False,
            props=dict(alpha=0.12, facecolor=_REGION_COLOR),
            button=1,
        )
        self.span.set_active(False)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.canvas.setFocusPolicy(QtCore.Qt.ClickFocus)

    def _build_guess_row(self) -> ControlsFlow:
        """Build the selected-fit actions, guess parameters and timing fields."""
        row = ControlsFlow()  # wraps onto more lines in a narrow window
        self.fit_btn = QtWidgets.QPushButton("Fit")
        self.fit_btn.setObjectName("primary")
        self.fit_btn.setToolTip(
            "Optimise the selected fit. With nothing set by hand the algorithm "
            "picks its own starting values; otherwise it starts from yours. The "
            "background, start level and peak you set are starting guesses, not "
            "fixed values \u2014 the fit refines them. Only the emission start "
            "and source-off times are taken as given, and the background when "
            "'Lock' is ticked.\n\n"
            "You do not have to press it: values you set by hand are used as-is, "
            "and the table's parameters and R\u00b2 are recomputed for whatever "
            "curve is currently drawn. The Mode column says which of the three "
            "you are looking at."
        )
        self.fit_btn.clicked.connect(self._on_fit)
        row.addWidget(self.fit_btn)

        self.reset_btn = QtWidgets.QPushButton("Reset guess")
        self.reset_btn.setToolTip(
            "Clear the selected fit's manual values and re-fit automatically."
        )
        self.reset_btn.clicked.connect(self._on_reset)
        row.addWidget(self.reset_btn)

        self.del_btn = QtWidgets.QPushButton("Delete fit")
        self.del_btn.setToolTip("Remove the selected fit and its region.")
        self.del_btn.clicked.connect(self._on_delete)
        row.addWidget(self.del_btn)

        row.addSpacing(10)
        row.addWidget(QtWidgets.QLabel("Start:"))
        self.start_edit = QtWidgets.QLineEdit()
        self.start_edit.setFixedWidth(80)
        self.start_edit.setToolTip(
            "The concentration when the source came on. This is a separate level "
            "from P\u2080: if an earlier event was still decaying, the window "
            "opens ABOVE the true background. Leave blank to take it from the "
            "pre-emission baseline.\n\n"
            "Drag the coloured segment over the start of the region to set it on "
            "the plot."
        )
        self.start_edit.editingFinished.connect(self._apply_guess_fields)
        row.addWidget(self.start_edit)

        row.addWidget(QtWidgets.QLabel("P₀:"))
        self.bg_edit = QtWidgets.QLineEdit()
        self.bg_edit.setFixedWidth(70)
        self.bg_edit.setPlaceholderText("auto")
        self.bg_edit.setToolTip(
            "Background concentration P₀ — the level the decay relaxes to. A "
            "value you type or drag is a starting guess the fit refines; tick "
            "'Lock' to hold it instead."
        )
        self.bg_edit.editingFinished.connect(self._apply_guess_fields)
        row.addWidget(self.bg_edit)

        self.bg_lock = QtWidgets.QCheckBox("Lock")
        self.bg_lock.setToolTip(
            "Hold P₀ fixed while everything else is fitted — for a peak in a "
            "busy stretch whose tail never reaches the true background.\n"
            "• at this value: locks the value shown (typed or dragged) for the "
            "fit being adjusted (the total, or the picked size bin).\n"
            "• from activity: the total and every size bin take their own "
            "time-weighted mean over that activity, e.g. a quiet period marked "
            "'Background' on the Time series tab. The background should be "
            "the same then as during the event."
        )
        self.bg_lock.toggled.connect(self._on_lock_changed)
        row.addWidget(self.bg_lock)
        self.bg_source = QtWidgets.QComboBox()
        self.bg_source.setMinimumWidth(130)
        self.bg_source.setToolTip(self.bg_lock.toolTip())
        self.bg_source.currentIndexChanged.connect(self._on_lock_source_changed)
        row.addWidget(self.bg_source)

        row.addWidget(QtWidgets.QLabel("Peak:"))
        self.peak_edit = QtWidgets.QLineEdit()
        self.peak_edit.setFixedWidth(80)
        self.peak_edit.setPlaceholderText("auto")
        self.peak_edit.setToolTip(
            "Peak concentration at source-off — a starting guess the fit refines."
        )
        self.peak_edit.editingFinished.connect(self._apply_guess_fields)
        row.addWidget(self.peak_edit)

        row.addWidget(QtWidgets.QLabel("Rate (1/h):"))
        self.rate_edit = QtWidgets.QLineEdit()
        self.rate_edit.setFixedWidth(68)
        self.rate_edit.setPlaceholderText("auto")
        self.rate_edit.setToolTip(
            "First-order-equivalent loss rate (1/h). Scroll over the plot in "
            "Adjust mode, or type a value."
        )
        self.rate_edit.editingFinished.connect(self._apply_guess_fields)
        row.addWidget(self.rate_edit)

        row.addWidget(QtWidgets.QLabel("Emission start:"))
        self.t0_edit = QtWidgets.QLineEdit()
        self.t0_edit.setFixedWidth(84)
        self.t0_edit.setPlaceholderText("HH:MM:SS")
        self.t0_edit.setToolTip(
            "Emission start time (within the window). Type HH:MM:SS or a full "
            "timestamp, or drag the green line. Snaps the dashed marker there."
        )
        self.t0_edit.editingFinished.connect(self._apply_time_fields)
        row.addWidget(self.t0_edit)

        row.addWidget(QtWidgets.QLabel("Source-off:"))
        self.tp_edit = QtWidgets.QLineEdit()
        self.tp_edit.setFixedWidth(84)
        self.tp_edit.setPlaceholderText("HH:MM:SS")
        self.tp_edit.setToolTip(
            "Source-off (peak) time. Type HH:MM:SS or a full timestamp, or drag "
            "the red line."
        )
        self.tp_edit.editingFinished.connect(self._apply_time_fields)
        row.addWidget(self.tp_edit)

        row.addStretch(1)
        return row

    def _build_table_panel(self) -> QtWidgets.QWidget:
        """Build the results table + export button shown below the plot."""
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(QtWidgets.QLabel("Fitted decays:"))
        head.addStretch(1)
        self.export_btn = QtWidgets.QPushButton("Export table…")
        self.export_btn.setToolTip("Export the fitted-parameter table to Excel / CSV.")
        self.export_btn.clicked.connect(self._export_table)
        head.addWidget(self.export_btn)
        self.copy_btn = _copy_button(
            "Copy the fitted-parameter table to paste into Excel."
        )
        self.copy_btn.clicked.connect(self._copy_table)
        head.addWidget(self.copy_btn)
        v.addLayout(head)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        # Only a small floor; the vertical splitter governs the actual height.
        self.table.setMinimumHeight(80)
        v.addWidget(self.table)
        return box

    # -- option syncing ------------------------------------------------------
    def _sync_metric_options(self) -> None:
        """Repopulate the metric drop-down for the active dataset.

        Particle number-concentration datasets keep the PNC (+ size-selective
        Pₓ / MASS for 2-D) kinds, which the cut-off field parameterises. Every
        other dataset — gases (Cl₂/NO₂ ppm), black carbon, LDSA, PM-mass, T/RH —
        instead offers its own named metrics from :meth:`available_metrics`, so
        the decay fit works on whatever quantity the instrument actually
        measured rather than an inapplicable PNC.
        """
        obj = self.obj
        is2d = helpers.is_2d(obj)
        number_primary = obj._has_number_primary()
        if number_primary:
            kinds = ["PNC"]
            if is2d:
                kinds += ["MASS", "PM", "PN", "PS", "PV"]
        else:
            # Named metrics (Cl₂, BC channels, LDSA, PM1/2.5/10, T, RH, …); none
            # of these use a size cut-off.
            kinds = obj._metric_keys() or [str(obj.data.columns[0])]

        current = self.metric_kind.currentData()
        self.metric_kind.blockSignals(True)
        self.metric_kind.clear()
        for key in kinds:
            # Show a canonical label but keep the internal key as item data.
            self.metric_kind.addItem(_KIND_LABELS.get(key, key), userData=key)
        idx = self.metric_kind.findData(current)
        self.metric_kind.setCurrentIndex(idx if idx >= 0 else 0)
        self.metric_kind.blockSignals(False)
        self.metric_cut.blockSignals(True)
        self.metric_cut.clear()
        self.metric_cut.addItems(["0.1", "0.25", "0.5", "1", "2.5", "4", "4.2", "10"])
        self.metric_cut.blockSignals(False)
        # Per-bin decay only applies to size-resolved particle data.
        self.per_bin.setEnabled(is2d and number_primary)
        if not (is2d and number_primary):
            self.per_bin.setChecked(False)
        self._sync_bin_pick()
        self._on_metric_kind_change()

    def _on_metric_kind_change(self, *_args) -> None:
        """Show the cut-off field only for size-selective fractions, then redraw."""
        is_fraction = self.metric_kind.currentData() in _FRACTION_KINDS
        self.metric_cut.setVisible(is_fraction)
        self.metric_cut_label.setVisible(is_fraction)
        # A different metric has its own data range/units: refit every region.
        self._recompute_all()
        self._draw(reset=True)

    def _on_metric_cut_change(self, *_args) -> None:
        """Refit when the fraction cut-off diameter changes."""
        if self.metric_kind.currentData() not in _FRACTION_KINDS:
            return
        self._recompute_all()
        self._draw(reset=True)

    def _on_logy(self, *_args) -> None:
        """Toggle the y-axis log scale, keeping the current fits."""
        self._draw()

    def _build_metric(self) -> str:
        """Assemble the metric string (kind plus cut-off where relevant)."""
        kind = self.metric_kind.currentData()
        if kind is None:  # empty picker (no dataset yet)
            return ""
        if kind in _FRACTION_KINDS:
            return f"{kind}{self.metric_cut.currentText().strip()}"
        return kind

    @staticmethod
    def _to_float(text: str, default=None):
        """Parse a field as a float (decimal point or comma), else ``default``."""
        return parse_number(text, default)

    # -- fit-spec access --------------------------------------------------
    @property
    def _active_ds(self):
        """The active dataset, or None."""
        return self.main.project.active

    def _specs(self) -> list:
        """The active dataset's list of decay-fit specs (empty if none)."""
        ds = self._active_ds
        return ds.decay_fits if ds is not None else []

    def _selected_spec(self):
        """The currently selected fit spec, or None."""
        specs = self._specs()
        if self._sel is not None and 0 <= self._sel < len(specs):
            return specs[self._sel]
        return None

    @staticmethod
    def _fit_mode(spec: dict) -> str:
        """Which of the three modes produced this fit's numbers.

        See :data:`_FIT_MODES`. A fit is "guided" rather than "auto" as soon as
        any manual value is set, even if it was later optimised, because the
        result then depends on where the user pointed the optimiser.
        """
        overrides = spec.get("overrides") or {}
        # Leading-underscore keys are bookkeeping (e.g. a per-bin "_optimized"
        # flag), not values the user set.
        touched = any(
            v is not None for k, v in overrides.items() if not k.startswith("_")
        )
        if not spec.get("optimized", True):
            return "manual"
        return "guided" if touched else "auto"

    @staticmethod
    def _new_overrides() -> dict:
        """Empty override set for a fresh fit spec."""
        return {
            "t0": None,
            "peak_time": None,
            "background": None,
            "start": None,
            "peakval": None,
            "rate": None,
            # Per-bin only: False once the user has set this bin's values by
            # hand, so they are used as given rather than re-optimised.
            "_optimized": True,
            # True when "background" is locked at its value: held fixed while
            # everything else is fitted (GitHub #30).
            "_lock_bg": False,
        }

    # -- which fit the handles act on -------------------------------------
    def _active_bin(self):
        """Header of the size bin being adjusted, or None for the total fit."""
        if not self.per_bin.isChecked() or not self.bin_pick.isEnabled():
            return None
        return self.bin_pick.currentData()

    def _active_overrides(self, spec: dict) -> dict:
        """The override set the handles write into for the current target."""
        header = self._active_bin()
        if header is None:
            return spec["overrides"]
        per_bin = spec.setdefault("bin_overrides", {})
        return per_bin.setdefault(header, self._new_overrides())

    def _set_optimized(self, spec: dict, value: bool) -> None:
        """Mark the *current target* optimised or hand-set.

        Per bin, so adjusting one bin's fit does not freeze every other bin at
        its seed — the rest keep being fitted (GitHub #30).
        """
        header = self._active_bin()
        if header is None:
            spec["optimized"] = value
        else:
            self._active_overrides(spec)["_optimized"] = value

    def _active_result(self, spec: dict):
        """The cached result the handles are drawn from for the current target."""
        header = self._active_bin()
        if header is None:
            return spec.get("_result")
        specs = self._specs()
        if spec not in specs:
            return None
        index = specs.index(spec)
        if index >= len(self._bin_results):
            return None
        headers = list(getattr(self.obj, "_sizebin_headers", []))
        for (mid, res, _excluded), name in zip(self._bin_results[index], headers):
            if name == header:
                return res
        return None

    def _peek_overrides(self, spec: dict) -> dict:
        """The current target's overrides, without creating a bin's entry."""
        header = self._active_bin()
        if header is None:
            return spec.get("overrides") or {}
        return (spec.get("bin_overrides") or {}).get(header) or {}

    # -- background lock (GitHub #30) ---------------------------------------
    def _bg_activity_names(self) -> list:
        """Activities a background can be taken from ("All data" is no quiet period)."""
        obj = self.obj
        return [
            a for a in (obj.activities if obj is not None else []) if a != "All data"
        ]

    def _bg_from_activity(self, spec=None) -> bool:
        """True when the (selected) fit's P₀ is locked to an existing activity."""
        spec = self._selected_spec() if spec is None else spec
        return bool(spec and spec.get("bg_activity") in self._bg_activity_names())

    def _bg_locked(self, spec) -> bool:
        """True when P₀ is held for the target being adjusted, by either source."""
        if spec is None:
            return False
        if self._bg_from_activity(spec):
            return True
        own = self._peek_overrides(spec)
        return bool(own.get("_lock_bg")) and own.get("background") is not None

    def _sync_lock_controls(self, spec) -> None:
        """Reflect the selected fit's lock in the controls; list the activities."""
        current = spec.get("bg_activity") if spec else None
        # Unlocked, the source picked so far is kept, so it can be chosen
        # before ticking Lock.
        keep = current or self.bg_source.currentData()
        self.bg_lock.blockSignals(True)
        self.bg_source.blockSignals(True)
        self.bg_source.clear()
        self.bg_source.addItem("at this value", None)
        for name in self._bg_activity_names():
            self.bg_source.addItem(f"from activity: {name}", name)
        idx = self.bg_source.findData(keep) if keep else 0
        self.bg_source.setCurrentIndex(max(idx, 0))
        self.bg_lock.setChecked(self._bg_locked(spec))
        self.bg_source.blockSignals(False)
        self.bg_lock.blockSignals(False)
        # An activity lock's value is that activity's mean: not editable here.
        self.bg_edit.setReadOnly(self._bg_from_activity(spec))

    def _on_lock_source_changed(self, *_args) -> None:
        """A new source only matters while locked; otherwise it is just kept."""
        if self.bg_lock.isChecked():
            self._on_lock_changed()

    def _on_lock_changed(self, *_args) -> None:
        """Apply the Lock tick box / source to the selected fit and refit."""
        spec = self._selected_spec()
        if spec is None:
            return
        source = self.bg_source.currentData()
        ov = self._active_overrides(spec)
        if not self.bg_lock.isChecked():
            spec["bg_activity"] = None
            ov["_lock_bg"] = False
        elif source:
            spec["bg_activity"] = source
            ov["_lock_bg"] = False
            self._set_optimized(spec, True)
        else:
            spec["bg_activity"] = None
            if ov.get("background") is None:
                current = self._active_result(spec)
                if current:
                    ov["background"] = float(current["background"])
            ov["_lock_bg"] = ov.get("background") is not None
            # Locking means "hold this, fit the rest": fit straight away.
            self._set_optimized(spec, True)
        self._recompute_one(self._sel)
        self._draw()

    def _sync_bin_pick(self) -> None:
        """Repopulate the bin picker from the active dataset."""
        headers = list(getattr(self.obj, "_sizebin_headers", []) or [])
        on = self.per_bin.isChecked() and bool(headers)
        self.bin_pick.blockSignals(True)
        prev = self.bin_pick.currentData()
        self.bin_pick.clear()
        self.bin_pick.addItem("Total", None)
        for header in headers:
            self.bin_pick.addItem(f"{header} nm", header)
        idx = self.bin_pick.findData(prev)
        self.bin_pick.setCurrentIndex(max(idx, 0))
        self.bin_pick.blockSignals(False)
        self.bin_pick.setEnabled(on)

    def _on_per_bin_toggled(self, *_a) -> None:
        """Per-bin fitting switched: refresh the picker, then recompute."""
        self._sync_bin_pick()
        if not self.per_bin.isChecked():
            self.bin_pick.setCurrentIndex(0)
        self._recompute_all()
        self._draw(rescale_y=True)

    def _on_bin_pick(self, *_a) -> None:
        """A different fit target was picked: redraw against it.

        A size bin is often orders of magnitude below the total, so the y-axis
        is fitted to what is now shown (keeping the time zoom).
        """
        self._draw(rescale_y=True)

    def _bin_frame(self):
        """``(per-bin series, unit)`` for the chosen metric.

        Each size bin's share of the metric the total is fitted on -- mass per
        bin for a mass fit, the weighted bin for a PM fraction -- so the bins
        add up to the total rather than always being number (GitHub #30).
        """
        return self.obj._metric_bin_series(self._build_metric())

    # -- rendering -------------------------------------------------------
    def refresh(self) -> None:
        """Re-sync selectors for the active dataset, recompute fits and redraw."""
        if self.obj is None:
            return
        changed = self._cols_obj is not self.obj
        if changed:
            self._sel = None
            self._sync_metric_options()
            self._cols_obj = self.obj
        self._recompute_all()
        # Rescale on a dataset switch or an explicit reset request; otherwise
        # keep the current zoom so unrelated actions don't snap the view back.
        self._draw(reset=changed or getattr(self.main, "_reset_view", True))

    def _series(self):
        """Return ``(times, values, unit, metric)`` for the whole active metric."""
        metric = self._build_metric()
        series, unit = self.obj._get_metric_series(metric)
        times = self.obj.time
        values = np.asarray(series, dtype=float)
        finite = np.isfinite(values)
        return times[finite], values[finite], self._display_unit(metric, unit), metric

    def _display_unit(self, metric: str, unit: str) -> str:
        """Return the unit to *show* for ``metric`` (may differ from the fit unit).

        Only the 1-D base :meth:`_get_metric_series` fabricates a unit: for a raw
        ``data``/``extra_data`` column it falls back to the *primary* series' unit
        (via :meth:`~aerosoltools.Aerosol1D.unit_of`), which mislabels e.g. a
        ``"Temperature (C)"`` channel as ``cm⁻³``. For such columns show only the
        header text (its unit, if any, is embedded), so use the column's genuine
        unit or none. The 2-D override instead returns real hardcoded units for
        its derived PNC/MASS/Pₓ metrics (which it also caches into
        ``extra_data``), so those are left untouched.
        """
        obj = self.obj
        if helpers.is_2d(obj):
            return unit
        is_raw_column = metric in obj.data.columns or (
            obj.extra_data is not None and metric in obj.extra_data.columns
        )
        if is_raw_column:
            return helpers.column_unit(obj, metric) or ""
        return unit

    # -- fitting -----------------------------------------------------------
    def _activity_background(self, spec: dict, series: pd.Series):
        """Time-weighted mean of ``series`` over the spec's background activity.

        None when no activity lock is set, the activity is gone, or it covers no
        finite sample. This is the "lock P₀ from an activity" source: the total
        and every size bin take their own mean over the same quiet period.
        """
        name = spec.get("bg_activity")
        obj = self.obj
        if not name or obj is None or name not in obj.activities:
            return None
        mask = obj.data[name].astype(bool).reindex(series.index, fill_value=False)
        value = time_weighted_mean(series, mask=mask.to_numpy())
        return float(value) if np.isfinite(value) else None

    def _locked_background(self, spec: dict, own: dict, series: pd.Series):
        """``(background, fixed)`` for one fit target (the total or a bin).

        An activity lock wins; otherwise a target locked at its value keeps it;
        otherwise the target's own guess (if any) is only a starting value.
        """
        from_activity = self._activity_background(spec, series)
        if from_activity is not None:
            return from_activity, True
        value = own.get("background")
        return value, bool(own.get("_lock_bg")) and value is not None

    def _fit_spec(self, spec: dict, optimize=None):
        """Run ``fit_decay`` for one spec; return the result dict or None."""
        if self.obj is None:
            return None
        ov = spec.get("overrides", {})
        model = spec.get("model", self.model.currentData())
        if not spec.get("optimized", True) and model == "auto" and spec.get("_result"):
            # Keep the last optimised family while previewing under Auto.
            model = spec["_result"]["model"]
        opt = spec.get("optimized", True) if optimize is None else optimize
        metric = self._build_metric()
        background, fixed = self._locked_background(
            spec, ov, self.obj._get_metric_series(metric)[0]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return self.obj.fit_decay(
                spec["window"],
                metric=metric,
                model=model,
                volume=self._to_float(self.volume.text(), None),
                air_exchange_rate=self._to_float(self.ach.text(), None),
                emission_start=ov.get("t0"),
                peak_time=ov.get("peak_time"),
                background=background,
                start_concentration=ov.get("start"),
                peak_concentration=ov.get("peakval"),
                decay_rate=ov.get("rate"),
                optimize=opt,
                snap_to_samples=False,
                fix_background=fixed,
            )

    def _fit_bins(self, spec: dict) -> list:
        """Fit each size bin over ``spec``'s window; return (mid, result, excluded)."""
        obj = self.obj
        if obj is None or not helpers.is_2d(obj):
            return []
        ov = spec.get("overrides", {})
        model = spec.get("model", self.model.currentData())
        volume = self._to_float(self.volume.text(), None)
        ach = self._to_float(self.ach.text(), None)
        # Emission start and source-off are inherited from the total_conc fit
        # and held fixed per bin: an emission event starts and stops at one
        # time, whatever size it produced, so letting each bin find its own
        # would just let noise on a small bin move it (GitHub #30). Override
        # them by hand on the total if a particular record needs it.
        total = spec.get("_result") or {}
        t0_fixed = ov.get("t0")
        tp_fixed = ov.get("peak_time")
        if total:
            w0 = total["window_start"]
            t0_fixed = t0_fixed or w0 + pd.to_timedelta(
                total["emission_start_s"], unit="s"
            )
            tp_fixed = tp_fixed or total["peak_time"]
        out = []
        per_bin_ov = spec.get("bin_overrides", {})
        mids = np.asarray(obj.bin_mids, dtype=float)
        frame, bin_unit = self._bin_frame()
        for header, mid in zip(obj._sizebin_headers, mids):
            # A bin the user has adjusted keeps their values; the rest are
            # fitted as before (GitHub #30). Only the timing and the decay rate
            # come down from the total: its background, start level and peak
            # are totals, far too large to seed a single bin with.
            mine = per_bin_ov.get(header) or {}
            rate = mine.get("rate")
            if rate is None:
                rate = ov.get("rate")
            background, fixed = self._locked_background(spec, mine, frame[header])
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    res = obj.fit_decay(
                        spec["window"],
                        metric=self._build_metric(),
                        model=model,
                        volume=volume,
                        air_exchange_rate=ach,
                        emission_start=t0_fixed,
                        peak_time=tp_fixed,
                        background=background,
                        start_concentration=mine.get("start"),
                        peak_concentration=mine.get("peakval"),
                        decay_rate=rate,
                        optimize=bool(mine.get("_optimized", True)),
                        snap_to_samples=False,
                        series=frame[header],
                        unit=bin_unit,
                        fix_background=fixed,
                    )
            except Exception:
                out.append((float(mid), None, True))
                continue
            excluded = not np.isfinite(res.get("r_squared", np.nan)) or (
                res["r_squared"] < _MIN_BIN_R2
            )
            out.append((float(mid), res, excluded))
        return out

    def _window_series(self, spec: dict):
        """The measured metric over ``spec``'s window, as a time-indexed Series."""
        try:
            times, values, _unit, _metric = self._series()
        except Exception:
            return None
        series = pd.Series(values, index=pd.DatetimeIndex(times))
        start, end = spec["window"]
        return series.loc[(series.index >= start) & (series.index <= end)]

    def _included_bins(self, index: int) -> list:
        """The fitted, non-excluded per-bin results for fit ``index``."""
        bins = self._bin_results[index] if index < len(self._bin_results) else []
        return [res for _mid, res, excluded in bins if res is not None and not excluded]

    @staticmethod
    def _sum_bin_curves(results: list, times) -> np.ndarray:
        """Sum of the per-bin modelled curves at the absolute ``times``.

        Each model counts time from its own first sample (``window_start``),
        which need not be the same for every bin, so the times are converted
        per result rather than once.
        """
        times = pd.DatetimeIndex(times)
        total = np.zeros(len(times), dtype=float)
        for res in results:
            t_rel = (times - res["window_start"]).total_seconds().to_numpy(float)
            total = total + _decay.decay_curve(res["model"], t_rel, res["model_popt"])
        return total

    def _bin_sum_result(self, index: int, spec: dict):
        """A result-shaped dict for the *sum* of a fit's per-bin curves.

        Only the quantities that survive summing are filled. A loss rate is not
        one of them: the sum of exponentials with different rate constants is
        not itself an exponential, so no single rate, half-life or wall loss
        describes the summed curve. Those columns are left blank rather than
        filled with a number that describes no fitted curve (GitHub #30).
        """
        results = self._included_bins(index)
        if not results:
            return None
        start, end = spec["window"]
        series = self._window_series(spec)
        if series is None or series.empty:
            return None

        modelled = self._sum_bin_curves(results, series.index)
        measured = series.to_numpy(dtype=float)

        # R² of the summed curve against the measured total, and the same over
        # the decay alone -- recomputed here, since neither follows from the
        # per-bin numbers. Timing is compared in absolute time, since each
        # bin's seconds count from its own first sample.
        w0 = min(r["window_start"] for r in results)

        def _at(r, key):
            return r["window_start"] + pd.to_timedelta(r[key], unit="s")

        t0 = min(_at(r, "emission_start_s") for r in results)
        tp = min(_at(r, "peak_time_s") for r in results)
        decay_mask = np.asarray(series.index >= tp)
        models = {r["model"] for r in results}
        return {
            "model": models.pop() if len(models) == 1 else "",
            "metric": results[0].get("metric", ""),
            "unit": results[0].get("unit", ""),
            "window_start": w0,
            "emission_start_s": (t0 - w0).total_seconds(),
            "peak_time_s": (tp - w0).total_seconds(),
            "peak_time": tp,
            "n_points": int(len(series)),
            "r_squared": _r2(measured, modelled),
            "decay_r_squared": _r2(measured[decay_mask], modelled[decay_mask]),
            "background": sum(r["background"] for r in results),
            "start_concentration": sum(r["start_concentration"] for r in results),
            "initial_excess": sum(r["initial_excess"] for r in results),
            # The maximum of the summed curve, which equals the sum of the
            # per-bin peaks while they share the inherited timing and stays
            # right if one of them is adjusted by hand.
            "peak_concentration": float(np.nanmax(modelled)) if modelled.size else None,
            "emission_rate": sum(r["emission_rate"] for r in results),
            "emission_rate_unit": results[0].get("emission_rate_unit", ""),
            "source_strength": _sum_optional(results, "source_strength"),
            "source_strength_unit": results[0].get("source_strength_unit"),
            "total_emitted": _sum_optional(results, "total_emitted"),
            "total_emitted_unit": results[0].get("total_emitted_unit"),
            "start_at_bound": any(r.get("start_at_bound") for r in results),
            "errors": {},
            "params": {},
            "_end": end,
            "_n_bins": len(results),
        }

    def _recompute_all(self) -> None:
        """Recompute every fit's result (and per-bin rows) for the active dataset."""
        specs = self._specs()
        self._results = []
        self._bin_results = []
        for spec in specs:
            try:
                res = self._fit_spec(spec)
            except Exception:
                res = None
            spec["_result"] = res
            self._results.append(res)
            if self.per_bin.isChecked() and res is not None:
                try:
                    self._bin_results.append(self._fit_bins(spec))
                except Exception:
                    self._bin_results.append([])
            else:
                self._bin_results.append([])

    def _recompute_all_and_draw(self) -> None:
        """Recompute all fits and redraw (kept view); used by shared controls."""
        self._recompute_all()
        self._draw()

    def _recompute_selected(self, *_args) -> None:
        """Recompute just the selected fit after a per-fit control change."""
        spec = self._selected_spec()
        if spec is None:
            return
        spec["model"] = self.model.currentData()
        self._recompute_one(self._sel)
        self._draw()

    def _recompute_one(self, index: int) -> None:
        """Recompute the result (and per-bin rows) for a single fit index."""
        specs = self._specs()
        if not (0 <= index < len(specs)):
            return
        spec = specs[index]
        try:
            res = self._fit_spec(spec)
        except Exception:
            res = None
        spec["_result"] = res
        while len(self._results) < len(specs):
            self._results.append(None)
            self._bin_results.append([])
        self._results[index] = res
        if self.per_bin.isChecked() and res is not None:
            self._bin_results[index] = self._fit_bins(spec)
        else:
            self._bin_results[index] = []

    # -- window selection & interaction ----------------------------------
    def _toggle_mark(self) -> None:
        """Arm/disarm a one-shot drag that creates a new fitting region."""
        active = self.mark_btn.isChecked()
        self.mark_btn.setText("Marking…" if active else "Mark new fitting area")
        self.span.set_active(active)
        if active:
            # Marking and adjusting are mutually exclusive; drop any pan/zoom.
            if self.adjust_btn.isChecked():
                self.adjust_btn.setChecked(False)
            self._drop_toolbar_mode()

    def _toggle_adjust(self) -> None:
        """Enter/leave Adjust mode (edit the selected fit vs zoom/pan)."""
        active = self.adjust_btn.isChecked()
        self.adjust_btn.setText("Adjusting…" if active else "Adjust")
        if active:
            if self.mark_btn.isChecked():
                self.mark_btn.setChecked(False)
            self._drop_toolbar_mode()
        else:
            self._select(None)  # leaving adjust hides the handles
        self._draw()

    def _drop_toolbar_mode(self) -> None:
        """Deactivate any active toolbar pan/zoom so drags reach this tab."""
        if self.toolbar.mode:
            mode = str(self.toolbar.mode)
            if "pan" in mode:
                self.toolbar.pan()
            elif "zoom" in mode:
                self.toolbar.zoom()

    def _scroll_reserved(self, event) -> bool:
        """In Adjust mode with a fit selected, the wheel sets the decay rate."""
        return self.adjust_btn.isChecked() and self._selected_spec() is not None

    def _pan_locked(self) -> bool:
        """Lock the view while marking or adjusting."""
        return self.mark_btn.isChecked() or self.adjust_btn.isChecked()

    def _on_span(self, xmin: float, xmax: float) -> None:
        """Create a new fit from the dragged window and select it."""
        if xmax - xmin < 1e-9 or self._active_ds is None:
            return
        if self.mark_btn.isChecked():
            self.mark_btn.setChecked(False)  # one-shot
        window = (self._num_to_ts(xmin), self._num_to_ts(xmax))
        spec = {
            "window": window,
            "metric": self._build_metric(),
            "model": self.model.currentData(),
            "optimized": True,
            "overrides": self._new_overrides(),
        }
        self._specs().append(spec)
        self._sel = len(self._specs()) - 1
        self._recompute_one(self._sel)
        # Adjusting the new fit right away is the common next step.
        self.adjust_btn.setChecked(True)
        self._draw()

    def _on_fit(self) -> None:
        """Optimise the loss kinetics of the selected fit."""
        spec = self._selected_spec()
        if spec is None:
            self.result_label.setText("Select a fit first (click inside its region).")
            return
        spec["optimized"] = True
        self._recompute_one(self._sel)
        self._draw()

    def _on_reset(self) -> None:
        """Clear the selected fit's manual guesses and re-auto-fit."""
        spec = self._selected_spec()
        if spec is None:
            return
        header = self._active_bin()
        if header is None:
            spec["overrides"] = self._new_overrides()
            spec["optimized"] = True
        else:  # just the picked size bin's own values
            spec.setdefault("bin_overrides", {}).pop(header, None)
        self._recompute_one(self._sel)
        self._draw()

    def _on_delete(self) -> None:
        """Delete the selected fit and its region."""
        spec = self._selected_spec()
        if spec is None:
            return
        del self._specs()[self._sel]
        self._sel = None
        self._recompute_all()
        self._draw(reset=True)

    def _apply_guess_fields(self) -> None:
        """Read the P₀/peak/rate fields into the selected fit and preview."""
        spec = self._selected_spec()
        if spec is None:
            return
        fields = (self.bg_edit, self.start_edit, self.peak_edit, self.rate_edit)
        if not any(f.isModified() for f in fields):
            return
        for f in fields:
            f.setModified(False)
        # The fields edit the fit being adjusted: the total, or the picked bin.
        ov = self._active_overrides(spec)
        if not self._bg_from_activity(spec):
            ov["background"] = self._to_float(self.bg_edit.text(), None)
        ov["start"] = self._to_float(self.start_edit.text(), None)
        ov["peakval"] = self._to_float(self.peak_edit.text(), None)
        rate_h = self._to_float(self.rate_edit.text(), None)
        ov["rate"] = (rate_h / 3600.0) if rate_h is not None else None
        # With P₀ locked, a typed value moves the lock and the rest is refitted
        # around it; otherwise typed values are used as-is.
        self._set_optimized(spec, self._bg_locked(spec))
        self._recompute_one(self._sel)
        self._draw()

    def _apply_time_fields(self) -> None:
        """Read the emission-start / source-off time fields into the selected fit."""
        spec = self._selected_spec()
        if spec is None or self._active_bin() is not None:
            return  # timing is set on the total only
        fields = (self.t0_edit, self.tp_edit)
        if not any(f.isModified() for f in fields):
            return
        for f in fields:
            f.setModified(False)
        ov = spec["overrides"]
        ov["t0"] = self._parse_time(self.t0_edit.text(), spec["window"][0])
        ov["peak_time"] = self._parse_time(self.tp_edit.text(), spec["window"][0])
        self._recompute_one(self._sel)
        self._draw()

    @staticmethod
    def _parse_time(text: str, ref):
        """Parse a full timestamp or a HH:MM:SS on ``ref``'s date, or None."""
        text = text.strip()
        if not text:
            return None
        # A time alone is on the region's date. Checked first: pandas would
        # otherwise read "14:55:00" as 14:55 *today*.
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                t = pd.to_datetime(text, format=fmt).time()
            except (ValueError, TypeError):
                continue
            return pd.Timestamp(pd.Timestamp(ref).date()).replace(
                hour=t.hour, minute=t.minute, second=t.second
            )
        try:
            return pd.Timestamp(text)
        except (ValueError, TypeError):
            return None

    def _select(self, index) -> None:
        """Select a fit by index (or None to deselect) and reload its fields."""
        self._sel = index
        spec = self._selected_spec()
        if spec is not None:
            self.model.blockSignals(True)
            mi = self.model.findData(spec.get("model", "auto"))
            self.model.setCurrentIndex(mi if mi >= 0 else 0)
            self.model.blockSignals(False)

    def _on_scroll(self, event) -> None:
        """Adjust-mode scroll over the plot: change the selected fit's decay rate."""
        if not self.adjust_btn.isChecked() or event.inaxes is not self.ax:
            return
        spec = self._selected_spec()
        if spec is None or self.toolbar.mode:
            return
        ov = self._active_overrides(spec)
        base = ov.get("rate")
        if base is None:
            current = self._active_result(spec)
            if current:
                base = current.get("decay_rate")
        if not base or not np.isfinite(base) or base <= 0:
            base = 1.0 / 1800.0
        ov["rate"] = float(max(base * (_SCROLL_RATE_STEP**event.step), 1e-9))
        self._set_optimized(spec, False)
        self._recompute_one(self._sel)
        self._draw()

    def _on_key(self, event) -> None:
        """Esc deselects the current fit (hiding its handles)."""
        if event.key == "escape" and self._sel is not None:
            self._select(None)
            self._draw()

    # -- draggable handles ------------------------------------------------
    def _on_press(self, event) -> None:
        """Handle a left-click: grab a handle, select a region, or deselect."""
        if event.button != 1 or event.inaxes is not self.ax:
            return
        if not self.adjust_btn.isChecked():
            return  # not editing: clicks do nothing (nav owns the mouse)
        # If a fit is selected, a click on one of its handles starts a drag.
        if self._selected_spec() is not None and self._grab_handle(event):
            return
        # Otherwise (re)select whichever region the click fell inside, or none.
        idx = self._region_at(event.xdata)
        self._select(idx)
        self._draw()

    def _region_at(self, xdata):
        """Index of the fit whose window contains ``xdata`` (last wins), or None."""
        if xdata is None:
            return None
        click = self._num_to_ts(xdata)
        found = None
        for i, spec in enumerate(self._specs()):
            start, end = spec["window"]
            if start <= click <= end:
                found = i
        return found

    def _grab_handle(self, event) -> bool:
        """Grab the selected fit's handle nearest the click; True if grabbed."""
        if self._result_selected() is None:
            return False
        if self._peak_marker is not None and event.y is not None:
            mx = mdates.date2num(self._peak_marker.get_xdata()[0])
            my = self._peak_marker.get_ydata()[0]
            px, py = self.ax.transData.transform((mx, my))
            if abs(event.x - px) <= 8 and abs(event.y - py) <= 8:
                self._grab("peakval")
                return True
        # The timing belongs to the total: in a size bin's view it is shown but
        # not draggable (GitHub #30).
        timing = (
            ()
            if self._active_bin() is not None
            else (
                ("t0", self._t0_line),
                ("peak", self._peak_line),
            )
        )
        for name, line in timing:
            px = self._line_x_pixels(line)
            if px is not None and abs(event.x - px) <= 6:
                self._grab(name)
                return True
        # The start segment is checked before the background line so it wins
        # inside its own x-range; outside it, the background line is grabbed even
        # when the two sit at the same level.
        if self._start_line is not None and event.x is not None:
            xs = self._start_line.get_xdata()
            x0 = self._x_pixels(xs[0])
            x1 = self._x_pixels(xs[-1])
            py = self._line_y_pixels(self._start_line)
            if (
                py is not None
                and event.y is not None
                and min(x0, x1) - 4 <= event.x <= max(x0, x1) + 4
                and abs(event.y - py) <= 6
            ):
                self._grab("start")
                return True
        # A background locked from an activity is that activity's mean, so it
        # is not draggable; one locked at a value is (it moves the value).
        py = self._line_y_pixels(self._bg_line)
        if (
            py is not None
            and event.y is not None
            and abs(event.y - py) <= 6
            and not self._bg_from_activity()
        ):
            self._grab("bg")
            return True
        # The region edges go last: the start-level segment begins exactly at
        # the region start, so checking the edge first would steal every click
        # meant for the level. The edges span the full height, so they are easy
        # to grab anywhere else.
        for name, line in (("rstart", self._rstart_line), ("rend", self._rend_line)):
            px = self._line_x_pixels(line)
            if px is not None and event.x is not None and abs(event.x - px) <= 6:
                self._grab(name)
                return True
        return False

    def _result_selected(self):
        """The cached result the handles act on — the total's, or a bin's."""
        spec = self._selected_spec()
        return self._active_result(spec) if spec else None

    def _line_x_pixels(self, line) -> float:
        """Screen-x (pixels) of a vertical marker line, or None."""
        if line is None:
            return None
        return self._x_pixels(line.get_xdata()[0])

    def _x_pixels(self, when) -> float:
        """Screen-x (pixels) of a timestamp on the current axes."""
        return float(self.ax.transData.transform((mdates.date2num(when), 0))[0])

    def _line_y_pixels(self, line) -> float:
        """Screen-y (pixels) of a horizontal marker line, or None."""
        if line is None:
            return None
        yval = line.get_ydata()[0]
        x0 = self.ax.get_xlim()[0]
        return float(self.ax.transData.transform((x0, yval))[1])

    def _grab(self, name: str) -> None:
        """Start dragging handle ``name`` (suspending the span selector)."""
        self._dragging = name
        self.span.set_active(False)

    def _on_motion(self, event) -> None:
        """Move the grabbed handle to follow the cursor."""
        if self._dragging is None or event.inaxes is not self.ax:
            return
        if self._dragging in ("t0", "peak", "rstart", "rend"):
            if event.xdata is None:
                return
            line = {
                "t0": self._t0_line,
                "peak": self._peak_line,
                "rstart": self._rstart_line,
                "rend": self._rend_line,
            }[self._dragging]
            num = mdates.num2date(event.xdata)
            line.set_xdata([num, num])
        elif self._dragging in ("bg", "start"):
            if event.ydata is None:
                return
            line = self._bg_line if self._dragging == "bg" else self._start_line
            line.set_ydata([event.ydata] * len(line.get_ydata()))
        elif self._dragging == "peakval":
            if event.ydata is None:
                return
            self._peak_marker.set_ydata([event.ydata])
        self.canvas.draw_idle()

    def _on_release(self, event) -> None:
        """Commit a dragged handle as an override and preview."""
        if self._dragging is None:
            return
        name, self._dragging = self._dragging, None
        self.span.set_active(self.mark_btn.isChecked())
        spec = self._selected_spec()
        if spec is None:
            return
        ov = self._active_overrides(spec)
        if name in ("rstart", "rend"):
            line = self._rstart_line if name == "rstart" else self._rend_line
            moved = self._num_to_ts(mdates.date2num(line.get_xdata()[0]))
            start, end = spec["window"]
            new_window = (moved, end) if name == "rstart" else (start, moved)
            lo, hi = sorted(new_window)
            if (hi - lo) < _MIN_REGION:
                self._draw()  # too short to fit; snap the handle back
                return
            spec["window"] = (lo, hi)
            # A region edge belongs to the whole fit, not to one bin. Timing
            # overrides are anchored to the old window, so a moved edge makes
            # them meaningless everywhere -- drop them and re-fit the region.
            for store in [spec["overrides"], *spec.get("bin_overrides", {}).values()]:
                for key in ("t0", "peak_time"):
                    store.pop(key, None)
            spec["optimized"] = True
            self._recompute_one(self._sel)
            self._draw()
            return
        if name in ("t0", "peak"):
            line = self._t0_line if name == "t0" else self._peak_line
            ts = self._num_to_ts(mdates.date2num(line.get_xdata()[0]))
            ov["t0" if name == "t0" else "peak_time"] = ts
        elif name == "bg":
            ov["background"] = float(self._bg_line.get_ydata()[0])
        elif name == "start":
            ov["start"] = float(self._start_line.get_ydata()[0])
        elif name == "peakval":
            ov["peakval"] = float(self._peak_marker.get_ydata()[0])
        # Dragging a locked P₀ moves the lock and refits the rest around it;
        # any other drag is a hand-set value used as-is.
        self._set_optimized(spec, name == "bg" and self._bg_locked(spec))
        self._recompute_one(self._sel)
        self._draw()

    @staticmethod
    def _num_to_ts(xnum: float) -> pd.Timestamp:
        """Matplotlib date number -> tz-naive pandas Timestamp."""
        return pd.Timestamp(mdates.num2date(xnum)).tz_localize(None)

    # -- drawing ----------------------------------------------------------
    def _draw(self, reset: bool = False, rescale_y: bool = False) -> None:
        """Redraw the series, every fit region/curve, and the selected handles.

        Args:
            reset: Rescale both axes to the data (else keep the current view).
            rescale_y: Keep the time zoom but fit the y-axis to what is shown
                in it -- used when switching between the total and a size bin.
        """
        if self.obj is None:
            return
        prev = None
        if not reset and self.ax.has_data():
            prev = (self.ax.get_xlim(), self.ax.get_ylim())
        try:
            self._draw_on()
        except Exception:
            self.result_label.setText(
                "Could not draw:\n" + traceback.format_exc(limit=1)
            )
            return
        if prev is not None:
            self.ax.set_xlim(prev[0])
            ylim = self._visible_y_range() if rescale_y else None
            self.ax.set_ylim(ylim or prev[1])
        else:
            self._sync_toolbar_home()
        self.canvas.draw_idle()
        self._rebuild_table()
        self._update_status()

    def _visible_y_range(self):
        """y-limits fitted to the trace and curves inside the current x-range."""
        lo, hi = self.ax.get_xlim()
        values = []
        for line in self.ax.get_lines():
            if line.get_transform() is not self.ax.transData:
                continue  # axhline/axvline: one coordinate is axes-relative
            x = np.asarray(line.get_xdata())
            x = (
                x.astype(float)
                if np.issubdtype(x.dtype, np.number)
                else mdates.date2num(x)
            )
            y = np.asarray(line.get_ydata(), dtype=float)
            values.append(y[(x >= lo) & (x <= hi)])
        if self._bg_line is not None:  # keep the background level in view
            values.append(np.asarray(self._bg_line.get_ydata(), dtype=float)[:1])
        if not values:
            return None
        return _autoscale.y_range(
            np.concatenate(values),
            log_y=self.log_y.isChecked(),
            anchor_zero=True,
        )

    def _draw_on(self) -> None:
        """Paint the base series, all fit regions/curves and the selected handles."""
        ax = self.ax
        ax.clear()
        self._t0_line = self._peak_line = self._bg_line = self._peak_marker = None
        self._start_line = None
        self._rstart_line = self._rend_line = None
        self._region_patches = []
        times, values, unit, metric = self._series()
        header = self._active_bin()
        if header is not None:
            # Adjusting a bin's fit means seeing that bin -- in the metric being
            # fitted -- not the total.
            series = pd.to_numeric(self._bin_frame()[0][header], errors="coerce")
            finite = np.isfinite(series.to_numpy(dtype=float))
            times = self.obj.time[finite]
            values = series.to_numpy(dtype=float)[finite]
            metric = f"{header} nm"
        ax.plot(times, values, "-", lw=0.8, color="#4c72b0", alpha=0.5)
        ax.plot(times, values, "o", ms=2.5, color="#4c72b0", label=metric)
        helpers.shade_activities(ax, self.obj, colors=self.main.project.activity_colors)
        ax.set_xlabel("Time")
        ax.set_ylabel(f"{metric}, {unit}".strip(", "))
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator())
        )
        ax.set_yscale("log" if self.log_y.isChecked() else "linear")

        for i, spec in enumerate(self._specs()):
            res = spec.get("_result")
            selected = i == self._sel
            self._draw_region(ax, spec, res, selected)
        ax.legend(loc="upper right", fontsize=8)

    def _draw_region(self, ax, spec, res, selected: bool) -> None:
        """Shade a fit's window; draw its curve, and handles when selected."""
        start, end = spec["window"]
        patch = ax.axvspan(
            start,
            end,
            color=_REGION_COLOR,
            alpha=0.16 if selected else 0.06,
            lw=0,
            zorder=0,
        )
        self._region_patches.append(patch)
        if res is None:
            return
        # While a single bin is picked, its own fit is what is being adjusted,
        # so its curve *and its handles* are drawn -- not the total's, which
        # made every adjustment appear to snap back (GitHub #30).
        picked_bin = self._active_bin()
        if picked_bin is not None:
            res = self._active_result(spec)
            if res is None:
                return
        # The model counts time from the first sample in the region, not from
        # where the region was dragged; drawing it from the latter shifted the
        # whole curve early by up to one sampling interval. The emission start
        # and source-off are added to the grid so the curve bends exactly at
        # the green and red lines rather than at the nearest grid point.
        w0 = res["window_start"]
        span_s = max((end - w0).total_seconds(), 0.0)
        t_fit = np.linspace(0.0, span_s, 400)
        t_fit = np.unique(
            np.concatenate([t_fit, [res["emission_start_s"], res["peak_time_s"]]])
        )
        c_fit = _decay.decay_curve(res["model"], t_fit, res["model_popt"])
        t_dates = w0 + pd.to_timedelta(t_fit, unit="s")
        optimized = spec.get("optimized", True)
        color = _PEAK_COLOR if optimized else _GUESS_COLOR
        # With per-bin fitting on, the curve drawn is the *sum of the per-bin
        # fits* rather than the total_conc fit: that is the thing the per-bin
        # numbers in the table actually add up to (GitHub #30). The total_conc
        # fit is kept on the plot, thin and dashed, so the two can be compared.
        index = self._specs().index(spec) if spec in self._specs() else -1
        summed = (
            self._included_bins(index)
            if self.per_bin.isChecked() and index >= 0 and picked_bin is None
            else []
        )
        if summed:
            ax.plot(
                t_dates,
                c_fit,
                ls=":",
                lw=1.0,
                color=color,
                alpha=0.7,
                zorder=5,
                label="total_conc fit" if selected else None,
            )
            c_fit = self._sum_bin_curves(summed, t_dates)
        ax.plot(
            t_dates,
            c_fit,
            ls="-" if optimized else "--",
            lw=2.0,
            color=color,
            zorder=6,
            label="sum of bin fits" if (summed and selected) else None,
        )
        if not selected:
            return
        # The region's own edges are draggable too: where the window starts
        # decides how much pre-emission data the initial excess is fitted over,
        # and where it ends decides how much of the tail the background is
        # measured from -- the two things most likely to be wrong when a fit
        # misbehaves (GitHub #30).
        self._rstart_line = ax.axvline(
            start, color=_REGION_EDGE_COLOR, ls="-", lw=1.6, zorder=7
        )
        self._rend_line = ax.axvline(
            end, color=_REGION_EDGE_COLOR, ls="-", lw=1.6, zorder=7
        )
        # Selected fit: draggable background line, peak handle and timing lines.
        # A locked background is drawn solid.
        locked = self._bg_locked(spec)
        self._bg_line = ax.axhline(
            res["background"],
            color=_BG_COLOR,
            ls="-" if locked else "--",
            lw=1.8 if locked else 1.2,
        )
        # The start level is drawn as a *segment* over the pre-emission part of
        # the region rather than a full-width line. That is where it physically
        # applies, and it gives it a grab zone that does not collide with the
        # background line's when the two levels coincide (xi = 0), which a second
        # full-width axhline would.
        t0_stamp = res["window_start"] + pd.to_timedelta(
            res["emission_start_s"], unit="s"
        )
        seg_end = max(t0_stamp, start + (end - start) * _START_SEGMENT_MIN_FRACTION)
        start_level = res.get("start_concentration", res["background"])
        self._start_line = ax.plot(
            [start, seg_end],
            [start_level, start_level],
            color=_START_COLOR,
            ls="-",
            lw=2.0,
            solid_capstyle="butt",
            zorder=8,
        )[0]
        self._peak_marker = ax.plot(
            [res["peak_time"]],
            [res["peak_concentration"]],
            marker="o",
            ms=9,
            mfc="white",
            mec=_PEAK_COLOR,
            mew=1.8,
            ls="None",
            zorder=9,
        )[0]
        t0_ts = res["window_start"] + pd.to_timedelta(res["emission_start_s"], unit="s")
        # In a size bin's view the timing is the total's and cannot be dragged:
        # the lines are drawn fainter to say so.
        timing_alpha = 0.45 if picked_bin is not None else 1.0
        self._t0_line = ax.axvline(
            t0_ts, color=_T0_COLOR, ls="--", lw=1.4, alpha=timing_alpha
        )
        self._peak_line = ax.axvline(
            res["peak_time"], color=_PEAK_COLOR, ls=":", lw=1.4, alpha=timing_alpha
        )
        self._sync_fit_fields(spec, res, t0_ts)

    def _sync_fit_fields(self, spec, res, t0_ts) -> None:
        """Reflect the selected fit's parameters into the editable fields."""
        pairs = (
            (self.bg_edit, _fmt(res.get("background")) if res else ""),
            (self.start_edit, _fmt(res.get("start_concentration")) if res else ""),
            (self.peak_edit, _fmt(res.get("peak_concentration")) if res else ""),
            (self.rate_edit, _fmt(res.get("decay_rate_per_hour")) if res else ""),
            (self.t0_edit, _fmt_time(t0_ts)),
            (self.tp_edit, _fmt_time(res.get("peak_time")) if res else ""),
        )
        for edit, text in pairs:
            edit.blockSignals(True)
            edit.setText("" if text == "n/a" else text)
            edit.setModified(False)
            edit.blockSignals(False)
        # Timing is the total's: shown in a size bin's view, but not editable.
        in_bin = self._active_bin() is not None
        for edit in (self.t0_edit, self.tp_edit):
            edit.setReadOnly(in_bin)
        self._sync_lock_controls(spec)

    def _update_status(self) -> None:
        """Set the one-line status under the plot for the selected fit."""
        spec = self._selected_spec()
        if spec is None:
            n = len(self._specs())
            self.result_label.setText(
                f"{n} fit(s). "
                + (
                    "Turn on 'Adjust' and click inside a region to edit a fit, "
                    "or 'Mark new fitting area' to add one."
                    if n
                    else "Click 'Mark new fitting area', then drag to add a decay fit."
                )
            )
            return
        res = self._active_result(spec)
        if res is None:
            self.result_label.setText("This region could not be fitted.")
            return
        model = res["model"].replace("_", " ")
        mode = self._fit_mode(spec)
        hint = {
            "auto": "press Fit again after editing to re-optimise",
            "guided": "optimised from your values",
            "manual": "press Fit to optimise from here",
        }[mode]
        tail = "Drag the handles, scroll to change the rate, or edit the fields."
        notes = []
        if self._bg_from_activity(spec):
            notes.append(
                f"P₀ locked at the mean over '{spec['bg_activity']}' "
                f"({_fmt(res.get('background'))})."
            )
        elif self._bg_locked(spec):
            notes.append(f"P₀ locked at {_fmt(res.get('background'))}.")
        if self._active_bin() is not None:
            notes.append("Timing is set on Total.")
        if notes:
            tail = " ".join(notes) + " " + tail
        if res.get("start_at_bound"):
            # The data wanted to open below the level it settles at, which the
            # model cannot represent, so the fit will have absorbed it elsewhere
            # -- usually a background dragged down and a decay slowed to match.
            tail = (
                "⚠ The start wanted to sit below the background, which is not "
                "possible — the background and rate may be biased. Check "
                "whether the region ends while the trace is still falling."
            )
        self.result_label.setText(
            f"Selected fit {self._sel + 1}: {model}, {_FIT_MODES[mode]} "
            f"({hint}) — "
            f"R² = {res['r_squared']:.4f}, decay R² = {res['decay_r_squared']:.4f}. "
            + tail
        )

    # -- results table ----------------------------------------------------
    def _table_columns(self, unit: str) -> list:
        """Ordered ``(header, key)`` columns; units filled from the metric unit."""
        u = unit or "conc"
        return [
            ("Fit", "fit"),
            ("Mode", "mode"),
            ("Size bin (nm)", "bin"),
            ("Metric", "metric"),
            ("Region start", "rstart"),
            ("Region end", "rend"),
            ("Emission start", "t0"),
            ("Source-off", "tp"),
            ("Model", "model"),
            ("n", "n"),
            ("R²", "r2"),
            ("decay R²", "dr2"),
            (f"Background [{u}]", "bg"),
            (f"Start level [{u}]", "start"),
            (f"Initial excess [{u}]", "xi"),
            (f"Peak [{u}]", "peak"),
            ("Decay rate [1/h]", "rate"),
            (f"Emission rate [{u}/s]", "emis"),
            ("First-order loss [1/h]", "loss"),
            ("Half-life [h]", "half"),
            (f"Zeroth-order a [{u}/s]", "zeroth"),
            ("2nd-order rate", "second"),
            ("Wall loss [1/h]", "wall"),
            ("Source strength", "source"),
            ("Total emitted", "emitted"),
            ("Note", "note"),
        ]

    def _row_cells(self, res, fit_label, bin_label, note) -> dict:
        """Build the display values for one result row."""
        if res is None:
            return {"fit": fit_label, "bin": bin_label, "note": note or "no fit"}
        errs = res.get("errors", {}) or {}
        t0_ts = res["window_start"] + pd.to_timedelta(res["emission_start_s"], unit="s")
        cells = {
            "fit": fit_label,
            "bin": bin_label,
            "metric": res.get("metric", ""),
            "rstart": "",  # filled from the spec window in _table_rows
            "rend": "",
            "t0": _fmt_datetime(t0_ts),
            "tp": _fmt_datetime(res.get("peak_time")),
            "model": res["model"].replace("_", " "),
            "n": str(res.get("n_points", "")),
            "r2": f"{res['r_squared']:.4f}",
            "dr2": f"{res['decay_r_squared']:.4f}",
            "bg": _fmt_pm(res.get("background"), errs.get("P0")),
            "start": _fmt(res.get("start_concentration")),
            "xi": _fmt_pm(res.get("initial_excess"), errs.get("xi")),
            "peak": _fmt_pm(res.get("peak_concentration"), errs.get("xmax")),
            "rate": _fmt(res.get("decay_rate_per_hour")),
            "emis": _fmt_pm(res.get("emission_rate"), errs.get("E")),
            "loss": _fmt(res.get("loss_rate_per_hour")),
            "half": _fmt(res.get("half_life_hours")),
            "zeroth": _fmt(res.get("zeroth_order_rate")),
            "second": _fmt(res.get("second_order_rate")),
            "wall": _fmt(res.get("wall_loss_rate_per_hour")),
            "source": _fmt(res.get("source_strength")),
            "emitted": _fmt(res.get("total_emitted")),
            "note": note or "",
        }
        return cells

    def _table_rows(self):
        """Yield ``(cells, unit)`` for every fit (and per-bin) result row."""
        rows = []
        unit = ""
        for i, spec in enumerate(self._specs()):
            res = self._results[i] if i < len(self._results) else None
            start, end = spec["window"]
            mode = _FIT_MODES[self._fit_mode(spec)]
            base = self._row_cells(res, str(i + 1), "", None)
            base["mode"] = _with_bound_note(mode, res)
            base["rstart"] = _fmt_datetime(start)
            base["rend"] = _fmt_datetime(end)
            if res is not None:
                unit = self._display_unit(self._build_metric(), res.get("unit", unit))
            rows.append(base)
            bins = self._bin_results[i] if i < len(self._bin_results) else []
            for mid, bres, excluded in bins:
                note = "excluded (R²<0.5)" if excluded else ""
                cells = self._row_cells(bres, f"{i + 1}·bin", f"{mid:g}", note)
                cells["mode"] = _with_bound_note(mode, bres)
                cells["rstart"] = _fmt_datetime(start)
                cells["rend"] = _fmt_datetime(end)
                rows.append(cells)
            if bins:
                summary = self._bin_sum_result(i, spec)
                if summary is not None:
                    cells = self._row_cells(
                        summary,
                        f"{i + 1}·sum",
                        f"sum of {summary['_n_bins']} bins",
                        "",
                    )
                    cells["mode"] = _with_bound_note(mode, summary)
                    cells["rstart"] = _fmt_datetime(start)
                    cells["rend"] = _fmt_datetime(end)
                    # The sum of exponentials with different rate constants is
                    # not an exponential, so no single rate describes the summed
                    # curve. Left blank rather than filled with a number that
                    # describes no fitted curve (GitHub #30).
                    for key in _SUM_ROW_BLANK:
                        cells[key] = ""
                    rows.append(cells)
        return rows, unit

    def _rebuild_table(self) -> None:
        """Repopulate the results table from the cached fit results."""
        rows, unit = self._table_rows()
        columns = self._table_columns(unit)
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([h for h, _ in columns])
        self.table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, (_h, key) in enumerate(columns):
                item = QtWidgets.QTableWidgetItem(str(cells.get(key, "")))
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _results_dataframe(self) -> pd.DataFrame:
        """The results table as a DataFrame (for export)."""
        rows, unit = self._table_rows()
        columns = self._table_columns(unit)
        data = [{h: cells.get(key, "") for h, key in columns} for cells in rows]
        return pd.DataFrame(data, columns=[h for h, _ in columns])

    def _export_table(self) -> None:
        """Export the fitted-parameter table to Excel / CSV."""
        df = self._results_dataframe()
        _export_table(self, df, self._export_stem(), with_index=False)

    def _copy_table(self) -> None:
        """Copy the fitted-parameter table to the clipboard."""
        _copy_table(self, self._results_dataframe(), with_index=False)

    def current_time_xlim(self):
        """Time-axis limits as date numbers, or None."""
        if self.ax.has_data():
            return self.ax.get_xlim()
        return None
