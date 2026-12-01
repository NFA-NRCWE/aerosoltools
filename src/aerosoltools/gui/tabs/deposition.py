"""Lung-deposition timeseries tab (Aerosol2D) — GitHub #26.

The deposition analogue of the PM-bands pane: instead of size-selective Pₓ
fractions, it plots how much of the measured aerosol deposits in each region of
the respiratory tract at every time step, with a toggle per region.
"""

from __future__ import annotations

import traceback

import matplotlib.dates as mdates

from ..._core.deposition import REGION_LABELS
from ..logic import helpers
from ..qt import QtWidgets
from ..view.widgets import repopulate_combo
from ._base import _PlotTab
from ._zoommeans import LegendMeans

#: Activity spans sit behind the bands/curves (fills are at zorder 1).
_ACTIVITY_ZORDER = 0.6

#: One colour per region, from the same colour-blind-safe palette the PM-bands
#: pane uses, so the two panes read alike. Total is grey: it is the sum of the
#: other three, not a fourth region alongside them.
_REGION_COLORS = {
    "head": "#0072B2",  # blue
    "tb": "#E69F00",  # orange
    "alveolar": "#009E73",  # green
    "total": "#666666",  # grey
}

#: Drawing order: the three regions, then the total over them.
_REGIONS = ("head", "tb", "alveolar", "total")


class DepositionTab(_PlotTab):
    """Deposited concentration over time, per respiratory-tract region.

    Reuses the library's ``deposition_calc`` (ICRP 66) on a working copy for the
    numerics, then renders one curve per ticked region on the embedded axis.
    """

    export_tag = "deposition"

    def __init__(self, main):
        """Build the basis/region controls and the plot."""
        super().__init__(main, nrows=1)

        self.dtype = QtWidgets.QComboBox()
        self.dtype.addItems(["dN", "dM", "dS", "dV"])
        self.dtype.setToolTip(
            "Distribution basis the deposited amount is integrated on: number "
            "(dN), mass (dM), surface (dS) or volume (dV)."
        )
        self.dtype.currentIndexChanged.connect(self.refresh)
        self.controls.addWidget(QtWidgets.QLabel("Basis:"))
        self.controls.addWidget(self.dtype)

        self.controls.addWidget(QtWidgets.QLabel("Regions:"))
        self.region_boxes = {}
        for key in _REGIONS:
            box = QtWidgets.QCheckBox(REGION_LABELS[key])
            box.setChecked(key != "total")
            box.stateChanged.connect(self.refresh)
            self.region_boxes[key] = box
            self.controls.addWidget(box)
        self.region_boxes["head"].setToolTip(
            "Nose, mouth, pharynx and larynx — where the coarsest particles stop."
        )
        self.region_boxes["tb"].setToolTip("Trachea and the bronchial airways.")
        self.region_boxes["alveolar"].setToolTip(
            "The gas-exchange region, where the finest particles reach."
        )
        self.region_boxes["total"].setToolTip(
            "The whole respiratory tract. ICRP 66 parameterises it separately, "
            "so it matches the sum of the other three only to within the ~3 % "
            "accuracy of the fits themselves."
        )

        self.inhalable = QtWidgets.QCheckBox("Inhalable")
        self.inhalable.setChecked(True)
        self.inhalable.setToolTip(
            "Count only the particles actually drawn into the airways (ICRP 66 "
            "inhalability). Untick to express the fractions relative to what is "
            "inhaled rather than to what is in the ambient air — the coarse end "
            "then looks much larger."
        )
        self.inhalable.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.inhalable)

        self.ambient = QtWidgets.QCheckBox("Show ambient")
        self.ambient.setToolTip(
            "Also draw the measured ambient concentration, so the deposited "
            "amount can be read as a share of what was in the air."
        )
        self.ambient.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.ambient)

        self.activity = QtWidgets.QComboBox()
        self.activity.currentIndexChanged.connect(self.refresh)
        self.controls.addWidget(QtWidgets.QLabel("Activity:"))
        self.controls.addWidget(self.activity)

        self.show_acts = QtWidgets.QCheckBox("Show activities")
        self.show_acts.setChecked(True)
        self.show_acts.setToolTip("Shade the activity periods behind the curves.")
        self.show_acts.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.show_acts)
        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        self.ax = self.figure.add_subplot(111)

    def _selected_regions(self) -> list[str]:
        """Ticked region keys, in drawing order."""
        return [k for k in _REGIONS if self.region_boxes[k].isChecked()]

    def _sync_activities(self) -> None:
        """Repopulate the activity combo, preserving the selection."""
        repopulate_combo(self.activity, self.obj.activities)

    def _plot_on(self, ax) -> None:
        """Compute and draw the deposited concentration per region onto ``ax``."""
        regions = self._selected_regions()
        if not regions:
            raise ValueError("Tick at least one region to plot.")

        dtype = self.dtype.currentText()
        dchar = dtype[-1].upper()
        inhalable = self.inhalable.isChecked()
        # The shared cache converts once (read-only); deposition_calc adds
        # columns to extra_data, so work on a copy.
        base, unit = self._converted_active(dtype)
        work = base.copy_self()
        for key in regions:
            work.deposition_calc(region=key, dtype=dtype, inhalable=inhalable)

        activity = self.activity.currentText()
        full = work.extra_data
        mask = work.data[activity].astype(bool).reindex(full.index, fill_value=False)
        dep = full.loc[mask]
        # Legend means are time-weighted and follow the zoom (GitHub #42).
        means = LegendMeans(ax, full.index, mask)

        ax.clear()
        x = dep.index
        for key in regions:
            label = f"DEP{dchar}_{key}"
            if label not in dep.columns:
                continue
            ax.plot(
                x,
                dep[label],
                color=_REGION_COLORS[key],
                lw=1.8,
                # Spell out "mean" (rather than "μ") so it is not mistaken for
                # the µ in µg/m³ already on the y-axis.
                label=means.add(REGION_LABELS[key], full[label], unit, ".3g"),
                # The total covers the other three, so dash it rather than
                # let it read as a fourth region alongside them.
                ls="--" if key == "total" else "-",
            )

        if self.ambient.isChecked():
            ambient = work.data["Total_conc"]
            ax.plot(
                x,
                ambient.loc[mask.to_numpy()],
                color="#888888",
                lw=1.0,
                alpha=0.8,
                ls=":",
                label=means.add(f"Ambient ({dtype})", ambient, unit, ".3g"),
            )

        ax.set_ylabel(f"Deposited {dtype}, {unit}")
        ax.set_xlabel("Time")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator())
        )
        handles, labels = ax.get_legend_handles_labels()
        if self.show_acts.isChecked():
            helpers.shade_activities(
                ax,
                self.obj,
                colors=self.main.project.activity_colors,
                legend=False,
                zorder=_ACTIVITY_ZORDER,
            )
            # After the curves, so LegendMeans (which rewrites entries by
            # index) still finds the curves first.
            for handle, label in helpers.activity_legend_handles(ax):
                handles.append(handle)
                labels.append(label)
        ax.legend(handles, labels, loc="upper right")
        self._legend_means = means  # Matplotlib keeps the callback weakly
        means.attach()

    def refresh(self) -> None:
        """Recompute and redraw the deposition time series."""
        if self.obj is None or not helpers.is_2d(self.obj):
            return
        self._sync_activities()
        try:
            self._plot_on(self.ax)
            self._sync_toolbar_home()
            self.canvas.draw_idle()
        except ValueError as exc:
            self._show_message(str(exc))
        except Exception:
            self._show_message(
                "Could not compute deposition:\n" + traceback.format_exc(limit=1)
            )

    def current_time_xlim(self):
        """Time-axis limits as date numbers, or None."""
        if self.ax.has_data():
            return self.ax.get_xlim()
        return None
