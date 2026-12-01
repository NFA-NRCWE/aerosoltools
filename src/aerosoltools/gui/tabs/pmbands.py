"""Stacked PM-bands tab (Aerosol2D)."""

from __future__ import annotations

import traceback

import matplotlib.dates as mdates

from ..logic import helpers
from ..qt import QtWidgets
from ..view.widgets import repopulate_combo
from ._base import _PlotTab
from ._zoommeans import LegendMeans

#: Activity spans sit behind the bands/curves (fills are at zorder 1).
_ACTIVITY_ZORDER = 0.6

#: A categorical, high-contrast palette (Okabe–Ito, colour-blind safe) so the
#: bands stay easy to tell apart — unlike the old pale diverging scheme whose
#: middle colours (and the first band's edge) looked alike.
_BAND_COLORS = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#D55E00",  # vermilion
    "#F0E442",  # yellow
    "#666666",  # grey
]


class PMBandsTab(_PlotTab):
    """Stacked size-selective Pₓ bands over time.

    Reuses the library's ``dtype_converter`` + ``PM_calc`` on a working copy for
    the numerics, then renders the stacked bands on the embedded axis.
    """

    export_tag = "pm_bands"

    def __init__(self, main):
        """Build the PM-bands controls and plot."""
        super().__init__(main, nrows=1)

        self.dtype = QtWidgets.QComboBox()
        self.dtype.addItems(["dM", "dN", "dS", "dV"])
        self.dtype.setToolTip(
            "Distribution basis the Pₓ bands are computed on: mass (dM), number "
            "(dN), surface (dS) or volume (dV)."
        )
        self.dtype.currentIndexChanged.connect(self.refresh)
        self.controls.addWidget(QtWidgets.QLabel("Basis:"))
        self.controls.addWidget(self.dtype)

        self.values = QtWidgets.QLineEdit("0.5, 2.5, 10")
        self.values.setFixedWidth(140)
        self.values.setToolTip(
            "Comma-separated cut diameters in µm (e.g. 0.5, 2.5, 10). Each gives a "
            "size-selective fraction such as PM2.5 = mass below 2.5 µm."
        )
        self.values.editingFinished.connect(self.refresh)
        self.controls.addWidget(QtWidgets.QLabel("Cut-offs (µm):"))
        self.controls.addWidget(self.values)

        self.cumulative = QtWidgets.QCheckBox("Cumulative")
        self.cumulative.setToolTip(
            "Stack cumulative fractions (each band is everything below its cut-off) "
            "instead of independent size bands between successive cut-offs."
        )
        self.cumulative.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.cumulative)

        self.activity = QtWidgets.QComboBox()
        self.activity.currentIndexChanged.connect(self.refresh)
        self.controls.addWidget(QtWidgets.QLabel("Activity:"))
        self.controls.addWidget(self.activity)

        self.show_acts = QtWidgets.QCheckBox("Show activities")
        self.show_acts.setChecked(True)
        self.show_acts.setToolTip("Shade the activity periods behind the bands.")
        self.show_acts.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.show_acts)
        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        self.ax = self.figure.add_subplot(111)

    def _parse_values(self) -> list[float]:
        """Parse the comma-separated cut-off field into sorted floats."""
        out: list[float] = []
        for part in self.values.text().split(","):
            part = part.strip()
            if not part:
                continue
            try:
                out.append(float(part))
            except ValueError:
                continue
        return sorted(out)

    def _sync_activities(self) -> None:
        """Repopulate the activity combo, preserving the selection."""
        repopulate_combo(self.activity, self.obj.activities)

    def _plot_on(self, ax) -> None:
        """Compute and draw the stacked Pₓ bands onto ``ax``."""
        values = self._parse_values()
        if not values:
            raise ValueError("Enter one or more numeric cut-off diameters (µm).")

        dtype = self.dtype.currentText()
        dchar = dtype[-1]
        # The shared cache converts once (read-only); pm_calc adds Pₓ columns, so
        # work on a copy.
        base, unit = self._converted_active(dtype)
        work = base.copy_self()
        for pm in values:
            work.pm_calc(dtype=dtype, PM=pm)
        activity = self.activity.currentText()
        full = work.extra_data
        mask = work.data[activity].astype(bool).reindex(full.index, fill_value=False)
        pm_data = full.loc[mask]
        # Legend means are time-weighted and follow the zoom (GitHub #42).
        means = LegendMeans(ax, full.index, mask)

        ax.clear()
        x = pm_data.index
        labels = [f"P{dchar}{v:g}" for v in values]
        cmap = _BAND_COLORS
        present = [(i, lab) for i, lab in enumerate(labels) if lab in pm_data.columns]
        # Legend entries in size order, smallest first, in both modes (the
        # drawing order can differ; see below).
        legend = []

        if self.cumulative.isChecked():
            # Stacked cumulative areas: 0→Pₓ₀, Pₓ₀→Pₓ₁, …  (top of stack = total).
            # Each layer also gets a crisp top outline in its own colour so the
            # boundaries between stacked bands read clearly. Each label carries
            # the mean of its cumulative value (everything below the cut-off).
            prev = None
            for i, label in present:
                series = pm_data[label]
                lower = 0 if prev is None else prev
                color = cmap[i % len(cmap)]
                fill = ax.fill_between(x, lower, series, color=color, alpha=0.85)
                ax.plot(x, series, color=color, lw=1.4, alpha=0.95)
                legend.append((fill, means.add(label, full[label], unit, ".2g")))
                prev = series
        else:
            # Differential bands, each drawn from zero so the concentration in
            # each size range is shown independently. Tallest band first (drawn
            # at the back); every band also gets a full-opacity outline so a
            # large-particle curve is never lost behind a dominant smaller one.
            # The drawing order is fixed by the full-range mean: zooming only
            # changes the label text, never which curve is in front. The
            # smallest band is everything below the first cut-off, so it is
            # simply named after it ("PM0.5", not "0–PM0.5").
            bands = []
            prev_label = None
            for i, label in present:
                if prev_label is None:
                    band = full[label]
                    rng = label
                else:
                    band = full[label] - full[prev_label]
                    rng = f"{prev_label}–{label}"
                bands.append((i, rng, band))
                prev_label = label
            lines = {}
            for i, _rng, band in sorted(bands, key=lambda t: -means.mean(t[2])):
                shown = band.loc[mask]
                color = cmap[i % len(cmap)]
                ax.fill_between(x, 0, shown, color=color, alpha=0.30)
                (lines[i],) = ax.plot(x, shown, color=color, lw=1.8)
            # Spell out "mean" (rather than "μ") so it isn't mistaken for the µ in
            # µg/m³ already shown on the y-axis.
            legend = [
                (lines[i], means.add(rng, band, unit, ".2g")) for i, rng, band in bands
            ]

        ax.set_ylabel(f"P{dchar}, {unit}")
        ax.set_xlabel("Time")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator())
        )
        if self.show_acts.isChecked():
            helpers.shade_activities(
                ax,
                self.obj,
                colors=self.main.project.activity_colors,
                legend=False,
                zorder=_ACTIVITY_ZORDER,
            )
            # After the bands, so LegendMeans (which rewrites entries by
            # index) still finds the bands first.
            legend += helpers.activity_legend_handles(ax)
        if legend:
            handles, texts = zip(*legend)
            ax.legend(handles, texts, loc="upper right")
        self._legend_means = means  # Matplotlib keeps the callback weakly
        means.attach()

    def refresh(self) -> None:
        """Recompute and redraw the stacked PM bands."""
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
                "Could not compute PM bands:\n" + traceback.format_exc(limit=1)
            )

    def current_time_xlim(self):
        """Time-axis limits as date numbers, or None."""
        if self.ax.has_data():
            return self.ax.get_xlim()
        return None
