"""Aerodynamic vs optical comparison tab (correlated APS / :class:`Aerosol3d`).

Two linked panels: the top shows total concentration over time with a movable
time cursor; the bottom shows, for the selected time, a 3-D **bar** plot of the
correlated optical×aerodynamic distribution — one bar per (optical, aerodynamic)
size bin, its height *and* colour both the concentration (so it reads like a
surface with clearly separated, unequally sized bins). Drag the cursor on the
top panel to scan through time; the colour scale is fixed to the dataset's
global range so bars are comparable across times.

The APS's leading under-range ("<") catch-all bin is left out by default -- it
is not a sized bin and typically holds most of the counts, which flattens the
colour scale over everything else. "Show under-range bin" brings it back.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from ..qt import QtWidgets
from ._base import _PlotTab

_CMAP = "jet"  # match the 2-D heatmaps


class AeroOpticalTab(_PlotTab):
    """Time-cursor + 3-D bar view of a correlated APS record."""

    export_tag = "aero_optical"
    # The 3-D panel has its own drag-to-rotate navigation and the top panel a
    # time-cursor drag, so the shared cursor-zoom / right-drag-pan is left off.
    interactive_nav = False

    def __init__(self, main):
        """Build the (empty) controls and the two-panel figure with a cursor."""
        super().__init__(main, nrows=2)
        self.controls.addWidget(
            QtWidgets.QLabel("Drag the line on the top plot to pick a time.")
        )
        self.normalize = QtWidgets.QCheckBox("Normalize (dlogDp)")
        self.normalize.setToolTip(
            "Divide each cell by BOTH log bin widths — dN/(dlogDp_optical · "
            "dlogDp_aerodynamic) — so bins of unequal width are comparable. The "
            "top total-concentration panel stays on the raw counts."
        )
        self.normalize.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.normalize)

        self.under_range = QtWidgets.QCheckBox("Show under-range bin")
        self.under_range.setToolTip(
            "Include the APS's leading '<' catch-all bin — everything detected "
            "below the instrument's lower channel bound, lumped together. It is "
            "not a sized bin and usually holds most of the counts, so showing it "
            "flattens the colour scale over the bins of interest. Off by default."
        )
        self.under_range.stateChanged.connect(self.refresh)
        self.controls.addWidget(self.under_range)

        self.topdown = QtWidgets.QCheckBox("Top-down")
        self.topdown.setToolTip(
            "Look straight down the concentration axis, so the bars read as a "
            "plain aerodynamic x optical heat map. Untick to go back to the 3-D "
            "view (your rotation is remembered)."
        )
        self.topdown.stateChanged.connect(self._on_topdown)
        self.controls.addWidget(self.topdown)

        self.controls.addWidget(QtWidgets.QLabel("Colour scale:"))
        self.scale_mode = QtWidgets.QComboBox()
        self.scale_mode.addItem("Whole series", "series")
        self.scale_mode.addItem("This time step", "step")
        self.scale_mode.addItem("Manual", "manual")
        self.scale_mode.setToolTip(
            "What the colours (and bar heights) are scaled to.\n"
            "• Whole series — one scale for the whole record, so times are "
            "comparable as you drag the cursor.\n"
            "• This time step — rescaled to the shown time, which brings out "
            "structure at low-concentration times but makes times "
            "incomparable.\n"
            "• Manual — the limits you type below."
        )
        self.scale_mode.currentIndexChanged.connect(self._on_scale_mode)
        self.controls.addWidget(self.scale_mode)

        self.scale_min = QtWidgets.QLineEdit()
        self.scale_min.setPlaceholderText("min")
        self.scale_min.setFixedWidth(70)
        self.scale_min.setToolTip("Lower colour/height limit (Manual only).")
        self.scale_min.editingFinished.connect(self._on_scale_limits)
        self.controls.addWidget(self.scale_min)

        self.scale_max = QtWidgets.QLineEdit()
        self.scale_max.setPlaceholderText("max")
        self.scale_max.setFixedWidth(70)
        self.scale_max.setToolTip("Upper colour/height limit (Manual only).")
        self.scale_max.editingFinished.connect(self._on_scale_limits)
        self.controls.addWidget(self.scale_max)
        self._sync_scale_fields()

        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        # Constrained layout fights a 3-D axes + colorbar; place axes manually.
        self.figure.set_layout_engine("none")
        self._obj = None  # currently drawn correlated object
        self._times = None  # correlation time index
        self._total = None  # total concentration per time
        self._disp = None  # displayed matrix (raw or dlogDp-normalized)
        self._opt_edges = None
        self._aero_edges = None
        self._norm = None
        self._sm = None  # colorbar mappable, re-normed when the scale changes
        self._sel = 0  # selected time index
        self._cursor = None
        self._dragging = False
        # Remembered 3-D view angle, so redrawing on a cursor move (or toggling
        # top-down and back) does not throw away the user's rotation. Seeded
        # with Matplotlib's own 3-D default so the first untick looks right.
        self._view = (30.0, -60.0)
        self._was_topdown = False

        self.ax_top = None
        self.ax_bot = None
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

    def _obj3d(self):
        """Active parent object if it's a correlated APS, else None."""
        obj = self.main.active_obj
        return obj if getattr(obj, "is_correlated", False) else None

    # -- rendering ---------------------------------------------------------
    def refresh(self) -> None:
        """Rebuild both panels for the active correlated APS dataset."""
        obj = self._obj3d()
        self.figure.clear()
        self._cursor = None
        if obj is None:
            self._obj = None
            self.canvas.draw_idle()
            return

        if obj is not self._obj:
            self._sel = 0  # start at the first time for a newly shown dataset
        self._obj = obj
        # Only APS records carry an under-range catch-all bin.
        self.under_range.setEnabled(obj.under_range_bin is not None)
        # The data object owns the reshape, the physical total and the optional
        # dlogDp normalization; the tab only renders the resulting cube.
        cube = obj.correlation_cube(
            normalize=self.normalize.isChecked(),
            include_under_range=self.under_range.isChecked(),
        )
        self._times = cube.times
        self._total = cube.total
        self._opt_edges = cube.optical_edges
        self._aero_edges = cube.aero_edges
        self._disp = cube.values
        self._sel = min(self._sel, len(self._times) - 1)
        self._norm = self._current_norm()

        self.ax_top = self.figure.add_axes([0.10, 0.72, 0.78, 0.22])
        self.ax_bot = self.figure.add_axes([0.02, 0.02, 0.86, 0.62], projection="3d")
        # One shared colorbar for the bar heights/colours. Its norm is swapped
        # in place when the scale mode is "This time step".
        self._sm = ScalarMappable(norm=self._norm, cmap=_CMAP)
        self._sm.set_array([])
        self.figure.colorbar(
            self._sm,
            ax=self.ax_bot,
            pad=0.08,
            shrink=0.7,
            label=self._conc_label(obj),
        )

        self._draw_top()
        self._draw_bottom()
        self._sync_toolbar_home()
        self.canvas.draw_idle()

    # -- colour / height scaling ------------------------------------------
    def _scale_mode(self) -> str:
        """Current scaling mode key ("series" / "step" / "manual")."""
        return self.scale_mode.currentData() or "series"

    def _sync_scale_fields(self) -> None:
        """Only the manual mode takes typed limits."""
        manual = self._scale_mode() == "manual"
        self.scale_min.setEnabled(manual)
        self.scale_max.setEnabled(manual)

    def _current_norm(self) -> Normalize:
        """Normalize for the current mode, falling back to the series range.

        The upper limit is also the height the z-axis is drawn to, so bars stay
        comparable between time steps in every mode except "This time step".
        """
        if self._disp is None or not self._disp.size:
            return Normalize(vmin=0.0, vmax=1.0)
        mode = self._scale_mode()
        if mode == "manual":
            lo = self._typed(self.scale_min)
            hi = self._typed(self.scale_max)
            if lo is None:
                lo = 0.0
            if hi is not None and hi > lo:
                return Normalize(vmin=lo, vmax=hi)
            # An unusable pair falls back to the series range rather than
            # silently drawing nothing.
        if mode == "step":
            vmax = np.nanmax(self._disp[self._sel])
        else:
            vmax = np.nanmax(self._disp)
        return Normalize(vmin=0.0, vmax=float(vmax) if vmax > 0 else 1.0)

    @staticmethod
    def _typed(edit) -> float | None:
        """Parse a limit field, or None when blank/unparseable."""
        text = edit.text().strip().replace(",", ".")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def _on_scale_mode(self) -> None:
        """Scale mode changed: re-enable the fields and rescale."""
        self._sync_scale_fields()
        self._rescale()

    def _on_scale_limits(self) -> None:
        """A manual limit was typed."""
        if self._scale_mode() == "manual":
            self._rescale()

    def _rescale(self) -> None:
        """Recompute the norm and redraw the bottom panel and its colorbar."""
        if self._disp is None:
            return
        self._norm = self._current_norm()
        if self._sm is not None:
            self._sm.set_norm(self._norm)
        self._draw_bottom()
        self.canvas.draw_idle()

    def _on_topdown(self) -> None:
        """Switch between the straight-down heat-map view and the 3-D view."""
        if self._disp is None:
            return
        self._draw_bottom()
        self.canvas.draw_idle()

    def _conc_label(self, obj) -> str:
        """Colourbar label reflecting whether the cells are dlogDp-normalized."""
        if self.normalize.isChecked():
            return f"dN / (dlogDp_opt · dlogDp_aero)  ({obj.unit})"
        return f"Concentration ({obj.unit})"

    def _draw_top(self) -> None:
        """Total concentration vs time with the draggable time cursor."""
        ax = self.ax_top
        ax.clear()
        ax.plot(self._times, self._total, "-", lw=1.0, color="#4c72b0")
        ax.set_ylabel(f"Total\n({self._obj.unit})", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator())
        )
        ax.tick_params(labelsize=8)
        self._cursor = ax.axvline(
            self._times[self._sel], color="crimson", lw=1.6, picker=5
        )

    def _draw_bottom(self) -> None:
        """3-D bar plot of the aerodynamic×optical distribution at the cursor."""
        ax = self.ax_bot
        # ax.clear() resets the camera, so remember where the user left it --
        # but only when the view on screen is their own rotation, not the
        # top-down one we forced, or unticking would "restore" top-down.
        if not self._was_topdown and ax.figure is not None:
            self._view = (ax.elev, ax.azim)
        self._was_topdown = self.topdown.isChecked()
        ax.clear()
        if self._scale_mode() == "step":
            # Only this mode depends on which time is shown.
            self._norm = self._current_norm()
            if self._sm is not None:
                self._sm.set_norm(self._norm)
        # Aerodynamic on x, optical on y -- the same way round in the 3-D and
        # the top-down view, so ticking Top-down changes the camera and nothing
        # else. The cube is stored (optical, aero), hence the transpose.
        mat = self._disp[self._sel].T  # (n_aero, n_optical)
        xe = np.log10(self._aero_edges)  # aerodynamic on x
        ye = np.log10(self._opt_edges)  # optical on y
        xs, ys, zs, dxs, dys, dzs, colors = [], [], [], [], [], [], []
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isfinite(v) or v <= 0:
                    continue
                xs.append(xe[i])
                ys.append(ye[j])
                zs.append(0.0)
                dxs.append(xe[i + 1] - xe[i])
                dys.append(ye[j + 1] - ye[j])
                dzs.append(v)
                colors.append(v)
        if dzs:
            cmap = ScalarMappable(norm=self._norm, cmap=_CMAP).to_rgba(colors)
            ax.bar3d(xs, ys, zs, dxs, dys, dzs, color=cmap, shade=True)
        self._log_ticks(ax.set_xticks, ax.set_xticklabels, self._aero_edges)
        self._log_ticks(ax.set_yticks, ax.set_yticklabels, self._opt_edges)
        # Pin the axes to the bin range *after* the ticks: on a 3-D axis
        # set_xticks widens the view limits to cover the ticks, which is what
        # pushed the diameter axes out to whole decades (100 nm ... 100 um) with
        # the bars squeezed into the middle. bar3d also autoscales to only the
        # bars populated at this time step, so without pinning the axes moved
        # as the cursor did and successive times could not be compared.
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(ye[0], ye[-1])
        ax.set_zlim(self._norm.vmin, self._norm.vmax)
        ax.set_xlabel("Aerodynamic Ø (nm)", fontsize=8)
        ax.set_ylabel("Optical Ø (nm)", fontsize=8)
        if self.normalize.isChecked():
            zlabel = "Norm. conc."
        else:
            zlabel = f"Conc. ({self._obj.unit})"
        ax.set_zlabel(zlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(
            f"t = {self._times[self._sel].strftime('%Y-%m-%d %H:%M:%S')}", fontsize=9
        )
        if self.topdown.isChecked():
            # Straight down the concentration axis: the bars read as a plain
            # aerodynamic x optical heat map, coloured by the same scale.
            ax.view_init(elev=90, azim=-90)
            ax.set_zticks([])
            ax.set_zlabel("")
        elif self._view is not None:
            ax.view_init(elev=self._view[0], azim=self._view[1])

    @staticmethod
    def _log_ticks(set_ticks, set_labels, values) -> None:
        """Log ticks (labelled in nm) on a log₁₀-valued 3-D axis.

        1-2-5 per decade, kept inside the data range. An APS spans well under
        two decades, so plain decade ticks would leave a pinned axis with two
        labels on it.
        """
        lo, hi = float(values.min()), float(values.max())
        decades = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
        ticks = [
            m * 10.0**d for d in decades for m in (1, 2, 5) if lo <= m * 10.0**d <= hi
        ]
        if len(ticks) < 2:  # a range narrower than one 1-2-5 step
            ticks = [lo, hi]
        set_ticks(np.log10(ticks))
        set_labels([f"{t:g}" for t in ticks])

    # -- time-cursor dragging ---------------------------------------------
    def _on_press(self, event) -> None:
        if event.inaxes is self.ax_top and event.xdata is not None:
            self._dragging = True
            self._set_time(event.xdata)

    def _on_motion(self, event) -> None:
        if self._dragging and event.inaxes is self.ax_top and event.xdata is not None:
            self._set_time(event.xdata)

    def _on_release(self, _event) -> None:
        self._dragging = False

    def _set_time(self, xdata) -> None:
        """Snap the cursor to the nearest time and redraw the bottom panel."""
        if self._times is None or self._cursor is None:
            return
        target = mdates.num2date(xdata).replace(tzinfo=None)
        idx = int(np.argmin(np.abs(self._times.to_numpy() - np.datetime64(target))))
        if idx == self._sel:
            return
        self._sel = idx
        self._cursor.set_xdata([self._times[idx], self._times[idx]])
        self._draw_bottom()
        self.canvas.draw_idle()
