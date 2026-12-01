"""Plotting for 1D aerosol data (total-concentration time series)."""

from __future__ import annotations

from typing import Sequence, Union

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from . import _shading
from ._labels import channel_label


class Plot1DMixin:
    """Plot the total-concentration time series."""

    def plot_total_conc(
        self,
        ax: Axes | None = None,
        mark_activities: bool | Sequence[str] = False,
        parameter: Union[int, str] = 0,
        activity_colors: dict | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot a selected scalar channel versus time for a multi-channel
        object.

        Args:
            ax (matplotlib.axes.Axes | None, optional):
                Existing Matplotlib axes to draw on. If ``None``, a new figure
                and axes are created. Defaults to ``None``.
            mark_activities (bool | Sequence[str], optional):
                Control highlighting of activity periods defined on the object:

                * ``False`` – no shading (default).
                * ``True`` – shade all activities except ``"All data"``.
                * sequence of str – shade only the named activities.

            parameter (int | str, optional):
                Index or column name of the signal to plot. If ``int``, it is
                interpreted as a positional index into :attr:`data.columns`. If
                ``str``, it is treated as a column label. Defaults to ``0``.
            activity_colors (dict | None, optional):
                ``{activity name: colour}`` overriding the shading colours that
                would otherwise be taken in turn from
                :data:`~aerosoltools._core._shading.ACTIVITY_PALETTE`. Only the
                activities you name are affected.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
                The figure and axes containing the time-series plot.

        Raises:
            LookupError:
                If ``parameter`` does not correspond to a valid column index or
                column label.

        Notes:
            Detailed description:
                This method overrides :meth:`Aerosol1D.plot_total_conc` to allow
                plotting of *any* scalar column stored in :attr:`data`, not only
                ``"Total_conc"``. It is particularly useful when an instrument
                logs multiple scalar metrics alongside time.

                Internally, the method:

                * Resolves ``parameter``:

                  - if an integer, it is used as a positional index into
                    :attr:`data.columns`,
                  - if a string, it must match a column label.

                * Creates or reuses a Matplotlib axes (depending on ``ax``).
                * Plots the selected column against the object’s time index.
                * Configures the x-axis with a concise datetime formatter via
                  :mod:`matplotlib.dates`.
                * Labels the y-axis: a particle instrument's total
                  concentration by its base dtype and unit (``"dN, cm⁻³"``);
                  any other channel by its own name, plus its own unit when
                  one is on record (``"PM2.5, µg/m³"``, ``"LDSA, nm²/cm³"``,
                  ``"Sample Length, s"``). A gas monitor's main series is
                  named by its gas (``"Cl₂, ppm"``).

                * Optionally shades activity periods defined by
                  :meth:`Aerosol1D.mark_activities` when ``mark_activities`` is
                  ``True`` or a list of activity names. Each activity receives
                  a distinct colour, and overlapping shaded regions are clipped
                  to the data’s time extent.

                * Calls ``fig.tight_layout()`` when it creates the figure to
                  ensure margins and labels do not overlap.

        Examples:
            A typical use is to visualise one of several channels stored in
            a multi-channel object, optionally with activity periods
            highlighted:

            .. code-block:: python

                import aerosoltools as at

                # Suppose 'alt' is a multi-channel object with columns: ["LDSA", "Flow", "Flag"]
                alt = at.load_partector_file("data/Partector_log.txt")

                # Plot LDSA with activity shading
                fig, ax = alt.plot_total_conc(
                    parameter="LDSA",
                    mark_activities=True,
                )

                # Plot Flow on existing axes without activity shading
                fig2, ax2 = plt.subplots()
                alt.plot_total_conc(ax=ax2, parameter="Flow", mark_activities=False)
        """
        # Resolve which column to use based on the requested parameter.
        if isinstance(parameter, int):
            if parameter >= len(self.data.columns):
                raise LookupError("Chosen parameter is invalid")
            parameter = self.data.columns[parameter]
        elif isinstance(parameter, str):
            if parameter not in self._data and parameter not in self._extra_data:
                raise LookupError(f"Chosen parameter '{parameter}' is invalid")
        else:
            raise LookupError("Chosen parameter is invalid")

        new_fig_created = False

        # Create or reuse axes.
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 5))
            new_fig_created = True
        else:
            fig = ax.figure

        # Plot the selected data column against time.
        if parameter in self._data:
            ax.plot(self.time, self.data[parameter], linestyle="-", zorder=3)
        elif parameter in self._extra_data:
            ax.plot(self.time, self.extra_data[parameter], linestyle="-", zorder=3)
        else:
            raise KeyError(f"Parameter '{parameter}' not found in data or extra_data")

        # Format x-axis as dates.
        locator = mdates.AutoDateLocator()
        formatter = mdates.ConciseDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

        ax.set_xlabel("Time")

        # The total concentration by its dtype; any other channel by its own
        # name and unit — the dtype/unit describe the primary series only.
        ax.set_ylabel(channel_label(self, parameter))
        ax.grid(True)

        # Optionally highlight activity periods as shaded regions (shared helper
        # so the 1D/2D plots and the GUI shade identically).
        if mark_activities and hasattr(self, "_activity_periods"):
            selected = _shading.resolve_activities(
                self._activity_periods, mark_activities
            )
            _shading.shade_activities(
                ax,
                self._activity_periods,
                selected,
                zorder=1,
                colors=activity_colors,
            )

            # Clamp x-limits to the actual data range.
            left = float(mdates.date2num(self.time.min()))
            right = float(mdates.date2num(self.time.max()))
            ax.set_xlim(left, right)

        if new_fig_created:
            fig.tight_layout()  # type: ignore[call-arg]

        return fig, ax  # type: ignore[return-value]
