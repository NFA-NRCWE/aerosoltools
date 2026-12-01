"""Public class for DiSCmini personal dosimeters (:class:`DiSCmini`).

The DiSCmini reports particle **number** concentration (kept as the primary
:attr:`total_concentration`), a mean particle :attr:`size`, and lung-deposited
surface area :attr:`ldsa`. It is a particle instrument, so it composes plain
:class:`Aerosol1D` and only adds typed accessors for its extra channels.
"""
from __future__ import annotations
from typing import Any, Optional, Sequence, cast

from .aerosol1d import Aerosol1D

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


# from matplotlib.axes import Axes
# from matplotlib.colors import LogNorm, Normalize
# from matplotlib.figure import Figure
# from numpy.typing import NDArray

from ._core import _shading

class Ranger(Aerosol1D):
    """Ranger PM number / size / LDSA time series.

    Args:
        dataframe (pandas.DataFrame): Input data with a time column/index and
            ``PM1``, ``PM2.5``, ``PMrsp``, ``PM10`` and ``TSP`` columns.
            All values in µg/m³.
    Attributes:
        size (pandas.Series): Mean particle size (nm).
        ldsa (pandas.Series): Lung-deposited surface area (nm²/cm³).
    """

    #: Primary summary metrics (see ``available_metrics``): number + LDSA.
    _primary_metric_keys = ("PM1", "PMrsp","TSP")

    
    def plot_PM_timeseries(
        self,
        PM_values: list[str] | None = None,
        activity: str = "All data",
        fraction: bool = False,
        cumulative: bool = False,
        mark_activities: bool | Sequence[str] = False,
        ax=None,
    ):
        """Plot time series of one or more size-selective Pₓ metrics.

        Args:
            PM_values (list[float]): Cut diameters in µm defining the
                Pₓ series to compute (for example [0.5, 2.5, 10]).
            dtype (str): Base distribution type for Pₓ evaluation, one of
                "dN", "dS", "dV", "dM". Defaults to "dM" (mass-based).
            activity (str): Name of the activity mask selecting which time
                steps to plot. Must be a boolean column in data.
            fraction (bool): If False (default), plot Pₓ in absolute
                units and stack bands between successive PM_values. If
                True, plot the largest Pₓ on the primary axis and the
                fractional contributions of each Pₓ on a secondary axis.
            cumulative (bool): Controls how bands/legend values are
                interpreted:

                    * False: legend reports band-wise contributions between
                      successive PM_values (for example PM10 − PM2.5).
                    * True: legend reports cumulative Pₓ at each cut
                      (for example PM2.5, PM10).
            ax (matplotlib.axes.Axes | None): Axis to plot into. If None,
                a new figure and axes are created.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The
                figure and primary axes. When fraction=True, a secondary
                y-axis for fractions is also created.

        Raises:
            Exception: If the number of PM_values exceeds the internal
                color palette. Reduce PM_values or extend the color list.
            KeyError: If activity is not a defined mask column in data.
                Check data.columns and mark_activities/Peak_finder calls.
            ValueError: If dtype is not one of "dN", "dS", "dV", "dM".

        Notes:
            Detailed description:
                The method works on a converted copy of the data (using
                dtype_converter) to compute Pₓ series for each requested
                cut diameter via PM_calc. It then restricts to the chosen
                activity and draws either stacked absolute bands or
                fractional contributions relative to the largest Pₓ. Mean
                ± standard deviation for each series (or band) are shown
                in the legend for quick comparison.

            Theory:
                Pₓ metrics reflect the contribution of different size
                ranges to overall exposure, following EN 481 / ISO 7708
                penetration curves for the chosen base distribution.
                Visualising absolute vs fractional Pₓ helps understand
                whether coarse or fine particles dominate during a task.

        Examples:
            Examine how PM0.5, PM2.5 and PM10 evolve during a shift:

            .. code-block:: python

                fig, ax = elpi.plot_PM_timeseries(
                    PM_values=[0.5, 2.5, 10],
                    dtype="dM",
                    activity="All data",
                    fraction=False,
                )
        """

        if PM_values is None:
            PM_values = ['PM1', 'PM2.5', 'PM10']

        # Color palette for stacking PM bands
        colors = [
            "brown",
            "chocolate",
            "darkorange",
            "gold",
            "olive",
            "darkgreen",
            "teal",
            "deepskyblue",
            "darkblue",
        ]
        if len(PM_values) > len(colors):
            raise Exception(
                "Number of PM values are above the limit. Reduce the number of PM-values"
            )

        # Work on a copy to avoid modifying base distributions
        data_copy = self.copy_self()

        # Restrict to selected activity
        mask = self.data[activity]
        PM_data = data_copy._data.loc[mask]

        # Create figure/axes. Tick and legend font sizes come from the shared
        # rcParams set on import (see aerosoltools.aerosol1d), so this figure
        # matches the rest of the library instead of hardcoding sizes.
        # figure, ax = plt.subplots()
        new_fig_created = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
            new_fig_created = True
        else:
            fig = ax.figure
            
        # Highlight activities (shared helper; "All data" excluded unless asked).
        if mark_activities and hasattr(self, "_activity_periods"):
            selected = _shading.resolve_activities(
                self._activity_periods, mark_activities
            )
            _shading.shade_activities(ax, self._activity_periods, selected, zorder=1)
            # Clip x-axis to actual data range
            left = float(mdates.date2num(self.time.min()))
            right = float(mdates.date2num(self.time.max()))
            ax.set_xlim(left, right)

        # Fractional mode: total on primary axis, fractions on secondary axis
        if fraction:
            # total_name = 
            total = PM_data['TSP']
            ax.plot(total, color="k", label="Total", lw=3)

            ax2 = ax.twinx()
            for i, pm in enumerate(PM_values):
                # Safe ratio
                ratio = PM_data[pm].where(total != 0, np.nan) / total.where(
                    total != 0, np.nan
                )

                if i == 0:
                    avg, sd = float(PM_data[pm].mean()), float(PM_data[pm].std())
                    ax2.fill_between(
                        self.time[mask],
                        ratio,
                        alpha=0.75,
                        color=colors[i],
                        label=f"{pm}: {avg:.2f}±{sd:.2f}",
                        zorder=3
                    )
                else:
                    pm_1 = f"{PM_values[i-1]}"
                    if cumulative:
                        avg, sd = float(PM_data[pm].mean()), float(PM_data[pm].std())
                        ax2.fill_between(
                            self.time[mask],
                            PM_data[pm_1].where(total != 0, np.nan)
                            / total.where(total != 0, np.nan),
                            ratio,
                            alpha=0.75,
                            color=colors[i],
                            label=f"{pm}: {avg:.2f}±{sd:.2f}",
                            zorder=3
                        )
                    else:
                        band = PM_data[pm] - PM_data[pm_1]
                        avg, sd = float(band.mean()), float(band.std())
                        ax2.fill_between(
                            self.time[mask],
                            PM_data[pm_1].where(total != 0, np.nan)
                            / total.where(total != 0, np.nan),
                            ratio,
                            alpha=0.75,
                            color=colors[i],
                            label=f"{pm}: {avg:.2f}±{sd:.2f}",
                            zorder=3
                        )

            ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax2.set_ylim(0, 1)
            ax2.set_ylabel("PM fraction")
            ax2.legend(
                loc="best",
                title=f"Average values ({data_copy.unit[pm]})",
            )
        else:
            for i, pm in enumerate(PM_values):
                if i == 0:
                    avg, sd = float(PM_data[pm].mean()), float(PM_data[pm].std())
                    ax.fill_between(
                        self.time[mask],
                        PM_data[pm],
                        alpha=1,
                        color=colors[i],
                        label=f"{pm}: {avg:.2f}±{sd:.2f}",
                        zorder=3
                    )
                else:
                    pm_1 = f"{PM_values[i-1]}"
                    if cumulative:
                        avg, sd = float(PM_data[pm].mean()), float(PM_data[pm].std())
                        ax.fill_between(
                            self.time[mask],
                            PM_data[pm_1],
                            PM_data[pm],
                            color=colors[i],
                            label=f"{pm}: {avg:.2f}±{sd:.2f}",
                            zorder=3
                        )
                    else:
                        band = PM_data[pm] - PM_data[pm_1]
                        avg, sd = float(band.mean()), float(band.std())
                        ax.fill_between(
                            self.time[mask],
                            PM_data[pm_1],
                            PM_data[pm],
                            color=colors[i],
                            label=f"{pm}: {avg:.2f}±{sd:.2f}",
                            zorder=3
                        )
            ax.legend(
                loc="best",
                title=f"Average values ({data_copy.unit[pm]})",
                title_fontsize=15,
            )

        ax.set_ylim(0)
        ax.set_ylabel(f"PM, {data_copy.unit[pm]}")
        loc = mdates.AutoDateLocator()
        fmt = mdates.ConciseDateFormatter(loc)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(fmt)

        if new_fig_created:
            fig.tight_layout()

        return fig, ax
        # return ax.figure, ax