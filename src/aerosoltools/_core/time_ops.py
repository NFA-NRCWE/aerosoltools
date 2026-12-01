"""Time-axis operations for 1D/2D aerosol data: crop, rebin, shift, smooth."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Callable, Optional, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # avoid a circular import at runtime; only for type hints
    from ..aerosol1d import Aerosol1D

DateLike = Union[dt.datetime, pd.Timestamp]

#: Columns that hold directions in degrees (e.g. a weather station's wind
#: direction). :meth:`TimeOpsMixin.timerebin` averages them as directions.
DIRECTION_COLUMNS: tuple[str, ...] = ("W_direction",)


def circular_mean_deg(values: pd.Series, freq: str) -> pd.Series:
    """Average directions in degrees per time step, as directions.

    The mean of 350° and 10° is 0°, not 180°: each value becomes a unit
    vector, the vectors are averaged, and the result is the vector's angle
    (0-360°). A step with no values is NaN, as is one whose vectors cancel
    exactly (e.g. 90° and 270°).

    Args:
        values (pandas.Series): Directions in degrees on a DatetimeIndex.
        freq (str): pandas offset alias of the time step.

    Returns:
        pandas.Series: The mean direction per time step.
    """
    rad = np.deg2rad(pd.to_numeric(values, errors="coerce").astype(float))
    sin = np.sin(rad).resample(freq).mean()
    cos = np.cos(rad).resample(freq).mean()
    mean = np.rad2deg(np.arctan2(sin, cos)) % 360
    return mean.where(np.hypot(sin, cos) > 1e-9)


class TimeOpsMixin:
    """Crop, rebin, shift and smooth the time axis."""

    def timecrop(
        self,
        start: Optional[Union[str, pd.Timestamp]] = None,
        end: Optional[Union[str, pd.Timestamp]] = None,
        inplace: bool = True,
        focus: bool = True,
        crop_extra: bool = True,
    ) -> "Aerosol1D":
        """Crop the time axis to include or exclude a time interval.

        Args:
            start (str | pandas.Timestamp | None): Start of the interval.
                If None, cropping starts at the first timestamp.
            end (str | pandas.Timestamp | None): End of the interval.
                If None, cropping ends at the last timestamp.
            inplace (bool): If True, modify the current object and return
                it. If False, return a cropped deep copy.
            focus (bool): If True, keep only the interval [start, end].
                If False, remove that interval and keep data before start
                and after end.
            crop_extra (bool): If True, also crop extra_data to the same
                time mask (when inplace=True or on the copy).

        Returns:
            Aerosol1D: The cropped object (self when inplace=True, or a
                new instance when inplace=False).

        Raises:
            ValueError: May be raised by pandas.to_datetime if start or
                end strings cannot be parsed. Check the date format
                (for example "YYYY-MM-DD HH:MM:SS").

        Notes:
            Detailed description:
                A boolean mask is built over the current time index based
                on start and end. Depending on focus, this mask either
                selects or removes the specified interval. All columns in
                self.data are subset accordingly. When crop_extra is True,
                extra_data is cropped using the same mask, keeping time
                alignment between main and extra channels.

        Examples:
            Drop a calibration period at the start of a measurement:

            .. code-block:: python

                data.timecrop(end="2025-01-24 09:00", focus=False)
                data.plot_total_conc()
        """

        mask = pd.Series(True, index=self.time)
        if start is not None:
            mask &= self.time >= pd.to_datetime(start)
        if end is not None:
            mask &= self.time <= pd.to_datetime(end)
        if not focus:
            mask = ~mask

        target = self if inplace else self.copy_self()
        target._data = target._data.loc[mask]
        if crop_extra and len(target._extra_data) > 0:
            target._extra_data = target._extra_data.loc[mask]
        # Derived columns are NOT invalidated: cropping subsets extra_data by the
        # same mask, so a cached MASS/Pₓ stays correct at the kept timestamps.
        return target

    def timerebin(
        self,
        freq: str = "s",
        start: Optional[DateLike] = None,
        end: Optional[DateLike] = None,
        method: Union[str, Callable] = "mean",
        inplace: bool = True,
    ) -> "Aerosol1D":
        """Resample the time series to a new regular frequency.

        Args:
            freq (str): Target sampling interval as a pandas offset alias
                (for example "30s", "1min", "5min", "1H"). Defaults to "s".
            start (datetime | pandas.Timestamp | None): Optional start time
                for the resampling window. If None, the first timestamp is
                used.
            end (datetime | pandas.Timestamp | None): Optional end time for
                the resampling window. If None, the last timestamp is used.
            method (str | Callable): Aggregation function for numeric
                columns. Any aggregation accepted by pandas.DataFrame.resample
                (for example "mean", "sum", "median") or a custom callable.
            inplace (bool): If True, update this object and return it. If
                False, leave this instance unchanged and return a rebinned
                deep copy.

        Returns:
            Aerosol1D: The rebinned object (self when inplace=True, or a
                new instance otherwise) with a regular DatetimeIndex and
                resampled main and extra data.

        Raises:
            ValueError: May be raised by pandas if freq is not a valid
                offset alias or if start/end cannot be interpreted as
                timestamps.

        Notes:
            Detailed description:
                Numeric columns in self.data are resampled using the chosen
                method; with ``"mean"``, a direction column (see
                :data:`DIRECTION_COLUMNS`, e.g. ``"W_direction"``) gets the
                direction mean of :func:`circular_mean_deg` instead, so 350°
                and 10° average to 0°. Boolean columns are aggregated with a logical
                maximum so that any True within a time step keeps it True; a
                time step with no original samples is False. The resulting
                DataFrame is reindexed to a fully regular time grid between
                the floored start and end times. Extra data, if present, are
                resampled in the same way and aligned to the new index.
                Activities are then re-marked from their stored periods on the
                new grid, so an empty time step inside a gap is part of an
                activity only if one of its periods covers it, and "All data"
                covers every row.

        Examples:
            Convert a high‑frequency logger to 1‑minute averages:

            .. code-block:: python

                data.timerebin(freq="1min", method="mean")
                data.plot_total_conc()
        """

        # Select numeric and boolean columns. Use ``include="number"`` (not
        # ``exclude="bool"``) so that text/object columns — e.g. status or
        # comment channels in some instruments' extra data — are not fed to a
        # numeric aggregation, which would raise. Such columns are dropped on
        # resampling, as they cannot be meaningfully aggregated over time.
        numeric_cols = list(self._data.select_dtypes(include="number").columns)
        bool_cols = list(self._data.select_dtypes(include="bool").columns)

        # Resample main data
        rebinned_numeric = (
            self._data[numeric_cols].resample(freq).agg(method)
            if numeric_cols
            else pd.DataFrame()
        )
        if method == "mean":
            # A wind direction is averaged as a direction, not as a number.
            for col in DIRECTION_COLUMNS:
                if col in numeric_cols:
                    rebinned_numeric[col] = circular_mean_deg(self._data[col], freq)
        # An empty time step has no maximum (NaN); fill it False *before* the
        # cast, which would otherwise turn NaN into True.
        rebinned_bool = (
            self._data[bool_cols].resample(freq).max().fillna(False).astype(bool)
            if bool_cols
            else pd.DataFrame()
        )
        rebinned = pd.concat([rebinned_numeric, rebinned_bool], axis=1)

        # Determine window and align to grid
        start_ts = (
            pd.Timestamp(start) if start is not None else pd.Timestamp(self.time[0])
        )
        end_ts = pd.Timestamp(end) if end is not None else pd.Timestamp(self.time[-1])
        start_time = start_ts.floor(freq)
        end_time = end_ts.floor(freq)

        # Reindex to aligned range
        time_index = pd.date_range(start=start_time, end=end_time, freq=freq)
        rebinned = rebinned.reindex(time_index)

        # Resample extra data (if any)
        rebinned_extra = pd.DataFrame(index=time_index)
        if len(self._extra_data) > 0:
            num_extra = list(self._extra_data.select_dtypes(include="number").columns)
            bool_extra = list(self._extra_data.select_dtypes(include="bool").columns)

            r_num = (
                self._extra_data[num_extra].resample(freq).agg(method)
                if num_extra
                else pd.DataFrame(index=time_index)
            )
            r_bool = (
                self._extra_data[bool_extra]
                .resample(freq)
                .max()
                .fillna(False)
                .astype(bool)
                if bool_extra
                else pd.DataFrame(index=time_index)
            )

            rebinned_extra = pd.concat([r_num, r_bool], axis=1).reindex(time_index)

            # Fill missing booleans
            if bool_extra:
                existing = [c for c in bool_extra if c in rebinned_extra.columns]
                if existing:
                    rebinned_extra[existing] = rebinned_extra[existing].fillna(False)

        # Fill missing booleans (time steps added by the reindex above)
        existing = [c for c in bool_cols if c in rebinned.columns]
        if existing:
            rebinned[existing] = rebinned[existing].fillna(False).astype(bool)

        # Assign results
        target = self if inplace else self.copy_self()
        target._data = rebinned
        if len(self._extra_data) > 0:
            target._extra_data = rebinned_extra
        # Re-mark activities on the new grid from their periods: combining the
        # old masks cannot tell an empty time step inside a period from one
        # outside it.
        target._remark_activities()
        target._drop_derived()  # recompute MASS/Pₓ from the rebinned data
        return target

    def timeshift(
        self,
        seconds: float = 0,
        minutes: float = 0,
        hours: float = 0,
        inplace: bool = True,
        shift_extra: bool = True,
    ):
        """Shift the time index by a constant offset.

        Args:
            seconds (float): Offset in seconds; positive shifts the series
                forward in time, negative backward. Defaults to 0.
            minutes (float): Offset in minutes, converted internally to
                seconds and added to seconds. Defaults to 0.
            hours (float): Offset in hours, converted internally to
                seconds and added to seconds. Defaults to 0.
            inplace (bool): If True, shift this object in place and return
                it. If False, return a shifted deep copy. Default is True.
            shift_extra (bool): If True, also shift the index of
                extra_data so that main and extra channels remain aligned.
                Default is True.

        Returns:
            Aerosol1D: Object with shifted time index (self when
                inplace=True, otherwise a new instance).

        Raises:
            None: Unless invalid types are passed for the offset arguments.

        Notes:
            Detailed description:
                A pandas.Timedelta is constructed from the combined offset:
                total_shift = seconds + 60*minutes + 3600*hours.
                This timedelta is added to the index of self.data, and
                optionally to self.extra_data. Activities keep their absolute
                times and are re-marked on the shifted axis; "All data" follows
                the data and still covers every row. The running total of all
                shifts applied is kept in ``metadata["time_shift_s"]``.

        Examples:
            Align measurements from two instruments with a known clock
            offset:

            .. code-block:: python

                cpc.timeshift(minutes=+2)
                elpi.timeshift(minutes=-1)
                cpc.plot_total_conc()
                elpi.plot_total_conc()
        """

        total_seconds = seconds + 60 * minutes + 3600 * hours
        delta = pd.to_timedelta(total_seconds, unit="s")

        target = self if inplace else self.copy_self()
        target._data.index = target._data.index + delta

        if shift_extra and len(target._extra_data) > 0:
            # Shift extra_data if it shares the same index
            target._extra_data.index = target._extra_data.index + delta
        # Activities keep their absolute times, so re-mark them on the shifted
        # axis. "All data" is the exception: it follows the data, otherwise a
        # forward shift would drop the rows moved past its old end.
        if "All data" in target._activity_periods and len(target.time):
            target._activity_periods["All data"] = [
                (target.time.min(), target.time.max())
            ]
        target.mark_activities(target.activity_periods, "replace")
        # Running total of every shift applied, so a processed dataset records
        # how far it was moved from the file's clock.
        target._meta["time_shift_s"] = float(
            target._meta.get("time_shift_s", 0.0)
        ) + float(total_seconds)
        # Derived columns are NOT invalidated: a shift only re-times, and
        # extra_data (incl. cached MASS/Pₓ) is shifted along, so values stay valid.
        return target

    def timesmooth(self, window: int = 5, method: str = "mean", inplace: bool = True):
        """Apply a centered rolling smoother to numeric columns.

        Args:
            window (int): Rolling window size in number of samples.
                Defaults to 5.
            method (str): Aggregation used for smoothing, one of
                "mean", "median", "sum", "min", "max". Defaults to "mean".
            inplace (bool): If True, replace the numeric columns of this
                object with their smoothed versions. If False, return a
                smoothed deep copy.

        Returns:
            Aerosol1D: Object with smoothed numeric columns and unchanged
                boolean/activity columns (self when inplace=True, otherwise
                a new instance).

        Raises:
            ValueError: If method is not among the supported names.
                Choose one of "mean", "median", "sum", "min", "max".

        Notes:
            Detailed description:
                The method separates numeric and boolean columns in
                self.data. A centered rolling window with at least one
                valid sample (min_periods=1) is applied to numeric columns
                using the requested aggregation, producing a smoothed
                version of each numeric time series. Boolean columns
                untouched.

            Theory:
                The smoothing is a simple moving-window operation. It
                can help reduce noise in total concentration or other
                instrument channels prior to further analysis.

        Examples:
            Smooth a noisy CPC time series while preserving activities:

            .. code-block:: python

                smooth = data.timesmooth(window=11, method="median", inplace=False)
                smooth.plot_total_conc(mark_activities=True)
        """

        if method not in ["mean", "median", "sum", "min", "max"]:
            raise ValueError(
                "Invalid method. Choose from 'mean', 'median', 'sum', 'min', 'max'."
            )

        numeric_cols = self._data.select_dtypes(exclude="bool").columns
        bool_cols = self._data.select_dtypes(include="bool").columns

        smoothed_numeric = getattr(
            self._data[numeric_cols].rolling(window=window, center=True, min_periods=1),
            method,
        )()
        preserved_bool = self._data[bool_cols]

        smoothed = pd.concat([smoothed_numeric, preserved_bool], axis=1)

        target = self if inplace else self.copy_self()
        target._data = smoothed
        target._drop_derived()  # memoised MASS/Pₓ recompute from the smoothed data
        return target
