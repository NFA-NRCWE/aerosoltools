"""Public 1D aerosol time-series class (:class:`Aerosol1D`).

This module holds the data model — ``__init__`` and the read-only properties —
plus a couple of fundamental helpers. The heavier behaviour is grouped by topic
into mixins under :mod:`aerosoltools._core` (time operations, activities, summary
statistics and plotting) which this class composes, so the file stays readable
while the public API is unchanged: every method is still available on
``Aerosol1D``.
"""

from __future__ import annotations

import copy
from typing import Dict, List, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._core.activities import ActivityMixin
from ._core.decay import DecayFitMixin
from ._core.plotting import Plot1DMixin
from ._core.statistics import SummaryMixin
from ._core.time_ops import TimeOpsMixin

# Matplotlib styling applied on import, kept here so that importing the package
# preserves the same default plot appearance it has always had.
params = {
    "legend.fontsize": 15,
    "axes.labelsize": 20,
    "axes.titlesize": 20,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "figure.figsize": (19, 10),
}
plt.rcParams.update(params)


class Aerosol1D(TimeOpsMixin, ActivityMixin, SummaryMixin, Plot1DMixin, DecayFitMixin):
    """Handle 1D aerosol time-series measurements.

    This class manages time-indexed aerosol concentration data (for example
    total particle number or mass concentration) and provides utilities for
    resampling, smoothing, marking activity segments, cropping, shifting,
    summarizing, and plotting.

    It is intended for pre- and post-processing of aerosol datasets collected
    with portable or stationary particle counters that report a single
    concentration value per time step.

    Args:
        dataframe (pandas.DataFrame): Input data. If the index is not a
            :class:`pandas.DatetimeIndex`, the first column is interpreted as
            timestamps and converted using :func:`pandas.to_datetime`, then
            set as the index. The first data column is assumed to represent
            total particle concentration.

    Attributes:
        data (pandas.DataFrame): Main data frame containing the time index,
            the total concentration column, and any activity masks (e.g.
            ``"All data"``, ``"Peak"``, user-defined activities).
        extra_data (pandas.DataFrame): Additional columns extracted from the
            raw file that are not considered core aerosol measurements
            (e.g. environmental or meta signals).
        activities (list[str]): List of defined activity labels for which
            boolean mask columns exist in :attr:`data`.
        activity_periods (dict[str, list[tuple[pandas.Timestamp, pandas.Timestamp]]]):
            Mapping from activity name to a list of (start, end) time intervals
            where that activity is considered active.
        metadata (dict): Dictionary of metadata such as unit, data type,
            instrument type and serial number. Internally stored in
            ``self._meta``.

    Notes:
        Users are encouraged to interact with the class via its public
        properties and methods (e.g. :attr:`data`, :meth:`mark_activities`,
        :meth:`timerebin`, :meth:`plot_total_conc`) rather than modifying
        private attributes directly.
    """

    def __init__(self, dataframe):
        self._meta = {}
        self._extra_data = pd.DataFrame([])
        # Names of the columns in ``_extra_data`` that are *derived* (memoised
        # results such as MASS / Pₓ), as opposed to loaded housekeeping columns.
        # Any data-changing mutation drops these so they recompute; loaded
        # columns are carried through untouched. See :meth:`_drop_derived`.
        self._derived_columns: set[str] = set()
        self._activities = []
        self._activity_periods = {}

        # Automatically handle timestamp column
        if not isinstance(dataframe.index, pd.DatetimeIndex):
            timestamp_col = dataframe.columns[0]
            dataframe.loc[:, timestamp_col] = pd.to_datetime(dataframe[timestamp_col])
            # pop + index assignment (not set_index(inplace=True), deprecated
            # in pandas 3.1) keep the caller's frame modified exactly as before.
            dataframe.index = pd.Index(dataframe.pop(timestamp_col), name=timestamp_col)

        # Ensure there is a meaningful column name
        if dataframe.columns[0] is None or dataframe.columns[0] == 0:
            dataframe.columns = ["Total_conc"]

        self._data = dataframe.copy()
        self._raw_data = dataframe.copy()
        self._raw_extra_data = pd.DataFrame([])
        self._data.loc[:, "All data"] = True
        self._activities.append("All data")
        self._activity_periods["All data"] = [(self.time.min(), self.time.max())]

    ###########################################################################
    """############################ Properties #############################"""
    ###########################################################################

    @property
    def activities(self) -> List[str]:
        """Names of all defined activity labels.

        Returns:
            list[str]: Activity names for which a boolean mask column exists
            in :attr:`data` (for example ``"All data"``, ``"Peak"``, or
            user-defined labels created via :meth:`mark_activities`).
        """
        return self._activities

    @property
    def activity_periods(self) -> Dict:
        """Time periods associated with each activity label.

        Returns:
            dict: Mapping from activity name (str) to a list of
            ``(start, end)`` timestamp tuples, where each tuple defines a
            contiguous period during which the activity is active.
        """
        return self._activity_periods

    @property
    def data(self) -> pd.DataFrame:
        """Main data frame with time index and measurement columns.

        Returns:
            pandas.DataFrame: The full data table, including the time index,
            the primary measurement columns (for example total concentration),
            and any boolean activity mask columns.
        """
        return self._data

    @property
    def dtype(self) -> str:
        """Data type descriptor for the primary measurements.

        Returns:
            str: A short description of the data type, for example
            ``"dN"`` (number concentration), ``"dM"`` (mass concentration),
            or ``"dN/dlogDp"`` when normalized. Falls back to
            ``"Unknown dtype"`` if not set in the metadata.
        """
        return self._meta.get("dtype", "Unknown dtype")

    @property
    def extra_data(self) -> pd.DataFrame:
        """Additional non-core data columns.

        Returns:
            pandas.DataFrame: Data frame containing extra columns that were
            extracted from the raw data file but are not considered part of the
            core aerosol time series (for example environmental or metadata
            channels). The index is aligned with :attr:`data`.
        """
        return self._extra_data

    @property
    def instrument(self) -> str:
        """Instrument used to acquire the measurements.

        Returns:
            str: Instrument name or description (for example model/type).
            Falls back to ``"Unknown instrument"`` if not set in the metadata.
        """
        return self._meta.get("instrument", "Unknown instrument")

    @property
    def measurement(self):
        """Human-readable name of the measured quantity, if known.

        Returns:
            The label describing *what* the primary series represents — for
            example ``"Cl₂"`` or ``"NO₂"`` for a gas monitor — as set by the
            loader in ``metadata["measurement"]``. Returns ``None`` when no
            explicit label was stored (in which case callers fall back to a
            generic name such as ``"Total concentration"`` or the channel name).
            This is distinct from :attr:`dtype` (``dN``/``dM``/…) and
            :attr:`unit`; it names the quantity rather than its basis or units.
        """
        return self._meta.get("measurement", None)

    @property
    def metadata(self) -> Dict:
        """Metadata associated with the dataset.

        Returns:
            dict: Dictionary containing metadata such as unit, data type,
            instrument type, and serial number. Internally stored in
            ``self._meta``.
        """
        return self._meta

    @property
    def original_data(self) -> pd.DataFrame:
        """Unmodified original main data frame.

        Returns:
            pandas.DataFrame: A copy of the raw data as it was immediately after
            loading and initial normalization of the time index and column
            names, before any further processing steps (such as cropping,
            smoothing, or rebinning).
        """
        return self._raw_data

    @property
    def original_extra_data(self) -> pd.DataFrame:
        """Unmodified original extra-data frame.

        Returns:
            pandas.DataFrame: A copy of the raw extra-data table (if any) before
            any processing steps. This will typically be empty if no extra data
            were extracted at load time.
        """
        return self._raw_extra_data

    @property
    def serial_number(self) -> str:
        """Instrument serial number.

        Returns:
            str: Serial number of the instrument, if available in the metadata.
            Falls back to ``"Unknown serial number"`` if not set.
        """
        return self._meta.get("serial_number", "Unknown serial number")

    @property
    def time(self) -> pd.DatetimeIndex:
        """Time index of the measurements.

        Returns:
            pandas.DatetimeIndex: The time stamps corresponding to each row in
            :attr:`data`. This is the index of the main data frame.
        """
        return cast(pd.DatetimeIndex, self._data.index)

    @property
    def total_concentration(self) -> pd.Series:
        """Total aerosol concentration time series.

        Returns:
            pandas.Series: The total concentration over time. If a column named
            ``"Total_conc"`` exists in :attr:`data`, that column is
            returned; otherwise the first data column is used as a fallback.
        """
        if "Total_conc" in self._data.columns:
            return self._data["Total_conc"]
        else:
            return self._data.iloc[:, 0]

    @property
    def _primary(self) -> pd.Series:
        """The dataset's primary channel (package-internal, not public API).

        This is the generic hook that reusable operations (e.g. default peak
        detection, default summaries) and the GUI use when they just need "the
        main channel of this dataset", independent of what that channel *is*.

        For particle classes it is the :attr:`total_concentration`. Non-particle
        classes (gases, black carbon, environmental, LDSA-only) override this to
        return their own primary channel, since ``total_concentration`` does not
        apply to them.

        Returns:
            pandas.Series: The primary measurement series.
        """
        return self.total_concentration

    @property
    def unit(self) -> str:
        """Measurement unit for the primary data.

        Returns:
            str: Unit string, for example ``"#/cm³"`` for number concentration
            or ``"µg/m³"`` for mass concentration. Falls back to
            ``"Unknown unit"`` if not set in the metadata. May be a per-column
            ``dict`` for multi-channel instruments — prefer :meth:`unit_of` for
            a resolved per-column string.
        """
        return self._meta.get("unit", "Unknown unit")

    @property
    def column_units(self) -> dict:
        """Canonical unit per column name (core *and* extra columns).

        Populated by the loaders from the shared unit registry (see
        :func:`aerosoltools._core.metrics.parse_header_unit`), so every column a
        loader could resolve carries one canonical unit string. A column that is
        **absent** from this map has no known unit — callers that need an honest
        "unknown" (e.g. an axis label) should show the header text alone rather
        than borrow the primary series' unit. Empty ``dict`` for objects built
        without unit resolution.

        Returns:
            dict: ``{column_name: canonical_unit}`` (possibly empty).
        """
        return self._meta.get("column_units", {})

    ###########################################################################
    """########################### Core helpers ###########################"""
    ###########################################################################

    def _register_derived(self, *names: str) -> None:
        """Mark ``names`` as derived (memoised) columns in :attr:`extra_data`.

        Called by the metric machinery (``PM_calc`` / ``_get_metric_series``)
        when it caches a computed result, so the object knows which
        ``extra_data`` columns are recomputable and may be invalidated. Loaded
        housekeeping columns are never registered.
        """
        # Defensive: older objects reconstructed without __init__ may lack the set.
        if not hasattr(self, "_derived_columns"):
            self._derived_columns = set()
        self._derived_columns.update(str(n) for n in names)

    def _drop_derived(self) -> None:
        """Invalidate memoised derived columns so they recompute from current data.

        Every data-changing mutation (crop / rebin / smooth / ``set_density`` /
        calibration) calls this. Only the columns registered via
        :meth:`_register_derived` (MASS, Pₓ, …) are dropped — loaded
        housekeeping columns (temperature, RH, …) are left intact — and the
        dropped ones refill lazily on next access via the usual
        ``compute-if-absent`` path. This is the single invalidation primitive
        shared by the API and the GUI.
        """
        derived = getattr(self, "_derived_columns", None)
        if not derived:
            return
        cols = [c for c in derived if c in self._extra_data.columns]
        if cols:
            self._extra_data = self._extra_data.drop(columns=cols)
        self._derived_columns = set()

    @staticmethod
    def _resolve_meta(meta, column):
        """Resolve a scalar-or-dict ``_meta`` value to a display string.

        ``unit``/``dtype`` metadata is a plain string for single-quantity
        instruments (CPC, size-resolved counters) but a per-column ``dict`` for
        multi-channel instruments (DiSCmini, DustTrak, aethalometer, …). This
        collapses either form to one string, indexing by ``column`` when a dict
        is given (falling back to the first entry).
        """
        if isinstance(meta, dict):
            if column is not None and column in meta:
                return str(meta[column])
            if meta:
                return str(next(iter(meta.values())))
            return ""
        return str(meta)

    def unit_of(self, column: str | None = None) -> str:
        """Return the unit for ``column`` as a string (per-column aware).

        Prefers the canonical per-column unit from :attr:`column_units` when the
        loader resolved one for ``column``; otherwise handles both scalar and
        per-column-``dict`` ``unit`` metadata. With ``column=None`` (or an
        unknown column with no ``unit`` dict entry) returns the scalar unit, or
        the first per-column unit for a multi-channel instrument.

        Args:
            column: Column/channel name to look up; ``None`` for the default.

        Returns:
            str: The resolved unit string.
        """
        units = self._meta.get("column_units")
        if column is not None and isinstance(units, dict) and column in units:
            return str(units[column])
        return self._resolve_meta(self._meta.get("unit", "Unknown unit"), column)

    def dtype_of(self, column: str | None = None) -> str:
        """Return the dtype descriptor for ``column`` as a string.

        The per-column-aware counterpart of :attr:`dtype` (see :meth:`unit_of`).

        Args:
            column: Column/channel name to look up; ``None`` for the default.

        Returns:
            str: The resolved dtype string (e.g. ``"dN"``, ``"dM"``).
        """
        return self._resolve_meta(self._meta.get("dtype", "Unknown dtype"), column)

    def _ensure_data_robustness(self, vals) -> pd.Series:
        """Validity mask from the original object (keeps alignment with self.time)

        This returns a cleaned series, so that no new data is generated,
        where before the primary channel was NaN.
        Args:
            vals (np.array):
                array of data structured as a column of data from either data
                extra data.
        Returns:
            pd.Series: Time series aligned to :attr:`time`. Time steps where the
            dataset's primary channel is NaN are returned as NaN. Uses
            :attr:`_primary` (total concentration for particle instruments, the
            main channel otherwise) so it works for every data class.
        """

        valid_mask = self._primary.notna()
        series = pd.Series(vals, index=self.time)

        return series.where(valid_mask, np.nan)

    ###########################################################################

    ###########################################################################
    """############################# Functions #############################"""
    ###########################################################################

    def apply_calibration(self, model, *, inplace: bool = False):
        """Apply a fitted calibration model to this dataset.

        This is the single-dataset *application* half of the calibration
        workflow: the cross-dataset fitting lives in
        :func:`aerosoltools.intercomparison.fit_calibration`, which produces the
        :class:`~aerosoltools.intercomparison.calibration.CalibrationModel`
        applied here. Fit once, apply to as many datasets as you like.

        Args:
            model (CalibrationModel | dict): A model from ``fit_calibration``
                (or its :meth:`~...CalibrationModel.to_dict` form). A
                ``"total"`` model scales the total/primary series by ``gain``
                (plus ``offset`` when the model includes one); a ``"per_bin"``
                model scales each size bin by its own gain and re-sums the total,
                applying only the bins the fit accepted.
            inplace (bool): Modify this object (``True``) or a deep copy
                (``False``, the default — calibration returns a new object).

        Returns:
            Aerosol1D: The calibrated object (``self`` when ``inplace``).

        Raises:
            ValueError: If a per-bin model is applied to non-size-resolved data,
                or the model's bin count does not match the dataset.
        """
        from .intercomparison.calibration import (
            BASIS_PER_BIN,
            CalibrationModel,
        )

        if isinstance(model, dict):
            model = CalibrationModel.from_dict(model)

        out = self if inplace else self.copy_self()

        if model.basis == BASIS_PER_BIN:
            headers = list(getattr(out, "_sizebin_headers", []) or [])
            if not headers:
                raise ValueError(
                    "A per-bin calibration can only be applied to size-resolved "
                    "(2D) data."
                )
            if len(model.gains) != len(headers):
                raise ValueError(
                    f"Model has {len(model.gains)} bin gains but the dataset has "
                    f"{len(headers)} size bins."
                )
            for header, m, b, ok in zip(
                headers, model.gains, model.offsets, model.applied
            ):
                if not ok:
                    continue
                out._data[header] = out._ensure_data_robustness(
                    out._data[header] * m + b
                )
            if model.clip_negative:
                out._data[headers] = out._data[headers].clip(lower=0.0)
            out._data["Total_conc"] = out._ensure_data_robustness(
                out._data[headers].sum(axis=1)
            )
        else:  # total / primary series only
            m = float(model.gains[0])
            b = float(model.offsets[0]) if model.include_offset else 0.0
            column = (
                "Total_conc"
                if "Total_conc" in out._data.columns
                else (getattr(out._primary, "name", None) or out._data.columns[0])
            )
            target_col = getattr(model, "result_column", None)
            if target_col:
                # Keep the original parameter and add the calibrated values as a
                # new quantity. Used when the calibration maps one dtype onto
                # another, where overwriting would relabel the column's meaning
                # without saying so (GitHub #41).
                source = (
                    out._data[column]
                    if column in out._data.columns
                    else out._extra_data[column]
                )
                values = out._ensure_data_robustness(source * m + b)
                if model.clip_negative:
                    values = values.clip(lower=0.0)
                if out._extra_data is None or out._extra_data.empty:
                    out._extra_data = pd.DataFrame(index=out.time)
                elif not out._extra_data.index.equals(out.time):
                    out._extra_data = out._extra_data.reindex(out.time)
                out._extra_data[str(target_col)] = values
                out._meta["calibration"] = model.to_dict()
                return out
            if column in out._data.columns:
                out._data[column] = out._ensure_data_robustness(
                    out._data[column] * m + b
                )
                if model.clip_negative:
                    out._data[column] = out._data[column].clip(lower=0.0)
            elif out._extra_data is not None and column in out._extra_data.columns:
                out._extra_data[column] = out._ensure_data_robustness(
                    out._extra_data[column] * m + b
                )
            else:
                raise KeyError(f"Parameter '{column}' not found in data or extra_data")

        out._meta["calibration"] = model.to_dict()
        out._drop_derived()  # data rescaled → MASS/Pₓ recompute
        return out

    ###########################################################################

    def copy_self(self):
        """Create and return a deep copy of the aerosol time-series object.

        Returns:
            Aerosol1D: A new object with independent copies of all data,
                extra_data, metadata, and activity definitions.

        Notes:
            Detailed description:
                The returned object is completely detached from the original:
                changing masks, cropping, rebinning, or smoothing on the copy
                does not affect the source instance, and vice versa. Both
                the original and the copy retain their own raw_data and
                raw_extra_data snapshots.

        Examples:
            Use this when you want to experiment with processing steps
            without changing your original dataset:

            .. code-block:: python

                cpc_raw = cpc_data
                cpc_proc = cpc_data.copy_self()
                cpc_proc.timerebin("1min").timesmooth(window=11)
        """
        return copy.deepcopy(self)
