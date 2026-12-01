"""Public class for environmental / weather loggers (:class:`Environmental1D`).

Multi-channel environmental time series — temperature, relative humidity,
pressure, wind, and sometimes co-logged gas/PM channels (e.g. Fourtec Bluefish,
DevLabs weather station). These are not particle number concentrations, so
``total_concentration`` does not apply; each channel is accessed by name.
"""

from __future__ import annotations

import pandas as pd

from ._core.nonparticle import _NonParticleMixin
from .aerosol1d import Aerosol1D


class Environmental1D(_NonParticleMixin, Aerosol1D):
    """Multi-channel environmental time series.

    Reuses the :class:`Aerosol1D` machinery but does **not** expose
    ``total_concentration``. The primary channel defaults to temperature when
    present, else the first data column.

    Args:
        dataframe (pandas.DataFrame): Input data with a time column/index and
            one or more environmental channels (e.g. ``"Temperature"``,
            ``"RH"``, ``"Pressure"``).

    Attributes:
        temperature (pandas.Series): Air temperature (°C), when present.
        relative_humidity / rh (pandas.Series): Relative humidity (%), when
            present.
        pressure (pandas.Series): Air pressure, when present.
    """

    #: Primary summary metrics (see ``available_metrics``): T and RH.
    _primary_metric_keys = ("Temperature", "RH")

    def _primary_name(self) -> str:
        for candidate in ("Temperature", "Temp"):
            if candidate in self._data.columns:
                return candidate
        return super()._primary_name()

    @property
    def temperature(self) -> pd.Series:
        """Air temperature (°C)."""
        if "Temperature" not in self._data.columns and "Temp" in self._data.columns:
            return self._data["Temp"]
        return self._require("Temperature")

    @property
    def relative_humidity(self) -> pd.Series:
        """Relative humidity (%)."""
        return self._require("RH")

    #: Short alias for :attr:`relative_humidity`.
    rh = relative_humidity

    @property
    def pressure(self) -> pd.Series:
        """Air pressure."""
        return self._require("Pressure")

    @property
    def wind_speed(self) -> pd.Series:
        """Wind speed (m/s)."""
        return self._require("W_speed")

    @property
    def compass_correction(self) -> float:
        """Degrees currently added to the wind direction (0 = as measured)."""
        return float(self._meta.get("compass_correction", 0.0))

    def set_compass_correction(self, degrees: float) -> "Environmental1D":
        """Correct the wind direction for a station not aligned to true north.

        Sets the total correction: every wind-direction value becomes
        ``(measured + degrees) % 360``. Calling it again replaces the earlier
        correction instead of adding to it, and ``0`` restores the measured
        directions. The value is kept in ``metadata["compass_correction"]``.

        Args:
            degrees (float): Correction in degrees, positive clockwise. If the
                station's north mark points 10° east of true north, a wind
                from true north reads 350°, so enter ``+10``.

        Returns:
            Environmental1D: ``self``, corrected in place.

        Raises:
            AttributeError: If the data has no wind-direction channel.
        """
        column = "W_direc" if "W_direc" in self._data.columns else "W_direction"
        if "W_direction" in self._data.columns:
            column = "W_direction"
        self._require(column)
        change = float(degrees) - self.compass_correction
        self._data[column] = (self._data[column] + change) % 360
        self._meta["compass_correction"] = float(degrees)
        return self

    @property
    def wind_direction(self) -> pd.Series:
        """Wind direction (°): where the wind comes from, clockwise from north."""
        if "W_direction" not in self._data.columns and "W_direc" in self._data.columns:
            return self._data["W_direc"]  # older name
        return self._require("W_direction")

    @property
    def CO(self) -> pd.Series:
        """CO mixing ratio (ppm)."""
        return self._require("CO")

    @property
    def CO2(self) -> pd.Series:
        """CO2 mixing ratio (ppm)."""
        return self._require("CO2")

    @property
    def NO2(self) -> pd.Series:
        """NO2 mixing ratio (ppb)."""
        return self._require("NO2")
