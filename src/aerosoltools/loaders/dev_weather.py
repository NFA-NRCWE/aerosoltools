"""Loader for DevLabs weather-station exports (:func:`load_devlabs_file`).

The DevLabs web portal exports one CSV per parameter and period, named like
``timeseries_line_chart_temperature(0).csv`` or
``timeseries_bar_chart_wind_speed(2).csv``. Each file has three ``;``-separated
columns::

    Timestamp;Entity Name;Temperature
    2026-06-04 11:53:07;DG-0001A;16.948

``Entity Name`` is the station ID; the third header names the parameter. A
measurement campaign is a folder of such files (several parameters, several
periods each), which :func:`load_devlabs_file` combines into one
:class:`~aerosoltools.Environmental1D` on a regular time grid.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

from ..environmental import Environmental1D
from .support.construct import build_1d

#: Header name in a DevLabs export -> channel name, unit and plot label.
#: Channels follow the names the rest of the package uses (Fourtec's
#: "Temperature"/"RH", and "W_direction"/"W_speed" for the wind roses).
DEVLABS_CHANNELS: dict[str, tuple[str, str, str]] = {
    "Temperature": ("Temperature", "°C", "Temperature"),
    "Relative Humidity": ("RH", "%", "RH"),
    "Wind Speed": ("W_speed", "m/s", "Wind speed"),
    "Wind Direction": ("W_direction", "°", "Wind direction"),
    "PM2.5": ("PM2.5", "µg/m³", "PM2.5"),
    "CO2": ("CO2", "ppm", "CO$_2$"),
    "CO": ("CO", "ppm", "CO"),
    "NO2": ("NO2", "ppb", "NO$_2$"),
}

_HEADER_START = ("timestamp", "entity name")


def _clean_header(name: str) -> str:
    """Header text without HTML tags (the portal writes ``CO<sub>2</sub>``)."""
    return re.sub(r"<[^>]+>", "", str(name)).strip()


def read_devlabs_header(file: str | Path) -> Optional[tuple[str, str]]:
    """Return ``(parameter header, station ID)`` of a DevLabs export, else None.

    Reads only the first two lines, so it is cheap enough for detection.

    Args:
        file (str | Path): Path to a file that may be a DevLabs export.

    Returns:
        tuple[str, str] | None: The cleaned parameter header (e.g.
        ``"Wind Direction"``) and the station ID (e.g. ``"DG-0001A"``), or
        ``None`` if the file does not look like a DevLabs export.
    """
    try:
        with open(file, encoding="utf-8-sig", errors="replace") as fh:
            header = fh.readline().strip().split(";")
            first = fh.readline().strip().split(";")
    except OSError:
        return None
    if len(header) != 3 or tuple(h.strip().lower() for h in header[:2]) != (
        _HEADER_START
    ):
        return None
    station = first[1].strip() if len(first) == 3 else ""
    return _clean_header(header[2]), station


def _read_one(file: Path) -> tuple[str, str, pd.Series]:
    """Read one export as ``(parameter header, station ID, series)``."""
    head = read_devlabs_header(file)
    if head is None:
        raise ValueError(f"{file} is not a DevLabs export.")
    parameter, station = head
    df = pd.read_csv(file, sep=";", encoding="utf-8-sig")
    times = pd.to_datetime(df.iloc[:, 0], format="%Y-%m-%d %H:%M:%S")
    values = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    return parameter, station, pd.Series(values.to_numpy(), index=times)


def _native_step(series: list[pd.Series]) -> str:
    """The logger's sampling step (median spacing), as a whole-minute alias."""
    diffs = pd.concat([s.index.to_series().diff() for s in series]).dropna()
    if diffs.empty:
        return "1min"
    minutes = max(1, round(diffs.median().total_seconds() / 60))
    return f"{minutes}min"


def load_devlabs_file(
    folder_path: str | Path,
    freq: Optional[str] = None,
    start=None,
    end=None,
) -> Environmental1D:
    """Load a DevLabs weather station's exports into one Environmental1D.

    Args:
        folder_path (str | Path): The folder holding the station's exports,
            or any one export in it. All DevLabs exports in that folder from
            the same station are combined (other files are ignored), so
            opening one file loads the whole campaign.
        freq (str | None): Time step of the combined data, as a pandas
            offset alias (e.g. ``"5min"``, ``"15min"``). ``None`` (default)
            uses the station's own logging step (5 min for the DevLabs
            portal exports), so no rows are left empty by an over-fine grid.
        start: Optional start of the time window (timestamp or string).
        end: Optional end of the time window (timestamp or string).

    Returns:
        Environmental1D: One column per parameter, named after
        :data:`DEVLABS_CHANNELS` (``Temperature``, ``RH``, ``W_speed``,
        ``W_direction``, ``PM2.5``, ``CO2``, ``CO``, ``NO2``); an unknown
        parameter keeps its header name. Metadata: ``instrument`` ``"DevLabs
        Weatherstation"``, ``serial_number`` (the station ID), and per-channel
        ``unit`` and ``dtype`` (plot label).

    Raises:
        FileNotFoundError: If ``folder_path`` does not exist.
        ValueError: If no DevLabs export is found, or a folder holds exports
            from more than one station (pass one of the files to pick the
            station).

    Notes:
        Each parameter's periods are concatenated (duplicate timestamps
        dropped) and every parameter is averaged onto the common grid with
        :meth:`~aerosoltools.Aerosol1D.timerebin`, which averages wind
        direction as a direction (vector mean), so 350° and 10° give 0°.

    Examples:
        .. code-block:: python

            import aerosoltools as at

            weather = at.load_devlabs_file("data/Devlabs")
            weather.wind_direction.head()
    """
    path = Path(folder_path)
    if not path.exists():
        raise FileNotFoundError(path)
    wanted_station: Optional[str] = None
    if path.is_file():
        head = read_devlabs_header(path)
        if head is None:
            raise ValueError(f"{path} is not a DevLabs export.")
        wanted_station = head[1]
        folder = path.parent
    else:
        folder = path

    found: dict[str, list[pd.Series]] = {}
    stations: set[str] = set()
    for file in sorted(folder.iterdir()):
        if not file.is_file() or file.suffix.lower() != ".csv":
            continue
        head = read_devlabs_header(file)
        if head is None or (wanted_station and head[1] != wanted_station):
            continue
        parameter, station, series = _read_one(file)
        stations.add(station)
        found.setdefault(parameter, []).append(series)

    if not found:
        raise ValueError(f"No DevLabs exports found in {folder}.")
    if len(stations) > 1:
        raise ValueError(
            "The folder holds exports from several DevLabs stations "
            f"({', '.join(sorted(stations))}); open one of the files to load "
            "that station only."
        )
    station = stations.pop()

    columns: dict[str, pd.Series] = {}
    units: dict[str, str] = {}
    labels: dict[str, str] = {}
    # Known channels in DEVLABS_CHANNELS order, then any others by name.
    order = list(DEVLABS_CHANNELS)
    for parameter in sorted(
        found, key=lambda p: (order.index(p) if p in order else len(order), p)
    ):
        parts = found[parameter]
        name, unit, label = DEVLABS_CHANNELS.get(parameter, (parameter, "", parameter))
        series = pd.concat(parts).sort_index()
        series = series[~series.index.duplicated(keep="first")]
        columns[name] = series
        if unit:
            units[name] = unit
        labels[name] = label

    step = freq or _native_step(list(columns.values()))
    raw = pd.DataFrame(columns)
    raw.index.name = "Datetime"
    weather = build_1d(
        raw.reset_index(),
        cls=Environmental1D,
        instrument="DevLabs Weatherstation",
        serial_number=station,
        unit=units,
    )
    weather._meta["dtype"] = labels
    weather.timerebin(freq=step, start=start, end=end)
    return weather


def load_parameter(file: str, parameter) -> Environmental1D:
    """Load a single DevLabs export as a one-channel Environmental1D.

    Deprecated: use :func:`load_devlabs_file`, which accepts a single export
    (and then loads all of its station's exports in that folder).

    Args:
        file (str): Path to one DevLabs export.
        parameter (str): Name to give the data column.

    Returns:
        Environmental1D: The file's values, with the station ID as
        ``serial_number``.
    """
    warnings.warn(
        "load_parameter is deprecated; use load_devlabs_file, which also "
        "accepts a single export.",
        DeprecationWarning,
        stacklevel=2,
    )
    _, station, series = _read_one(Path(file))
    df = series.rename(parameter).rename_axis("Datetime").reset_index()
    return build_1d(
        df,
        cls=Environmental1D,
        instrument="DevLabs Weatherstation",
        serial_number=station,
    )
