"""DevLabs weather-station loader, detection and GUI loading.

Sample: ``tests/data/Devlabs`` — one station (DG-0001A), 8 parameters x 3
daily exports, 4-7 June 2026, plus 3 OPS files from the same days.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aerosoltools as at
from aerosoltools.loaders.registry import detect_instrument

DEVLABS = Path(__file__).parent / "data" / "Devlabs"
ONE_FILE = DEVLABS / "timeseries_line_chart_wind_direction(1).csv"
CHANNELS = ["Temperature", "RH", "W_speed", "W_direction", "PM2.5", "CO2", "CO", "NO2"]


@pytest.fixture(scope="module")
def weather():
    return at.load_devlabs_file(DEVLABS)


def test_folder_loads_every_channel_on_the_station_step(weather):
    assert isinstance(weather, at.Environmental1D)
    assert weather.metadata["instrument"] == "DevLabs Weatherstation"
    assert weather.metadata["serial_number"] == "DG-0001A"
    assert [c for c in weather.data.columns if c != "All data"] == CHANNELS
    steps = weather.data.index.to_series().diff().dropna().unique()
    assert list(steps) == [pd.Timedelta("5min")]  # the station's own step
    assert weather.time[0] == pd.Timestamp("2026-06-04 11:50")
    assert weather.time[-1] == pd.Timestamp("2026-06-07 11:40")
    # Not a mostly-empty 1-minute grid: nearly every row has every channel.
    assert weather.data[CHANNELS].notna().all(axis=1).mean() > 0.9


def test_units_labels_and_accessors_match_the_channels(weather):
    unit = weather.metadata["unit"]
    assert unit["Temperature"] == "°C" and unit["W_direction"] == "°"
    assert unit["W_speed"] == "m/s" and unit["RH"] == "%"
    assert set(unit) == set(CHANNELS)
    assert weather.metadata["dtype"]["CO2"] == "CO$_2$"
    assert weather.temperature.iloc[0] == pytest.approx(16.948347, abs=1e-5)
    assert weather.wind_direction.iloc[0] == pytest.approx(243.410281, abs=1e-5)
    assert weather.wind_speed.iloc[0] == pytest.approx(0.123371, abs=1e-5)


def test_one_export_loads_its_whole_campaign(weather):
    one = at.load_devlabs_file(ONE_FILE)
    pd.testing.assert_frame_equal(one.data, weather.data)


def test_detected_and_loaded_through_the_registry(weather):
    for f in DEVLABS.iterdir():
        expected = "OPS" if f.name.startswith("2026") else "DevLabs"
        assert detect_instrument(f) == expected, f.name
    via_registry = at.load_file(ONE_FILE)
    pd.testing.assert_frame_equal(via_registry.data, weather.data)


def test_wind_direction_is_averaged_as_a_direction():
    t = pd.date_range("2026-06-04 12:00", periods=4, freq="5min")
    df = pd.DataFrame(
        {"Temperature": 20.0, "W_direction": [350.0, 10.0, 80.0, 100.0]}, index=t
    )
    w = at.Environmental1D(df.rename_axis("Datetime").reset_index())
    out = w.timerebin("10min", inplace=False).data["W_direction"]
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-6) or out.iloc[0] == (
        pytest.approx(360.0, abs=1e-6)
    )
    assert out.iloc[1] == pytest.approx(90.0)
    # Other statistics are left to pandas, as before.
    med = w.timerebin("10min", method="median", inplace=False).data["W_direction"]
    assert med.iloc[0] == pytest.approx(180.0)


def test_folder_with_two_stations_asks_for_one(tmp_path):
    for i, station in enumerate(["DG-0001A", "DG-0002B"]):
        (tmp_path / f"timeseries_line_chart_temperature({i}).csv").write_text(
            f"Timestamp;Entity Name;Temperature\n2026-06-04 12:00:00;{station};20\n",
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="several DevLabs stations"):
        at.load_devlabs_file(tmp_path)
    one = at.load_devlabs_file(tmp_path / "timeseries_line_chart_temperature(1).csv")
    assert one.metadata["serial_number"] == "DG-0002B"


def test_old_single_file_reader_still_works_with_a_deprecation():
    from aerosoltools.loaders.dev_weather import load_parameter

    with pytest.warns(DeprecationWarning):
        obj = load_parameter(str(ONE_FILE), "W_direction")
    assert obj.metadata["serial_number"] == "DG-0001A"
    assert np.isfinite(obj.data["W_direction"]).sum() > 250


# -- GUI ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_gui_loads_the_campaign_once_from_any_selection(app, weather):
    from aerosoltools.gui.app.main_window import MainWindow

    win = MainWindow()
    files = sorted(str(f) for f in DEVLABS.iterdir())
    win.load_files(files)  # 24 DevLabs exports + 3 OPS files, all selected
    instruments = [ds.instrument_key for ds in win.project.datasets]
    assert instruments.count("DevLabs") == 1
    assert instruments.count("OPS") == 3
    ds = next(d for d in win.project.datasets if d.instrument_key == "DevLabs")
    assert ds.label == "DevLabs DG-0001A"
    pd.testing.assert_frame_equal(ds.obj.data, weather.data)
