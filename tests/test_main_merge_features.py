"""Core features merged in from ``main`` (JBL, Sep-Oct 2026).

wind_rose_inv, the single-time-step fit_psd fix, the summary ``sheet_name``
Excel export and ``dataset_psd_fitting``.
"""

from __future__ import annotations

import contextlib
import io
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import aerosoltools as at  # noqa: E402

_DATA = os.path.join(os.path.dirname(__file__), "data")


def _load(name, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return at.load_file(os.path.join(_DATA, name), **kwargs)


def _weather_for(obj, seed=0):
    """A synthetic weather station logging on ``obj``'s time base."""
    t = obj.time
    rng = np.random.default_rng(seed)
    weather = at.Environmental1D(
        pd.DataFrame(
            {
                "Temperature": 20.0,
                "W_direction": rng.uniform(0, 360, len(t)),
                "W_speed": rng.uniform(0.5, 6, len(t)),
            },
            index=t,
        )
    )
    weather._meta["unit"] = {"Temperature": "°C", "W_direction": "°", "W_speed": "m/s"}
    return weather


def test_wind_rose_inv_puts_the_source_at_travel_distance():
    part = _load("Sample_Partector.txt")
    weather = _weather_for(part)
    fig, ax = at.wind_rose_inv(
        weather, part, parameter="LDSA", travel_time=300, min_observations=1
    )
    try:
        assert ax.name == "polar"
        # The radius is distance travelled: travel time × the fastest wind.
        speed = weather.timerebin(freq="1min", inplace=False).data["W_speed"]
        assert ax.get_rmax() == pytest.approx(300 * speed.max(), rel=1e-6)
        labels = [a.get_ylabel() for a in fig.axes]
        assert any(lbl.startswith("LDSA, ") for lbl in labels), labels
    finally:
        plt.close(fig)


def test_wind_rose_inv_rejects_an_unknown_activity():
    part = _load("Sample_Partector.txt")
    weather = _weather_for(part)
    with pytest.raises(ValueError, match="not in either dataset"):
        at.wind_rose_inv(weather, part, parameter="LDSA", activity="Nope")
    plt.close("all")


def test_fit_psd_works_on_a_single_time_step():
    ops = _load("Sample_OPS.csv", instrument="OPS")
    t = ops.time[len(ops.time) // 2]
    modes, _ = ops.fit_psd(period=(t, t), mu=[500], sigma=[2.0], factor=[1000.0])
    assert len(modes["mu"]) == 1 and np.isfinite(modes["mu"][0])


def test_summary_sheet_name_keeps_other_sheets(tmp_path):
    cpc = _load("Sample_CPC_AIM.txt", instrument="CPC")
    out = tmp_path / "summary.xlsx"
    with contextlib.redirect_stdout(io.StringIO()):
        cpc.summarize_exposure(metric="PNC", filename=str(out), sheet_name="First")
        cpc.summarize_exposure(metric="PNC", filename=str(out), sheet_name="Second")
        cpc.summarize_exposure(metric="PNC", filename=str(out), sheet_name="First")
    sheets = pd.read_excel(out, sheet_name=None)
    assert list(sheets) == ["First", "Second"]
    assert len(sheets["First"]) == len(sheets["Second"])  # replaced, not stacked


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_dataset_psd_fitting_marks_filled_bins_and_keeps_the_old_total():
    ns = _load("Sample_NS.csv", instrument="NanoScan (NS)")
    zeros = int((ns.data[ns._sizebin_headers] == 0).sum().sum())
    assert zeros > 0  # the sample has empty bins to fill
    # The NanoScan sample alone peaks at its top bin (~365 nm), so the default
    # three-mode guess (made for NS+OPS) does not fit; one broad mode does. Its
    # range is below the 2-decade minimum, so the check is lowered on purpose.
    guess = {"mu": [1000], "sigma": [2.5], "factor": [5e10]}
    with pytest.warns(UserWarning, match="model estimates"):
        out = ns.dataset_psd_fitting(def_fit=guess, inplace=False, min_decades=1)
    assert out is not ns
    assert {"PSD fit", "Old_total"} <= set(out.extra_data.columns)
    assert "PSD fit" not in ns.extra_data.columns  # the original is untouched
    filled = out.extra_data["PSD fit"]
    assert (filled > 0).any()
    # Only empty bins, or a NanoScan bin just below an empty one (which reads
    # too low), are filled, and a filled bin is no longer empty.
    bins = ns._sizebin_headers
    for i, b in enumerate(bins):
        may_fill = ~(ns.data[b] > 0)
        if i < len(bins) - 1:
            may_fill |= ~(ns.data[bins[i + 1]] > 0)
        marked = (filled.astype(int) & (1 << i)) > 0
        assert not (marked & ~may_fill).any(), b
        assert (out.data.loc[marked, b] > 0).all(), b
    pd.testing.assert_series_equal(
        out.extra_data["Old_total"], ns.data["Total_conc"], check_names=False
    )


def test_dataset_psd_fitting_refuses_a_narrow_size_range():
    ns = _load("Sample_NS.csv", instrument="NanoScan (NS)")
    with pytest.raises(ValueError, match="orders of magnitude"):
        ns.dataset_psd_fitting(inplace=False)
    assert "PSD fit" not in ns.extra_data.columns  # refused before any change


@pytest.mark.filterwarnings("ignore:dataset_psd_fitting fills:UserWarning")
def test_dataset_psd_fitting_explains_an_unsuitable_guess():
    ns = _load("Sample_NS.csv", instrument="NanoScan (NS)")
    with pytest.raises(ValueError, match="not suitable"):
        ns.dataset_psd_fitting(inplace=False, min_decades=1)


def test_wind_rose_inv_places_the_source_upwind():
    """Wind from the east carrying the high values puts the hot wedge east."""
    part = _load("Sample_Partector.txt")
    t = part.time
    n = len(t)
    east = np.arange(n) < n // 2  # one half from the east, then from the west
    weather = at.Environmental1D(
        pd.DataFrame(
            {
                "Temperature": 20.0,
                "W_direction": np.where(east, 90.0, 270.0),
                "W_speed": 3.0,
            },
            index=t,
        )
    )
    weather._meta["unit"] = {"Temperature": "°C", "W_direction": "°", "W_speed": "m/s"}
    part._data["LDSA"] = np.where(east, 100.0, 1.0)
    fig, ax = at.wind_rose_inv(weather, part, parameter="LDSA", min_observations=1)
    try:
        mesh = next(c for c in ax.collections if hasattr(c, "get_array"))
        values = np.ma.masked_invalid(mesh.get_array()).reshape(-1, 8)
        sector_means = values.mean(axis=0)  # sectors N, NE, E, SE, S, SW, W, NW
        # (The minute where the wind turns mixes the two, hence the margins.)
        assert sector_means[2] > 50  # east: where the high values came from
        assert sector_means[6] < 10  # west
    finally:
        plt.close(fig)
