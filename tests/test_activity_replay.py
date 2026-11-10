"""Activity masks after time-axis operations, and the time-shift record.

A time rebin used to mark every empty time step in a gap True for *every*
activity (resample max -> NaN -> astype(bool) -> True). Activities are now
re-marked from their stored periods, which therefore have to describe the mask
exactly: union/intersection store the combined periods, and the last sample
can be marked. A forward time shift used to drop rows from "All data".
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

import aerosoltools as at
from aerosoltools._core._sampling import sample_durations, time_weighted_mean

_DATA = os.path.join(os.path.dirname(__file__), "data")
T = pd.Timestamp


@pytest.fixture
def ops():
    return at.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), "OPS")


@pytest.fixture
def gappy(ops):
    """OPS2 (1-min data) with 09:00-09:20 removed and an early activity."""
    ops.timecrop(start="2018-02-02 09:00", end="2018-02-02 09:20", focus=False)
    ops.mark_activities({"Early": [("2018-02-02 07:45", "2018-02-02 08:15")]})
    return ops


def test_rebin_leaves_gap_rows_out_of_other_activities(gappy):
    before = int(gappy.data["Early"].sum())
    rebinned = gappy.timerebin(freq="1min", inplace=False)

    gap = rebinned.data.loc["2018-02-02 09:00":"2018-02-02 09:19"]
    assert gap["Total_conc"].isna().all()
    assert not gap["Early"].any()  # was True for every gap row
    assert int(rebinned.data["Early"].sum()) == before
    # "All data" covers every row, the empty ones included.
    assert rebinned.data["All data"].all()


def test_rebin_in_place_does_the_same(gappy):
    gappy.timerebin(freq="1min")
    assert not gappy.data.loc["2018-02-02 09:00":"2018-02-02 09:19", "Early"].any()


def test_union_stores_the_merged_periods(ops):
    ops.mark_activities({"A": [(T("2018-02-02 08:00"), T("2018-02-02 08:10"))]})
    ops.mark_activities({"A": [(T("2018-02-02 09:00"), T("2018-02-02 09:10"))]})
    ops.mark_activities({"A": [(T("2018-02-02 08:05"), T("2018-02-02 08:20"))]})

    assert ops.activity_periods["A"] == [
        (T("2018-02-02 08:00"), T("2018-02-02 08:20")),
        (T("2018-02-02 09:00"), T("2018-02-02 09:10")),
    ]
    # Replaying the stored periods reproduces the mask exactly.
    mask = ops.data["A"].copy()
    ops._remark_activities()
    pd.testing.assert_series_equal(ops.data["A"], mask)


def test_intersection_stores_the_overlap(ops):
    ops.mark_activities({"B": [(T("2018-02-02 08:00"), T("2018-02-02 08:30"))]})
    ops.mark_activities(
        {"B": [(T("2018-02-02 08:20"), T("2018-02-02 09:00"))]}, mode="intersection"
    )
    assert ops.activity_periods["B"] == [(T("2018-02-02 08:20"), T("2018-02-02 08:30"))]


def test_the_last_sample_can_be_marked(ops):
    t = ops.time
    ops.mark_activities({"End": [(t[-3], t[-1])]})
    assert ops.data["End"].iloc[-3:].tolist() == [True, True, True]


def test_a_sample_aligned_period_does_not_mark_the_sample_before_it(ops):
    t = ops.time
    ops.mark_activities({"Run": [(t[10], t[12])]})
    assert ops.data["Run"].to_numpy().nonzero()[0].tolist() == [10, 11, 12]


def test_peak_periods_replay_to_the_same_mask(ops):
    ops.peak_finder(ratio=1.0)
    mask = ops.data["Peak"].copy()
    assert mask.any()
    ops._remark_activities()
    pd.testing.assert_series_equal(ops.data["Peak"], mask)


def test_forward_shift_keeps_all_data_and_records_the_total(ops):
    n = len(ops.data)
    ops.timeshift(hours=1)
    assert int(ops.data["All data"].sum()) == n  # was 104 of 164
    ops.timeshift(minutes=-30)
    assert ops.metadata["time_shift_s"] == pytest.approx(1800.0)


def test_sample_durations_gap_rule():
    t = pd.to_datetime(
        [
            "2020-01-01 00:00",
            "2020-01-01 00:01",
            "2020-01-01 00:02",
            "2020-01-01 01:00",
            "2020-01-01 01:01",
            "2020-01-01 01:02",
        ]
    )
    d = sample_durations(t)
    # The sample before the gap and the last sample count for the step before them.
    assert d.tolist() == [60.0, 60.0, 60.0, 60.0, 60.0, 60.0]


def test_time_weighted_mean_weights_by_duration():
    t = pd.to_datetime(
        [
            "2020-01-01 00:00",
            "2020-01-01 00:05",
            "2020-01-01 00:10",
            "2020-01-01 00:11",
            "2020-01-01 00:12",
        ]
    )
    s = pd.Series([10.0, 10.0, 100.0, 100.0, 100.0], index=t)
    # 10 for 10 min, 100 for 3 min -> (100 + 300) / 13
    assert time_weighted_mean(s) == pytest.approx(400 / 13)
    assert np.isnan(time_weighted_mean(s, start="2021-01-01"))


def test_diffusion_with_no_tubing_marks_the_data_corrected():
    nano = at.load_file(os.path.join(_DATA, "Sample_NS.csv"))
    before = nano.data[nano._sizebin_headers].to_numpy().copy()
    nano.correct_diffusion_losses(D_tube=0, L=0, Q=0)

    assert nano.metadata["diffusion_loss_corrected"] is True
    assert nano.metadata["diffusion_tubing"] is None
    assert nano.metadata["diffusion_efficiency"] == [1.0] * len(nano.bin_mids)
    np.testing.assert_array_equal(nano.data[nano._sizebin_headers].to_numpy(), before)


def test_diffusion_records_its_tubing():
    nano = at.load_file(os.path.join(_DATA, "Sample_NS.csv"))
    nano.correct_diffusion_losses(D_tube=0.004, L=2.0, Q=5.0)
    assert nano.metadata["diffusion_tubing"]["L_m"] == 2.0
    assert nano.metadata["diffusion_tubing"]["D_tube_m"] == 0.004
