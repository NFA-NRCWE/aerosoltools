"""APS loader: the exported weighting, and the correlated time base (GitHub #1).

AIM does not reliably record the weighting it exported with -- it writes the
*previous* file's, so the first file of a saving session has none -- so
``load_aps_file`` takes it from the caller instead of guessing.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from aerosoltools import load_aps_file
from aerosoltools.loaders.aps import (
    _AIM_DLOGDP_SIZED,
    _AIM_DLOGDP_UNDER_RANGE,
    APS_CORRELATED_TIME_SCALE,
)

_DATA = os.path.join(os.path.dirname(__file__), "data")
_AERO = os.path.join(_DATA, "Sample_APS_aero.txt")
_CORR = os.path.join(_DATA, "Sample_APS_correlated.txt")


def _bins(obj) -> np.ndarray:
    """The size-bin columns only, as floats."""
    cols = [str(m) for m in obj.metadata["bin_mids"]]
    return obj.data[cols].to_numpy(float)


def test_default_is_assumed_dn():
    aps = load_aps_file(_AERO)
    assert aps.dtype == "dN"
    assert aps.unit == "cm⁻³"
    # Recorded, so a user can tell a stated weighting from an assumed one.
    assert aps.metadata["dtype_source"] == "assumed dN"


def test_normalized_export_is_undone_with_aims_widths():
    # Not with the widths derived from the headers: those are 0.0313 +- 0.0002
    # for the sized bins and 0.0353 for the catch-all, where AIM uses a flat
    # 1/32 and 1/4.
    plain = _bins(load_aps_file(_AERO))
    norm = _bins(load_aps_file(_AERO, dtype="dN/dlogDp"))

    nonzero = plain != 0
    ratio = np.divide(norm, plain, out=np.full_like(norm, np.nan), where=nonzero)
    assert np.allclose(ratio[:, 0][nonzero[:, 0]], _AIM_DLOGDP_UNDER_RANGE)
    rest = ratio[:, 1:][nonzero[:, 1:]]
    assert np.allclose(rest, _AIM_DLOGDP_SIZED)

    # Our own widths would have given something else for the catch-all.
    edges = load_aps_file(_AERO).metadata["bin_edges"]
    assert not np.isclose(np.diff(np.log10(edges))[0], _AIM_DLOGDP_UNDER_RANGE)


def test_mass_export_is_converted_to_number():
    mass = load_aps_file(_AERO, dtype="dM")
    assert mass.dtype == "dN"  # every loader lands on number concentration
    assert mass.unit == "cm⁻³"
    assert mass.metadata["dtype_source"] == "caller"
    # Treating a mass export as mass must not give the same numbers as
    # treating it as number.
    assert not np.allclose(_bins(mass), _bins(load_aps_file(_AERO)))


@pytest.mark.parametrize("bad", ["dX", "dN/dDp", "number", 5])
def test_unknown_dtype_is_rejected(bad):
    with pytest.raises(ValueError, match="Unsupported APS dtype"):
        load_aps_file(_AERO, dtype=bad)


def test_the_catch_all_takes_tsis_geometry():
    """Its own two numbers change; every other edge is left alone (GitHub #1)."""
    aps = load_aps_file(_AERO)
    edges = np.asarray(aps.metadata["bin_edges"], dtype=float)
    mids = np.asarray(aps.metadata["bin_mids"], dtype=float)

    assert mids[0] == pytest.approx(300.0)  # AIM's representative diameter
    assert edges[0] == pytest.approx(297.0)  # the lower edge AIM's 1/4 implies
    # ... which makes the derived width agree with the constant we un-normalize
    # a /dlogDp export with, so there is one geometry rather than two.
    assert np.diff(np.log10(edges))[0] == pytest.approx(
        _AIM_DLOGDP_UNDER_RANGE, abs=1e-4
    )
    # Edges are built as midpoints between successive mids, so overriding the
    # catch-all's mid before that would drag bin 1's lower edge down with it.
    assert edges[1] == pytest.approx(528.2)
    assert np.diff(np.log10(edges))[1:].max() < 0.032


def test_the_catch_all_is_left_out_of_size_resolved_derivations():
    """It has no measured diameter, so nothing derived from one uses it."""
    aps = load_aps_file(_AERO)
    bin0 = str(aps.metadata["bin_mids"][0])

    mass = aps.dtype_converter("dM", False)
    assert mass.data[bin0].isna().all()
    # The sized bins are untouched.
    other = str(aps.metadata["bin_mids"][1])
    assert mass.data[other].notna().any()

    # ... but its counts stay in the number total, which is the whole point.
    plain = _bins(aps)
    assert np.nansum(plain[0]) == pytest.approx(
        float(aps.data["Total_conc"].iloc[0]), rel=1e-6
    )
    assert plain[0][0] > 0


def test_a_correlated_file_is_time_corrected_by_default():
    plain = load_aps_file(_CORR, time_scale=1.0).time
    auto = load_aps_file(_CORR).time

    assert (auto[-1] - auto[0]) / (plain[-1] - plain[0]) == pytest.approx(
        APS_CORRELATED_TIME_SCALE, rel=1e-6
    )
    assert load_aps_file(_CORR).metadata["time_scale"] == APS_CORRELATED_TIME_SCALE


def test_an_aerodynamic_only_file_is_not_corrected_by_default():
    # An aerodynamic-only *export* of a correlated *collection* looks identical
    # to an ordinary one, so the caller has to say so explicitly.
    auto = load_aps_file(_AERO).time
    plain = load_aps_file(_AERO, time_scale=1.0).time
    assert list(auto) == list(plain)
    assert load_aps_file(_AERO).metadata["time_scale"] is None

    told = load_aps_file(_AERO, time_scale=APS_CORRELATED_TIME_SCALE).time
    assert (told[-1] - told[0]) / (plain[-1] - plain[0]) == pytest.approx(
        APS_CORRELATED_TIME_SCALE, rel=1e-6
    )


def test_time_scale_stretches_about_the_first_sample():
    plain = load_aps_file(_AERO).data.index
    scaled = load_aps_file(_AERO, time_scale=APS_CORRELATED_TIME_SCALE).data.index

    assert scaled[0] == plain[0]  # anchored on the first sample
    assert (scaled[-1] - scaled[0]) / (plain[-1] - plain[0]) == pytest.approx(
        APS_CORRELATED_TIME_SCALE, rel=1e-6
    )
    assert len(scaled) == len(plain)


def test_correlated_file_keeps_both_axes_under_a_stated_dtype():
    aps = load_aps_file(_CORR, dtype="dN/dlogDp")
    assert aps.is_correlated
    assert aps.dtype == "dN" and aps.optical.dtype == "dN"
    plain = load_aps_file(_CORR)

    # Un-normalizing has to happen per aerodynamic bin, before anything sums
    # across them -- and the catch-all's width is not the sized bins'.
    norm_cube = aps.correlation.to_numpy(float)
    plain_cube = plain.correlation.to_numpy(float)
    widths = np.full(len(aps.metadata["bin_mids"]), _AIM_DLOGDP_SIZED)
    widths[aps.under_range_bin] = _AIM_DLOGDP_UNDER_RANGE
    n_opt = norm_cube.shape[1] // len(widths)
    assert np.allclose(norm_cube, plain_cube * np.tile(widths, n_opt), rtol=1e-6)

    # The optical axis sums across aerodynamic bins, so it only adds up once
    # that has been done -- summing values each divided by their own width
    # would be meaningless.
    opt_cols = [str(m) for m in aps.optical.metadata["bin_mids"]]
    opt = aps.optical.data[opt_cols].to_numpy(float)
    assert np.allclose(opt, norm_cube.reshape(len(opt), n_opt, -1).sum(axis=2))
