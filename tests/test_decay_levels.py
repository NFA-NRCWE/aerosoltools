"""Separate start and background levels in the decay fit (GitHub #30).

The fit used to take the level the window opened at *as* the background, so a
window that opened while an earlier event was still decaying got a background
that was much too high -- and, to make the decay flatten out there, a loss rate
that was much too fast. Background and start level are now fitted separately.

The synthetic peaks here are built from the closed-form solution directly rather
than through :func:`decay_curve`, so the tests check the fit against an
independent ground truth rather than against the module's own model code.
"""

import numpy as np
import pandas as pd
import pytest

from aerosoltools import Aerosol1D
from aerosoltools._core import decay as _decay

TRUE_BG = 100.0
TRUE_K = 1 / 400.0  # 9 /h
TRUE_E = 2.0
T0, TP, N = 300.0, 300.0, 1200


def _first_order_peak(initial_excess, noise_frac=0.01, seed=1):
    """A first-order peak whose start sits ``initial_excess`` from the background.

    Positive means the window opens above the background (an earlier event still
    decaying); negative means it opens below, so the concentration never returns
    to where it started -- a later activity raised the baseline.
    """
    t = np.arange(N, dtype=float)
    s = t - T0
    xss = TRUE_E / TRUE_K
    relax = np.exp(-TRUE_K * np.clip(s, 0, None))
    emit = xss * (1 - relax) + initial_excess * relax
    relax_tp = np.exp(-TRUE_K * TP)
    xmax = xss * (1 - relax_tp) + initial_excess * relax_tp
    dec = xmax * np.exp(-TRUE_K * np.clip(s - TP, 0, None))
    x = np.where(s < 0, initial_excess, np.where(s < TP, emit, dec))

    y = TRUE_BG + x
    y = y + np.random.default_rng(seed).normal(0, noise_frac * y.max(), N)
    times = pd.date_range("2026-01-01", periods=N, freq="1s")
    obj = Aerosol1D(pd.DataFrame({"Datetime": times, "Total_conc": y}))
    obj._meta["unit"] = "cm-3"
    return obj, y


def _fit(obj, **kw):
    return obj.fit_decay((obj.time[0], obj.time[-1]), model="first_order", **kw)


@pytest.mark.parametrize("initial_excess", [0.0, 20.0, 50.0, 100.0, 150.0, 300.0])
def test_background_recovered_however_elevated_the_start(initial_excess):
    """The fitted background is the asymptote, not wherever the window opened."""
    obj, y = _first_order_peak(initial_excess)
    res = _fit(obj)

    assert res.background == pytest.approx(TRUE_BG, rel=0.10)
    # The start level tracks the data, and sits above the background.
    assert res.start_concentration == pytest.approx(float(y[0]), rel=0.15)
    assert res.start_concentration >= res.background - 0.1 * TRUE_BG
    assert res.initial_excess == pytest.approx(initial_excess, abs=0.15 * TRUE_BG + 15)


@pytest.mark.parametrize("initial_excess", [0.0, 50.0, 150.0, 300.0])
def test_loss_rate_not_inflated_by_an_elevated_start(initial_excess):
    """The old behaviour doubled k for an elevated start; it must not now."""
    obj, _ = _first_order_peak(initial_excess)
    res = _fit(obj)
    assert res.params["k"] == pytest.approx(TRUE_K, rel=0.10)


def test_levels_are_self_consistent():
    obj, _ = _first_order_peak(150.0)
    res = _fit(obj)
    assert res.start_concentration == pytest.approx(
        res.background + res.initial_excess, rel=1e-9
    )
    assert res.peak_concentration == pytest.approx(
        res.background + res.peak_excess, rel=1e-9
    )


def test_the_curve_starts_at_the_start_level_and_relaxes_to_the_background():
    obj, _ = _first_order_peak(150.0)
    res = _fit(obj)

    at_start = _decay.decay_curve(res.model, [0.0], res.model_popt)[0]
    assert at_start == pytest.approx(res.start_concentration, rel=1e-9)

    # Far past the peak the curve has relaxed towards the background.
    far = _decay.decay_curve(res.model, [res.peak_time_s + 10 * 3600], res.model_popt)[
        0
    ]
    assert far == pytest.approx(res.background, rel=1e-3)


# -- manual values are guesses, not constraints ------------------------------


def test_a_guessed_background_is_refined_not_pinned():
    obj, _ = _first_order_peak(150.0)
    guessed = _fit(obj, background=40.0)
    assert guessed.background != pytest.approx(40.0, rel=1e-3)
    assert guessed.background == pytest.approx(TRUE_BG, rel=0.10)


def test_a_guessed_peak_is_refined_not_pinned():
    obj, y = _first_order_peak(150.0)
    honest = _fit(obj)
    guessed = _fit(obj, peak_concentration=float(y.max()) * 0.75)
    # The bad guess does not survive as the reported peak.
    assert guessed.peak_concentration > float(y.max()) * 0.80
    assert guessed.peak_concentration == pytest.approx(
        honest.peak_concentration, rel=0.20
    )


def test_a_guessed_start_level_is_accepted_as_a_seed():
    obj, y = _first_order_peak(150.0)
    res = _fit(obj, start_concentration=float(y[0]))
    assert res.start_concentration == pytest.approx(float(y[0]), rel=0.15)


def test_a_background_above_the_window_minimum_is_not_clipped():
    """The measured bound must not silently overrule an explicit value.

    A decay approaching its asymptote from above cannot pass below it, so the
    lowest post-peak sample bounds a *measured* background -- but a caller may
    know the level from a separate measurement, and noise pushes single samples
    under the true asymptote. Their value is taken as given instead.
    """
    obj, y = _first_order_peak(150.0)
    window = (obj.time[0], obj.time[-1])
    peak_idx = int(np.argmax(y))
    floor = float(np.nanmin(y[peak_idx:]))
    high = floor * 1.2

    manual = obj.fit_decay(window, model="first_order", background=high, optimize=False)
    assert manual.background == pytest.approx(high, rel=1e-9)

    # And the optimiser is free to stay above the floor when seeded there.
    fitted = obj.fit_decay(window, model="first_order", background=high)
    assert fitted.background > 0


def test_a_dragged_start_above_the_peak_does_not_snap_back():
    """The GUI can hand over a start level above the peak mid-drag."""
    obj, y = _first_order_peak(150.0)
    high = float(y.max()) * 1.1
    res = obj.fit_decay(
        (obj.time[0], obj.time[-1]),
        model="first_order",
        start_concentration=high,
        optimize=False,
    )
    assert res.start_concentration == pytest.approx(high, rel=1e-6)


def test_optimize_false_stops_at_the_guess():
    """The GUI's live preview must show exactly what was typed/dragged."""
    obj, _ = _first_order_peak(150.0)
    res = _fit(obj, background=42.0, peak_concentration=900.0, optimize=False)
    assert res.background == pytest.approx(42.0, rel=1e-6)
    assert res.peak_concentration == pytest.approx(900.0, rel=1e-6)


def test_errors_are_reported_for_the_fitted_levels():
    obj, _ = _first_order_peak(150.0)
    res = _fit(obj)
    for key in ("P0", "xi", "xmax"):
        assert key in res.errors
        assert np.isfinite(res.errors[key])


# -- model preference --------------------------------------------------------


def test_zeroth_order_is_disfavoured_relative_to_first_order():
    assert _decay._MODEL_PENALTY["zeroth_order"] > _decay._MODEL_PENALTY["first_order"]
    assert _decay._MODEL_PENALTY["zeroth_order"] >= 1.4


@pytest.mark.parametrize("initial_excess", [0.0, 150.0])
def test_auto_selects_first_order_for_a_first_order_peak(initial_excess):
    """An elevated start used to push 'auto' onto the zeroth-order model."""
    obj, _ = _first_order_peak(initial_excess)
    res = obj.fit_decay((obj.time[0], obj.time[-1]), model="auto")
    assert res.model != "zeroth_order"


# -- back-compat -------------------------------------------------------------


@pytest.mark.parametrize(
    "model,loss",
    [
        ("zeroth_order", [0.5]),
        ("first_order", [1 / 400.0]),
        ("second_order", [2e-5]),
        ("combined", [1 / 600.0, 1e-5]),
    ],
)
def test_legacy_popt_without_the_initial_excess_still_evaluates(model, loss):
    """Saved fits predate the trailing ``xi`` parameter; they must still draw."""
    t = np.array([0.0, 450.0, 900.0])
    legacy = _decay.decay_curve(model, t, [*loss, 100.0, 2.0, 300.0, 300.0])
    explicit = _decay.decay_curve(model, t, [*loss, 100.0, 2.0, 300.0, 300.0, 0.0])
    assert np.allclose(legacy, explicit)
    # xi = 0 means the curve opens at the background, as it always did.
    assert legacy[0] == pytest.approx(100.0)


# -- half-life is defined for every loss model -------------------------------


@pytest.mark.parametrize(
    "model,loss",
    [
        ("zeroth_order", [0.5]),
        ("first_order", [1 / 400.0]),
        ("second_order", [2e-5]),
        ("combined", [1 / 600.0, 1e-5]),
    ],
)
def test_half_life_matches_when_the_modelled_excess_actually_halves(model, loss):
    """Solved per model, checked against the model's own decay kernel."""
    xmax = 500.0
    reported = _decay.DecayFitMixin._half_life_hours(model, loss, xmax)
    assert np.isfinite(reported) and reported > 0

    kernel = _decay._DECAY_EXCESS[model]
    td = np.linspace(0.0, reported * 3600 * 3, 300001)
    measured = td[int(np.argmin(np.abs(kernel(td, *loss, xmax) - xmax / 2)))] / 3600
    assert reported == pytest.approx(measured, rel=1e-3)


def test_half_life_and_wall_loss_survive_a_non_exponential_model():
    """They used to be None unless the fit picked a model with a linear term."""
    obj, _ = _first_order_peak(150.0)
    res = obj.fit_decay(
        (obj.time[0], obj.time[-1]), model="second_order", air_exchange_rate=2.0
    )
    assert res.model == "second_order"
    assert res.loss_rate_per_hour is None  # genuinely has no first-order term
    assert np.isfinite(res.half_life_hours) and res.half_life_hours > 0
    assert res.wall_loss_rate_per_hour == pytest.approx(
        res.decay_rate_per_hour - 2.0, rel=1e-9
    )


# -- the two levels are independent, in both directions ----------------------


# Kept above -TRUE_BG so the synthetic concentration stays positive.
@pytest.mark.parametrize("initial_excess", [-30.0, -60.0, -80.0])
def test_a_raised_baseline_is_pinned_and_reported(initial_excess):
    """A window opening below the settling level is clamped, not hidden.

    An excess is an excess: ``xi >= 0`` (GitHub #30). Where the data would
    rather have a negative one -- here, a synthetic peak whose baseline is
    lifted after the emission so it settles above where it started -- the fit
    sits on the bound and says so, rather than silently returning zero.
    """
    obj, y = _first_order_peak(initial_excess)
    assert y[-1] > y[0], "the synthetic case must actually end above its start"

    res = _fit(obj)

    assert res.initial_excess == 0.0
    assert res.start_concentration == pytest.approx(res.background)
    assert res.start_at_bound is True

    # The flag has to be worth raising: the model cannot represent this peak,
    # so the fit absorbs it by dragging the background down to meet the opening
    # level and slowing the decay to match. Both are visibly wrong, which is
    # exactly why the user is told rather than handed a silent zero.
    assert res.background < 0.9 * TRUE_BG
    assert res.params["k"] < 0.9 * TRUE_K


@pytest.mark.parametrize("initial_excess", [-5.0, 0.0, 60.0, 120.0, 300.0])
def test_an_ordinary_peak_is_not_flagged(initial_excess):
    """The flag must mean something -- it cannot be on for every fit.

    ``-5`` is there on purpose: a start a hair below the background is fitting
    noise on a peak of several hundred, not a raised baseline.
    """
    res = _fit(_first_order_peak(initial_excess)[0])
    assert res.start_at_bound is False
    # ... and these are the fits that recover the truth.
    assert res.background == pytest.approx(TRUE_BG, rel=0.10)
    assert res.params["k"] == pytest.approx(TRUE_K, rel=0.10)


def test_the_flag_survives_whichever_level_rung_wins():
    """It comes from the rungs that fit xi, not from the one that won.

    "anchored" pins the start at the background by construction, so it can
    never report wanting to go below it; if the verdict were read off the
    winner, a peak that opened below its settling level would vanish into a
    dragged-down background without a word.
    """
    res = _fit(_first_order_peak(-60.0)[0])
    assert res.start_at_bound is True
    assert res.initial_excess == 0.0  # i.e. the winner looks "anchored"


def test_the_two_levels_still_move_independently_above_the_background():
    """Raising the start must not drag the background up with it."""
    backgrounds = []
    for initial_excess in (0.0, 60.0, 120.0):
        obj, _ = _first_order_peak(initial_excess)
        res = _fit(obj)
        backgrounds.append(res.background)
        assert res.background == pytest.approx(TRUE_BG, rel=0.10)
    assert max(backgrounds) - min(backgrounds) < 0.15 * TRUE_BG


@pytest.mark.parametrize(
    "model", ["zeroth_order", "first_order", "second_order", "combined"]
)
def test_every_model_evaluates_with_a_start_below_the_background(model):
    """The kernels must stay finite and positive on the low side too."""
    loss = {
        "zeroth_order": [0.5],
        "first_order": [1 / 300.0],
        "second_order": [2e-5],
        "combined": [1 / 400.0, 1e-5],
    }[model]
    t = np.linspace(0.0, 900.0, 901)
    curve = _decay.decay_curve(model, t, [*loss, 200.0, 3.0, 300.0, 300.0, -60.0])

    assert np.all(np.isfinite(curve))
    assert np.all(curve >= 0.0)
    assert curve[0] == pytest.approx(140.0, rel=1e-6)  # P0 + xi
    assert curve.max() > 200.0


def test_params_agree_with_the_reported_initial_excess():
    obj, _ = _first_order_peak(-60.0)
    res = _fit(obj)
    assert res.params["xi"] >= 0
    assert res.params["xi"] == pytest.approx(res.initial_excess, rel=1e-9)


def test_a_start_typed_below_the_background_is_clamped_too():
    """The manual route obeys the same bound as the fitted one."""
    obj, _ = _first_order_peak(0.0)
    res = obj.fit_decay(
        (obj.time[0], obj.time[-1]),
        model="first_order",
        background=TRUE_BG,
        start_concentration=TRUE_BG * 0.4,
        optimize=False,
    )
    assert res.background == pytest.approx(TRUE_BG, rel=1e-6)
    assert res.initial_excess == 0.0
    assert res.start_concentration == pytest.approx(TRUE_BG, rel=1e-6)
    assert res.start_at_bound is True


def test_a_start_typed_above_the_background_is_honoured():
    obj, _ = _first_order_peak(0.0)
    res = obj.fit_decay(
        (obj.time[0], obj.time[-1]),
        model="first_order",
        background=TRUE_BG,
        start_concentration=TRUE_BG * 1.6,
        optimize=False,
    )
    assert res.start_concentration == pytest.approx(TRUE_BG * 1.6, rel=1e-6)
    assert res.start_at_bound is False
