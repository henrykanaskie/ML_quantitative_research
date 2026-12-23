"""Sim core: the two traps documented in src/sim.py, plus path-matrix shape."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.contract import HistoricalPanel
from src.engines.historical import HistoricalBootstrapEngine
from src.sim import Portfolio, SimulationPaths, portfolio_simple_returns, simulate


def make_panel(log_returns, alive=None):
    lr = np.asarray(log_returns, dtype=np.float64)
    alive = np.ones_like(lr, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    dates = np.array([date(2020, 1, 1) for _ in range(lr.shape[0])], dtype=object)
    return HistoricalPanel(["A", "B"], dates, lr, alive, date(2020, 12, 31))


# ---------------------------------------------------------------- TRAP 1

def test_weighting_happens_in_simple_space():
    """Hand-computed: 50/50 of +10% and -10% simple is exactly 0%."""
    log = np.log1p(np.array([[0.10, -0.10]]))
    got = portfolio_simple_returns(log, np.array([0.5, 0.5]))
    assert got[0] == pytest.approx(0.0, abs=1e-15)


def test_weighting_in_log_space_understates_and_is_wrong():
    """The bug this project must never ship. Log returns don't add across assets.

    Weighting in log space gives ln(1.1)*0.5 + ln(0.9)*0.5 = -0.00504, i.e.
    -0.5%, for a portfolio whose true return is exactly 0%. The error always
    understates the return (Jensen's inequality), so losses look worse than they
    were. It grows with dispersion: smallest in calm markets, largest in the tail.
    """
    log = np.log1p(np.array([[0.10, -0.10]]))
    w = np.array([0.5, 0.5])

    right = portfolio_simple_returns(log, w)[0]
    wrong = np.expm1((log @ w)[0])

    assert right == pytest.approx(0.0, abs=1e-15)
    assert wrong == pytest.approx(-0.00501, abs=1e-4)
    assert wrong < right, "the log-space error must understate; if not, re-derive"


def test_log_space_error_grows_with_dispersion():
    """Small on quiet days (why it passes review), large in the tail (why it matters)."""
    w = np.array([0.5, 0.5])
    gaps = []
    for move in (0.01, 0.10, 0.30):
        log = np.log1p(np.array([[move, -move]]))
        gaps.append(abs(portfolio_simple_returns(log, w)[0] - np.expm1((log @ w)[0])))
    assert gaps[0] < gaps[1] < gaps[2]
    assert gaps[0] < 1e-4 and gaps[2] > 1e-2


# ---------------------------------------------------------------- TRAP 2

def test_dead_holding_weight_is_redistributed_not_left_flat():
    """Alive asset returns +1%; dead asset must not dilute it to +0.5%."""
    log = np.log1p(np.array([[0.01, 0.0]]))
    alive = np.array([[True, False]])
    got = portfolio_simple_returns(log, np.array([0.5, 0.5]), alive)
    assert got[0] == pytest.approx(0.01)


def test_returns_leading_into_a_delisting_are_kept():
    """The catastrophic day BEFORE the delisting must still hit the portfolio."""
    log = np.log1p(np.array([[0.01, -0.90], [0.01, 0.0]]))
    alive = np.array([[True, True], [True, False]])
    got = portfolio_simple_returns(log, np.array([0.5, 0.5]), alive)
    assert got[0] == pytest.approx(-0.445)  # the collapse is NOT dropped
    assert got[1] == pytest.approx(0.01)  # then weight moves to the survivor


def test_all_dead_row_returns_zero_not_nan():
    log = np.zeros((1, 2))
    got = portfolio_simple_returns(log, np.array([0.5, 0.5]), np.array([[False, False]]))
    assert got[0] == 0.0 and np.isfinite(got[0])


# ---------------------------------------------------------------- path matrix

def test_path_matrix_shape_and_start_value():
    panel = make_panel(np.log1p(np.full((50, 2), 0.001)))
    engine = HistoricalBootstrapEngine(panel)
    pf = Portfolio({"A": 1, "B": 1})
    paths = simulate(engine, panel, pf, n_paths=7, horizon=13, rng=np.random.default_rng(0))

    assert paths.values.shape == (7, 14)  # horizon + 1
    assert np.allclose(paths.values[:, 0], 1.0)
    assert paths.horizon == 13 and paths.n_paths == 7


def test_paths_must_start_at_one():
    with pytest.raises(ValueError, match="start at exactly 1.0"):
        SimulationPaths(values=np.full((3, 5), 2.0), weights_were_redistributed=True)


def test_row_resampling_engine_enables_weight_redistribution():
    panel = make_panel(np.zeros((30, 2)))
    engine = HistoricalBootstrapEngine(panel)
    paths = simulate(engine, panel, Portfolio({"A": 1, "B": 1}), 5, 10, np.random.default_rng(0))
    assert paths.weights_were_redistributed is True


def test_same_seed_reproduces_paths_exactly():
    panel = make_panel(np.log1p(np.random.default_rng(3).normal(0, 0.01, (200, 2))))
    engine = HistoricalBootstrapEngine(panel)
    pf = Portfolio({"A": 1, "B": 1})
    a = simulate(engine, panel, pf, 50, 20, np.random.default_rng(9)).values
    b = simulate(engine, panel, pf, 50, 20, np.random.default_rng(9)).values
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- portfolio

def test_weights_normalise():
    assert Portfolio({"A": 3, "B": 1}).normalised() == {"A": 0.75, "B": 0.25}


def test_portfolio_rejects_shorts_and_empties():
    with pytest.raises(ValueError, match="negative"):
        Portfolio({"A": -1.0})
    with pytest.raises(ValueError, match="at least one"):
        Portfolio({})


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_portfolio_rejects_weights_that_are_not_finite(bad):
    with pytest.raises(ValueError, match="finite"):
        Portfolio({"A": bad, "B": 1.0})


def test_unknown_ticker_is_a_loud_error():
    with pytest.raises(KeyError, match="ZZZZ"):
        Portfolio({"ZZZZ": 1.0}).vector(["A", "B"])
