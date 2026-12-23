"""
Build step 3: the sim core. Deliberately small.

Takes an engine's (n_paths, horizon, n_assets) log returns, applies portfolio
weights, compounds, and returns a (n_paths, horizon + 1) matrix of portfolio
value starting at 1.0.

The effort in this project belongs in the engines and the output layer, not
here. But two things in this file are easy to get silently wrong, and both
would corrupt every number downstream.

TRAP 1: weighting in log space
-------------------------------
Log returns add across TIME, not across ASSETS.

    WRONG:  portfolio_log = sum_i w_i * asset_log_i
    RIGHT:  portfolio_log = ln(1 + sum_i w_i * (exp(asset_log_i) - 1))

The wrong form is a geometric-mean approximation. It agrees to ~4 decimal
places on quiet days, which is why it passes casual review, and diverges
exactly when moves are large, in the tail. It also systematically *understates*
portfolio return (by Jensen's inequality), so losses look bigger and gains
smaller than they were. We convert to simple space, weight, convert back.
`test_sim.py::test_weighting_in_log_space_understates_and_is_wrong` measures it.

TRAP 2: dead holdings
----------------------
When a name stops trading, its column is 0.0-padded (see contract.py). Leaving
its weight allocated models capital frozen in a phantom position at exactly
0% forever, which suppresses portfolio volatility and flatters the tail.

Instead we redistribute its weight across the names trading on that sampled
day, which is what an index does on deletion. This requires knowing which
historical row each simulated day came from, which is why row-resampling
engines expose `sample_rows`. A parametric engine cannot do this at all: it
invents days that correspond to no date, so it has no delisting information.
That limitation is real and gets disclosed rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.contract import (
    HistoricalPanel,
    ReturnEngine,
    RowResamplingEngine,
    validate_engine_output,
)


@dataclass(frozen=True)
class Portfolio:
    """Weights by ticker. Normalised on construction; long-only."""

    weights: dict[str, float]
    label: str = "portfolio"

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("portfolio must hold at least one asset")
        if not np.isfinite(list(self.weights.values())).all():
            raise ValueError(f"weights must be finite numbers, got {self.weights}")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("negative weights (shorts) unsupported: drawdown maths assumes W > 0")
        if sum(self.weights.values()) <= 0:
            raise ValueError("weights must sum to something positive")

    def normalised(self) -> dict[str, float]:
        total = sum(self.weights.values())
        return {t: w / total for t, w in self.weights.items()}

    def vector(self, tickers: list[str]) -> np.ndarray:
        """Weights aligned to the panel's column order. Absent tickers get 0."""
        norm = self.normalised()
        unknown = sorted(set(norm) - set(tickers))
        if unknown:
            raise KeyError(f"portfolio holds tickers absent from the panel: {unknown}")
        return np.array([norm.get(t, 0.0) for t in tickers], dtype=np.float64)

    @property
    def tickers(self) -> list[str]:
        return sorted(self.weights)


@dataclass(frozen=True)
class SimulationPaths:
    """(n_paths, horizon + 1) of portfolio value, every path starting at 1.0."""

    values: np.ndarray
    weights_were_redistributed: bool  # False means dead holdings could not be handled

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError(f"values must be 2-D, got shape {self.values.shape}")
        if not np.allclose(self.values[:, 0], 1.0):
            raise ValueError("every path must start at exactly 1.0")

    @property
    def n_paths(self) -> int:
        return int(self.values.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.values.shape[1]) - 1


def portfolio_simple_returns(
    asset_log_returns: np.ndarray,
    weight_vector: np.ndarray,
    alive: np.ndarray | None = None,
) -> np.ndarray:
    """Collapse (..., n_assets) log returns to (...) portfolio simple returns.

    Handles both traps. `alive` is a boolean array broadcastable to
    asset_log_returns; where False, that asset's weight is redistributed across
    the survivors for that day.
    """
    simple: np.ndarray = np.expm1(asset_log_returns)  # TRAP 1: leave log space before weighting

    if alive is None:
        unmasked: np.ndarray = simple @ weight_vector
        return unmasked

    # TRAP 2: renormalise weights across the names actually trading that day.
    live_weight = alive * weight_vector
    denom = live_weight.sum(axis=-1, keepdims=True)
    effective = live_weight / np.where(denom == 0.0, 1.0, denom)
    masked: np.ndarray = (np.where(alive, simple, 0.0) * effective).sum(axis=-1)
    return masked


def simulate(
    engine: ReturnEngine,
    panel: HistoricalPanel,
    portfolio: Portfolio,
    n_paths: int,
    horizon: int,
    rng: np.random.Generator,
) -> SimulationPaths:
    """Run one simulation. The only function callers need.

    Uses `sample_rows` when the engine offers it, so dead holdings are handled;
    falls back to `sample` otherwise and records that fact on the result so the
    output layer can disclose it.
    """
    w = portfolio.vector(panel.tickers)

    if isinstance(engine, RowResamplingEngine):
        rows = engine.sample_rows(n_paths, horizon, rng)
        asset_log = panel.log_returns[rows]
        alive = panel.alive[rows]
        redistributed = True
    else:
        asset_log = engine.sample(n_paths, horizon, rng)
        alive = None
        redistributed = False

    validate_engine_output(asset_log, n_paths, horizon, panel.n_assets)

    port_simple = portfolio_simple_returns(asset_log, w, alive)
    wealth = np.cumprod(1.0 + port_simple, axis=1)
    values = np.concatenate([np.ones((n_paths, 1)), wealth], axis=1)

    return SimulationPaths(values=values, weights_were_redistributed=redistributed)


if __name__ == "__main__":
    from datetime import date

    from src.data import Lookback, load_panel
    from src.engines.historical import HistoricalBootstrapEngine

    panel, _ = load_panel(
        Lookback(date(2016, 1, 4), date(2026, 1, 23)), ["AAPL", "MSFT", "JPM", "XOM"]
    )
    engine = HistoricalBootstrapEngine(panel)
    pf = Portfolio({t: 1.0 for t in panel.tickers}, label="equal weight")
    paths = simulate(engine, panel, pf, n_paths=10_000, horizon=252, rng=np.random.default_rng(42))

    print(f"paths {paths.values.shape}  (n_paths, horizon + 1), all starting at 1.0")
    terminal = paths.values[:, -1] - 1.0
    print(f"terminal return  p1 {np.percentile(terminal, 1):+.1%}  "
          f"median {np.median(terminal):+.1%}  p99 {np.percentile(terminal, 99):+.1%}")

    # TRAP 1, measured on this real portfolio.
    w = pf.vector(panel.tickers)
    right = np.log1p(portfolio_simple_returns(panel.log_returns, w))
    wrong = panel.log_returns @ w
    print("\nTRAP 1: cumulative portfolio return over the lookback:")
    print(f"  correct (weight in simple space) : {np.expm1(right.sum()):+.1%}")
    print(f"  wrong   (weight in log space)    : {np.expm1(wrong.sum()):+.1%}")
    print(f"  worst single-day gap             : {np.abs(right - wrong).max():.4%}")
