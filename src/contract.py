"""
THE FROZEN DATA CONTRACT. Read before writing any engine.

Every module talks through the shapes defined here. If a module disagrees with
this file, the module is wrong. Nothing here computes anything; it defines
shapes, validates them, and documents the two places where the shapes are
subtle enough to get silently wrong.

    HistoricalPanel   (T_hist, n_assets)          log returns, no NaNs
         |
         v  engine.sample(n_paths, horizon, rng)
    sampled returns   (n_paths, horizon, n_assets) log returns, no NaNs
         |
         v  simulate(...)
    path matrix       (n_paths, horizon + 1)       portfolio value, starts 1.0

--------------------------------------------------------------------------
SUBTLETY 1: why the panel carries an `alive` mask
--------------------------------------------------------------------------
The contract says the returns array has no NaNs. But a survivorship-free panel
contains companies that stopped trading mid-window, and their post-delisting
cells have no return.

Filling those cells with 0.0 satisfies "no NaNs" but tells a lie: it models a
dead holding as a position that sits at exactly flat forever, which drags
simulated volatility down and makes the portfolio look calmer than it was.

So the panel carries BOTH: `log_returns` is 0.0-filled (contract-conformant,
safe to resample), and `alive` is a boolean mask of the same shape recording
where those zeros are real and where they are padding. The simulator uses
`alive` to redistribute a dead name's weight across survivors (which is what
an index does on deletion) instead of leaving capital in a phantom position.

Discarding `alive` and treating the zeros as real returns is survivorship bias
inverted: not a flattered tail, but a suppressed variance. Both are wrong.

--------------------------------------------------------------------------
SUBTLETY 2: log returns do NOT aggregate across assets
--------------------------------------------------------------------------
Log returns are additive across TIME, which is why we store them:

    total log return over a horizon = sum of daily log returns          ✓

They are NOT additive across ASSETS. For a portfolio with weights w:

    portfolio_log_return  !=  sum_i w_i * log_return_i                  ✗

    portfolio_log_return  ==  ln(1 + sum_i w_i * (exp(log_return_i) - 1))  ✓

The wrong version is a geometric-mean approximation. It is close when daily
moves are small (which is exactly why it survives code review) and it breaks
down precisely when moves are large, i.e. in the tail this project exists to
measure. `simulate()` converts to simple space, weights, then converts back.
`test_contract.py::test_weighting_in_log_space_is_wrong` pins the difference
down with numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol, runtime_checkable

import numpy as np

# --------------------------------------------------------------------------
# The historical panel
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoricalPanel:
    """Observed history. Shape (T_hist, n_assets), log returns, no NaNs.

    Attributes:
        tickers: column order. `log_returns[:, i]` belongs to `tickers[i]`.
        dates: row order, length T_hist.
        log_returns: ln(1 + simple_return). Dead cells are 0.0, see `alive`.
        alive: True where the asset actually traded. False marks padding.
        as_of: the hard wall. No data after this date is present, by construction.
    """

    tickers: list[str]
    dates: np.ndarray  # dtype=object, datetime.date
    log_returns: np.ndarray  # (T_hist, n_assets) float64
    alive: np.ndarray  # (T_hist, n_assets) bool
    as_of: date

    def __post_init__(self) -> None:
        validate_panel(self)

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def t_hist(self) -> int:
        return len(self.dates)

    @property
    def shape(self) -> tuple[int, int]:
        return self.log_returns.shape

    def column(self, ticker: str) -> np.ndarray:
        return self.log_returns[:, self.tickers.index(ticker)]

    def death_row(self, ticker: str) -> int | None:
        """First row index where the ticker is no longer trading, or None."""
        col = self.alive[:, self.tickers.index(ticker)]
        traded = np.flatnonzero(col)
        if traded.size == 0:
            return 0
        last = int(traded[-1])
        return last + 1 if last + 1 < self.t_hist else None


def validate_panel(panel: HistoricalPanel) -> None:
    """Raise if the panel violates the contract. Called on construction."""
    lr, alive = panel.log_returns, panel.alive
    expected = (len(panel.dates), len(panel.tickers))

    if lr.ndim != 2 or lr.shape != expected:
        raise ValueError(f"log_returns shape {lr.shape} != (T_hist, n_assets) {expected}")
    if alive.shape != expected:
        raise ValueError(f"alive shape {alive.shape} != {expected}")
    if alive.dtype != np.bool_:
        raise TypeError(f"alive must be boolean, got {alive.dtype}")
    if not np.isfinite(lr).all():
        bad = np.argwhere(~np.isfinite(lr))[:5]
        raise ValueError(f"log_returns contains NaN/inf at rows/cols {bad.tolist()}")
    if len(set(panel.tickers)) != len(panel.tickers):
        raise ValueError("duplicate tickers in panel")
    if panel.dates[-1] > panel.as_of:
        raise ValueError(f"LOOKAHEAD: panel ends {panel.dates[-1]} > as_of {panel.as_of}")
    if not (lr[~alive] == 0.0).all():
        raise ValueError("cells marked not-alive must be exactly 0.0 padding")


# --------------------------------------------------------------------------
# The engine interface
# --------------------------------------------------------------------------


@runtime_checkable
class ReturnEngine(Protocol):
    """Every return engine implements exactly this.

    An engine is constructed with a HistoricalPanel (so it knows n_assets and
    whatever it needs to fit), then sampled from repeatedly.
    """

    name: str

    def sample(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Return (n_paths, horizon, n_assets) of log returns. No NaNs.

        Must use the passed `rng` and never touch global `np.random` state, so
        that a seed fully determines the output.
        """
        ...


@runtime_checkable
class RowResamplingEngine(ReturnEngine, Protocol):
    """An engine that works by resampling whole historical ROWS (dates).

    This is an extension of ReturnEngine, not a replacement: `sample()` still
    behaves identically. It additionally exposes the row indices it drew.

    Why the simulator needs them: to redistribute a delisted name's weight it
    must know which historical row each simulated day came from, so it can look
    up the `alive` mask for that row. Reconstructing that from the returns
    array alone is impossible.

    The Gaussian baseline does NOT implement this; it synthesises returns that
    correspond to no real date, so it has no rows to report and no way to know
    who was trading. That gap is itself informative: a parametric engine cannot
    represent a delisting at all.
    """

    def sample_rows(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Return (n_paths, horizon) int64 indices into the panel's rows."""
        ...


def validate_engine_output(out: np.ndarray, n_paths: int, horizon: int, n_assets: int) -> None:
    """Raise if an engine's output violates the contract."""
    expected = (n_paths, horizon, n_assets)
    if out.shape != expected:
        raise ValueError(f"engine returned {out.shape}, contract requires {expected}")
    if not np.isfinite(out).all():
        raise ValueError("engine returned non-finite values; contract requires no NaNs")
    if out.dtype.kind != "f":
        raise TypeError(f"engine must return floats, got {out.dtype}")


# --------------------------------------------------------------------------
# Conversions: the only sanctioned way to move between return spaces
# --------------------------------------------------------------------------


def to_log(simple: np.ndarray) -> np.ndarray:
    """simple return -> log return. Values <= -1 (total wipeout) are invalid."""
    if np.any(simple <= -1.0):
        raise ValueError("simple return <= -100% has no finite log return")
    log: np.ndarray = np.log1p(simple)
    return log


def to_simple(log: np.ndarray) -> np.ndarray:
    """log return -> simple return. Uses expm1 for precision near zero."""
    simple: np.ndarray = np.expm1(log)
    return simple


__all__ = [
    "HistoricalPanel",
    "ReturnEngine",
    "RowResamplingEngine",
    "to_log",
    "to_simple",
    "validate_engine_output",
    "validate_panel",
]
