"""
Risk metrics. Pure numpy over a (n_paths, horizon + 1) path matrix.

Every function returns a *distribution*, one number per path, never a single
summary. Collapsing to a scalar is the output layer's job, and the output layer
is required to show the spread beside it (modeling rule 4).

WHY DRAWDOWN IS THE HEADLINE
----------------------------
Terminal return says where you ended. Max drawdown says the worst loss you had
to sit through to get there. Investors rarely fail because the ten-year number
was bad; they fail because a 45% drawdown in year three made them capitulate at
the bottom. A report showing only terminal outcomes describes a journey nobody
actually experiences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Deliberately dense in the left tail. A 25/50/75 ladder hides the region where
# a portfolio actually breaks.
DEFAULT_PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def terminal_returns(values: np.ndarray) -> np.ndarray:
    """Total return per path. (n_paths,). Paths start at 1.0."""
    returns: np.ndarray = values[:, -1] / values[:, 0] - 1.0
    return returns


def max_drawdowns(values: np.ndarray) -> np.ndarray:
    """Worst peak-to-trough decline per path, as a negative fraction. (n_paths,).

    `np.maximum.accumulate` gives every path's running high-water mark in one
    pass, so this is a couple of array operations rather than a loop over paths.
    The starting value 1.0 is included in the peak, so a path that only falls
    still registers a drawdown from day zero.
    """
    peak = np.maximum.accumulate(values, axis=1)
    drawdowns: np.ndarray = (values / peak - 1.0).min(axis=1)
    return drawdowns


def time_to_recovery(values: np.ndarray) -> np.ndarray:
    """Steps spent below the starting value. (n_paths,). Underwater duration."""
    underwater: np.ndarray = (values < values[:, [0]]).sum(axis=1)
    return underwater


def value_at_risk(outcomes: np.ndarray, level: float = 0.95) -> float:
    """The loss exceeded (1 - level) of the time. Returned POSITIVE for a loss.

    VaR sign conventions cause a notorious class of off-by-a-minus bugs, so
    this commits: losses are positive. A negative result means even the tail
    was profitable.

    VaR's flaw: it says nothing about how far past the threshold things go. Two
    portfolios with identical VaR can hide very different disasters. Never
    quote it alone: that is what CVaR is for.
    """
    _check_level(level)
    return float(-np.quantile(outcomes, 1.0 - level))


def conditional_value_at_risk(outcomes: np.ndarray, level: float = 0.95) -> float:
    """Expected Shortfall: the AVERAGE loss given you are past the VaR.

    Lead with this. It is coherent (sub-additive, combining two portfolios can
    never increase it, which VaR can absurdly do) and it responds to the shape
    of the tail rather than one point on it.
    """
    _check_level(level)
    threshold = np.quantile(outcomes, 1.0 - level)
    tail = outcomes[outcomes <= threshold]
    return float(-tail.mean()) if tail.size else float(-threshold)


def probability_worse_than(outcomes: np.ndarray, threshold: float) -> float:
    return float((outcomes <= threshold).mean())


def percentile_ladder(
    outcomes: np.ndarray, percentiles: tuple[int, ...] = DEFAULT_PERCENTILES
) -> dict[int, float]:
    values = np.percentile(outcomes, percentiles)
    return {int(p): float(v) for p, v in zip(percentiles, values, strict=True)}


def fan_quantiles(
    values: np.ndarray, levels: tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)
) -> dict[int, np.ndarray]:
    """Quantile bands across time for the fan chart. {level: (horizon+1,)}."""
    return {int(p): np.percentile(values, p, axis=0) for p in levels}


@dataclass(frozen=True)
class Distribution:
    """Outcomes plus the summaries that must travel together.

    There is deliberately no `.value` or `.expected` accessor. Getting a point
    estimate out requires naming `mean` or `median` explicitly, and the report
    template prints the ladder beside it. Making the scalar slightly awkward to
    reach is a design decision, not an oversight.
    """

    name: str
    samples: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.samples.mean())

    @property
    def median(self) -> float:
        return float(np.median(self.samples))

    @property
    def ladder(self) -> dict[int, float]:
        return percentile_ladder(self.samples)

    @property
    def worst(self) -> float:
        return float(self.samples.min())

    @property
    def best(self) -> float:
        return float(self.samples.max())

    def var(self, level: float = 0.95) -> float:
        return value_at_risk(self.samples, level)

    def cvar(self, level: float = 0.95) -> float:
        return conditional_value_at_risk(self.samples, level)


def historical_worst_drawdown(
    panel_log_returns: np.ndarray, weight_vector: np.ndarray, alive: np.ndarray | None = None
) -> float:
    """Deepest drawdown that ACTUALLY occurred in the lookback.

    The honesty anchor for the whole report. A bootstrap can rearrange history
    but cannot invent a day worse than the worst day it was shown.

    Pass the panel's `alive` mask, so dead holdings are treated exactly as the
    simulator treats them instead of as flat 0% positions.
    """
    from src.sim import portfolio_simple_returns

    simple = portfolio_simple_returns(panel_log_returns, weight_vector, alive)
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + simple)])
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    daily = rng.standard_t(df=3, size=(5000, 252)) * 0.01
    values = np.concatenate([np.ones((5000, 1)), np.cumprod(1 + daily, axis=1)], axis=1)

    tr = Distribution("terminal", terminal_returns(values))
    dd = Distribution("drawdown", max_drawdowns(values))
    print("terminal " + "  ".join(f"p{p}:{v:+.0%}" for p, v in tr.ladder.items()))
    print(f"         VaR95 {tr.var():.1%}  CVaR95 {tr.cvar():.1%}  CVaR99 {tr.cvar(0.99):.1%}")
    print(f"drawdown median {dd.median:.1%}  p1 {dd.ladder[1]:.1%}  worst {dd.worst:.1%}")
