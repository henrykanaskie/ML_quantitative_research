"""Out-of-sample check of the tail forecasts: is a 95% VaR breached 5% of the time?

    python -m research.validation.var_backtest

Walk forward through history. At each forecast date T, load the panel with
`as_of=T` so nothing later can be read, forecast the next `horizon` days, then
compare with what the same portfolio really did over those days. The windows do
not overlap, so within one portfolio the breaches can be counted as separate
trials. Different portfolios share the same dates and are not independent.

Forecasts resample days on which since-dead holdings still traded, exactly as
the report does, while the outcome is that of the holdings alive at the time.

A few dozen windows is little evidence. A 99% VaR expects less than one breach
here, so only a badly wrong 99% forecast can show up.
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from src.cli import build_parser
from src.contract import HistoricalPanel, ReturnEngine
from src.data import (
    DEFAULT_PANEL_PATH,
    Identity,
    Lookback,
    load_panel,
    universe_alive_at_start,
)
from src.engines.block import BlockBootstrapEngine
from src.engines.gaussian import GaussianBaselineEngine
from src.engines.historical import HistoricalBootstrapEngine
from src.metrics import conditional_value_at_risk, max_drawdowns, terminal_returns, value_at_risk
from src.sim import Portfolio, portfolio_simple_returns, simulate

ENGINES: dict[str, Callable[[HistoricalPanel], ReturnEngine]] = {
    "historical": HistoricalBootstrapEngine,
    "block": BlockBootstrapEngine,
    "gaussian": GaussianBaselineEngine,
}
LEVELS = (0.95, 0.99)


@dataclass(frozen=True)
class Forecasts:
    """One engine's forecasts for one portfolio, one entry per window."""

    window: np.ndarray  # first day of each window
    realized_return: np.ndarray
    realized_drawdown: np.ndarray
    var: dict[float, np.ndarray]  # level -> forecast loss, positive
    cvar: dict[float, np.ndarray]
    drawdown_p5: np.ndarray  # forecast 5th-percentile drawdown, negative

    def breaches(self, level: float) -> np.ndarray:
        return self.realized_return < -self.var[level]

    @property
    def drawdown_breaches(self) -> np.ndarray:
        return self.realized_drawdown < self.drawdown_p5


def backtest(
    lookback: Lookback,
    tickers: list[str],
    *,
    identity: Identity = "as_of",
    horizon: int = 21,
    min_history: int = 756,
    n_paths: int = 10_000,
    seed: int = 0,
    panel_path: Path = DEFAULT_PANEL_PATH,
) -> dict[str, Forecasts]:
    """Walk forward over the lookback with an equal-weight portfolio."""
    full, _ = load_panel(lookback, tickers, panel_path, identity)
    portfolio = Portfolio({t: 1.0 for t in full.tickers})
    weights = portfolio.vector(full.tickers)
    starts = range(min_history, full.t_hist - horizon + 1, horizon)
    if not starts:
        raise ValueError(f"need {min_history + horizon} days of history, got {full.t_hist}")

    realized: list[tuple[float, float]] = []
    forecast: dict[str, list[list[float]]] = {name: [] for name in ENGINES}
    for i in starts:
        known = Lookback(lookback.start, full.dates[i - 1])
        past, _ = load_panel(known, tickers, panel_path, identity)
        # As in the report, the normal is not fitted on assumed delisting days.
        observed, _ = load_panel(known, tickers, panel_path, identity, None)

        ahead = slice(i, i + horizon)
        daily = portfolio_simple_returns(full.log_returns[ahead], weights, full.alive[ahead])
        path = np.concatenate([[1.0], np.cumprod(1.0 + daily)])[None, :]
        realized.append((terminal_returns(path)[0], max_drawdowns(path)[0]))

        for name, build in ENGINES.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the normal drops incomplete rows, by design
                engine = build(observed if name == "gaussian" else past)
            rng = np.random.default_rng([seed, i])
            values = simulate(engine, past, portfolio, n_paths, horizon, rng).values
            outcome = terminal_returns(values)
            forecast[name].append(
                [value_at_risk(outcome, level) for level in LEVELS]
                + [conditional_value_at_risk(outcome, level) for level in LEVELS]
                + [float(np.quantile(max_drawdowns(values), 0.05))]
            )

    actual = np.array(realized)
    out = {}
    for name, rows in forecast.items():
        f = np.array(rows)
        out[name] = Forecasts(
            window=full.dates[list(starts)],
            realized_return=actual[:, 0],
            realized_drawdown=actual[:, 1],
            var={level: f[:, k] for k, level in enumerate(LEVELS)},
            cvar={level: f[:, len(LEVELS) + k] for k, level in enumerate(LEVELS)},
            drawdown_p5=f[:, -1],
        )
    return out


def report(label: str, results: dict[str, Forecasts], p_value: bool = True) -> str:
    """Breach counts against the number a correct forecast expects."""
    n = len(next(iter(results.values())).realized_return)
    lines = [f"\n{label}: {n} windows"]
    for name, r in results.items():
        checks = [(f"VaR {level:.0%}", r.breaches(level), 1 - level) for level in LEVELS]
        checks.append(("drawdown p5", r.drawdown_breaches, 0.05))
        for check, breached, rate in checks:
            k = int(breached.sum())
            line = f"  {name:<11}{check:<12}{k:>4} breaches, expected {n * rate:>5.1f}"
            if not p_value:
                line += f"   in {len(set(r.window[breached]))} different periods"
            if p_value:
                line += f"   p={binomtest(k, n, rate).pvalue:.2f}"
            lines.append(line)
        if not p_value:
            days, counts = np.unique(r.window[r.breaches(0.99)], return_counts=True)
            worst = sorted(zip(counts, days, strict=True), reverse=True)[:3]
            shown = ", ".join(f"{day} ({count})" for count, day in worst)
            lines.append(f"  {name:<11}VaR 99% broke most in the periods starting {shown}")
        hit = r.breaches(0.95)
        if hit.any():
            lines.append(
                f"  {name:<11}loss when VaR 95% broke: {-r.realized_return[hit].mean():.1%} real, "
                f"{r.cvar[0.95][hit].mean():.1%} forecast by CVaR 95%"
            )
    return "\n".join(lines)


def pool(runs: list[dict[str, Forecasts]]) -> dict[str, Forecasts]:
    def join(parts: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts)

    return {
        name: Forecasts(
            window=join([r[name].window for r in runs]),
            realized_return=join([r[name].realized_return for r in runs]),
            realized_drawdown=join([r[name].realized_drawdown for r in runs]),
            var={level: join([r[name].var[level] for r in runs]) for level in LEVELS},
            cvar={level: join([r[name].cvar[level] for r in runs]) for level in LEVELS},
            drawdown_p5=join([r[name].drawdown_p5 for r in runs]),
        )
        for name in runs[0]
    }


def main() -> None:
    window = build_parser().parse_args([])  # the same default window as the CLI
    p = argparse.ArgumentParser(description="Out-of-sample VaR and drawdown breach counts.")
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--paths", type=int, default=10_000)
    p.add_argument("--universes", type=int, default=10, help="Random 8-name member portfolios.")
    args = p.parse_args()

    lookback = Lookback(window.start, window.as_of)
    four = backtest(
        lookback, ["AAPL", "MSFT", "JPM", "XOM"], horizon=args.horizon, n_paths=args.paths
    )
    print(report("AAPL/MSFT/JPM/XOM", four))

    runs = [
        backtest(
            lookback, universe_alive_at_start(lookback, 8, seed), identity="start",
            horizon=args.horizon, n_paths=args.paths,
        )
        for seed in range(args.universes)
    ]
    if runs:
        label = f"{len(runs)} random 8-name portfolios of 2016 index members, pooled"
        print(report(label, pool(runs), p_value=False))


if __name__ == "__main__":
    main()
