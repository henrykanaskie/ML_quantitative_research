"""
Build step 5b — the parametric Gaussian engine.

=============================================================================
  THIS ENGINE IS DELIBERATELY THE WORST ONE IN THE PROJECT.
  It UNDERSTATES TAIL RISK. It exists only to be the strawman the honest
  engines are measured against. Never wire it in as a default.
=============================================================================

It deliberately violates three of the five modeling rules in CLAUDE.md, and
that is its entire purpose — you cannot show someone the cost of an assumption
without building the thing that makes it:

  Rule 1  "No Gaussian-only modeling as the product."
          This IS the Gaussian model. It is labeled, opt-in via `--baseline`,
          and lazily imported in cli.py so it can never be reached by default.

  Rule 3  "Correlation is handled by sampling joint historical observations,
          not by assuming a fixed correlation matrix."
          This fits ONE covariance matrix over the whole lookback and assumes
          it holds in every regime. Measured on AAPL/MSFT/JPM/XOM, mean
          pairwise correlation runs 0.137 across the calmest half of days,
          0.698 on the top 5% most volatile, and 0.800 through the COVID
          crash — against the single 0.430 this engine assumes throughout.
          It therefore prices in diversification that a crisis does not
          deliver, which is the error that matters most when it matters most.

          Worth noting precisely: the spike is a property of sharp liquidity
          crises, not of losses generally. The 2022 bear market sat at 0.425,
          essentially the full-sample value, despite a large drawdown. "In a
          crash correlations go to 1" is true of March 2020 and false of 2022.

  Rule 5  (partially) It synthesises returns that correspond to no real date,
          so it cannot represent a delisting at all. `sim.py` detects this —
          it does not implement `RowResamplingEngine` — and the report
          discloses that dead holdings were treated as flat 0% positions.

WHY THE NORMAL DISTRIBUTION FAILS HERE
--------------------------------------
Fit a normal to daily equity returns and you get roughly 1% daily volatility.
Under that normal a -7% day is a 7-sigma event: probability ~1e-12, or once
every few billion years. Markets deliver several per decade. The distribution
is not wrong at the centre — it is wrong precisely in the tail, which is the
only region a risk tool exists to describe.

Run `python -m src.engines.gaussian` to see the gap measured on real data.

A NOTE ON FITTING WITH RAGGED DATA
----------------------------------
The panel 0.0-pads days when an asset was not trading. Fitting a covariance on
those zeros would invent a spurious "this asset was perfectly calm" signal and
shrink the estimated variance. So this engine fits on **complete-case rows**
only — days where every asset in the panel traded.

That is the honest choice available, and it is also a fourth strike against the
parametric approach: it has to throw away real data to get a matrix at all,
while the bootstrap engines use every row they are given. With a delisted name
in the portfolio, complete-case fitting can discard most of the panel.
"""

from __future__ import annotations

import warnings

import numpy as np

from src.contract import HistoricalPanel, validate_engine_output

MIN_COMPLETE_ROWS = 60


class GaussianBaselineEngine:
    """LABELED BASELINE — UNDERSTATES TAIL RISK. For contrast only, never default.

    Fits a multivariate normal (mean vector + covariance matrix) to the
    historical log returns and draws from it. That is the whole model: the
    textbook-naive approach, implemented faithfully so the comparison is fair.

    Deliberately does NOT implement `RowResamplingEngine`. It has no rows to
    report because it invents days that never happened, which is exactly why it
    cannot handle delistings and why `sim.py` flags it.
    """

    name = "gaussian-baseline (UNDERSTATES TAILS — comparison only)"

    def __init__(self, panel: HistoricalPanel) -> None:
        complete = panel.alive.all(axis=1)
        n_complete = int(complete.sum())

        if n_complete < MIN_COMPLETE_ROWS:
            raise ValueError(
                f"only {n_complete} complete-case rows (need >= {MIN_COMPLETE_ROWS}) — too much "
                "of the panel is padded to fit a covariance matrix. The bootstrap engines have "
                "no such limitation."
            )
        if n_complete < panel.t_hist:
            warnings.warn(
                f"gaussian baseline discarded {panel.t_hist - n_complete} of {panel.t_hist} rows "
                "to fit a covariance matrix (ragged panel). Bootstrap engines use all of them.",
                stacklevel=2,
            )

        fit_rows = panel.log_returns[complete]
        self.panel = panel
        self.n_fit_rows = n_complete
        self.mean = fit_rows.mean(axis=0)
        # rowvar=False: columns are variables. Getting this backwards silently
        # produces a (T x T) matrix and a much later, much more confusing error.
        self.covariance = np.cov(fit_rows, rowvar=False).reshape(panel.n_assets, panel.n_assets)

    @property
    def n_assets(self) -> int:
        return self.panel.n_assets

    def sample(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """(n_paths, horizon, n_assets) of log returns drawn from the fitted normal."""
        if n_paths < 1:
            raise ValueError("n_paths must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        out = rng.multivariate_normal(
            self.mean, self.covariance, size=(n_paths, horizon), method="cholesky"
        )
        validate_engine_output(out, n_paths, horizon, self.n_assets)
        return out

    def implied_correlation(self) -> np.ndarray:
        """The static correlation matrix this engine assumes holds in every regime.

        Compare against the correlation measured during the worst days in the
        panel — see the __main__ demo. The gap is the diversification this
        engine promises and a crash does not deliver.
        """
        sd = np.sqrt(np.diag(self.covariance))
        return self.covariance / np.outer(sd, sd)


if __name__ == "__main__":
    from datetime import date

    from scipy.stats import kurtosis

    from src.data import Lookback, load_panel
    from src.engines.historical import HistoricalBootstrapEngine
    from src.metrics import (
        Distribution,
        conditional_value_at_risk,
        max_drawdowns,
        terminal_returns,
    )
    from src.sim import Portfolio, simulate

    tickers = ["AAPL", "MSFT", "JPM", "XOM"]
    panel, _ = load_panel(Lookback(date(2016, 1, 4), date(2026, 1, 23)), tickers)
    pf = Portfolio({t: 1.0 for t in panel.tickers})

    gauss = GaussianBaselineEngine(panel)
    boot = HistoricalBootstrapEngine(panel)

    print(f"fitted on {gauss.n_fit_rows}/{panel.t_hist} complete-case rows\n")

    # 1. Marginal tail: the assumption failing at the level of a single day.
    daily = panel.log_returns[:, 0]
    sim_daily = gauss.sample(2000, 252, np.random.default_rng(0))[:, :, 0].ravel()
    print("SINGLE-DAY RETURNS (AAPL)")
    print(f"  excess kurtosis  real {kurtosis(daily):>6.2f}   gaussian {kurtosis(sim_daily):>6.2f}"
          "   (a normal is 0 by construction)")
    print(f"  worst day        real {np.expm1(daily.min()):>6.1%}   gaussian "
          f"{np.expm1(sim_daily.min()):>6.1%}")
    sigma = daily.std()
    print(f"  real days beyond 5 sigma: {(np.abs(daily - daily.mean()) > 5 * sigma).sum()}"
          "   a normal predicts ~0.0007 in 2528 days\n")

    # 2. Static correlation vs what actually happens by regime.
    #
    # Condition on VOLATILITY, not on the portfolio's own worst returns. The
    # latter selects days when any single holding moved a lot, which is not the
    # same thing as a crisis and badly understates the effect.
    tri = np.triu_indices(panel.n_assets, k=1)
    magnitude = np.abs(panel.log_returns).mean(axis=1)
    in_window = lambda a, b: np.array([a <= x <= b for x in panel.dates])  # noqa: E731

    def mean_corr(mask: np.ndarray) -> float:
        return float(np.corrcoef(panel.log_returns[mask], rowvar=False)[tri].mean())

    print("CROSS-ASSET CORRELATION — mean pairwise")
    print(f"  gaussian assumes, in every regime : {gauss.implied_correlation()[tri].mean():.3f}")
    print(f"  calmest 50% of days              : "
          f"{mean_corr(magnitude <= np.quantile(magnitude, 0.50)):.3f}")
    print(f"  top 5% highest-volatility days   : "
          f"{mean_corr(magnitude >= np.quantile(magnitude, 0.95)):.3f}")
    print(f"  COVID crash, Feb-Apr 2020        : "
          f"{mean_corr(in_window(date(2020, 2, 20), date(2020, 4, 15))):.3f}")
    print(f"  2022 bear market                 : "
          f"{mean_corr(in_window(date(2022, 1, 1), date(2022, 10, 31))):.3f}")
    print("  ^ one number cannot be all of these. The Gaussian engine prices in")
    print("    diversification that a sharp crisis does not deliver. Note the 2022")
    print("    row: a slow grinding bear market does NOT spike correlation — it is")
    print("    liquidity crises specifically that do.\n")

    # 3. Portfolio outcomes at two horizons.
    for horizon in (21, 252):
        b = simulate(boot, panel, pf, 20_000, horizon, np.random.default_rng(1))
        g = simulate(gauss, panel, pf, 20_000, horizon, np.random.default_rng(1))
        bt, gt = terminal_returns(b.values), terminal_returns(g.values)
        bd, gd = max_drawdowns(b.values), max_drawdowns(g.values)
        print(f"HORIZON {horizon} DAYS{'':<8}{'BOOTSTRAP':>12}{'GAUSSIAN':>12}{'ratio':>10}")
        for label, x, y in (
            ("  terminal p1", np.percentile(bt, 1), np.percentile(gt, 1)),
            ("  CVaR 99%", conditional_value_at_risk(bt, 0.99), conditional_value_at_risk(gt, 0.99)),
            ("  drawdown p1", np.percentile(bd, 1), np.percentile(gd, 1)),
            ("  worst drawdown", bd.min(), gd.min()),
        ):
            print(f"{label:<22}{x:>11.1%}{y:>12.1%}{abs(x) / abs(y):>9.2f}x")
        print()
