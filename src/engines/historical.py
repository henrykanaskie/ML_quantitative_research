"""
Build step 2: the historical bootstrap. The workhorse engine.

THE ONE IDEA
------------
It resamples **row indices**, not returns.

    rows    = engine.sample_rows(n_paths, horizon, rng)   # (n_paths, horizon) ints
    returns = panel.log_returns[rows]                     # (n_paths, horizon, n_assets)

Because a row is a *date*, every asset's return in a sampled day comes from the
same real day. Sample 2020-03-16 and you get every holding's actual crash-day
move together. Cross-asset correlation (including the way correlations
converge toward 1 in a crash and diversification stops working) is reproduced
exactly, with **no correlation matrix anywhere**.

That is the failure a parametric engine cannot escape: it estimates covariance
in calm markets and assumes it still holds in the storm. It does not. See
`engines/gaussian.py` for the labeled demonstration.

Resampling assets independently would destroy all of this and is the single
worst thing you could do to this module. `test_engines.py` asserts against it.

WHAT THIS ENGINE DOES NOT PRESERVE
----------------------------------
Time structure. Days are drawn independently, so volatility clustering (the
fact that violent days arrive in streaks) is destroyed. That is precisely the
gap `block.py` exists to fill, and why this engine is the baseline workhorse
rather than the final answer.
"""

from __future__ import annotations

import numpy as np

from src.contract import HistoricalPanel, validate_engine_output


class HistoricalBootstrapEngine:
    """IID resampling of whole historical days. Conforms to RowResamplingEngine."""

    name = "historical-bootstrap"

    def __init__(self, panel: HistoricalPanel) -> None:
        if panel.t_hist < 2:
            raise ValueError(f"need >= 2 historical rows to resample, got {panel.t_hist}")
        self.panel = panel

    @property
    def n_assets(self) -> int:
        return self.panel.n_assets

    def sample_rows(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform draws with replacement over historical rows. (n_paths, horizon)."""
        _check(n_paths, horizon)
        return rng.integers(0, self.panel.t_hist, size=(n_paths, horizon), dtype=np.int64)

    def sample(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """(n_paths, horizon, n_assets) of log returns, drawn from real days."""
        rows = self.sample_rows(n_paths, horizon, rng)
        out: np.ndarray = self.panel.log_returns[rows]
        validate_engine_output(out, n_paths, horizon, self.n_assets)
        return out


def _check(n_paths: int, horizon: int) -> None:
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")


if __name__ == "__main__":
    from datetime import date

    from src.data import Lookback, load_panel

    panel, _ = load_panel(
        Lookback(date(2016, 1, 4), date(2026, 1, 23)), ["AAPL", "MSFT", "JPM", "XOM"]
    )
    engine = HistoricalBootstrapEngine(panel)
    rng = np.random.default_rng(0)
    out = engine.sample(n_paths=5000, horizon=252, rng=rng)

    print(f"panel  {panel.shape}  ->  sample {out.shape}")

    src_corr = np.corrcoef(panel.log_returns, rowvar=False)
    sim_corr = np.corrcoef(out.reshape(-1, panel.n_assets), rowvar=False)
    print(f"\nmax |correlation drift| vs source: {np.abs(src_corr - sim_corr).max():.4f}")
    print(f"source AAPL-MSFT corr {src_corr[0, 2]:.3f}   sampled {sim_corr[0, 2]:.3f}")

    from scipy.stats import kurtosis

    print(f"\nexcess kurtosis  source {kurtosis(panel.log_returns[:, 0]):.2f}   "
          f"sampled {kurtosis(out[:, :, 0].ravel()):.2f}  (fat tails must survive)")
