"""
Build step 5a: the block bootstrap. Preserves volatility clustering.

WHY THIS ENGINE EXISTS
----------------------
`historical.py` draws single days independently. That keeps the fat tails and
the cross-asset correlation, but it destroys **time** structure: real markets
have calm years and violent months, and shuffling days makes every stretch
equally average. Crashes arrive in streaks, not as isolated bad days, and a
drawdown is by definition a *run*. Sampling isolated days smooths away exactly
the tail persistence a risk tool has to capture.

This engine resamples contiguous **blocks** of historical days instead, so a
simulated path can contain three real weeks of March 2020 intact: the crash,
the correlation spike, and the bounce, in the order they actually happened.

BLOCK LENGTH (default 20 trading days ≈ one calendar month)
-----------------------------------------------------------
The parameter trades two errors against each other:

  too short  the block degenerates toward iid and clustering is lost. At
             length 1 this engine IS the historical bootstrap, a continuity
             check the tests assert on.
  too long   you have few effectively independent blocks (n_days / L), so
             simulated paths become near-copies of a handful of real stretches
             and tail estimates get noisy no matter how many paths you draw.

20 days is long enough to contain a crash and its immediate aftermath, short
enough to leave ~126 independent blocks in a ten-year panel. It is a parameter,
not a constant, because the right value depends on the autocorrelation horizon
of your data: measure it, don't inherit it.

TWO LENGTH DISTRIBUTIONS
------------------------
`geometric` (default): Politis & Romano's *stationary* bootstrap. Block lengths
are Geometric(p) with p = 1/L. The name refers to a property of the resampled
series: because the lengths are random, the result is itself stationary. With
fixed-length blocks it is not, which biases variance estimates. The randomness
is the whole trick, and it dissolves the partial-trailing-block problem rather
than patching it: there is no "clean multiple" to worry about.

`fixed`: classic moving-block bootstrap, every block exactly L days. Included
because it is what most references describe, and because comparing the two on
your own data is more instructive than taking my word for it.

NO BIAS TOWARD ANY PART OF HISTORY
----------------------------------
Both variants are **circular**: blocks wrap around the end of the panel
(`% t_hist`). The naive alternative restricts block starts to `[0, T - L]` so
blocks never run off the end, which silently undersamples the final L-1 days,
the most recent history, and usually the part you care most about. Wrapping
costs one modulo and makes every day equally likely to appear.
`test_engines.py::test_block_bootstrap_samples_all_history_uniformly` asserts it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.contract import HistoricalPanel, validate_engine_output

LengthDistribution = Literal["geometric", "fixed"]

DEFAULT_MEAN_BLOCK_DAYS = 20


class BlockBootstrapEngine:
    """Resamples contiguous blocks of historical days. Conforms to RowResamplingEngine."""

    def __init__(
        self,
        panel: HistoricalPanel,
        mean_block_days: int = DEFAULT_MEAN_BLOCK_DAYS,
        length_distribution: LengthDistribution = "geometric",
    ) -> None:
        if panel.t_hist < 2:
            raise ValueError(f"need >= 2 historical rows to resample, got {panel.t_hist}")
        if mean_block_days < 1:
            raise ValueError(f"mean_block_days must be >= 1, got {mean_block_days}")
        if length_distribution not in ("geometric", "fixed"):
            raise ValueError(f"unknown length_distribution {length_distribution!r}")
        if mean_block_days > panel.t_hist:
            raise ValueError(
                f"mean_block_days ({mean_block_days}) exceeds the {panel.t_hist} days of history"
            )

        self.panel = panel
        self.mean_block_days = mean_block_days
        self.length_distribution: LengthDistribution = length_distribution
        self.name = f"block-bootstrap({length_distribution}, L={mean_block_days})"

    @property
    def n_assets(self) -> int:
        return self.panel.n_assets

    @property
    def restart_probability(self) -> float:
        """p for the geometric variant. Mean of Geometric(p) is 1/p, so p = 1/L."""
        return 1.0 / self.mean_block_days

    @property
    def effective_independent_blocks(self) -> float:
        """How many independent chunks of history the sampler really has."""
        return self.panel.t_hist / self.mean_block_days

    def sample_rows(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        if n_paths < 1:
            raise ValueError("n_paths must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        if self.length_distribution == "geometric":
            return self._geometric_rows(n_paths, horizon, rng)
        return self._fixed_rows(n_paths, horizon, rng)

    def _geometric_rows(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Stationary bootstrap. Vectorised across paths, one Python step per day.

        The loop runs `horizon` times (252), not n_paths * horizon (2.5M). Same
        maths, ~1000x faster than the obvious nested loop.
        """
        t = self.panel.t_hist
        p = self.restart_probability

        rows = np.empty((n_paths, horizon), dtype=np.int64)
        current = rng.integers(0, t, size=n_paths, dtype=np.int64)
        rows[:, 0] = current

        for step in range(1, horizon):
            restart = rng.random(n_paths) < p
            fresh = rng.integers(0, t, size=n_paths, dtype=np.int64)
            advanced = (current + 1) % t  # circular: no end-of-history bias
            current = np.where(restart, fresh, advanced)
            rows[:, step] = current

        return rows

    def _fixed_rows(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Moving-block bootstrap, every block exactly L days, circular.

        Draws enough whole blocks to cover the horizon, then truncates. The
        trailing block is partial, which is fine precisely because starts are
        uniform over ALL of history, the partial block is no more likely to
        come from the beginning of the panel than from anywhere else.
        """
        t, L = self.panel.t_hist, self.mean_block_days
        n_blocks = -(-horizon // L)  # ceiling division

        starts = rng.integers(0, t, size=(n_paths, n_blocks), dtype=np.int64)
        offsets = np.arange(L, dtype=np.int64)
        rows = (starts[:, :, None] + offsets[None, None, :]) % t
        return rows.reshape(n_paths, n_blocks * L)[:, :horizon]

    def sample(self, n_paths: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        rows = self.sample_rows(n_paths, horizon, rng)
        out: np.ndarray = self.panel.log_returns[rows]
        validate_engine_output(out, n_paths, horizon, self.n_assets)
        return out


def observed_block_length(rows: np.ndarray, t_hist: int) -> float:
    """Diagnostic: the mean block length that actually came out.

    A "continuation" is a step where the row index advanced by exactly 1
    (mod t_hist). Should land near `mean_block_days`; if it doesn't, the
    restart wiring is wrong.

    Expect a downward bias when `mean_block_days` is a large fraction of the
    horizon, because the final block of every path is censored by the end of
    the path. With L=60 and horizon=252 a path holds 1 + 251/60 ≈ 5.2 blocks,
    so this returns 252/5.2 ≈ 49, not 60. That is the measurement being cut
    off, not the sampler drawing short blocks, verify by lengthening the
    horizon and watching the number climb toward L.
    """
    continued = (np.diff(rows, axis=1) % t_hist) == 1
    n_breaks = int((~continued).sum()) + rows.shape[0]  # every path starts a block
    return float(rows.size / max(n_breaks, 1))


def volatility_clustering_score(returns: np.ndarray) -> float:
    """Lag-1 autocorrelation of |returns|, the standard clustering measure.

    Raw returns are close to unpredictable (efficient markets), but their
    *magnitudes* are strongly autocorrelated: big days follow big days. That
    persistence is what block sampling preserves and iid destroys.
    """
    flat = np.abs(returns.reshape(returns.shape[0], -1))
    a, b = flat[:, :-1].ravel(), flat[:, 1:].ravel()
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    from datetime import date

    from src.data import Lookback, load_panel
    from src.engines.historical import HistoricalBootstrapEngine

    panel, _ = load_panel(
        Lookback(date(2016, 1, 4), date(2026, 1, 23)), ["AAPL", "MSFT", "JPM", "XOM"]
    )
    rng = lambda: np.random.default_rng(0)  # noqa: E731

    print(f"panel {panel.shape}, {panel.t_hist} days of history\n")
    print(f"{'engine':<34}{'obs. block':>11}{'|r| autocorr':>14}{'indep blocks':>14}")

    iid = HistoricalBootstrapEngine(panel)
    iid_rows = iid.sample_rows(3000, 252, rng())
    print(f"{'historical (iid)':<34}{observed_block_length(iid_rows, panel.t_hist):>11.2f}"
          f"{volatility_clustering_score(panel.log_returns[iid_rows][:, :, 0]):>14.4f}"
          f"{panel.t_hist:>14}")

    for dist in ("geometric", "fixed"):
        for L in (5, 20, 60):
            eng = BlockBootstrapEngine(panel, mean_block_days=L, length_distribution=dist)
            rows = eng.sample_rows(3000, 252, rng())
            print(f"{eng.name:<34}{observed_block_length(rows, panel.t_hist):>11.2f}"
                  f"{volatility_clustering_score(panel.log_returns[rows][:, :, 0]):>14.4f}"
                  f"{eng.effective_independent_blocks:>14.0f}")

    print(f"\nsource data |r| autocorrelation: "
          f"{volatility_clustering_score(panel.log_returns[None, :, 0]):.4f}"
          "   <- the target blocks are trying to reproduce")
