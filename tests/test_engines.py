"""Engine conformance + the statistical properties each engine must preserve.

These are the checks @stats-validator re-runs. Any new engine added at build
step 5 should be added to ENGINE_FACTORIES and inherit the shared suite for
free.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from scipy.stats import kurtosis

from src.contract import RowResamplingEngine, validate_engine_output
from src.data import DEFAULT_PANEL_PATH, Lookback, load_panel
from src.engines.block import (
    BlockBootstrapEngine,
    observed_block_length,
    volatility_clustering_score,
)
from src.engines.gaussian import GaussianBaselineEngine
from src.engines.historical import HistoricalBootstrapEngine

needs_panel = pytest.mark.skipif(not DEFAULT_PANEL_PATH.exists(), reason="price panel not built")

TICKERS = ["AAPL", "MSFT", "JPM", "XOM"]
LOOKBACK = Lookback(date(2016, 1, 4), date(2026, 1, 23))

# Every engine registered here inherits the shared conformance suite below.
ENGINE_FACTORIES = {
    "historical": HistoricalBootstrapEngine,
    "block-geometric": lambda p: BlockBootstrapEngine(p, 20, "geometric"),
    "block-fixed": lambda p: BlockBootstrapEngine(p, 20, "fixed"),
    "gaussian": GaussianBaselineEngine,
}


@pytest.fixture(scope="module")
def panel():
    if not DEFAULT_PANEL_PATH.exists():
        pytest.skip("price panel not built")
    return load_panel(LOOKBACK, TICKERS)[0]


@pytest.fixture(params=sorted(ENGINE_FACTORIES))
def engine(request, panel):
    return ENGINE_FACTORIES[request.param](panel)


# ------------------------------------------------- contract conformance

def test_output_shape_is_exactly_paths_horizon_assets(engine, panel):
    out = engine.sample(11, 7, np.random.default_rng(0))
    validate_engine_output(out, 11, 7, panel.n_assets)
    assert out.shape == (11, 7, panel.n_assets)


def test_output_has_no_nans(engine):
    assert np.isfinite(engine.sample(50, 30, np.random.default_rng(0))).all()


def test_engine_respects_the_passed_rng(engine):
    a = engine.sample(20, 10, np.random.default_rng(7))
    b = engine.sample(20, 10, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_engine_is_independent_of_global_numpy_state(engine):
    """Never call global np.random — a seed must fully determine the output."""
    np.random.seed(1)
    a = engine.sample(20, 10, np.random.default_rng(7))
    np.random.seed(999)
    b = engine.sample(20, 10, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_draws(engine):
    a = engine.sample(20, 10, np.random.default_rng(1))
    b = engine.sample(20, 10, np.random.default_rng(2))
    assert not np.array_equal(a, b)


def test_rejects_nonsense_dimensions(engine):
    for bad in ((0, 10), (10, 0), (-1, 5)):
        with pytest.raises(ValueError):
            engine.sample(*bad, np.random.default_rng(0))


# ------------------------------------------------- distributional honesty

def test_bootstrap_emits_only_real_historical_values(engine, panel):
    """Every sampled return must exist in the source. No synthesis."""
    if not isinstance(engine, RowResamplingEngine):
        pytest.skip("only meaningful for resampling engines")
    out = engine.sample(200, 40, np.random.default_rng(0))
    assert np.isin(out[:, :, 0], panel.log_returns[:, 0]).all()


def test_cross_asset_correlation_is_preserved(engine, panel):
    """The core claim: sampling whole ROWS keeps co-movement without a covariance matrix."""
    if not isinstance(engine, RowResamplingEngine):
        pytest.skip("parametric engines are checked against their own fitted matrix")
    out = engine.sample(4000, 252, np.random.default_rng(0))
    src = np.corrcoef(panel.log_returns, rowvar=False)
    sim = np.corrcoef(out.reshape(-1, panel.n_assets), rowvar=False)
    assert np.abs(src - sim).max() < 0.02


def test_assets_are_not_sampled_independently(engine, panel):
    """The worst possible bug in a bootstrap engine, asserted against directly.

    Independent per-asset sampling would drive cross-asset correlation to ~0
    while leaving every marginal distribution untouched — invisible unless you
    look for it, and it would erase exactly the crash-correlation behaviour the
    tool exists to capture.
    """
    if not isinstance(engine, RowResamplingEngine):
        pytest.skip("resampling engines only")
    out = engine.sample(3000, 100, np.random.default_rng(0))
    flat = out.reshape(-1, panel.n_assets)
    off_diagonal = np.corrcoef(flat, rowvar=False)[np.triu_indices(panel.n_assets, k=1)]
    assert off_diagonal.mean() > 0.2, "correlation collapsed — assets sampled independently?"


def test_fat_tails_survive_resampling(engine, panel):
    """Kurtosis must not be thinned. A suspiciously Gaussian tail is a red flag."""
    if not isinstance(engine, RowResamplingEngine):
        pytest.skip("resampling engines only")
    out = engine.sample(2000, 252, np.random.default_rng(0))
    src_k = kurtosis(panel.log_returns[:, 0])
    sim_k = kurtosis(out[:, :, 0].ravel())
    assert src_k > 3, "source data should be fat-tailed; check the panel"
    assert sim_k == pytest.approx(src_k, rel=0.15)


def test_marginal_mean_and_worst_day_are_preserved(engine, panel):
    if not isinstance(engine, RowResamplingEngine):
        pytest.skip("resampling engines only")
    out = engine.sample(3000, 252, np.random.default_rng(0))
    assert out[:, :, 0].mean() == pytest.approx(panel.log_returns[:, 0].mean(), abs=2e-4)
    assert out[:, :, 0].min() == pytest.approx(panel.log_returns[:, 0].min())


# ------------------------------------------------- row-resampling specifics

@needs_panel
def test_sample_rows_indexes_into_the_panel(panel):
    engine = HistoricalBootstrapEngine(panel)
    rows = engine.sample_rows(100, 50, np.random.default_rng(0))
    assert rows.shape == (100, 50)
    assert rows.min() >= 0 and rows.max() < panel.t_hist
    np.testing.assert_array_equal(
        engine.sample(100, 50, np.random.default_rng(0)), panel.log_returns[rows]
    )


@needs_panel
def test_historical_engine_needs_at_least_two_rows(panel):
    from src.contract import HistoricalPanel

    tiny = HistoricalPanel(
        ["A"], np.array([date(2020, 1, 1)], dtype=object),
        np.zeros((1, 1)), np.ones((1, 1), dtype=bool), date(2020, 1, 2),
    )
    with pytest.raises(ValueError, match=">= 2"):
        HistoricalBootstrapEngine(tiny)


# ------------------------------------------------- block engine specifics

@needs_panel
def test_block_engine_hits_its_target_block_length(panel):
    """Long horizon so the end-of-path censoring in the diagnostic is negligible."""
    engine = BlockBootstrapEngine(panel, mean_block_days=20, length_distribution="geometric")
    rows = engine.sample_rows(2000, 2000, np.random.default_rng(0))
    assert observed_block_length(rows, panel.t_hist) == pytest.approx(20.0, rel=0.10)


@needs_panel
def test_block_length_one_degenerates_to_iid(panel):
    """p = 1/1 = 1, so every day restarts. Continuity check on the implementation."""
    engine = BlockBootstrapEngine(panel, mean_block_days=1, length_distribution="geometric")
    rows = engine.sample_rows(2000, 200, np.random.default_rng(0))
    assert observed_block_length(rows, panel.t_hist) == pytest.approx(1.0, rel=0.05)


@needs_panel
def test_fixed_blocks_are_actually_contiguous(panel):
    """Within a block, consecutive rows must advance by exactly 1 (mod T)."""
    engine = BlockBootstrapEngine(panel, mean_block_days=10, length_distribution="fixed")
    rows = engine.sample_rows(200, 30, np.random.default_rng(0))
    steps = np.diff(rows[:, :10], axis=1) % panel.t_hist  # first whole block
    assert (steps == 1).all()


@needs_panel
@pytest.mark.parametrize("dist", ["geometric", "fixed"])
def test_block_bootstrap_preserves_volatility_clustering(panel, dist):
    """The engine's entire reason to exist (spec requirement).

    Measured as lag-1 autocorrelation of |returns|. Raw returns are near
    unpredictable, but their magnitudes persist: big days follow big days.
    """
    rng = np.random.default_rng(0)
    iid_rows = HistoricalBootstrapEngine(panel).sample_rows(2000, 252, rng)
    blk_rows = BlockBootstrapEngine(panel, 20, dist).sample_rows(2000, 252, rng)

    source = volatility_clustering_score(panel.log_returns[None, :, 0])
    iid = volatility_clustering_score(panel.log_returns[iid_rows][:, :, 0])
    blk = volatility_clustering_score(panel.log_returns[blk_rows][:, :, 0])

    assert iid < 0.02, f"iid should destroy clustering, got {iid:.4f}"
    assert blk > 10 * iid, f"block ({blk:.4f}) must far exceed iid ({iid:.4f})"
    assert blk > 0.6 * source, f"block ({blk:.4f}) should recover most of source ({source:.4f})"


@needs_panel
def test_blocks_wrap_and_sample_all_history_uniformly(panel):
    """No bias toward any part of history — the end must be as reachable as the start."""
    engine = BlockBootstrapEngine(panel, mean_block_days=20, length_distribution="fixed")
    rows = engine.sample_rows(4000, 252, np.random.default_rng(0)).ravel()
    counts = np.bincount(rows, minlength=panel.t_hist)
    assert counts.min() > 0, "some historical days are unreachable"
    tail = counts[-19:].mean()  # the days a non-circular sampler would starve
    assert tail == pytest.approx(counts.mean(), rel=0.15)


@needs_panel
def test_block_engine_rejects_bad_configuration(panel):
    for kwargs in ({"mean_block_days": 0}, {"length_distribution": "normal"},
                   {"mean_block_days": 10**6}):
        with pytest.raises(ValueError):
            BlockBootstrapEngine(panel, **kwargs)


# ------------------------------------------------- gaussian baseline

@needs_panel
def test_gaussian_baseline_understates_the_tail(panel):
    """This engine's entire reason to exist: it must LOSE to the bootstrap.

    Compared on single-day returns, where the assumption fails unambiguously.
    Over long horizons the central limit theorem pulls compounded outcomes back
    toward normal and the gap narrows — real, documented, and exactly why the
    comparison is made at the daily level here.
    """
    from src.metrics import conditional_value_at_risk

    rng = np.random.default_rng(0)
    real = panel.log_returns[:, 0]
    fake = GaussianBaselineEngine(panel).sample(2000, 252, rng)[:, :, 0].ravel()

    assert conditional_value_at_risk(real, 0.99) > conditional_value_at_risk(fake, 0.99)
    assert real.min() < fake.min(), "the real worst day must beat anything a normal invents"
    assert kurtosis(fake) == pytest.approx(0.0, abs=0.15), "a normal has no excess kurtosis"
    assert kurtosis(real) > 3.0


@needs_panel
def test_gaussian_baseline_understates_drawdown_at_short_horizon(panel):
    """Drawdown is a path statistic the CLT does not smooth away."""
    from src.metrics import max_drawdowns
    from src.sim import Portfolio, simulate

    pf = Portfolio({t: 1.0 for t in panel.tickers})
    boot = simulate(HistoricalBootstrapEngine(panel), panel, pf, 8000, 21,
                    np.random.default_rng(1))
    gauss = simulate(GaussianBaselineEngine(panel), panel, pf, 8000, 21,
                     np.random.default_rng(1))
    assert max_drawdowns(boot.values).min() < max_drawdowns(gauss.values).min()


@needs_panel
def test_gaussian_cannot_resample_rows(panel):
    """It invents days that match no date, so it cannot represent a delisting.

    sim.py relies on this to decide whether weight redistribution is possible,
    and the report discloses it when it is not.
    """
    assert not isinstance(GaussianBaselineEngine(panel), RowResamplingEngine)


@needs_panel
def test_gaussian_name_warns_the_reader(panel):
    name = GaussianBaselineEngine(panel).name
    assert "UNDERSTATES" in name.upper()


@needs_panel
def test_gaussian_refuses_to_fit_on_a_mostly_padded_panel(panel):
    """It must fail loudly rather than fit a covariance on padding zeros."""
    from src.contract import HistoricalPanel

    lr = np.zeros((100, 2))
    alive = np.zeros((100, 2), dtype=bool)
    alive[:30] = True
    ragged = HistoricalPanel(["A", "B"], panel.dates[:100], lr, alive, panel.as_of)
    with pytest.raises(ValueError, match="complete-case"):
        GaussianBaselineEngine(ragged)
