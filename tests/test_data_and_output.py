"""Lookahead, survivorship, and the mandatory disclosures — modeling rules 1, 2, 5."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pytest

from src.data import DEFAULT_PANEL_PATH, Lookback, load_panel, universe_alive_at_start
from src.engines.historical import HistoricalBootstrapEngine
from src.output import Report, render
from src.sim import Portfolio, simulate

needs_panel = pytest.mark.skipif(not DEFAULT_PANEL_PATH.exists(), reason="price panel not built")

FULL = Lookback(date(2016, 1, 4), date(2026, 1, 23))


# --------------------------------------------------- RULE 1: no lookahead

def test_lookback_rejects_inverted_bounds():
    with pytest.raises(ValueError):
        Lookback(date(2020, 1, 1), date(2019, 1, 1))


@needs_panel
def test_panel_never_contains_data_after_as_of():
    panel, _ = load_panel(Lookback(date(2016, 1, 4), date(2020, 3, 1)), ["AAPL", "MSFT"])
    assert panel.dates[-1] <= date(2020, 3, 1)


@needs_panel
def test_truncating_the_window_cannot_change_earlier_returns():
    """The real lookahead test: if anything were fitted on the full series,
    shortening the series would shift values computed earlier in it."""
    early, _ = load_panel(Lookback(date(2016, 1, 4), date(2020, 3, 1)), ["AAPL"])
    late, _ = load_panel(FULL, ["AAPL"])
    np.testing.assert_allclose(
        early.column("AAPL"), late.column("AAPL")[: early.t_hist], rtol=1e-12
    )


@needs_panel
def test_as_of_before_covid_excludes_the_crash():
    pre, _ = load_panel(Lookback(date(2016, 1, 4), date(2020, 3, 1)), ["AAPL", "MSFT"])
    post, _ = load_panel(FULL, ["AAPL", "MSFT"])
    assert pre.log_returns.min() > post.log_returns.min()


# --------------------------------------------------- RULE 2: survivorship

@needs_panel
def test_delisted_tickers_are_loadable_not_filtered_away():
    """AABA (Altaba, dissolved 2019) must load, with its history intact."""
    panel, diag = load_panel(FULL, ["AABA", "AAPL"])
    assert "AABA" in panel.tickers
    assert "AABA" in diag.delisted
    assert panel.death_row("AABA") is not None
    assert panel.alive[:, panel.tickers.index("AABA")].sum() > 250


@needs_panel
def test_universe_selection_includes_names_that_later_die():
    """Selecting on 'alive at window start' must not accidentally pick survivors only."""
    picks = universe_alive_at_start(FULL, n=40, seed=0)
    _, diag = load_panel(FULL, picks)
    assert diag.delisted, "a 40-name 2016 universe should contain some that died"


@needs_panel
def test_padding_is_recorded_not_silently_zeroed():
    panel, diag = load_panel(FULL, ["AABA", "AAPL"])
    dead_col = panel.tickers.index("AABA")
    death = panel.death_row("AABA")
    assert (panel.log_returns[death:, dead_col] == 0.0).all()
    assert not panel.alive[death:, dead_col].any()
    assert diag.padded_cell_fraction > 0


# --------------------------------------------------- RULE 5: disclosure

@pytest.fixture(scope="module")
def report():
    if not DEFAULT_PANEL_PATH.exists():
        pytest.skip("price panel not built")
    panel, diag = load_panel(FULL, ["AAPL", "MSFT", "JPM", "XOM"])
    engine = HistoricalBootstrapEngine(panel)
    pf = Portfolio({t: 1.0 for t in panel.tickers}, label="test")
    started = time.perf_counter()
    paths = simulate(engine, panel, pf, 2000, 126, np.random.default_rng(0))
    return Report(
        engine_name=engine.name, lookback=FULL, portfolio=pf, panel=panel,
        diagnostics=diag, paths=paths, seed=0, capital=100_000.0,
        elapsed_seconds=time.perf_counter() - started,
    )


@pytest.mark.parametrize("required", [
    "CANNOT INVENT A CRISIS",
    "deepest drawdown that actually occurred",
    "SURVIVORSHIP",
    "INDEPENDENT SAMPLE SIZE",
    "RISK TOOL, NOT A PREDICTOR",
    "WHAT IS NOT MODELLED",
    "LIMITATIONS",
    "FAN CHART",
    "MAXIMUM DRAWDOWN",
    "CVaR",
])
def test_report_contains_required_disclosure(report, required):
    assert required in render(report)


def test_report_shows_the_full_percentile_ladder(report):
    text = render(report)
    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        assert f"p{p}" in text


def test_report_leads_with_the_tail_not_the_average(report):
    """Ordering is a control: whatever is printed first is what gets remembered."""
    text = render(report)
    assert text.index("THE TAIL") < text.index("mean ")


def test_worst_historical_drawdown_is_a_real_negative_number(report):
    assert -1.0 < report.worst_historical_drawdown < 0.0
