"""The VaR backtest, the correlation script and the Kalman demo, on synthetic data."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pipelines.filters.apply_kalman import filter_closes
from research.correlation import pearson_heatmap
from research.validation.var_backtest import backtest
from src.data import Lookback

DAYS = [date(2010, 1, 1) + timedelta(days=i) for i in range(1400)]
WINDOW = Lookback(DAYS[0], DAYS[-1])


def write_prices(path, returns):
    frames = [
        pl.DataFrame({
            "date": DAYS, "ticker": ticker,
            "close": 100 * np.exp(np.cumsum(r)), "volume": 1000.0,
        })
        for ticker, r in returns.items()
    ]
    pl.concat(frames).write_parquet(path)
    return path


# --------------------------------------------------- VaR backtest

def test_var_is_breached_about_as_often_as_it_claims(tmp_path):
    """On independent normal days every engine is right by construction."""
    rng = np.random.default_rng(0)
    path = write_prices(tmp_path / "p.parquet", {"A": rng.normal(0, 0.01, len(DAYS))})
    results = backtest(
        WINDOW, ["A"], horizon=2, min_history=400, n_paths=1000, panel_path=path
    )
    for name, r in results.items():
        assert len(r.realized_return) == 499
        assert 0.02 < r.breaches(0.95).mean() < 0.085, name
        assert (r.cvar[0.95] >= r.var[0.95]).all(), name


def test_forecasts_never_read_the_days_they_are_judged_on(tmp_path):
    rng = np.random.default_rng(1)
    calm = rng.normal(0, 0.01, len(DAYS))
    crash = calm.copy()
    crash[1000:] -= 0.05
    kwargs = dict(horizon=100, min_history=400, n_paths=200)
    a, b = (
        backtest(WINDOW, ["A"], panel_path=write_prices(tmp_path / f"{i}.parquet", {"A": r}),
                 **kwargs)
        for i, r in enumerate((calm, crash))
    )
    # Return row k is day k + 1, so windows 0 to 5 are forecast from days up to 900.
    for name in a:
        np.testing.assert_allclose(a[name].var[0.95][:6], b[name].var[0.95][:6], rtol=1e-9)
        assert b[name].breaches(0.95)[6], "the crash itself must count as a breach"


# --------------------------------------------------- correlation script

def test_each_sector_reads_its_own_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(pearson_heatmap, "SECTOR_DIR", tmp_path)
    for sector, ticker in (("Health Care", "PFE"), ("Energy", "XOM")):
        frame = pd.DataFrame({ticker: [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
        frame.to_csv(tmp_path / f"{sector.replace(' ', '_')}.csv")
    assert list(pearson_heatmap.download_data(["PFE"], "Health Care").columns) == ["PFE"]
    assert list(pearson_heatmap.download_data(["XOM"], "Energy").columns) == ["XOM"]


def test_a_new_listing_does_not_shorten_the_other_pairs():
    rng = np.random.default_rng(0)
    shared = rng.normal(0, 0.01, 600)
    returns = pd.DataFrame({
        "A": shared, "B": shared + rng.normal(0, 0.003, 600), "NEW": rng.normal(0, 0.01, 600),
    })
    prices = 100 * (1 + returns).cumprod()
    expected = pearson_heatmap.get_correlation_data(prices[["A", "B"]])
    prices.loc[:399, "NEW"] = np.nan  # 200 days of history, fewer than MIN_COMMON_DAYS
    found = pearson_heatmap.get_correlation_data(prices)
    assert found[["Ticker_A", "Ticker_B"]].to_numpy().tolist() == [["A", "B"]]
    pd.testing.assert_frame_equal(found, expected)


# --------------------------------------------------- Kalman demo

def test_kalman_filter_treats_every_price_level_alike_and_looks_only_backward():
    closes = [100.0, 103.2, 107.1, 104.8, 106.0, 105.5]
    filtered = filter_closes(closes)
    assert filter_closes([c / 20 for c in closes]) == pytest.approx([f / 20 for f in filtered])
    assert filter_closes(closes[:3]) == filtered[:3]
