"""Lookahead, survivorship, and the mandatory disclosures: modeling rules 1, 2, 5."""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.cli import load_portfolio_yaml, main, parse_holdings
from src.data import (
    CORRECTED_RETURNS,
    DEFAULT_PANEL_PATH,
    RENAMES,
    Lookback,
    load_panel,
    universe_alive_at_start,
)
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
    _, diag = load_panel(FULL, picks, identity="start")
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


# --------------------------------------------------- dirty source data
#
# Synthetic price files, so these run on a fresh clone without the real panel.

DAYS = [date(2020, 1, 1) + timedelta(days=i) for i in range(60)]
WINDOW = Lookback(DAYS[0], DAYS[-1])


def rows(ticker, closes, first=0, volume=1000.0):
    return [(DAYS[first + i], ticker, float(c), volume) for i, c in enumerate(closes)]


def write_panel(tmp_path, *groups):
    path = tmp_path / "prices.parquet"
    pl.DataFrame(
        [row for group in groups for row in group],
        schema={"date": pl.Date, "ticker": pl.String, "close": pl.Float32, "volume": pl.Float64},
        orient="row",
    ).write_parquet(path)
    return path


LIVE = rows("LIVE", [100 + i % 3 for i in range(60)])


def test_phantom_rows_and_a_reused_ticker_become_two_securities(tmp_path):
    """The SHLD case: dies, prints flat zero-volume rows, returns as another company."""
    path = write_panel(
        tmp_path, LIVE,
        rows("X", [10 + i % 2 for i in range(20)]),
        rows("X", [11] * 20, first=20, volume=0.0),
        rows("X", [700 + i % 2 for i in range(20)], first=40),
    )
    first, diag = load_panel(WINDOW, ["X", "LIVE"], path, identity="start")
    assert first.alive[:, 1].sum() == 19, "only returns between real trades count as alive"
    assert diag.delisted == {"X": DAYS[19]}
    assert "X" in diag.reused

    latest, diag = load_panel(WINDOW, ["X", "LIVE"], path)
    assert diag.delisted == {}
    assert latest.alive[:, 1].sum() == 19
    for panel in (first, latest):
        assert np.abs(panel.log_returns).max() < 0.2, "a return linked two companies"


def test_a_long_gap_with_no_rows_also_splits_the_ticker(tmp_path):
    """The FB case: rows simply stop, then the ticker returns as something else."""
    path = write_panel(tmp_path, LIVE, rows("X", [10] * 20), rows("X", [90] * 20, first=40))
    for identity in ("start", "as_of"):
        panel, _ = load_panel(WINDOW, ["X", "LIVE"], path, identity=identity)
        assert np.abs(panel.column("X")).max() == 0.0


def test_a_short_quiet_spell_is_not_a_delisting(tmp_path):
    path = write_panel(
        tmp_path, LIVE, rows("X", [10] * 20), rows("X", [10] * 9, first=20, volume=0.0),
        rows("X", [12] * 31, first=29),
    )
    panel, diag = load_panel(WINDOW, ["X", "LIVE"], path)
    assert panel.column("X").max() == pytest.approx(np.log(1.2), abs=1e-6)
    assert diag.delisted == {} and diag.reused == {}


def test_failed_company_gets_the_assumed_final_loss_and_a_buyout_does_not(tmp_path):
    path = write_panel(tmp_path, LIVE, rows("BUST", [100, 90, 20]), rows("DEAL", [80, 99, 100]))
    panel, diag = load_panel(WINDOW, ["BUST", "DEAL", "LIVE"], path, failed_delisting_return=-0.5)
    assert diag.exit_kinds == {"BUST": "failed", "DEAL": "near high"}
    assert panel.column("BUST")[2] == pytest.approx(np.log(0.5))  # the day after its last trade
    assert panel.alive[:, 0].sum() == 3
    assert panel.alive[:, 1].sum() == 2

    observed, _ = load_panel(WINDOW, ["BUST", "LIVE"], path, failed_delisting_return=None)
    assert observed.alive[:, 0].sum() == 2

    with pytest.raises(ValueError, match="failed_delisting_return"):
        load_panel(WINDOW, ["BUST"], path, failed_delisting_return=-1.0)


def test_a_lone_dead_holding_is_reported_as_dead(tmp_path):
    """Judged against the market calendar, not only against the other holdings."""
    path = write_panel(tmp_path, LIVE, rows("BUST", [100, 90, 20]))
    _, diag = load_panel(WINDOW, ["BUST"], path)
    assert diag.delisted == {"BUST": DAYS[2]}


def test_report_shows_the_assumption_and_counts_it_in_the_drawdown(tmp_path, capsys):
    path = write_panel(tmp_path, LIVE, rows("BUST", [100, 90, 20]))
    args = ["--holdings", "BUST,LIVE", "--start", str(DAYS[0]), "--as-of", str(DAYS[-1]),
            "--panel-path", str(path), "--paths", "50", "--horizon", "5"]
    assert main([*args, "--failed-delisting-return", "-0.4"]) == 0
    text = capsys.readouterr().out
    assert "ASSUMPTION: each failed name returns -40%" in text
    assert "ASSUMED -40% delisting day" in text


def test_historical_drawdown_does_not_hold_dead_names_flat(tmp_path):
    """LIVE halves after DEAD is bought out: the survivor carries the full weight."""
    path = write_panel(tmp_path, rows("DEAD", [10] * 5), rows("LIVE", [100] * 30 + [50] * 30))
    panel, diag = load_panel(WINDOW, ["DEAD", "LIVE"], path)
    engine = HistoricalBootstrapEngine(panel)
    pf = Portfolio({t: 1.0 for t in panel.tickers})
    report = Report(
        engine_name=engine.name, lookback=WINDOW, portfolio=pf, panel=panel, diagnostics=diag,
        paths=simulate(engine, panel, pf, 5, 5, np.random.default_rng(0)), seed=0,
        capital=1.0, elapsed_seconds=0.0,
    )
    assert report.worst_historical_drawdown == pytest.approx(-0.5)


def test_universe_uses_the_membership_list_in_force_at_the_start(tmp_path):
    """LATER trades from day one but joins the index afterwards: picking it is lookahead."""
    path = write_panel(tmp_path, LIVE, rows("LATER", [5] * 60), rows("GONE", [5] * 60))
    components = tmp_path / "components.csv"
    components.write_text(
        'date,tickers\n2019-01-01,"GONE,LIVE"\n2019-12-31,"LIVE"\n2020-01-20,"LATER,LIVE"\n'
    )
    assert universe_alive_at_start(WINDOW, 1, 0, path, components) == ["LIVE"]
    with pytest.raises(ValueError, match="only 1 index members"):
        universe_alive_at_start(WINDOW, 2, 0, path, components)


def test_a_booked_spin_off_uses_the_corrected_return(tmp_path, monkeypatch):
    """The RTX case: the price drops because shares in another company were paid out."""
    path = write_panel(tmp_path, LIVE, rows("SPUN", [100] * 30 + [40] * 30))
    raw, diag = load_panel(WINDOW, ["LIVE", "SPUN"], path)
    assert raw.column("SPUN").min() == pytest.approx(np.log(0.4), abs=1e-6)
    assert diag.implausible_moves == {"SPUN": 1} and diag.corrected == {}

    monkeypatch.setitem(CORRECTED_RETURNS, ("SPUN", DAYS[30]), -0.02)
    fixed, diag = load_panel(WINDOW, ["LIVE", "SPUN"], path)
    assert fixed.column("SPUN")[29] == pytest.approx(np.log(0.98))
    assert np.count_nonzero(fixed.column("SPUN")) == 1
    np.testing.assert_array_equal(fixed.column("LIVE"), raw.column("LIVE"))
    assert diag.implausible_moves == {} and diag.corrected == {"SPUN": DAYS[30]}

    before = Lookback(DAYS[0], DAYS[29])
    assert load_panel(before, ["SPUN"], path)[1].corrected == {}


@needs_panel
def test_every_correction_replaces_a_move_the_panel_really_shows():
    tickers = sorted(ticker for ticker, _ in CORRECTED_RETURNS)
    source = pl.read_parquet(DEFAULT_PANEL_PATH, columns=["date", "ticker", "close"]).sort("date")
    for (ticker, day), _ in CORRECTED_RETURNS.items():
        closes = source.filter((pl.col("ticker") == ticker) & (pl.col("date") <= day))["close"]
        assert closes[-1] / closes[-2] < 0.6, ticker
    _, diag = load_panel(FULL, tickers)
    assert diag.corrected == {ticker: day for ticker, day in CORRECTED_RETURNS}
    assert diag.implausible_moves == {}
    # A renamed ticker follows its successor, so it needs the same correction.
    assert load_panel(FULL, ["UTX"])[1].corrected == {"UTX": date(2020, 4, 3)}


# --------------------------------------------------- command line

def cli_args(tmp_path, holdings="LIVE"):
    return ["--holdings", holdings, "--start", str(DAYS[0]), "--as-of", str(DAYS[-1]),
            "--panel-path", str(write_panel(tmp_path, LIVE)), "--paths", "50", "--horizon", "5"]


def test_independence_caveat_is_printed_only_for_the_engine_it_applies_to(tmp_path, capsys):
    args = [*cli_args(tmp_path), "--block", "5"]
    assert main([*args, "--engine", "historical"]) == 0
    assert "SHUFFLES DAYS INDEPENDENTLY" in capsys.readouterr().out
    assert main([*args, "--engine", "block"]) == 0
    assert "SHUFFLES DAYS INDEPENDENTLY" not in capsys.readouterr().out


def test_bad_input_is_a_message_not_a_traceback(tmp_path, capsys):
    assert main(cli_args(tmp_path, "LIVE:nan")) == 1
    assert "finite" in capsys.readouterr().err
    assert main(["--holdings", "LIVE", "--start", "2020-02-01", "--as-of", "2020-01-01"]) == 1
    assert "must precede" in capsys.readouterr().err


def test_a_ticker_listed_twice_is_rejected():
    with pytest.raises(argparse.ArgumentTypeError, match="listed twice"):
        parse_holdings("AAPL:1,aapl:3")


@pytest.mark.parametrize("second", ["AAPL", "aapl"])
def test_a_ticker_listed_twice_in_a_portfolio_file_is_rejected(tmp_path, second):
    path = tmp_path / "p.yaml"
    path.write_text(f"holdings:\n  AAPL: 1\n  {second}: 3\n")
    with pytest.raises(ValueError, match="AAPL twice"):
        load_portfolio_yaml(path)
    path.write_text("label: x\nholdings:\n  AAPL: 1\n  MSFT: 3\n")
    assert load_portfolio_yaml(path) == ({"AAPL": 1.0, "MSFT": 3.0}, "x")


@needs_panel
def test_every_rename_is_proven_by_the_panel():
    """Same history under both tickers up to the rename, or it does not belong in RENAMES."""
    source = pl.read_parquet(DEFAULT_PANEL_PATH, columns=["date", "ticker", "close", "volume"])
    closes = source.pivot(on="ticker", index="date", values="close").sort("date")
    volumes = source.pivot(on="ticker", index="date", values="volume").sort("date")
    for old, (new, last_day) in RENAMES.items():
        both = closes.filter(pl.col("date") <= last_day).select(old, new).drop_nulls()
        returns = both.select(pl.all().log().diff()).drop_nulls().to_numpy()
        assert len(returns) > 200, old
        # Dividend adjustment is rounded to the cent, so allow a few noisy days.
        assert (np.abs(returns[:, 0] - returns[:, 1]) < 2e-3).mean() > 0.98, (old, new)
        if old != "DWDP":  # its volume was rescaled by a later reverse split
            traded = volumes.filter(pl.col("date") <= last_day).select(old, new).drop_nulls()
            assert (traded[old] == traded[new]).all(), (old, new)


@needs_panel
def test_known_bad_tickers_in_the_real_panel():
    start, diag = load_panel(FULL, ["FB", "META", "SBNY", "SHLD", "SIVB"], identity="start")
    np.testing.assert_array_equal(start.column("FB"), start.column("META"))
    assert diag.renamed == {"FB": "META"}
    assert diag.delisted == {
        "SBNY": date(2023, 3, 10), "SHLD": date(2018, 10, 23), "SIVB": date(2023, 3, 9),
    }
    assert set(diag.exit_kinds.values()) == {"failed"}
