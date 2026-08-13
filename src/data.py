"""
Step 1b — the data layer. Parquet -> HistoricalPanel.

The lookback is a required, explicit parameter. There is deliberately no
default: a silent lookback is the most consequential hidden assumption a risk
tool can have, because it alone decides whether a crisis is in the sample.

`as_of` is a hard wall enforced in the polars query itself, so data after it is
never read, let alone used. Everything downstream inherits that guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.contract import HistoricalPanel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PANEL_PATH = PROJECT_ROOT / "data_collection" / "data" / "sp500_historical_data.parquet"

# A one-day move beyond this is almost certainly an unadjusted corporate action
# rather than a real return. Reported, never clipped — clipping outliers is how
# you delete the fat tail you are trying to measure.
IMPLAUSIBLE_DAILY_MOVE = 0.60


@dataclass(frozen=True)
class Lookback:
    """The window of history the model may see. Both bounds required."""

    start: date
    as_of: date

    def __post_init__(self) -> None:
        if self.start >= self.as_of:
            raise ValueError(f"start ({self.start}) must precede as_of ({self.as_of})")

    def describe(self) -> str:
        return f"{self.start.isoformat()} → {self.as_of.isoformat()}"


@dataclass(frozen=True)
class PanelDiagnostics:
    """What the loader saw. Surfaced in the report; never silently discarded."""

    n_rows: int
    delisted: dict[str, date]  # ticker -> last trading day, for names that died
    late_listings: dict[str, date]  # ticker -> first trading day, if after window start
    implausible_moves: dict[str, int]
    padded_cell_fraction: float


def load_panel(
    lookback: Lookback,
    tickers: list[str],
    panel_path: Path = DEFAULT_PANEL_PATH,
) -> tuple[HistoricalPanel, PanelDiagnostics]:
    """Build a contract-conformant HistoricalPanel of log returns.

    Notably absent: any step that drops a ticker for having an incomplete
    history. That step is survivorship bias, and it is the single most common
    way a backtest quietly flatters its own tail. A name that traded for
    eighteen months and then went to zero contributes eighteen months of real
    returns — including the ones on the way down.
    """
    if not panel_path.exists():
        raise FileNotFoundError(
            f"price panel missing at {panel_path}. Run data_collection/get_sp_by_date.py first."
        )
    if not tickers:
        raise ValueError("tickers must be non-empty")

    requested = sorted(set(tickers))

    prices = (
        pl.scan_parquet(panel_path)
        .filter(
            (pl.col("date") >= lookback.start)
            & (pl.col("date") <= lookback.as_of)  # <- the wall
            & (pl.col("ticker").is_in(requested))
        )
        .select(["date", "ticker", "close"])
        .sort(["ticker", "date"])
        .collect()
    )
    if prices.is_empty():
        raise ValueError(f"no rows for {requested} in {lookback.describe()}")

    missing = sorted(set(requested) - set(prices["ticker"].unique().to_list()))
    if missing:
        raise KeyError(f"tickers absent from the panel in {lookback.describe()}: {missing}")

    # Log returns computed WITHIN ticker. Doing this after the pivot would
    # compute a return across a delisting gap, linking two unrelated prices.
    with_returns = (
        prices.with_columns(
            (pl.col("close").log() - pl.col("close").log().shift(1).over("ticker")).alias("logret")
        )
        .drop_nulls("logret")
        .filter(pl.col("logret").is_finite())
    )

    wide = with_returns.pivot(on="ticker", index="date", values="logret").sort("date")
    present = [t for t in requested if t in wide.columns]

    dates = np.array(wide["date"].to_list(), dtype=object)
    raw = wide.select(present).to_numpy().astype(np.float64)

    alive = ~np.isnan(raw)
    log_returns = np.where(alive, raw, 0.0)  # contract: no NaNs; alive records the padding

    panel = HistoricalPanel(
        tickers=present,
        dates=dates,
        log_returns=log_returns,
        alive=alive,
        as_of=lookback.as_of,
    )

    stats = with_returns.group_by("ticker").agg(
        pl.col("date").min().alias("first"),
        pl.col("date").max().alias("last"),
        (pl.col("logret").abs() > np.log1p(IMPLAUSIBLE_DAILY_MOVE)).sum().alias("wild"),
    )
    last_row_date = dates[-1]
    first_row_date = dates[0]

    diagnostics = PanelDiagnostics(
        n_rows=len(dates),
        delisted={
            t: d for t, d in zip(stats["ticker"], stats["last"]) if d < last_row_date
        },
        late_listings={
            t: d for t, d in zip(stats["ticker"], stats["first"]) if d > first_row_date
        },
        implausible_moves={t: int(w) for t, w in zip(stats["ticker"], stats["wild"]) if w > 0},
        padded_cell_fraction=float((~alive).mean()),
    )
    return panel, diagnostics


def universe_alive_at_start(
    lookback: Lookback,
    n: int,
    seed: int = 0,
    panel_path: Path = DEFAULT_PANEL_PATH,
) -> list[str]:
    """Pick n tickers trading at the START of the window. The unbiased selection.

    Selecting on "still trading at as_of" would guarantee every holding
    survived the whole window — knowledge no investor had at the time. This
    selects from the names actually available on day one and lets some of them
    die, which is the point.
    """
    first_fortnight = (
        pl.scan_parquet(panel_path)
        .filter((pl.col("date") >= lookback.start) & (pl.col("date") <= lookback.as_of))
        .filter(pl.col("date") <= pl.col("date").min() + pl.duration(days=14))
        .select("ticker")
        .unique()
        .collect()["ticker"]
        .to_list()
    )
    if len(first_fortnight) < n:
        raise ValueError(f"only {len(first_fortnight)} tickers alive at {lookback.start}; want {n}")

    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(first_fortnight), size=n, replace=False).tolist())


if __name__ == "__main__":
    lb = Lookback(start=date(2016, 1, 4), as_of=date(2026, 1, 23))
    picks = universe_alive_at_start(lb, n=25, seed=0)
    panel, diag = load_panel(lb, picks)

    print(f"lookback   : {lb.describe()}")
    print(f"panel      : {panel.shape}  (T_hist, n_assets), log returns, no NaNs")
    print(f"padded     : {diag.padded_cell_fraction:.1%} of cells (delistings + late listings)")
    print(f"delisted   : {len(diag.delisted)} -> {dict(list(diag.delisted.items())[:4])}")
    print(f"wild moves : {sum(diag.implausible_moves.values())} across "
          f"{len(diag.implausible_moves)} tickers")
    for t in list(diag.delisted)[:3]:
        print(f"  {t}: last traded {diag.delisted[t]}, death row {panel.death_row(t)}")
