"""
Step 1b: the data layer. Parquet -> HistoricalPanel.

The lookback is a required, explicit parameter with no default here: a silent
lookback is the most consequential hidden assumption a risk tool can have,
because it alone decides whether a crisis is in the sample. (The command line
does default to the whole price file, and prints the window in every report.)

`as_of` is a hard wall enforced in the polars query itself, so data after it is
never read, let alone used. Everything downstream inherits that guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from src.contract import HistoricalPanel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PANEL_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_historical_data.parquet"
COMPONENTS_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_components_20260117.csv"

# A one-day move beyond this is almost certainly an unadjusted corporate action
# rather than a real return. Reported, never clipped: clipping outliers is how
# you delete the fat tail you are trying to measure.
IMPLAUSIBLE_DAILY_MOVE = 0.60

# Trading days of no volume and no price change (or no rows at all) after which
# a ticker is treated as dead, and anything later as a different security.
MAX_IDLE_DAYS = 10

# The source does not say WHY a series ended, so the loader guesses from the
# last close relative to its own high over the previous 252 trading days. At or
# below FAILED_BELOW the company is treated as failed; at or above
# NEAR_HIGH_ABOVE the exit looks like a completed buyout; between them it is
# unclear. This is a heuristic: a distressed takeover, or a rename missing from
# RENAMES after a steep fall (or an unadjusted spin-off), is misread as a failure.
FAILED_BELOW = 0.25
NEAR_HIGH_ABOVE = 0.90

# ASSUMPTION, not data: what a holder loses the day after a failed company's
# last recorded trade. SIVB's last close here is $106.04, the day before it was
# seized. Set it per run with --failed-delisting-return.
DEFAULT_FAILED_DELISTING_RETURN = -0.99

ExitKind = Literal["failed", "near high", "unclear"]
Identity = Literal["as_of", "start"]

# Renames, as old ticker -> (new ticker, last day under the old one). Only pairs
# the panel itself proves: up to that day both tickers carry the same daily
# returns and the same volume, i.e. one history stored twice (DWDP matches on
# returns only, its volume is split-scaled). `tests/` re-verifies every pair.
RENAMES: dict[str, tuple[str, date]] = {
    "ABC": ("COR", date(2023, 8, 29)),
    "BHGE": ("BKR", date(2019, 10, 17)),
    "BLL": ("BALL", date(2022, 5, 9)),
    "CCE": ("CCEP", date(2018, 11, 6)),
    "CDAY": ("DAY", date(2024, 1, 31)),
    "CHK": ("EXE", date(2024, 10, 1)),
    "COG": ("CTRA", date(2021, 10, 1)),
    "CTL": ("LUMN", date(2020, 9, 17)),
    "DWDP": ("DD", date(2019, 5, 31)),
    "FB": ("META", date(2022, 6, 8)),
    "FLT": ("CPAY", date(2024, 3, 22)),
    "HCP": ("DOC", date(2019, 11, 4)),
    "HRS": ("LHX", date(2019, 6, 28)),
    "JEC": ("J", date(2019, 12, 9)),
    "KORS": ("CPRI", date(2018, 12, 31)),
    "MMC": ("MRSH", date(2026, 1, 13)),
    "NLOK": ("GEN", date(2022, 11, 7)),
    "PEAK": ("DOC", date(2024, 3, 1)),
    "PKI": ("RVTY", date(2023, 5, 15)),
    "RE": ("EG", date(2023, 7, 7)),
    "SYMC": ("GEN", date(2019, 11, 4)),
    "TMK": ("GL", date(2019, 8, 8)),
    "UTX": ("RTX", date(2020, 4, 2)),
    "WLTW": ("WTW", date(2022, 1, 7)),
    "WRK": ("SW", date(2024, 7, 5)),
}

# Days on which the price file books a spin-off or special dividend as a crash:
# (ticker, date) -> the simple return a holder really had. Only days where Yahoo
# Finance records the corporate action on that date AND its adjusted return
# differs. Values are Yahoo's, read 2026-12-23. Moves it cannot settle (delisted
# names, or no action on record) stay in the data and are flagged in the report.
CORRECTED_RETURNS: dict[tuple[str, date], float] = {
    ("APTV", date(2017, 12, 5)): 0.0154,  # Delphi Technologies spin-off, file says -72%
    ("ASH", date(2017, 5, 15)): 0.0565,  # Valvoline spin-off, file says -48%
    ("CNX", date(2017, 11, 29)): 0.0025,  # coal business spin-off, file says -90%
    ("EQT", date(2018, 11, 13)): -0.0157,  # Equitrans spin-off, file says -57%
    ("KDP", date(2018, 7, 10)): 0.1145,  # $103.75 special dividend, file says -82%
    ("MTW", date(2016, 3, 4)): 0.0531,  # foodservice business spin-off, file says -76%
    ("RTX", date(2020, 4, 3)): -0.0776,  # Carrier and Otis spin-offs, file says -71%
}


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
    exit_kinds: dict[str, ExitKind] = field(default_factory=dict)  # one per delisted ticker
    failed_delisting_return: float | None = None  # the assumption applied to "failed" exits
    renamed: dict[str, str] = field(default_factory=dict)  # requested ticker -> series used
    reused: dict[str, tuple[date, date]] = field(default_factory=dict)  # ticker -> history used
    corrected: dict[str, date] = field(default_factory=dict)  # ticker -> day in CORRECTED_RETURNS


def _split_securities(prices: pl.DataFrame, calendar: list[date]) -> pl.DataFrame:
    """Drop phantom rows and number each ticker's separate securities (`segment`).

    The source keeps emitting rows for a dead ticker (zero volume, last close
    repeated) and later attaches the ticker's next user to the same series. A
    row is phantom when it belongs to a run of at least MAX_IDLE_DAYS such
    rows. Removing the run leaves a hole, so one rule covers both cases: a hole
    of MAX_IDLE_DAYS trading days or more starts a new security.

    A relisting after a long halt is split too. Prices alone cannot tell it
    from a reused ticker, and splitting is the choice that never invents a return.
    """
    days = pl.DataFrame({"date": calendar}, schema={"date": pl.Date}).with_row_index("day")
    idle = (pl.col("volume") == 0) & (pl.col("close") == pl.col("close").shift(1).over("ticker"))
    return (
        prices.join(days, on="date")
        .sort(["ticker", "date"])
        .with_columns(pl.col("day").cast(pl.Int64), idle.fill_null(False).alias("idle"))
        .with_columns(pl.struct("ticker", "idle").rle_id().alias("run"))
        .filter(~(pl.col("idle") & (pl.len().over("run") >= MAX_IDLE_DAYS)))
        .with_columns(
            (pl.col("day") - pl.col("day").shift(1).over("ticker") > MAX_IDLE_DAYS)
            .fill_null(False)
            .cum_sum()
            .over("ticker")
            .alias("segment")
        )
        .select(["date", "ticker", "close", "segment"])
    )


def _exit_kind(closes: np.ndarray) -> ExitKind:
    """Guess from price alone why a series ended. See FAILED_BELOW for the limits."""
    ratio = float(closes[-1] / closes[-252:].max())
    if ratio <= FAILED_BELOW:
        return "failed"
    return "near high" if ratio >= NEAR_HIGH_ABOVE else "unclear"


def load_panel(
    lookback: Lookback,
    tickers: list[str],
    panel_path: Path = DEFAULT_PANEL_PATH,
    identity: Identity = "as_of",
    failed_delisting_return: float | None = DEFAULT_FAILED_DELISTING_RETURN,
) -> tuple[HistoricalPanel, PanelDiagnostics]:
    """Build a contract-conformant HistoricalPanel of log returns.

    Notably absent: any step that drops a ticker for having an incomplete
    history. That step is survivorship bias, and it is the single most common
    way a backtest quietly flatters its own tail. A name that traded for
    eighteen months and then went to zero contributes eighteen months of real
    returns, including the ones on the way down.

    identity: which security a reused ticker means. "as_of" is the latest one,
        right for holdings you own now. "start" is the first one in the window,
        required for tickers from `universe_alive_at_start`.
    failed_delisting_return: simple return ASSUMED on the day after a failed
        company's last trade, because the source has no price for what holders
        got back. None applies nothing.
    """
    if not panel_path.exists():
        raise FileNotFoundError(
            f"price panel missing at {panel_path}. "
            "Run python -m pipelines.ingest.get_sp_by_date first."
        )
    if not tickers:
        raise ValueError("tickers must be non-empty")
    if failed_delisting_return is not None and not -1.0 < failed_delisting_return <= 0.0:
        raise ValueError(
            f"failed_delisting_return must be in (-1, 0], got {failed_delisting_return}"
        )

    requested = sorted(set(tickers))
    successors = {RENAMES[t][0] for t in requested if t in RENAMES}

    window = pl.scan_parquet(panel_path).filter(
        (pl.col("date") >= lookback.start)
        & (pl.col("date") <= lookback.as_of)  # <- the wall
    )
    # Every date anyone traded: a dead name is judged against the market's
    # calendar, not against the other holdings, which may be dead too.
    calendar = window.select("date").unique().sort("date").collect()["date"].to_list()
    raw = (
        window.filter(pl.col("ticker").is_in(sorted(successors.union(requested))))
        .select(["date", "ticker", "close", "volume"])
        .collect()
    )
    segments = {
        (str(t), int(s)): g
        for (t, s), g in _split_securities(raw, calendar)
        .partition_by(["ticker", "segment"], as_dict=True, maintain_order=True)
        .items()
    }

    def pick(ticker: str) -> pl.DataFrame | None:
        ids = [s for t, s in segments if t == ticker]
        if not ids:
            return None
        return segments[ticker, min(ids) if identity == "start" else max(ids)]

    chosen: dict[str, pl.DataFrame] = {}
    renamed: dict[str, str] = {}
    reused: dict[str, tuple[date, date]] = {}
    missing: list[str] = []
    for t in requested:
        source, prices = t, pick(t)
        if prices is not None and t in RENAMES:
            successor, last_day = RENAMES[t]
            continued = pick(successor)
            if prices["date"][-1] == last_day and continued is not None:
                source, prices = successor, continued
                renamed[t] = successor
        if prices is None:
            missing.append(t)
            continue
        chosen[t] = prices
        if sum(ticker == source for ticker, _ in segments) > 1:
            reused[t] = (prices["date"][0], prices["date"][-1])
    if not chosen:
        raise ValueError(f"no rows for {requested} in {lookback.describe()}")
    if missing:
        raise KeyError(f"tickers absent from the panel in {lookback.describe()}: {missing}")

    # Log returns computed WITHIN one security, so a return can never link the
    # prices of two companies that happened to use the same ticker.
    with_returns = pl.concat([
        prices.select(
            "date",
            pl.lit(t).alias("ticker"),
            (pl.col("close").log() - pl.col("close").log().shift(1)).alias("logret"),
        )
        for t, prices in chosen.items()
    ]).drop_nulls("logret").filter(pl.col("logret").is_finite())
    if with_returns.is_empty():
        raise ValueError(f"fewer than two prices for {requested} in {lookback.describe()}")

    fixes = pl.DataFrame(
        [
            (day, t, float(np.log1p(simple)))
            for t in chosen
            for (source, day), simple in CORRECTED_RETURNS.items()
            if source == renamed.get(t, t)
        ],
        schema={"date": pl.Date, "ticker": pl.String, "fixed": pl.Float64},
        orient="row",
    ).join(with_returns.select("date", "ticker"), on=["date", "ticker"], how="semi")
    with_returns = with_returns.join(fixes, on=["date", "ticker"], how="left").select(
        "date", "ticker", pl.coalesce("fixed", "logret").alias("logret")
    )

    delisted = {t: p["date"][-1] for t, p in chosen.items() if p["date"][-1] < calendar[-1]}
    exit_kinds = {t: _exit_kind(chosen[t]["close"].to_numpy()) for t in delisted}
    failed = [t for t, kind in exit_kinds.items() if kind == "failed"]

    observed = with_returns
    if failed and failed_delisting_return is not None:
        assumed = pl.DataFrame(
            {
                "date": [calendar[calendar.index(delisted[t]) + 1] for t in failed],
                "ticker": failed,
                "logret": [float(np.log1p(failed_delisting_return))] * len(failed),
            },
            schema=observed.schema,
        )
        with_returns = pl.concat([observed, assumed])

    wide = with_returns.pivot(on="ticker", index="date", values="logret").sort("date")
    present = [t for t in requested if t in wide.columns]

    dates = np.array(wide["date"].to_list(), dtype=object)
    values = wide.select(present).to_numpy().astype(np.float64)

    alive = ~np.isnan(values)
    log_returns = np.where(alive, values, 0.0)  # contract: no NaNs; alive records the padding

    panel = HistoricalPanel(
        tickers=present,
        dates=dates,
        log_returns=log_returns,
        alive=alive,
        as_of=lookback.as_of,
    )

    stats = observed.group_by("ticker").agg(
        pl.col("date").min().alias("first"),
        (pl.col("logret").abs() > np.log1p(IMPLAUSIBLE_DAILY_MOVE)).sum().alias("wild"),
    )

    diagnostics = PanelDiagnostics(
        n_rows=len(dates),
        delisted=delisted,
        late_listings={
            t: d for t, d in zip(stats["ticker"], stats["first"], strict=True) if d > calendar[1]
        },
        implausible_moves={
            t: int(w) for t, w in zip(stats["ticker"], stats["wild"], strict=True) if w > 0
        },
        padded_cell_fraction=float((~alive).mean()),
        exit_kinds=exit_kinds,
        failed_delisting_return=failed_delisting_return,
        renamed=renamed,
        reused=reused,
        corrected=dict(zip(fixes["ticker"], fixes["date"], strict=True)),
    )
    return panel, diagnostics


def universe_alive_at_start(
    lookback: Lookback,
    n: int,
    seed: int = 0,
    panel_path: Path = DEFAULT_PANEL_PATH,
    components_path: Path = COMPONENTS_PATH,
) -> list[str]:
    """Pick n index members trading at the START of the window. The unbiased selection.

    Selecting on "still trading at as_of" would guarantee every holding
    survived the whole window, knowledge no investor had at the time. This
    selects from the names actually available on day one and lets some of them
    die, which is the point.

    Being in the price panel is not enough: it holds every ticker that was EVER
    in the index, so it includes companies added years later because they did
    well. Membership is read from the components file, using the last list
    published on or before the start. Load the result with identity="start".
    """
    lists = (
        pl.scan_csv(components_path)
        .with_columns(pl.col("date").str.to_date())
        .filter(pl.col("date") <= lookback.start)
        .sort("date")
        .last()
        .collect()
    )
    if lists.is_empty():
        raise ValueError(f"no index membership list on or before {lookback.start}")
    members = lists["tickers"][0].split(",")

    first_fortnight = (
        pl.scan_parquet(panel_path)
        .filter((pl.col("date") >= lookback.start) & (pl.col("date") <= lookback.as_of))
        .filter(pl.col("date") <= pl.col("date").min() + pl.duration(days=14))
        .filter(pl.col("ticker").is_in(members))
        .select("ticker")
        .unique()
        .collect()["ticker"]
        .to_list()
    )
    if len(first_fortnight) < n:
        raise ValueError(
            f"only {len(first_fortnight)} index members alive at {lookback.start}; want {n}"
        )

    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(first_fortnight), size=n, replace=False).tolist())


if __name__ == "__main__":
    lb = Lookback(start=date(2016, 1, 4), as_of=date(2026, 1, 23))
    picks = universe_alive_at_start(lb, n=25, seed=0)
    panel, diag = load_panel(lb, picks, identity="start")

    print(f"lookback   : {lb.describe()}")
    print(f"panel      : {panel.shape}  (T_hist, n_assets), log returns, no NaNs")
    print(f"padded     : {diag.padded_cell_fraction:.1%} of cells (delistings + late listings)")
    print(f"delisted   : {len(diag.delisted)} -> "
          + ", ".join(f"{t} {d} ({diag.exit_kinds[t]})" for t, d in diag.delisted.items()))
    print(f"renamed    : {diag.renamed}")
    print(f"wild moves : {sum(diag.implausible_moves.values())} across "
          f"{len(diag.implausible_moves)} tickers")
    for t in list(diag.delisted)[:3]:
        print(f"  {t}: last traded {diag.delisted[t]}, death row {panel.death_row(t)}")
