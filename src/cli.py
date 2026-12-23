"""
Entry point.

    ./quant_venv/bin/python -m src.cli --help

Parses arguments, builds the objects, prints the report. All validation lives
in the dataclasses, so a bad input fails in one place with one message whether
it arrived from the command line, a YAML file, or a notebook.

Uses argparse from the standard library, for a tool this size a CLI dependency
buys nothing, and argparse is in every Python codebase you will ever join.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np

from src.data import (
    DEFAULT_FAILED_DELISTING_RETURN,
    DEFAULT_PANEL_PATH,
    Identity,
    Lookback,
    load_panel,
    universe_alive_at_start,
)
from src.engines.block import BlockBootstrapEngine
from src.engines.historical import HistoricalBootstrapEngine
from src.output import Report, render, save_fan_chart
from src.sim import Portfolio, simulate

# `historical` is the default. The Gaussian baseline must never be reachable as a
# default (modeling rule 1) and is opt-in through --baseline only.
ENGINES = ("block", "historical")


def _load_gaussian():
    """Imported lazily and only when explicitly requested, so it cannot leak into a default path."""
    from src.engines.gaussian import GaussianBaselineEngine

    return GaussianBaselineEngine


def parse_holdings(raw: str) -> dict[str, float]:
    """'AAPL:3,MSFT:1' or 'AAPL,MSFT,JPM' (equal weight)."""
    weights: dict[str, float] = {}
    for chunk in filter(None, (c.strip() for c in raw.split(","))):
        ticker, sep, w = chunk.partition(":")
        ticker = ticker.strip().upper()
        if ticker in weights:
            raise argparse.ArgumentTypeError(f"{ticker} is listed twice; give it one weight")
        try:
            weights[ticker] = float(w) if sep else 1.0
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"bad weight in {chunk!r}; expected TICKER:NUMBER"
            ) from None
    if not weights:
        raise argparse.ArgumentTypeError("no tickers parsed")
    return weights


def parse_date(raw: str) -> date:
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad date {raw!r}; expected YYYY-MM-DD") from None


def load_portfolio_yaml(path: Path) -> tuple[dict[str, float], str]:
    import yaml

    text = path.read_text()
    doc = yaml.safe_load(text) or {}
    holdings = doc.get("holdings")
    if not isinstance(holdings, dict) or not holdings:
        raise ValueError(f"{path} must contain a non-empty `holdings:` mapping")
    # YAML silently keeps the last of two equal keys, so count them in the source.
    listed = [
        ticker.value.upper()
        for key, block in yaml.compose(text).value if key.value == "holdings"
        for ticker, _ in block.value
    ]
    repeated = sorted({t for t in listed if listed.count(t) > 1})
    if repeated:
        raise ValueError(f"{path} lists {', '.join(repeated)} twice; give each one weight")
    return {str(k).upper(): float(v) for k, v in holdings.items()}, str(doc.get("label", path.stem))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="src.cli",
        description="Monte Carlo portfolio risk by resampling observed history. "
                    "Assumes no distribution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python -m src.cli --holdings AAPL,MSFT,JPM,XOM
  python -m src.cli --portfolio config/portfolio.example.yaml --fan-chart out/fan.png
  python -m src.cli --universe 30                    # survivorship-free selection
  python -m src.cli --holdings AAPL,MSFT --as-of 2020-03-01   # engine cannot see past this
  python -m src.cli --holdings AAPL,MSFT --baseline           # show what a normal hides
""",
    )
    g = p.add_argument_group("portfolio (choose exactly one)")
    g.add_argument("--holdings", type=parse_holdings, help="TICKER[:WEIGHT], comma separated.")
    g.add_argument("--portfolio", type=Path, help="YAML file with a `holdings:` mapping.")
    g.add_argument("--universe", type=int, metavar="N",
                   help="Equal-weight N index members AS OF the window start (unbiased selection).")
    g.add_argument("--universe-seed", type=int, default=0)

    w = p.add_argument_group("lookback (defaults to the whole price file, printed in every report)")
    w.add_argument("--start", type=parse_date, default=date(2016, 1, 4))
    w.add_argument("--as-of", type=parse_date, default=date(2026, 1, 23),
                   help="HARD WALL. No data after this is read.")
    w.add_argument("--failed-delisting-return", type=float, metavar="R",
                   default=DEFAULT_FAILED_DELISTING_RETURN,
                   help="ASSUMED simple return the day after a failed company's last trade "
                        f"(default {DEFAULT_FAILED_DELISTING_RETURN}). 0 assumes full recovery.")

    s = p.add_argument_group("simulation")
    s.add_argument("--engine", choices=ENGINES, default="historical")
    s.add_argument("--block", type=int, default=20, metavar="DAYS",
                   help="Mean block length, block engine only (default 20).")
    s.add_argument("--paths", type=int, default=10_000)
    s.add_argument("--horizon", type=int, default=252, help="Trading days (default 252 = 1yr).")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--capital", type=float, default=100_000.0)
    s.add_argument("--baseline", action="store_true",
                   help="Also run the LABELED Gaussian baseline for contrast.")

    p.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    p.add_argument("--fan-chart", type=Path, help="Write the fan chart PNG here.")
    p.add_argument("--out", type=Path, help="Also write the text report here.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    chosen = [bool(args.holdings), bool(args.portfolio), bool(args.universe)]
    if sum(chosen) != 1:
        print("error: pass exactly one of --holdings, --portfolio, --universe", file=sys.stderr)
        return 2

    try:
        lookback = Lookback(start=args.start, as_of=args.as_of)
        if args.universe:
            tickers = universe_alive_at_start(
                lookback, args.universe, args.universe_seed, args.panel_path
            )
            weights = {t: 1.0 for t in tickers}
            label = f"equal-weight {args.universe}, alive at {lookback.start}"
        elif args.portfolio:
            weights, label = load_portfolio_yaml(args.portfolio)
        else:
            weights, label = args.holdings, f"{len(args.holdings)}-holding portfolio"

        started = time.perf_counter()
        # A universe is named as of the start; holdings are what you own at as_of.
        identity: Identity = "start" if args.universe else "as_of"
        panel, diagnostics = load_panel(
            lookback, sorted(weights), args.panel_path, identity, args.failed_delisting_return
        )
        portfolio = Portfolio(weights, label=label)

        engine: BlockBootstrapEngine | HistoricalBootstrapEngine = (
            BlockBootstrapEngine(panel, mean_block_days=args.block)
            if args.engine == "block"
            else HistoricalBootstrapEngine(panel)
        )

        paths = simulate(
            engine, panel, portfolio, args.paths, args.horizon, np.random.default_rng(args.seed)
        )

        baseline = baseline_name = None
        if args.baseline:
            # No normal can represent a delisting, and one assumed -99% day would
            # wreck its covariance, so the baseline is fitted on observed days only.
            observed, _ = load_panel(lookback, sorted(weights), args.panel_path, identity, None)
            gaussian = _load_gaussian()(observed)
            baseline = simulate(
                gaussian, panel, portfolio, args.paths, args.horizon,
                np.random.default_rng(args.seed + 1000),
            )
            baseline_name = gaussian.name

        report = Report(
            engine_name=engine.name,
            lookback=lookback,
            portfolio=portfolio,
            panel=panel,
            diagnostics=diagnostics,
            paths=paths,
            seed=args.seed,
            capital=args.capital,
            elapsed_seconds=time.perf_counter() - started,
            baseline=baseline,
            baseline_name=baseline_name or "",
        )
    except (FileNotFoundError, KeyError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"error: engine not built yet: {exc}", file=sys.stderr)
        return 1

    text = render(report)
    print(text)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"report written to {args.out}", file=sys.stderr)
    if args.fan_chart:
        print(f"fan chart written to {save_fan_chart(report, args.fan_chart)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
