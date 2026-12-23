"""
Build step 4: the output layer.

The report is a risk *control*, not a formatting concern. Its structure enforces
two of the five modeling rules, and neither is negotiable:

  Rule 4: report distributions, never a point estimate. No code path here
           prints a median without the percentile ladder beneath it, and the
           deliverables are the fan chart, the tail percentiles, and the
           max-drawdown distribution. If a reader can skim the top line and
           feel safe, the report has failed.

  Rule 5: state the model's blind spot. `_limitations()` always runs and is
           never conditional. It names the lookback bounds, the worst drawdown
           actually inside them, and the fact that a bootstrap cannot invent a
           crisis it never saw.

Ordering is a control too: the tail is printed BEFORE the central tendency,
because whatever comes first is what gets remembered.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.contract import HistoricalPanel
from src.data import Lookback, PanelDiagnostics
from src.engines.historical import HistoricalBootstrapEngine
from src.metrics import (
    Distribution,
    fan_quantiles,
    historical_worst_drawdown,
    max_drawdowns,
    probability_worse_than,
    terminal_returns,
    time_to_recovery,
)
from src.sim import Portfolio, SimulationPaths

WIDTH = 78
RULE = "=" * WIDTH
THIN = "-" * WIDTH


@dataclass(frozen=True)
class Report:
    """Everything the output layer needs, and everything an auditor needs to reproduce it."""

    engine_name: str
    lookback: Lookback
    portfolio: Portfolio
    panel: HistoricalPanel
    diagnostics: PanelDiagnostics
    paths: SimulationPaths
    seed: int
    capital: float
    elapsed_seconds: float
    baseline: SimulationPaths | None = None
    baseline_name: str = ""

    @property
    def terminal(self) -> Distribution:
        return Distribution("terminal return", terminal_returns(self.paths.values))

    @property
    def drawdown(self) -> Distribution:
        return Distribution("max drawdown", max_drawdowns(self.paths.values))

    @property
    def worst_historical_drawdown(self) -> float:
        return historical_worst_drawdown(
            self.panel.log_returns,
            self.portfolio.vector(self.panel.tickers),
            self.panel.alive,
        )

    @property
    def assumed_failures(self) -> list[str]:
        """Holdings carrying an ASSUMED delisting return rather than an observed one."""
        if self.diagnostics.failed_delisting_return is None:
            return []
        return [t for t, kind in self.diagnostics.exit_kinds.items() if kind == "failed"]


def render(report: Report) -> str:
    parts = [
        _header(report),
        _tail_first(report),
        _ladder("TERMINAL RETURN OVER THE HORIZON", report.terminal),
        _ladder("MAXIMUM DRAWDOWN ALONG THE WAY", report.drawdown),
        _fan_chart_ascii(report),
        _baseline_comparison(report),
        _data_quality(report),
        _limitations(report),
    ]
    return "\n".join(p for p in parts if p)


def _header(r: Report) -> str:
    h = r.paths.horizon
    holdings = ", ".join(f"{t} {w:.0%}" for t, w in sorted(r.portfolio.normalised().items()))
    return "\n".join([
        RULE,
        f"  PORTFOLIO RISK: {r.portfolio.label}",
        RULE,
        f"  holdings   : {holdings}",
        f"  capital    : ${r.capital:,.0f}",
        f"  horizon    : {h} trading days (~{h / 252:.1f} years)",
        f"  engine     : {r.engine_name}",
        f"  paths      : {r.paths.n_paths:,}  (seed {r.seed}, {r.elapsed_seconds:.2f}s)",
        f"  drawn from : {r.panel.t_hist} observed days × {r.panel.n_assets} assets, "
        f"{r.lookback.describe()}",
    ])


def _tail_first(r: Report) -> str:
    """The tail, in dollars, before anything else."""
    cap, t, d = r.capital, r.terminal, r.drawdown
    p1, p5 = t.ladder[1], t.ladder[5]
    return "\n".join([
        "", THIN, "  THE TAIL  (read this before the averages)", THIN,
        f"  1-in-20 bad outcome : you end at {cap * (1 + p5):>12,.0f}  ({p5:+.1%})",
        f"  1-in-100 bad outcome: you end at {cap * (1 + p1):>12,.0f}  ({p1:+.1%})",
        f"  worst simulated     : you end at {cap * (1 + t.worst):>12,.0f}  ({t.worst:+.1%})",
        "",
        f"  VaR  95% : lose at least  {t.var(0.95):>6.1%}  in the worst 1-in-20 outcomes",
        f"  CVaR 95% : lose on average {t.cvar(0.95):>5.1%}  once inside that worst 5%",
        f"  CVaR 99% : lose on average {t.cvar(0.99):>5.1%}  once inside the worst 1%",
        "",
        f"  P(end below start)            : {probability_worse_than(t.samples, 0.0):>6.1%}",
        f"  P(down 20% or more)           : {probability_worse_than(t.samples, -0.20):>6.1%}",
        f"  P(down 40% or more)           : {probability_worse_than(t.samples, -0.40):>6.1%}",
        f"  P(drawdown 30%+ at any point) : {probability_worse_than(d.samples, -0.30):>6.1%}",
        f"  P(drawdown 50%+ at any point) : {probability_worse_than(d.samples, -0.50):>6.1%}",
        f"  median days spent underwater  : {np.median(time_to_recovery(r.paths.values)):>6.0f}",
    ])


def _ladder(title: str, dist: Distribution) -> str:
    ladder = dist.ladder
    lo, hi = min(ladder.values()), max(ladder.values())
    span = (hi - lo) or 1.0
    lines = ["", THIN, f"  {title}", THIN]
    for p, v in ladder.items():
        filled = int(round((v - lo) / span * 40))
        lines.append(f"  p{p:<3} {v:>8.1%}  {'█' * filled}{'·' * (40 - filled)}"
                     + ("  <- median" if p == 50 else ""))
    lines += [
        f"\n  mean {dist.mean:+.1%}   median {dist.median:+.1%}   "
        f"range [{dist.worst:+.1%}, {dist.best:+.1%}]",
        "  (the mean is printed last on purpose, on a skewed distribution it is not",
        "   the outcome to plan around, and nobody experiences it)",
    ]
    return "\n".join(lines)


def _fan_chart_ascii(r: Report, rows: int = 18, cols: int = 62) -> str:
    """The fan chart, in the terminal. See `save_fan_chart` for the real one.

    Plots the 1/25/50/75/99th percentile bands of portfolio value over time.
    The widening of the fan IS the message: uncertainty compounds, and the
    lower edge is the part that matters.
    """
    bands = fan_quantiles(r.paths.values, levels=(1, 25, 50, 75, 99))
    horizon = r.paths.horizon
    x = np.linspace(0, horizon, cols).astype(int)

    lo = min(b[x].min() for b in bands.values())
    hi = max(b[x].max() for b in bands.values())
    span = (hi - lo) or 1.0

    grid = [[" "] * cols for _ in range(rows)]
    marks = {1: ".", 25: "-", 50: "=", 75: "-", 99: "."}
    for level, series in bands.items():
        for ci, xi in enumerate(x):
            ri = int((1 - (series[xi] - lo) / span) * (rows - 1))
            grid[min(max(ri, 0), rows - 1)][ci] = marks[level]

    lines = ["", THIN, "  FAN CHART: portfolio value, percentile bands over time", THIN]
    for ri, row in enumerate(grid):
        label = f"{(hi - (ri / (rows - 1)) * span) * r.capital:>11,.0f}"
        lines.append(f"  {label} |{''.join(row)}")
    lines += [
        f"  {'':>11} +{'-' * cols}",
        f"  {'':>11}  day 0{' ' * (cols - 12)}day {horizon}",
        "",
        "  '=' median   '-' 25th/75th   '.' 1st/99th",
        "  The fan widens because uncertainty compounds. The lower edge is the",
        "  only part of this picture that can end a portfolio.",
    ]
    return "\n".join(lines)


def _baseline_comparison(r: Report) -> str:
    """How much risk the labeled Gaussian baseline would have hidden."""
    if r.baseline is None:
        return ""
    bt, bd = r.terminal, r.drawdown
    gt = Distribution("g", terminal_returns(r.baseline.values))
    gd = Distribution("g", max_drawdowns(r.baseline.values))

    def row(label: str, boot: float, gauss: float) -> str:
        ratio = abs(boot) / abs(gauss) if gauss else float("inf")
        return f"  {label:<26}{boot:>11.1%}{gauss:>12.1%}{ratio:>12.2f}x"

    return "\n".join([
        "", THIN, "  WHAT A NORMAL DISTRIBUTION WOULD HAVE HIDDEN", THIN,
        f"  baseline: {r.baseline_name}",
        "  Same portfolio, same data, only the distributional assumption differs.",
        "  The Gaussian column is a labeled strawman that exists to be beaten,",
        "  never a second opinion.",
        *(["  The baseline leaves out the assumed delisting losses, which no normal can",
           "  represent, so part of the gap below comes from that assumption."]
          if r.assumed_failures else []),
        "",
        f"  {'':<26}{'BOOTSTRAP':>11}{'GAUSSIAN':>12}{'ratio':>13}",
        row("terminal p5", bt.ladder[5], gt.ladder[5]),
        row("terminal p1", bt.ladder[1], gt.ladder[1]),
        row("CVaR 99%", bt.cvar(0.99), gt.cvar(0.99)),
        row("drawdown p5", bd.ladder[5], gd.ladder[5]),
        row("drawdown p1", bd.ladder[1], gd.ladder[1]),
        row("worst drawdown", bd.worst, gd.worst),
        "",
        "  ratio > 1.00 : the normal model UNDERSTATES this risk.",
        "  ratio < 1.00 : it overstates it, which happens, and is worth",
        "                 understanding rather than explaining away. The central",
        "                 limit theorem pulls compounded returns back toward normal",
        "                 over long horizons, so the gap is widest on drawdown (a",
        "                 path statistic the CLT does not smooth) and at short",
        "                 horizons. Compare --horizon 21 against --horizon 252.",
    ])


def _data_quality(r: Report) -> str:
    d = r.diagnostics
    lines = ["", THIN, "  DATA QUALITY", THIN, f"  trading days in window : {d.n_rows}"]

    if d.delisted:
        shown = ", ".join(f"{t} ({dt})" for t, dt in list(d.delisted.items())[:5])
        lines += [
            f"  stopped trading mid-window : {len(d.delisted)}, {shown}"
            + (" ..." if len(d.delisted) > 5 else ""),
            "    ^ weight redistributed to survivors from that date forward. Returns",
            "      leading INTO the delisting are retained, not discarded.",
            "    Why each one ended is NOT in the source data. Guessed from its last price:",
        ]
        for kind, meaning in (
            ("failed", "fell 75%+ from its 1-year high, treated as a failure"),
            ("near high", "within 10% of its 1-year high, looks like a buyout"),
            ("unclear", "cannot tell, left at its last price"),
        ):
            names = [t for t, k in d.exit_kinds.items() if k == kind]
            if names:
                lines.append(f"      {kind:<9} ({meaning}): {', '.join(names)}")
        if r.assumed_failures:
            lines += [
                f"    !! ASSUMPTION: each failed name returns {d.failed_delisting_return:.0%} on "
                "the day after its last trade.",
                "       That is a modelling choice, not data. Change it with",
                "       --failed-delisting-return.",
            ]
    else:
        lines.append("  stopped trading mid-window : none")

    if d.late_listings:
        lines.append(f"  listed after window start : {len(d.late_listings)}, "
                     f"{', '.join(list(d.late_listings)[:5])}")
    lines.append(f"  padded cells (not trading) : {d.padded_cell_fraction:.1%}")
    if d.renamed:
        lines.append("  renamed, history continued : "
                     + ", ".join(f"{old} -> {new}" for old, new in d.renamed.items()))
    if d.reused:
        lines += [
            "  ticker with a long dead stretch or more than one user, history used:",
            *(f"      {t}: {first} to {last}" for t, (first, last) in d.reused.items()),
        ]

    if d.corrected:
        lines.append("  spin-off or special dividend corrected : "
                     + ", ".join(f"{t} ({day})" for t, day in d.corrected.items()))
    if d.implausible_moves:
        lines.append(
            f"  daily moves >60% (possible unadjusted actions) : "
            f"{sum(d.implausible_moves.values())} across {len(d.implausible_moves)} tickers "
            f", NOT clipped, inspect manually"
        )
    if not r.paths.weights_were_redistributed:
        lines += [
            "",
            "  !! This engine synthesises returns rather than resampling real dates,",
            "     so it CANNOT represent a delisting. Dead holdings were treated as",
            "     flat 0% positions, which suppresses volatility. Bootstrap engines",
            "     do not have this problem.",
        ]
    return "\n".join(lines)


def _limitations(r: Report) -> str:
    """Rule 5. Always printed, never conditional."""
    worst_seen = r.worst_historical_drawdown
    sim_p1 = r.drawdown.ladder[1]
    lb = r.lookback

    lines = [
        "", RULE, "  LIMITATIONS: read before acting on anything above", RULE, "",
        "  1. THIS CANNOT INVENT A CRISIS IT NEVER SAW.",
        f"     Every simulated day is a real day from {lb.describe()}.",
        *([f"     Except: an ASSUMED {r.diagnostics.failed_delisting_return:.0%} delisting day "
           f"for {', '.join(r.assumed_failures)}."] if r.assumed_failures else []),
        f"     The deepest drawdown that actually occurred there was {worst_seen:.1%}"
        + (" (assumption included)." if r.assumed_failures else "."),
        f"     The simulated 1st-percentile drawdown is {sim_p1:.1%}, reached by",
        "     reshuffling real bad days into a worse sequence, not by imagining a",
        "     worse day. A shock larger than anything in the lookback is outside",
        "     this model entirely.",
    ]

    if lb.start.year >= 2010:
        lines += [
            "",
            "  2. THE LOOKBACK EXCLUDES THE 2008 CREDIT CRISIS.",
            f"     Your window starts {lb.start.isoformat()}. Equity drawdowns in 2008-09",
            "     exceeded 50% with correlations converging toward 1. That regime is",
            "     absent here, so these tails are optimistic by an unknown margin.",
        ]
    else:
        lines += ["", "  2. Lookback begins pre-2010 and may include the 2008 crisis."]

    lines += [
        "",
        "  3. SURVIVORSHIP.",
        "     The panel includes delisted and index-deleted companies, but not what",
        "     holders of a failed one got back. That loss is an assumption, listed",
        "     under DATA QUALITY when it applies. And a portfolio is only as",
        "     unbiased as its holdings: hand-picking tickers you know still trade",
        "     today reintroduces the bias yourself. Use",
        "     `src.data.universe_alive_at_start()` to select from the index members",
        "     at the START of the window instead.",
        "",
        "  4. INDEPENDENT SAMPLE SIZE.",
        f"     {r.paths.n_paths:,} paths were drawn from {r.panel.t_hist} historical days.",
        "     Monte Carlo error shrinks with the number of paths; it does NOT shrink",
        "     with more paths drawn from the same finite history. Tail percentiles",
        "     are less precise than the path count suggests. Only more history fixes",
        "     that.",
        "",
        "  5. THIS IS A RISK TOOL, NOT A PREDICTOR.",
        "     It says nothing about what to buy. It describes the distribution of",
        "     outcomes for holdings you already chose.",
        "",
        "  6. WHAT IS NOT MODELLED.",
        "     Transaction costs, taxes, slippage, liquidity limits in a crash,",
        "     leverage, financing costs, and any change to the portfolio over the",
        "     horizon. Weights are held fixed with implicit daily rebalancing.",
    ]

    if r.engine_name == HistoricalBootstrapEngine.name:
        lines += [
            "",
            "  7. THIS ENGINE SHUFFLES DAYS INDEPENDENTLY.",
            "     Real bad days arrive in streaks and here they do not, so drawdowns are",
            "     understated. Rerun with --engine block, which keeps runs of days",
            "     together, before relying on a drawdown.",
        ]

    lines += ["", RULE]
    return "\n".join(lines)


def save_fan_chart(report: Report, path: Path) -> Path:
    """Write the real fan chart to a PNG. Matplotlib import is local and lazy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = report.paths.values * report.capital
    days = np.arange(values.shape[1])
    bands = fan_quantiles(values, levels=(1, 5, 25, 50, 75, 95, 99))

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for lo, hi, alpha, label in ((1, 99, 0.15, "1st–99th"), (5, 95, 0.20, "5th–95th"),
                                 (25, 75, 0.30, "25th–75th")):
        ax.fill_between(days, bands[lo], bands[hi], alpha=alpha, color="#1f4e79", label=label)
    ax.plot(days, bands[50], color="#0b2545", lw=2, label="median")
    ax.axhline(report.capital, color="#888", ls="--", lw=1, label="starting capital")

    ax.set_title(f"{report.portfolio.label} - {report.engine_name}\n"
                 f"{report.paths.n_paths:,} paths resampled from {report.lookback.describe()}")
    ax.set_xlabel("trading days")
    ax.set_ylabel("portfolio value ($)")
    ax.legend(loc="upper left", frameon=False)
    ax.margins(x=0)

    t = report.terminal
    ax.annotate(
        f"1-in-100 bad outcome: ${report.capital * (1 + t.ladder[1]):,.0f} ({t.ladder[1]:+.1%})\n"
        f"worst drawdown seen in lookback: {report.worst_historical_drawdown:.1%}\n"
        "a bootstrap cannot invent a crisis it never saw",
        xy=(0.99, 0.03), xycoords="axes fraction", ha="right", fontsize=8, color="#555",
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
