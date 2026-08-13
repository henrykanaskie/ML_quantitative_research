# src — Monte Carlo portfolio risk engine

Answers one question: **given holdings you already chose, what is the
distribution of outcomes — especially the ugly tail?** It is a risk and
planning tool, not a predictor. It says nothing about what to buy.

```bash
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM
./quant_venv/bin/python -m src.cli --portfolio config/portfolio.example.yaml --fan-chart out/fan.png
```

---

## Reading order

Every module runs standalone and prints a demo of only its own job. This is the
fastest way in — run it, then read the source beside the output.

```bash
./quant_venv/bin/python -m src.data                # prices -> log-return panel
./quant_venv/bin/python -m src.engines.historical  # the core resampling idea
./quant_venv/bin/python -m src.sim                 # weighting + compounding
./quant_venv/bin/python -m src.metrics             # drawdown / VaR / CVaR
./quant_venv/bin/python -m pytest tests/ -q
```

| # | File | Job | The idea worth taking away |
| --- | --- | --- | --- |
| 0 | `contract.py` | Frozen shapes | Freeze the interface before writing engines |
| 1 | `data.py` | Parquet → panel | Delistings are signal, not missing data |
| 2 | `engines/historical.py` | Resample **rows** | Sampling dates preserves correlation for free |
| 3 | `sim.py` | Weight + compound | Log returns don't add across assets |
| 4 | `metrics.py` | Risk numbers | CVaR sees tail shape; VaR is blind to it |
| 5 | `output.py` | Report + fan chart | Structure is a risk control, not formatting |
| 6 | `cli.py` | Entry point | Parse, build, print. Nothing else |

---

## The one idea

Most risk tools fit a distribution and sample from it. This one resamples
**days that actually happened**:

```python
rows    = engine.sample_rows(n_paths, horizon, rng)   # (n_paths, horizon) ints
returns = panel.log_returns[rows]                     # (n_paths, horizon, n_assets)
```

The indirection through *row indices* is the whole design. A row is a **date**,
so every asset in a sampled day comes from the same real day. Sample
2020-03-16 and you get every holding's actual crash-day move together —
including the fact that correlations converge toward 1 in a crash and
diversification stops working. Reproduced exactly, with **no correlation matrix
anywhere**.

Measured on AAPL/MSFT/JPM/XOM: max correlation drift vs source `0.0012`,
excess kurtosis `6.70 → 6.75`. Fat tails and co-movement both survive.

---

## The two traps that would silently corrupt everything

Both are documented at length in the source. Both have tests.

**1. Log returns do not add across assets.** They add across *time*, which is
why we store them. But:

```text
WRONG:  portfolio_log = Σ wᵢ · logᵢ
RIGHT:  portfolio_log = ln(1 + Σ wᵢ · (exp(logᵢ) − 1))
```

The wrong form agrees to ~4 decimals on quiet days — which is why it survives
review — and diverges exactly when moves are large. Measured over this
lookback on the equal-weight 4-stock portfolio: **+654.9% correct vs +540.0%
wrong.** It errs in the reassuring direction (Jensen's inequality), so it
produces a risk report that is comfortably wrong.

**2. Dead holdings.** A delisted name's cells are 0.0-padded to satisfy the
contract's no-NaN rule. Leaving its weight allocated models capital frozen in a
phantom position at exactly 0% forever, which suppresses volatility and
flatters the tail. Instead the panel carries an `alive` mask and the simulator
redistributes that weight to the names trading that day — what an index does on
deletion. Returns *leading into* the delisting are kept.

---

## Things to actually try

**Time-travel.** `--as-of` is a hard wall enforced in the polars query, so data
past it is never read.

```bash
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM --as-of 2020-03-01
```

1,045 days of history and the COVID crash is invisible. Compare its tail to the
full-window run — that gap is what "a bootstrap cannot invent a crisis it never
saw" means in numbers.

**Reintroduce survivorship bias, then remove it.**

```bash
./quant_venv/bin/python -m src.cli --universe 30              # alive at window START
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,NVDA,GOOGL   # known winners
```

The `--universe` run picks from names available in 2016 and lets some die (AK
Steel, Legg Mason, Kansas City Southern, DISH...). The hand-picked run selects
on knowing they survived to 2026 — knowledge nobody had.

**Watch a delisting flow through.**

```bash
./quant_venv/bin/python -m src.cli --holdings AABA,AAPL,MSFT
```

AABA (Altaba) dissolved in 2019. `DATA QUALITY` reports it, and 25.7% of panel
cells are padding.

---

## Reading the report

Ordered **tail first, mean last** on purpose — whatever comes first is what gets
remembered.

- **VaR 95%** — the loss exceeded 1 year in 20. Says nothing about how far past
  it you go. Never quote alone.
- **CVaR 95%** — the *average* loss once inside that worst 5%. Coherent
  (sub-additive, which VaR is not) and responsive to tail shape. Lead with it.
- **Max drawdown** — the worst loss along the way. Investors rarely fail
  because the ten-year number was bad; they fail because a 45% drawdown in year
  three made them sell at the bottom.

`LIMITATIONS` always prints and is never conditional. Wanting to suppress it is
the moment it is doing its job.

---

## Build status

| Step | What | State |
| --- | --- | --- |
| 1 | Contract + data layer | done |
| 2 | Historical bootstrap engine | done |
| 3 | Sim core | done |
| 4 | Output layer (fan chart, tails, drawdown dist, disclaimer) | done |
| 5a | `engines/block.py` — volatility clustering | done |
| 5b | `engines/gaussian.py` — labeled baseline | done |
| 5c | `@stats-validator` verification pass | **pending** |
| 5d | `@finance-reviewer` domain audit | **pending** |

95 tests pass, 5 skip (row-resampling checks correctly skipped for the
parametric engine). The two audit agents are installed in `.claude/agents/` and
have not yet run — everything above was written by one author, so an
independent read is still owed.

---

## What the engines actually show

**Block bootstrap recovers volatility clustering that iid destroys.** Lag-1
autocorrelation of |returns|, AAPL, 2016–2026:

| | source data | iid | block L=20 | block L=60 |
| --- | --- | --- | --- | --- |
| \|r\| autocorrelation | 0.2356 | 0.0004 | 0.2214 | 0.2296 |

iid annihilates it. Blocks recover ~94%.

**The Gaussian baseline fails hardest where it matters.** Single-day AAPL
returns: excess kurtosis **6.70 real vs 0.02 fitted**; 8 days beyond 5 sigma in
2,528 where a normal predicts 0.0007. And the static correlation matrix cannot
represent regime change — mean pairwise correlation across AAPL/MSFT/JPM/XOM:

| regime | correlation |
| --- | --- |
| Gaussian assumes (always) | 0.430 |
| calmest 50% of days | 0.137 |
| top 5% most volatile | 0.698 |
| COVID crash, Feb–Apr 2020 | 0.800 |
| 2022 bear market | 0.425 |

Note the last row. "Correlations go to 1 in a crash" is true of March 2020 and
**false** of 2022 — a slow grinding bear market does not spike correlation, a
sharp liquidity crisis does. The blanket version of that claim is folklore.

**The horizon decides how much the Gaussian hides.** Block engine vs baseline:

| | 21 days | 252 days |
| --- | --- | --- |
| CVaR 99% | 1.52x | 1.02x |
| worst drawdown | 1.82x | 1.01x |

The central limit theorem pulls *compounded* returns back toward normal, so a
one-year horizon partially Gaussianises no matter how fat each day's tail is.
Drawdown resists longest because it is a **path** statistic — it depends on the
order days arrive in, which the CLT says nothing about. If you only ever check
annual terminal returns, you will conclude the normal assumption is harmless.
It isn't; you picked the horizon that hides it.
