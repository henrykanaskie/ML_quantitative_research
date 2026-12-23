# src: Monte Carlo portfolio risk engine

Answers one question: **given holdings you already chose, what is the
distribution of outcomes, especially the ugly tail?** It is a risk and
planning tool, not a predictor. It says nothing about what to buy.

```bash
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM
./quant_venv/bin/python -m src.cli --portfolio config/portfolio.example.yaml --fan-chart out/fan.png
```

---

## Reading order

Every module runs standalone and prints a demo of only its own job. This is the
fastest way in: run it, then read the source beside the output.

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
2020-03-16 and you get every holding's actual crash-day move together,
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

The wrong form agrees to ~4 decimals on quiet days (which is why it survives
review) and diverges exactly when moves are large. Measured over this
lookback on the equal-weight 4-stock portfolio: **+654.9% correct vs +540.0%
wrong.** It errs in the reassuring direction (Jensen's inequality), so it
produces a risk report that is comfortably wrong.

**2. Dead holdings.** A delisted name's cells are 0.0-padded to satisfy the
contract's no-NaN rule. Leaving its weight allocated models capital frozen in a
phantom position at exactly 0% forever, which suppresses volatility and
flatters the tail. Instead the panel carries an `alive` mask and the simulator
redistributes that weight to the names trading that day, what an index does on
deletion. Returns *leading into* the delisting are kept.

---

## What the price file gets wrong, and what the loader does about it

The raw parquet is never edited. `load_panel` cleans it on every load:

- **Dead tickers that keep printing.** After a company dies the source often
  repeats its last close with zero volume, sometimes for years. Runs of 10 or
  more such days are dropped, so the name counts as dead, not as flat.
- **Reused tickers.** SHLD was Sears and is now a defence ETF. A dead stretch
  of 10+ trading days starts a new security, and no return ever links the two.
  `--holdings` uses the security trading at `--as-of`, because that is what you
  own. `--universe` uses the one trading at `--start`. The report prints which
  dates were used. A relisting after a long halt (SMCI) is split the same way,
  since prices alone cannot tell the two cases apart.
- **Renames.** FB and META are one history stored twice. The 25 pairs in
  `RENAMES` are only those the file itself proves: identical returns, and
  identical volume in all but one, up to the change. Other renames still look
  like delistings.

**The loss after the last trade is an assumption.** The file ends SIVB at
$106.04, the day before it was seized, and never shows what holders got back.
Nor does it say why any series ended, so the loader guesses from the last close
against its own 1-year high:

| last close vs 1-year high | read as | next-day return |
| --- | --- | --- |
| 25% or less | failed | **-99%, assumed** |
| 90% or more | probable buyout | none, weight moves at the last price |
| in between | unclear | none, weight moves at the last price |

Change it with `--failed-delisting-return` (`0` turns it off). The report names
every holding it touched. The guess can be wrong: among the 2016 index members
it flags CHK, DO, ENDP, ESV, FTR and MNK, and ESV was a rename (to VAL) that the
file cannot prove.

---

## Things to actually try

**Time-travel.** `--as-of` is a hard wall enforced in the polars query, so data
past it is never read.

```bash
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM --as-of 2020-03-01
```

1,045 days of history and the COVID crash is invisible. Compare its tail to the
full-window run: that gap is what "a bootstrap cannot invent a crisis it never
saw" means in numbers.

**Reintroduce survivorship bias, then remove it.**

```bash
./quant_venv/bin/python -m src.cli --universe 30              # index members at window START
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,NVDA,GOOGL   # known winners
```

The `--universe` run picks from the S&P 500 member list in force at the start
date and lets some die (with the default seed: DNB, Linear Technology, Patterson,
Spectra Energy). The hand-picked run selects on knowing they survived to 2026,
knowledge nobody had. 14 of the 504 members in January 2016 cannot be picked,
because the member list or the price file carries them under a later ticker.

**Watch a delisting flow through.**

```bash
./quant_venv/bin/python -m src.cli --holdings AABA,AAPL,MSFT
```

AABA (Altaba) dissolved in 2019. `DATA QUALITY` reports it, and 25.7% of panel
cells are padding.

---

## Reading the report

Ordered **tail first, mean last** on purpose, whatever comes first is what gets
remembered.

- **VaR 95%**: the loss exceeded 1 year in 20. Says nothing about how far past
  it you go. Never quote alone.
- **CVaR 95%**: the *average* loss once inside that worst 5%. Coherent
  (sub-additive, which VaR is not) and responsive to tail shape. Lead with it.
- **Max drawdown**: the worst loss along the way. Investors rarely fail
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
| 5a | `engines/block.py`: volatility clustering | done |
| 5b | `engines/gaussian.py`: labeled baseline | done |
| 5c | `@stats-validator` verification pass | **pending** |
| 5d | `@finance-reviewer` domain audit | **pending** |

105 tests pass, 5 skip (row-resampling checks correctly skipped for the
parametric engine). The two audit agents are installed in `.claude/agents/` and
have not yet run, everything above was written by one author, so an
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
represent regime change: mean pairwise correlation across AAPL/MSFT/JPM/XOM:

| regime | correlation |
| --- | --- |
| Gaussian assumes (always) | 0.430 |
| calmest 50% of days | 0.137 |
| top 5% most volatile | 0.698 |
| COVID crash, Feb–Apr 2020 | 0.800 |
| 2022 bear market | 0.425 |

Note the last row. "Correlations go to 1 in a crash" is true of March 2020 and
**false** of 2022, a slow grinding bear market does not spike correlation, a
sharp liquidity crisis does. The blanket version of that claim is folklore.

**The horizon decides how much the Gaussian hides.** Block engine vs baseline
(above 1.00x means the Gaussian understates the risk):

| | 21 days | 252 days |
| --- | --- | --- |
| CVaR 99% | 1.57x | 1.09x |
| 1st-percentile drawdown | 1.41x | 1.19x |
| worst drawdown | 1.86x | 1.25x |

```bash
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM --engine block --baseline --horizon 21
./quant_venv/bin/python -m src.cli --holdings AAPL,MSFT,JPM,XOM --engine block --baseline --horizon 252
```

Those are 10,000 paths at the default seed. Over three other runs of 20,000
paths the 252-day CVaR ratio was 0.98x to 1.05x, so treat it as no clear gap.
The drawdown gap is stable (1st percentile 1.17x to 1.20x, worst path 1.15x to
1.20x).

The central limit theorem pulls *compounded* returns back toward normal, so at
one year the terminal tail looks nearly Gaussian no matter how fat each day's
tail is. Drawdown does not: it is a **path** statistic, it depends on the order
days arrive in, and the block engine keeps bad days together. At one year the
normal still understates a bad drawdown by about a fifth. If you only ever check
annual terminal returns, you will conclude the normal assumption is harmless.
It isn't; you picked the statistic that hides it.

The gap needs the block engine. The default iid engine shuffles days
independently, and its one-year drawdowns come out about the same as the
Gaussian's (0.98x to 1.05x).
