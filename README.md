# Monte Carlo Portfolio Risk Engine

A **risk and planning** tool, not a predictor. Given a set of holdings it
reports the *distribution* of outcomes, especially the ugly tail. It says
nothing about what to buy.

The modeling rules that make this trustworthy are listed in
[src/README.md](src/README.md#the-modeling-rules). Read them before changing
anything under `src/`.

## Layout

```
src/                      The risk engine. Frozen data contract: contract.py.
  contract.py             The one shape every module agrees on.
  data.py                 Loads the historical panel into log returns.
  engines/                Return engines: historical, block, gaussian (baseline).
  sim.py                  Weight, compound, produce path matrices.
  metrics.py              Tail percentiles, max drawdown.
  output.py               Fan chart, report rendering, blind-spot disclaimer.
  cli.py                  Entry point (`mc-risk`).

pipelines/                Data acquisition and preprocessing.
  ingest/                 Alpaca download of the price panel, delisted names included.
  filters/                Kalman filter demo, not used by the risk engine.

research/                 Exploratory analysis. Not part of the product.
  correlation/            Same-day correlation pairs and heatmaps by sector.
  validation/             Walk-forward check of the VaR and drawdown forecasts.

data/                     All datasets. Large files are gitignored, not deleted.
  raw/                    Source inputs: S&P components, tickers, price panel.
  correlation/            Sector price panels, correlation pair results, archive.

config/                   portfolio.example.yaml (copy to portfolio.yaml) + creds loader.
docs/                     Panel diagnostics.
tests/                    pytest suite.
out/                      Generated charts and reports (gitignored).
```

## Setup

```bash
pip install -e . && pip install -r requirements.txt -r requirements-dev.txt
```

Credentials go in a project-root `.env` (gitignored):

```
KEY=your-alpaca-key
SECRET=your-alpaca-secret
```

## Usage

```bash
# Report on the example portfolio, writing a fan chart.
python -m src.cli --portfolio config/portfolio.example.yaml --fan-chart out/fan.png

# Compare against a universe selected from the index members at the START of the
# window, so nothing is picked with hindsight.
python -m src.cli --universe 8

# Check the forecasts against what happened next (several minutes).
python -m research.validation.var_backtest
```

The reports need the price panel, which is not in the repo: see Data below.

## Checks

```bash
pytest -q
ruff check src tests && mypy src
```

## Data

`data/raw/tickers.csv` and `data/raw/sp500_components_20260117.csv` are tracked:
they are small and they are what makes everything else reproducible. The price
panels (`*.parquet`, `data/correlation/`) are gitignored because they are large.
With Alpaca credentials in `.env`, build the main one from the repo root:

```bash
python -m pipelines.ingest.get_sp_by_date   # writes data/raw/sp500_historical_data.parquet
```

It covers 2016-01-04 to 2026-01-23, the window every default uses. Alpaca
re-adjusts old prices after new splits and dividends, so a rebuilt panel gives
close, not identical, numbers. The sector files come from
`python -m research.correlation.pearson_heatmap`.

The price panel has known defects (dead tickers that keep printing, reused
tickers, spin-offs booked as crashes, no final loss for failed companies).
`src/data.py` handles them at load time and never edits the file. Two parts are
assumptions, not data, and you should know about them:

- A failed company returns -99% after its last trade unless you pass
  `--failed-delisting-return`.
- A ticker that comes back after 10 or more dead trading days is treated as a
  different company, even if it is the same one relisting.

Details in [src/README.md](src/README.md).
