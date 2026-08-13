# Monte Carlo Portfolio Risk Engine

A **risk and planning** tool, not a predictor. Given a set of holdings it
reports the *distribution* of outcomes — especially the ugly tail. It says
nothing about what to buy.

The modeling rules that make this trustworthy (no Gaussian-only headline, log
returns throughout, correlation from joint historical sampling, distributions
over point estimates, and an explicit statement of the model's blind spot) live
in [CLAUDE.md](CLAUDE.md). Read that before changing anything under `src/`.

## Layout

```
src/                      The risk engine. Frozen data contract — see CLAUDE.md.
  contract.py             The one shape every module agrees on.
  data.py                 Loads the historical panel into log returns.
  engines/                Return engines: historical, block, gaussian (baseline).
  sim.py                  Weight, compound, produce path matrices.
  metrics.py              Tail percentiles, max drawdown.
  output.py               Fan chart, report rendering, blind-spot disclaimer.
  cli.py                  Entry point (`mc-risk`).

pipelines/                Data acquisition and preprocessing.
  ingest/                 Alpaca download of the survivorship-unbiased panel.
  filters/                Kalman smoothing (kalman.py + apply_kalman.py).

research/                 Exploratory analysis. Not part of the product.
  correlation/            Pearson lead-lag correlation and heatmaps.

data/                     All datasets. Large files are gitignored, not deleted.
  raw/                    Source inputs: S&P components, tickers, price panel.
  correlation/            Sector price panels, correlation pair results, archive.

config/                   portfolio.example.yaml (copy to portfolio.yaml) + creds loader.
docs/                     Onboarding notes and panel diagnostics.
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

# Compare against a universe selected from names alive at the START of the
# window — the honest, survivorship-unbiased view.
python -m src.cli --universe 8
```

## Checks

```bash
pytest -q
ruff check src tests && mypy src
```

## Data

`data/raw/tickers.csv` and `data/raw/sp500_components_20260117.csv` are tracked —
they are small and they are what makes everything else reproducible. The price
panels (`*.parquet`, `data/correlation/`) are gitignored: they are large and
regenerable via `pipelines/ingest/` and `research/correlation/`.
