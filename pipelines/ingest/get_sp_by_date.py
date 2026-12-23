"""Download the price panel that src/data.py reads. Run from the repo root:

    python -m pipelines.ingest.get_sp_by_date

Alpaca re-adjusts old prices for every new split and dividend, so a new download
will not match an earlier one exactly. An existing panel is therefore never overwritten.
"""

import sys
from pathlib import Path

import polars as pl
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from config.creds import KEY, SECRET
from src.data import DEFAULT_PANEL_PATH

# Anchored to the repo root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPONENTS_CSV = PROJECT_ROOT / "data" / "raw" / "sp500_components_20260117.csv"
OUTPUT_PARQUET = DEFAULT_PANEL_PATH

# Pinned so a rebuild covers the same window. Daily bars are stamped in the early
# morning UTC, so midnight on the 24th keeps the 23rd and excludes the 24th.
START = "2016-01-01"
END = "2026-01-24"

if OUTPUT_PARQUET.exists():
    sys.exit(f"{OUTPUT_PARQUET} already exists. Move it away first to download it again.")

client = StockHistoricalDataClient(KEY, SECRET)

df_long = (
  pl.scan_csv(COMPONENTS_CSV)
  .with_columns([
    pl.col("date").str.to_date(),
    pl.col("tickers").str.split(",")
  ])
  .explode("tickers")
  .collect()
)
historical_tickers = df_long["tickers"].unique().to_list()

latest_date = df_long["date"].max()

# 2. Get the tickers active on that latest date (The "Survivors")
current_sp500_tickers = (
    df_long.filter(pl.col("date") == latest_date)
    .select("tickers")
    .unique()
    .to_series()
    .to_list()
)

delisted_tickers = [t for t in historical_tickers if t not in current_sp500_tickers]
all_dfs = []
# chunking list into batches of 50 to avoid URL length & limit issues
batch_size = 50

for i in range(0, len(historical_tickers), batch_size):
    batch = historical_tickers[i:i + batch_size]
    print(f"Downloading batch {i//batch_size + 1}: {batch[0]} to {batch[-1]}...")
    
    request_params = StockBarsRequest(
        symbol_or_symbols=batch,
        timeframe=TimeFrame.Day,
        start=START,
        end=END,
        adjustment='all'
    )
    
    # alpaca-py's get_stock_bars handles pagination automatically if you convert to .df
    batch_bars = client.get_stock_bars(request_params)
    
    if batch_bars.data: # Ensure we actually got data back
        batch_df = pl.from_pandas(batch_bars.df.reset_index())
        all_dfs.append(batch_df)

# Combine all batches into one master unbiased DataFrame
final_df = pl.concat(all_dfs)

# Cast types for Pillar One performance (32-bit floats save RAM)
final_df = final_df.with_columns([
    pl.col("timestamp").dt.date().alias("date"),
    pl.col("symbol").alias("ticker"),
    pl.col("close").cast(pl.Float32)
]).select(["date", "ticker", "open", "high", "low", "close", "volume"])

# Save once to Parquet
OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
final_df.write_parquet(OUTPUT_PARQUET)
print(f"Success! Saved {final_df.select(pl.col('ticker').n_unique()).item()} unique tickers.")

# print(f"Current Members: {len(current_sp500_tickers)}")
# print(f"Historical 'Dead' Members: {delisted_tickers}")