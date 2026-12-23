"""Kalman filter demo: print a filtered close for one ticker. Nothing is saved.

    python -m pipelines.filters.apply_kalman

This is filtering, not smoothing: each value uses prices up to that day only.
Not used by the risk engine.
"""

from pathlib import Path

import numpy as np
import polars as pl

from pipelines.filters import kalman

# Anchored to the repo root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_historical_data.parquet"

# Noise levels for a stock that starts at $100. `filter_closes` scales them to each
# stock's first price, so a $5 and a $500 stock are filtered equally hard.
REFERENCE_PRICE = 100.0
F = np.array([[1,1], [0,1]])
H = np.array([[1,0]])
Q = np.array([[0.001, 0], [0, 0.001]])
P = np.array([[1,0], [0,1]])
R = np.array([1.0])


def filter_closes(closes):
  """Filtered price for each day, from that day's close and earlier ones only."""
  first_price = closes[0]
  scale = (first_price / REFERENCE_PRICE) ** 2 # variances scale with price squared
  x = np.array([[first_price], [0]])
  ticker_kf = kalman.Kalman_Filter(x, P * scale, F, H, Q * scale, R * scale)

  filtered = []
  for price in closes:
    ticker_kf.predict()
    ticker_kf.update(price)
    filtered.append(ticker_kf.get_state())
  return filtered


def main(ticker="A"):
  ticker_df = (
    pl.scan_parquet(PANEL_PATH).filter(pl.col("ticker") == ticker).sort("date").collect()
  )
  ticker_df = ticker_df.with_columns(
    pl.Series(name="denoised_close", values=filter_closes(ticker_df["close"].to_list()))
  )
  print(ticker_df.head(20).select(["date", "close", "denoised_close"]))


if __name__ == "__main__":
  main()
