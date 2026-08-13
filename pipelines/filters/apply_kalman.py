from pathlib import Path

import numpy as np
import polars as pl

from pipelines.filters import kalman

# Anchored to the repo root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = PROJECT_ROOT / "data" / "raw" / "sp500_historical_data.parquet"

F = np.array([[1,1], [0,1]])
H = np.array([[1,0]])
Q = np.array([[0.001, 0], [0, 0.001]])
P = np.array([[1,0], [0,1]])
R = np.array([1.0])

data = pl.scan_parquet(PANEL_PATH)

sorted_data = data.sort("date")

groups = sorted_data.group_by('ticker')

filters = {}
filtered = []
for ticker, ticker_df in sorted_data.collect().group_by("ticker"):
  if ticker not in filters:
    first_price = ticker_df['close'][0]
    x = np.array([[first_price], [0]])

    filters[ticker] = kalman.Kalman_Filter(x, P, F, H, Q, R)

  ticker_kf = filters[ticker]
  filtered_stock = []
  for price in ticker_df["close"]:
    ticker_kf.predict()
    ticker_kf.update(price)
    filtered_stock.append(ticker_kf.get_state())
  
  ticker_df = ticker_df.with_columns(
    pl.Series(name="denoised_close", values=filtered_stock)
  )

  filtered.append(ticker_df)
final_df = pl.concat(filtered)
test_check = final_df.filter(pl.col("ticker") == "A").head(20)
print(test_check.select(["date", "close", "denoised_close"]))