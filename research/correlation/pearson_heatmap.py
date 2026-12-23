"""Same-day correlation between stocks in one sector, on 5-day average returns.

    python -m research.correlation.pearson_heatmap

This is not a lead-lag study: both stocks are measured over the same days. The
tickers are today's index members (tickers.csv), so failed and deleted companies
are missing. Exploratory only, not an input to the risk engine.
"""

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import yfinance as yf

# --- Settings ---
# Anchored to the repo root so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "correlation"
SECTOR_DIR = DATA_DIR / "sectors"  # one price file per sector
RESULTS_DIR = DATA_DIR / "pairs"
TICKERS_CSV = PROJECT_ROOT / "data" / "raw" / "tickers.csv"
THRESHOLD = 0.85
MIN_COMMON_DAYS = 252  # fewest shared days for a pair to count
SECTORS = [
    'Information Technology', 'Health Care', 'Financials', 
    'Consumer Discretionary', 'Communication Services', 'Industrials', 
    'Consumer Staples', 'Energy', 'Utilities', 'Real Estate', 'Materials'
]

SECTOR_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def get_tickers(sector):
    filepath = TICKERS_CSV
    if filepath.exists():
        df = pd.read_csv(filepath)
    else:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers)
        df = pd.read_html(io.StringIO(response.text))[0]
        df.to_csv(filepath, index=False)
    
    sector_tickers = df[df['GICS Sector'] == sector]['Symbol'].tolist()
    return [t.replace('.', '-') for t in sector_tickers]

def download_data(tickers, sector):
    filepath = SECTOR_DIR / f"{sector.replace(' ', '_')}.csv"
    
    if filepath.exists():
        return pd.read_csv(filepath, index_col=0, parse_dates=True)

    print(f"Downloading {sector}...")
    data = yf.download(tickers, start="2015-01-01", end="2025-11-01", progress=False)
    if data.empty:
        return None

    prices = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
    prices = prices.dropna(axis=1, thresh=252)
    prices.to_csv(filepath)
    return prices

def get_correlation_data(price_data, threshold=THRESHOLD):
    """Pairs at or above the threshold, strongest first, each pair once.

    Every pair uses the days both stocks have. Dropping any date with one missing
    ticker would let the newest listing cut the history of the whole sector.
    """
    returns = price_data.pct_change(fill_method=None)
    rolling_data = returns.rolling(window=5).mean()
    corrs = rolling_data.corr(min_periods=MIN_COMMON_DAYS)

    tickers = list(corrs.columns)
    pairs = []
    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            val = corrs.loc[a, b]
            # 0.99 and up is two share classes of one company, not a relationship
            if threshold <= val < 0.99:
                pairs.append({'Ticker_A': a, 'Ticker_B': b, 'Correlation': val})

    df = pd.DataFrame(pairs, columns=['Ticker_A', 'Ticker_B', 'Correlation'])
    return df.sort_values(by='Correlation', ascending=False, ignore_index=True)

def save_heatmap(results_df, sector, path):
    if results_df.empty:
        return

    # Pivot for the heatmap
    top_results = results_df.head(30)
    pivot = top_results.pivot(index='Ticker_B', columns='Ticker_A', values='Correlation')

    plt.figure(figsize=(12, 10))
    sns.heatmap(pivot, annot=True, cmap="rocket_r", fmt=".2f")
    plt.title(f'{sector}: Strongest Same-Day Correlations (5-day average returns)', fontsize=16)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

if __name__ == "__main__":
    for sector in SECTORS:
        print(f"\nProcessing: {sector}")
        tickers = get_tickers(sector)
        price_data = download_data(tickers, sector)
        if price_data is None:
            continue
        results = get_correlation_data(price_data)
        name = sector.replace(' ', '_')
        results.to_csv(RESULTS_DIR / f"{name}_same_day_pairs.csv", index=False)
        save_heatmap(results, sector, RESULTS_DIR / f"{name}_same_day_pairs.png")
        print(f"{len(results)} pairs at or above {THRESHOLD}")
