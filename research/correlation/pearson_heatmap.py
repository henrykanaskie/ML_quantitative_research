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
RESULTS_DIR = DATA_DIR / "pairs"
TICKERS_CSV = PROJECT_ROOT / "data" / "raw" / "tickers.csv"
THRESHOLD = 0.85
MAX_LAG = 0
SECTORS = [
    'Information Technology', 'Health Care', 'Financials', 
    'Consumer Discretionary', 'Communication Services', 'Industrials', 
    'Consumer Staples', 'Energy', 'Utilities', 'Real Estate', 'Materials'
]

DATA_DIR.mkdir(parents=True, exist_ok=True)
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
    filepath = DATA_DIR / "total_data.csv"
    
    if filepath.exists():
        return pd.read_csv(filepath, index_col=0, parse_dates=True)

    print(f"Downloading {sector}...")
    data = yf.download(tickers, start="2015-01-01", end="2025-11-01", progress=False)
    if data.empty: return None

    prices = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
    prices = prices.dropna(axis=1, thresh=252)
    prices.to_csv(filepath)
    return prices

def get_correlation_data(price_data, sector, threshold=0.85):
    returns = price_data.pct_change().dropna()
    rolling_data = returns.rolling(window=5).mean().dropna()
    
    tickers = rolling_data.columns
    all_findings = []

    for leader in tickers:
        # Check lags from 0 to MAX_LAG
        for lag in range(MAX_LAG + 1):
            shifted_leader = rolling_data[leader].shift(lag)
            corrs = rolling_data.corrwith(shifted_leader)
            
            matches = corrs[(corrs >= threshold) & (corrs < 0.99)]
            
            for laggard, val in matches.items():
                if leader != laggard:
                    all_findings.append({
                        'Leader': leader, 
                        'Laggard': laggard, 
                        'Correlation': val, 
                        'Lag_Days': lag
                    })

    if not all_findings:
        return pd.DataFrame()

    df = pd.DataFrame(all_findings)

    # --- REMOVE DOUBLES LOGIC ---
    # 1. Create a sorted tuple of the two stocks so (A, B) and (B, A) look the same
    df['pair_key'] = df.apply(lambda row: tuple(sorted([row['Leader'], row['Laggard']])), axis=1)
    
    # 2. Sort by correlation so the strongest relationship is at the top
    df = df.sort_values(by='Correlation', ascending=False)
    
    # 3. Drop duplicates based on the pair_key, keeping the highest correlation
    df = df.drop_duplicates(subset=['pair_key'])
    
    # Clean up and save
    df = df.drop(columns=['pair_key'])
    df.to_csv(RESULTS_DIR / f"{sector.replace(' ', '_')}_unique_pairs.csv", index=False)
    return df

def plot_peak_lag_heatmap(results_df, sector):
    if results_df.empty: return
    
    # Pivot for the heatmap
    top_results = results_df.head(30)
    pivot = top_results.pivot(index='Laggard', columns='Leader', values='Correlation')
    
    plt.figure(figsize=(12, 10))
    # Using a mask to show only the upper triangle if you prefer that look
    sns.heatmap(pivot, annot=True, cmap="rocket_r", fmt=".2f")
    plt.title(f'{sector}: Strongest Unique Lead-Lag Correlations', fontsize=16)
    plt.tight_layout()
    # plt.show()

if __name__ == "__main__":
    for sector in SECTORS:
        print(f"\nProcessing: {sector}")
        tickers = get_tickers(sector)
        price_data = download_data(tickers, sector)
        # if price_data is not None:
        #     results = get_correlation_data(price_data, sector, THRESHOLD)
        #     plot_peak_lag_heatmap(results, sector)