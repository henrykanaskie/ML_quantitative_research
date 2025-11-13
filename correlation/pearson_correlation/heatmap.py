from time import sleep
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
import io
import requests

cmap = sns.cm.rocket_r
def get_tickers(sector):

  filepath = "../data/tickers.csv"
  # Get the directory part of the filepath
  directory = os.path.dirname(filepath)
  # stock must have at least 1 year of data to have a meaningful correlation
  
  # --- FIX 1: Check if the file exists ---
  if os.path.exists(filepath):
      print(f'File already exists, reading from {filepath}\n')
      
      try:
          list_of_tickers = pd.read_csv(filepath)
          tickers = list_of_tickers[list_of_tickers['GICS Sector'] == sector]['Symbol'].tolist()

          cleaned_tickers = [ticker.replace('.', '-') for ticker in tickers]

          return cleaned_tickers

      except Exception as e:
          print(f"Error reading ticker CSV file: {e}")
          return None
      
  
  # --- If file does NOT exist ---
  else:
      print(f'File does not exist, downloading data from wikipedia\n')
      
      # --- FIX 3: Automatically create the directory ---
      if not os.path.exists(directory):
          os.makedirs(directory)
          print(f"Created directory: {directory}")

      try:
          # First, download the data
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

        headers = {
              'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/104.0.0.0 Safari/537.36'
          }
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()  # Check if the request was successful

            tables = pd.read_html(io.StringIO(response.text))
            
            tables[1].to_csv(filepath)

            print(f"Tickers downloaded and saved to {filepath}\n")
            
            list_of_tickers = tables[1]
            
            list_of_tickers.to_csv('../data/tickers.csv', index=False)
            print(list_of_tickers)
            tickers = list_of_tickers[list_of_tickers['GICS Sector'] == sector]['Symbol'].tolist()

            cleaned_tickers = [ticker.replace('.', '-') for ticker in tickers]
            return cleaned_tickers


        except requests.exceptions.HTTPError as err:
            print(f"HTTP error fetching tickers: {err}")
            return None
        except Exception as err:
            print(f"Error fetching tickers: {err}")
            return None

      except Exception as e:
          print(f"Data failed to download: {e}\n")
          return None
  

def download_data(tickers, sector):
    filepath = f"../data/{sector}_data.csv"
    
    # Get the directory part of the filepath
    directory = os.path.dirname(filepath)
    min_data_points = 252 
    # --- FIX 1: Check if the file exists ---
    if os.path.exists(filepath):
        print(f'File already exists, reading from {filepath}\n')
        
        # --- FIX 2: Load CSV correctly! ---
        # You MUST tell pandas to use the first column as the index
        # and to parse the dates.
        try:
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
            cleaned_data = data.dropna(axis='columns', thresh=min_data_points)

            return cleaned_data
        except Exception as e:
            print(f"Error reading CSV file: {e}")
            return None
        
    
    # --- If file does NOT exist ---
    else:
        print(f'File does not exist, downloading data from yfinance...\n')
        
        # --- FIX 3: Automatically create the directory ---
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")

        try:
            # First, download the data
            data = yf.download(tickers, start="2015-01-01", end="2025-11-01")
            
            if data.empty:
                print("No data downloaded.")
                return None
            cleaned_data = data.dropna(axis='columns', thresh=min_data_points)
            # Get the 'Adj Close'
            close = cleaned_data['Close']
            
            # Now, save it
            close.to_csv(filepath)
            print(f"Data downloaded and saved to {filepath}\n")
            
            # --- FIX 4: Return the data you just downloaded ---
            return close
            
        except Exception as e:
            print(f"Data failed to download: {e}\n")
            return None

def get_correlation_data(price_data, sector, threshold=0.80):
    return_data = price_data.pct_change()
    correlation_data = return_data.corr()
    # stack into 1d matrix of pairs with correlation score
    stacked_corr = correlation_data.stack()
    # correlations == 1 are the same stock, so ignore those
    correlated_stocks = stacked_corr[(stacked_corr > threshold) & (stacked_corr < 1.0)]

    # 1. Explicitly rename the two index levels *before* resetting.
    correlated_stocks.index.names = ['Stock 1', 'Stock 2']
    
    # 2. Reset the index. This will now use your new names.
    #    We also add name='Correlation' to name the values column.
    corr_df = correlated_stocks.reset_index(name='Correlation')

    corr_df['sorted_pair'] = corr_df.apply(
        lambda row: tuple(sorted((row['Stock 1'], row['Stock 2']))),
        axis=1
    )

    final_list = corr_df.drop_duplicates(subset=['sorted_pair'])

    final_list = final_list.drop('sorted_pair', axis=1).sort_values(by='Correlation', ascending=False)
    print("\n--- CORRELATED STOCKS ---")
    result_dir = "../results"
    result_file = f"../results/{sector}_correlated_stocks.csv"
    if not os.path.exists(result_dir):
      os.makedirs(result_dir)
      print(f"Created directory: {result_dir}")
    
    final_list.to_csv(result_file, index=False)
    print(final_list)

    return correlation_data

def plot_heatmap(correlation_data, sector):
    
  # format numbers as strings
  formatted_strings = correlation_data.map(lambda x: f"{x:.2f}")
  # create a mask for values above threshold
  mask = (correlation_data > threshold) & (correlation_data < 1.0)
  # create dataframe
  # where(mask, "")-> keeps the formatted string if mask is True, replaces with "" if False
  annot_df = formatted_strings.where(mask, "")
  sns.heatmap(correlation_data, annot=annot_df, fmt="", cmap=cmap)
  plt.title(f'{sector} Correlation Heatmap', fontsize=20)
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  threshold = 0.80
  sectors = ['Information Technology', 'Health Care', 'Financials', 'Consumer Discretionary', 'Communication Services', 'Industrials', 'Consumer Staples', 'Energy', 'Utilities', 'Real Estate', 'Materials']
  
  for sector in sectors:
    print(f"\n--- Sector: {sector} ---")
    tickers = get_tickers(sector)
    price_data = download_data(tickers, sector)
    correlation_data = get_correlation_data(price_data, sector, threshold)
    plot_heatmap(correlation_data, sector)