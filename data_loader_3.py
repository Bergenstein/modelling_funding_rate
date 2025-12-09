
"""
Data Loader Module
==================
Loads the data from local storage, calculates additional and optinal features such as spread time series and the relative spread. Does some summary stats Store data locally. 
"""

# Config files to import tensorflow
import tf_config

# import rest of files 
import pandas as pd
import numpy as np
from pathlib import Path
import glob, sys
from typing import Optional, Union


class DataLoader:
    """Load and process Bybit perpetual futures ticker data.
       also creates derived vars for T1 task
    """
    
    def __init__(self, data_root: str = '../DATA'):
        """
        Initialize DataLoader.
        
        Args
            data_root: the actual path to the data dir that contained the data
        """
        self.data_root = Path(data_root)
        self.available_tickers = self._find_tickers()
        
    def _find_tickers(self) -> list:
        """Find all available ticker directories."""
        if not self.data_root.exists(): return [] #if it doesnt exist return empty 
        # check all sub folders inside the data folder 
        return [d.name for d in self.data_root.iterdir() if d.is_dir()]
    
    def load_ticker(self, ticker: str, resample: Optional[str] = None) -> pd.DataFrame:
        """
        Load all CSV files for a ticker with derived variables for task T1.
        
        Args:
            ticker: Ticker name (one of the tickers such as 'TRUMP', 'AAVE')
            resample: Optional it can optionally resample freq ('1min', '5min', '1H')
            
        Returns:
            pandas df with all the origianl data processes, retrieved + derived features
        """
        ticker_path = self.data_root / ticker # the actial path to the ticker dir
        
        if not ticker_path.exists():
            raise ValueError(f"Ticker directory cannot be found: {ticker_path}")
        
        # Find all CSV files even if compressed 
        files = sorted(
            list(ticker_path.glob('*.csv.gz')) + 
            list(ticker_path.glob('*.csv')) #find all CSV files 
        )
        
        if not files: raise ValueError(f"No CSV files found in {ticker_path}")
        
        print(f"Loading and processing {ticker}: {len(files)} files...!!")
        
        # load and store all files
        dfs = [] #empty array to store data 
        for f in files:
            compression = 'gzip' if f.suffix == '.gz' else None
            #read the CSV and append to the array 
            df = pd.read_csv(f, compression=compression)
            dfs.append(df)
        
        # Combine the data_frames from the sub-dirs and craete a unified df
        df = pd.concat(dfs, ignore_index=True)
        
        # Keep original timestamp in ms to be able to reference later
        df['timestamp_us'] = df['timestamp']
        
        # this is parsing the timestamps (microseconds => datetime)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='us')
        
        # creating && adding 'datetime' feature for (human-readable) requireents!
        df['datetime'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
        
        # defensive programming. Only store if exists 
        if 'funding_timestamp' in df.columns:
            df['funding_timestamp'] = pd.to_datetime(df['funding_timestamp'], unit='us')
        if 'local_timestamp' in df.columns:
            df['local_timestamp'] = pd.to_datetime(df['local_timestamp'], unit='us')
        
        # Now sorting the timestamps by val 
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # --alculating derived variable  ---
        
        df['spread'] = df['last_price'] - df['index_price']
        
        # 2. Optional Relative Spread using formula: (Last - Index) / Index
        df['rel_spread'] = df['spread'] / df['index_price']
        #helper feature to be able to visaualise 
        df['spread_bps'] = df['rel_spread'] * 10000 
        
        # 3. Funding Context (T2 Requirement)
        # Forward fill so that we have got the rate funding rate + timestamp for every tick
        df['open_interest'] = df['open_interest'].ffill()
        df['funding_rate'] = df['funding_rate'].ffill()
        df['funding_timestamp'] = df['funding_timestamp'].ffill()

        # 4. Time to Next Funding. A reuuirement of T1 analysis 
        if 'funding_timestamp' in df.columns:
            # hours remaining till the funding payment
            df['time_to_funding'] = (df['funding_timestamp'] -df['timestamp']).dt.total_seconds() / 3600.0
            # if values are negative we clip them (time cannot be negative)
            df['time_to_funding'] = df['time_to_funding'].clip(lower=0)
        
        # if resamping is requested => resample and add vol
        if resample:
            df = self._resample(df, resample)
        
        return df
    
    def _resample(self, df: pd.DataFrame, freq: str) -> pd.DataFrame:
        """
        `meth` that resample data to specified frequency and add volatility.
        """
        df_indexed = df.set_index('timestamp')

        # a hashmap that store key-val params for resampling 
        agg_dict = {
            'last_price': 'last',
            'index_price': 'last',
            'mark_price': 'last',
            'open_interest': 'last',
            'funding_rate': 'last',
            'spread': 'last',
            'rel_spread': 'last',
            'spread_bps': 'last',
            'funding_timestamp': 'last',
            'timestamp_us': 'last',
        }
        agg_dict = {k: v for k, v in agg_dict.items() if k in df_indexed.columns}

        df_resampled = df_indexed.resample(freq, label='right', closed='right').agg(agg_dict)

        # compute log returns on resampled 'last_price' if it is in the dataframe
        if 'last_price' in df_resampled.columns:
            df_resampled['log_ret'] = np.log(df_resampled['last_price'] / df_resampled['last_price'].shift(1))

        # Rolling vol: with option to choose rolling window
        # computing a fewwindows but keep initial NaNs and wont drop them immed
        df_resampled['vol_20'] = df_resampled['log_ret'].rolling(window=20, min_periods=5).std()
        df_resampled['vol_60'] = df_resampled['log_ret'].rolling(window=60, min_periods=10).std()

        # forward-fill funding related metadata so each bar knows which funding payment it belongs to
        if 'funding_timestamp' in df_resampled.columns:
            df_resampled['funding_timestamp'] = df_resampled['funding_timestamp'].ffill()

        # Reset index in a bid to have timestamp column back
        df_resampled = df_resampled.reset_index()
        return df_resampled

    
    def save_to_csv(self, df: pd.DataFrame, output_path: str) -> str:
        """
        Save DataFrame to CSV into the output path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_path, index=False)
        
        size_mb = output_path.stat().st_size / (1024 * 1024) # sizme in MBs
        
        return str(output_path)
    
    def load_and_save(self, ticker: str, resample: Optional[str] = None, 
                      output_dir: str = 'output') -> pd.DataFrame:
        """
        Loads ticker data and save to CSV and returns the df:
        """
        df = self.load_ticker(ticker, resample)
        
        # Generating output filename
        suffix = f"_{resample}" if resample else "_raw"
        output_path = Path(output_dir) / f"{ticker}{suffix}.csv"
        # saving the file to csv locally 
        self.save_to_csv(df, output_path)
        
        return df
    
    def get_summary(self, df: pd.DataFrame) -> dict:
        """computes some summary stats for the df."""
        summary = {
            'rows': len(df),
            'columns': list(df.columns),
            'date_range': (
                df['timestamp'].min().isoformat() if 'timestamp' in df.columns else None,
                df['timestamp'].max().isoformat() if 'timestamp' in df.columns else None
            ),
            'missing_values': df.isnull().sum().to_dict(), #missing values per column
            'numeric_stats': df.describe().to_dict(), #basic stats 
        }
        return summary
    
    def print_summary(self, df: pd.DataFrame)-> None:
        """Print the summary in a formatted summary."""
        print("\n" + "=" * 60)
        print("SUMMARY of Data")
        print("=" * 60)
        
        print(f"\nShape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        
        if 'timestamp' in df.columns:
            print(f"\nDate Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        print("\nMissing Values:")
        missing = df.isnull().sum() #calculating missing values 
        for col in df.columns:
            if missing[col] > 0:
                pct = missing[col] / len(df) * 100
                print(f"  {col}: {missing[col]:,} ({pct:.2f}%)")
        
        print("\nNumeric Summary:")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        # Print specific features revelant to task 1 
        priority_cols = ['spread', 'rel_spread', 'time_to_funding', 'volatility']
        numeric_cols = [c for c in priority_cols if c in numeric_cols] + \
                       [c for c in numeric_cols if c not in priority_cols]
                       
        for col in numeric_cols[:8]:  # Print first 8 columns that are of relevance here
            print(f"\n  {col}:")
            print(f"    mean: {df[col].mean():.6f}")
            print(f"    std:  {df[col].std():.6f}")
            print(f"    min:  {df[col].min():.6f}")
            print(f"    max:  {df[col].max():.6f}")


def main():
    """Main morphism to show data loading with TRUMP coin as the default coin."""
    
    # Parsing the argument with TRUMP as the defalt coin
    ticker = sys.argv[1] if len(sys.argv) > 1 else 'TRUMP'
    resample = sys.argv[2] if len(sys.argv) > 2 else None
    
    # init the data loader obj
    loader = DataLoader(data_root='../DATA')
    
    print(f"\nthe Available tickers are: {loader.available_tickers}")
    
    # Load and save data
    df = loader.load_and_save(ticker, resample=resample, output_dir='res')
    
    # Print summary
    loader.print_summary(df)
    
    print("\nData loaded and saved successfully!")
    
    return df


if __name__ == "__main__":
    main()