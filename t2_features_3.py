"""
T2 Feature Engineering: Funding-Event Snapshots
===============================================

For each funding payment (unique funding_timestamp) 

- Features computed using data with timestamp < funding_timestamp
- Label = funding_rate at that funding_timestamp.

"""

import tf_config  # noqa: F401

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from data_loader_3 import DataLoader


class FundingFeatureEngineerT2:
    """
    Build one feature row per funding event for a given ticker.
    """

    def __init__(
        self,
        data_root: str = "../DATA",
        resample: str = "1min",
        window_long: int = 60,
        safety_seconds: float = 60.0,
        min_history_bars: int = 20,
        out_dir: str = "features_t2",
    ):
        """
        Args:
            data_root: where the raw Bybit ticker folders is at
            resample: bar size passed to DataLoader (e.g. "1min")
            window_long: rolling window length for longer-horizon stats
            safety_seconds: require snapshot strictly before funding_timestamp
            min_history_bars: minimum bars before snapshot to compute rolling features
            out_dir: where to save per-ticker features CSVs
        """
        self.data_root = data_root
        self.resample = resample
        self.window_long = window_long
        self.safety_seconds = safety_seconds
        self.min_history_bars = min_history_bars
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _snapshot_rows_for_ticker(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Core logic: turn a resampled df into one row per funding_timestamp.
        """
        data = df.copy().sort_values("timestamp").reset_index(drop=True)

        required_cols = ["timestamp", "funding_timestamp", "funding_rate"]
        for c in required_cols:
            if c not in data.columns:
                raise ValueError(f"Required column missing for T2: {c}")

        # if needed and nor present aleady calc spread, rel_spread, log_ret, vol
        if "spread" not in data.columns:
            if "last_price" in data.columns and "index_price" in data.columns:
                data["spread"] = data["last_price"] - data["index_price"]
            else:
                raise ValueError("Need 'spread' OR ('last_price','index_price') in df.")
        if "rel_spread" not in data.columns:
            data["rel_spread"] = data["spread"] / data["index_price"]

        if "log_ret" not in data.columns and "last_price" in data.columns:
            data["log_ret"] = np.log(data["last_price"] / data["last_price"].shift(1))

        if "vol_20" not in data.columns:
            data["vol_20"] = data["log_ret"].rolling(window=20, min_periods=5).std()
        if "vol_60" not in data.columns:
            data["vol_60"] = data["log_ret"].rolling(window=60, min_periods=10).std()

        if "open_interest" in data.columns and "oi_change" not in data.columns:
            data["oi_change"] = data["open_interest"].pct_change(fill_method=None)

        rows = []

        # unique funding events, sorted
        funding_events = (
            data["funding_timestamp"]
            .dropna()
            .sort_values()
            .unique()
        )

        for f_ts in funding_events:
            f_ts = pd.to_datetime(f_ts)

            # choose latest bar strictly before funding_timestamp 
            cutoff = f_ts - pd.Timedelta(seconds=self.safety_seconds)
            as_of_mask = data["timestamp"] < cutoff
            if not as_of_mask.any():
                continue

            last_idx = as_of_mask[as_of_mask].index[-1]
            as_of_row = data.loc[last_idx]

            # history window in index space (simple, time-ordered)
            history_start_idx = max(0, last_idx - self.window_long * 2)
            history = data.iloc[history_start_idx:last_idx + 1]

            if len(history) < self.min_history_bars:
                # not enough history to compute stable rolling stats so we continye 
                continue

            snap = {}
            snap["funding_timestamp"] = f_ts
            snap["as_of_timestamp"] = as_of_row["timestamp"]

            # LABEL: funding_rate at this funding event (no future info) to prevent leakage
            label_rows = data[data["funding_timestamp"] == f_ts]["funding_rate"].dropna()
            if label_rows.empty:
                continue
            snap["label_funding_rate"] = label_rows.iloc[-1]

            # snapshot of features ()
            snap["spread_last"] = as_of_row["spread"]
            snap["rel_spread_last"] = as_of_row.get("rel_spread", np.nan)
            snap["open_interest_last"] = as_of_row.get("open_interest", np.nan)
            snap["oi_change_last"] = as_of_row.get("oi_change", np.nan)
            snap["time_to_funding_hr"] = (
                (f_ts - as_of_row["timestamp"]).total_seconds() / 3600.0
            )

            # long-window spread stats
            snap["spread_mean_long"] = (
                history["spread"]
                .rolling(window=self.window_long, min_periods=5)
                .mean()
                .iloc[-1]
            )
            snap["spread_std_long"] = (
                history["spread"]
                .rolling(window=self.window_long, min_periods=5)
                .std()
                .iloc[-1]
            )
            snap["spread_zscore"] = (
                (snap["spread_last"] - snap["spread_mean_long"])
                / (snap["spread_std_long"] + 1e-9)
            )

            # volatility features
            snap["vol_20_last"] = history["vol_20"].iloc[-1] if "vol_20" in history.columns else np.nan
            snap["vol_60_last"] = history["vol_60"].iloc[-1] if "vol_60" in history.columns else np.nan

            # lags of spread at bar level (recent microstructure shape)
            n_lags = 6
            spread_hist = history["spread"].iloc[-n_lags:].tolist()
            spread_hist = ([np.nan] * (n_lags - len(spread_hist))) + spread_hist
            for i, v in enumerate(spread_hist, start=1):
                snap[f"spread_lag_{i}"] = v

            # short-term OI move (e.g., approx 5–6 bars ago if 1min)
            if "open_interest" in history.columns and len(history) >= 6:
                oi_then = history["open_interest"].iloc[-6]
                oi_now = as_of_row["open_interest"]
                snap["oi_pct_5m"] = (oi_now - oi_then) / (oi_then + 1e-9)
            else:
                snap["oi_pct_5m"] = np.nan

            # predicted_funding_rate from exchange (explicitly allowed by PDF)
            snap["predicted_funding_rate"] = as_of_row.get("predicted_funding_rate", np.nan)
            snap["predicted_funding_missing"] = int(pd.isna(snap["predicted_funding_rate"]))

            rows.append(snap)

        features_df = pd.DataFrame(rows)
        features_df = features_df.sort_values("funding_timestamp").reset_index(drop=True)

        # Add lags of *previous funding* (this is past, so no leakage)
        features_df["prev_funding_rate"] = features_df["label_funding_rate"].shift(1)
        features_df["prev2_funding_rate"] = features_df["label_funding_rate"].shift(2)
        features_df["prev3_funding_rate"] = features_df["label_funding_rate"].shift(3)
        
        # REGIME DETECTION: we ae answerinf the question Is funding rate stuck at cap?
        # Count how many of last N funding rates were at cap (0.00005)
        CAP_VALUE = 0.00005
        features_df["prev_is_capped"] = (features_df["prev_funding_rate"] == CAP_VALUE).astype(int)
        features_df["prev2_is_capped"] = (features_df["prev2_funding_rate"] == CAP_VALUE).astype(int)
        features_df["prev3_is_capped"] = (features_df["prev3_funding_rate"] == CAP_VALUE).astype(int)
        
        # Rolling count of capped events (last 6 funding times = ~24 hours)
        for i in range(1, 7):
            col = f"prev{i}_funding_rate"
            if col not in features_df.columns:
                features_df[col] = features_df["label_funding_rate"].shift(i)
        
        # Count how many of last 6 were capped
        capped_cols = []
        for i in range(1, 7):
            col = f"prev{i}_is_capped"
            features_df[col] = (features_df[f"prev{i}_funding_rate"] == CAP_VALUE).astype(int)
            capped_cols.append(col)
        
        features_df["capped_count_6"] = features_df[capped_cols].sum(axis=1)
        features_df["regime_capped"] = (features_df["capped_count_6"] >= 4).astype(int)  # 4+ of last 6
        
        # Funding rate momentum (is it trending negative?)
        features_df["funding_delta"] = features_df["prev_funding_rate"] - features_df["prev2_funding_rate"]
        features_df["funding_ma3"] = (features_df["prev_funding_rate"] + 
                                       features_df["prev2_funding_rate"] + 
                                       features_df["prev3_funding_rate"]) / 3.0

        # We keep NaNs for prev_funding_rate in early rows; model-prep will decide what to drop
        return features_df

    def build_for_ticker(self, ticker: str, save: bool = True) -> pd.DataFrame:
        """
        Full pipeline for a single ticker:
            DataLoader -> resampled df -> funding snapshots -> CSV
        """
        loader = DataLoader(data_root=self.data_root)
        df = loader.load_ticker(ticker, resample=self.resample)

        features_df = self._snapshot_rows_for_ticker(df)

        if save:
            out_path = self.out_dir / f"{ticker}_t2_features.csv"
            features_df.to_csv(out_path, index=False)
            print(f"[T2] Saved features for {ticker} -> {out_path} ({len(features_df)} rows)")

        return features_df


def main():
    """
    CLI example:

        python t2_features_3.py TRUMP 1min
    """
    import sys

    ticker = sys.argv[1] if len(sys.argv) > 1 else "TRUMP"
    resample = sys.argv[2] if len(sys.argv) > 2 else "1min"

    engineer = FundingFeatureEngineerT2(
        data_root="../DATA",
        resample=resample,
        out_dir="features_t2",
    )
    engineer.build_for_ticker(ticker, save=True)


if __name__ == "__main__":
    main()
