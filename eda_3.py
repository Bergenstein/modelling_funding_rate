"""
Exploratory Data Analysis Module
================================
- Loads preprocessed/resampled CSVs from the local directory.
- Produces the following:
    * spread distribution and time-series plots
    * funding rate time-series + summary stats (no assumed cadence)
    * open interest dynamics
    * price comparison plots
    * tests for stationarity and normality 
    * correlation matrix + VIF table (for feature redundancy inspection)
    * just a EDA module and it isnt used later in analysis. A functional file called `t1_model_3.py` does the modelling task.

Dumps output inside of : eda/ dir
"""

# Import TensorFlow config FIRST (your convention)
import tf_config  # noqa: F401

import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: for VIF computation
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from scipy import stats


class EDA:
    """Exploratory Data Analysis for crypto futures data."""

    def __init__(self, output_dir: str = "eda"):
        """
        Args:
            output_dir: Root directory for saving all EDA outputs.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Plotting style
        plt.style.use("seaborn-v0_8-whitegrid")
        sns.set_palette("husl")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _ensure_timestamp(df: pd.DataFrame) -> pd.DataFrame:
        """
        Make sure 'timestamp' is a datetime column. Uses sample data format:
        timestamp is already in iso string and should be parsed.
        """
        if "timestamp" in df.columns and not np.issubdtype(df["timestamp"].dtype, np.datetime64):
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "funding_timestamp" in df.columns and not np.issubdtype(
            df["funding_timestamp"].dtype, np.datetime64
        ):
            df["funding_timestamp"] = pd.to_datetime(df["funding_timestamp"])
        if "local_timestamp" in df.columns and not np.issubdtype(
            df["local_timestamp"].dtype, np.datetime64
        ):
            df["local_timestamp"] = pd.to_datetime(df["local_timestamp"])
        return df

    @staticmethod
    def compute_vif(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """
        Compute VIF (Variance Inflation Factor) for a set of numeric features.

        This is purely diagnostic: we DO NOT drop features here.
        """
        X = df[features].copy()
        X = X.dropna()
        # Only numeric columns
        X = X.select_dtypes(include=[np.number])

        vif_rows = []
        for col in X.columns:
            y = X[col]
            X_others = X.loc[:, X.columns != col]
            if X_others.empty:
                continue
            X_others = sm.add_constant(X_others)
            try:
                model = sm.OLS(y, X_others).fit()
                r2 = model.rsquared
                vif = np.inf if (1.0 - r2) <= 1e-8 else 1.0 / (1.0 - r2)
            except Exception:
                vif = np.nan
            vif_rows.append({"feature": col, "VIF": vif})

        vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
        return vif_df

    @staticmethod
    def test_stationarity(series: pd.Series, name: str = "Series") -> dict:
        """
        Test stationarity using ADF and KPSS tests.
        
        Args:
            series: Time series data
            name: Name of the series for reporting
            
        Returns:
            Dictionary with test results
        """
        # Remove NaN values
        series_clean = series.dropna()
        
        if len(series_clean) < 12:
            return {
                "series": name,
                "error": "Insufficient data for stationarity tests (need >= 12 points)"
            }
        
        results = {"series": name}
        
        # Augmented Dickey-Fuller Test
        # H0: Series has a unit root (non-stationary)
        # If p-value < 0.05, reject H0 -> series is stationary
        try:
            adf_result = adfuller(series_clean, autolag='AIC')
            results["adf_statistic"] = adf_result[0]
            results["adf_pvalue"] = adf_result[1]
            results["adf_lags"] = adf_result[2]
            results["adf_critical_1%"] = adf_result[4]['1%']
            results["adf_critical_5%"] = adf_result[4]['5%']
            results["adf_critical_10%"] = adf_result[4]['10%']
            results["adf_stationary"] = adf_result[1] < 0.05
        except Exception as e:
            results["adf_error"] = str(e)
        
        # KPSS Test (Kwiatkowski-Phillips-Schmidt-Shin)
        # H0: Series is stationary
        # If p-value < 0.05, reject H0 -> series is non-stationary
        try:
            kpss_result = kpss(series_clean, regression='c', nlags='auto')
            results["kpss_statistic"] = kpss_result[0]
            results["kpss_pvalue"] = kpss_result[1]
            results["kpss_lags"] = kpss_result[2]
            results["kpss_critical_1%"] = kpss_result[3]['1%']
            results["kpss_critical_5%"] = kpss_result[3]['5%']
            results["kpss_critical_10%"] = kpss_result[3]['10%']
            results["kpss_stationary"] = kpss_result[1] >= 0.05
        except Exception as e:
            results["kpss_error"] = str(e)
        
        # Combined interpretation
        if "adf_stationary" in results and "kpss_stationary" in results:
            if results["adf_stationary"] and results["kpss_stationary"]:
                results["interpretation"] = "Stationary (both tests agree)"
            elif not results["adf_stationary"] and not results["kpss_stationary"]:
                results["interpretation"] = "Non-stationary (both tests agree)"
            else:
                results["interpretation"] = "Inconclusive (tests disagree - difference stationary)"
        
        return results

    @staticmethod
    def test_normality(series: pd.Series, name: str = "Series") -> dict:
        """
        Test normality using multiple statistical tests.
        
        Args:
            series: Data series
            name: Name of the series for reporting
            
        Returns:
            Dictionary with test results
        """
        # Remove NaN values
        series_clean = series.dropna()
        
        if len(series_clean) < 3:
            return {
                "series": name,
                "error": "Insufficient data for normality tests (need >= 3 points)"
            }
        
        results = {"series": name, "n_samples": len(series_clean)}
        
        # Shapiro-Wilk Test (best for n < 5000)
        # H0: Data is normally distributed
        # If p-value < 0.05, reject H0 -> not normal
        try:
            if len(series_clean) <= 5000:
                shapiro_stat, shapiro_p = stats.shapiro(series_clean)
                results["shapiro_statistic"] = shapiro_stat
                results["shapiro_pvalue"] = shapiro_p
                results["shapiro_normal"] = shapiro_p >= 0.05
        except Exception as e:
            results["shapiro_error"] = str(e)
        
        # Jarque-Bera Test (based on skewness and kurtosis)
        # H0: Data is normally distributed
        # If p-value < 0.05, reject H0 -> not normal
        try:
            jb_stat, jb_p = stats.jarque_bera(series_clean)
            results["jarque_bera_statistic"] = jb_stat
            results["jarque_bera_pvalue"] = jb_p
            results["jarque_bera_normal"] = jb_p >= 0.05
        except Exception as e:
            results["jarque_bera_error"] = str(e)
        
        # Anderson-Darling Test
        # Returns critical values for different significance levels
        try:
            ad_result = stats.anderson(series_clean, dist='norm')
            results["anderson_statistic"] = ad_result.statistic
            results["anderson_critical_15%"] = ad_result.critical_values[0]
            results["anderson_critical_10%"] = ad_result.critical_values[1]
            results["anderson_critical_5%"] = ad_result.critical_values[2]
            results["anderson_critical_2.5%"] = ad_result.critical_values[3]
            results["anderson_critical_1%"] = ad_result.critical_values[4]
            results["anderson_normal_5%"] = ad_result.statistic < ad_result.critical_values[2]
        except Exception as e:
            results["anderson_error"] = str(e)
        
        # D'Agostino's K-squared Test (combines skew and kurtosis)
        # H0: Data is normally distributed
        try:
            if len(series_clean) >= 8:  # Requires at least 8 samples
                k2_stat, k2_p = stats.normaltest(series_clean)
                results["dagostino_statistic"] = k2_stat
                results["dagostino_pvalue"] = k2_p
                results["dagostino_normal"] = k2_p >= 0.05
        except Exception as e:
            results["dagostino_error"] = str(e)
        
        # Descriptive statistics for normality assessment
        results["skewness"] = stats.skew(series_clean)
        results["kurtosis"] = stats.kurtosis(series_clean)
        
        # Combined interpretation
        normal_tests = []
        if "shapiro_normal" in results:
            normal_tests.append(results["shapiro_normal"])
        if "jarque_bera_normal" in results:
            normal_tests.append(results["jarque_bera_normal"])
        if "anderson_normal_5%" in results:
            normal_tests.append(results["anderson_normal_5%"])
        if "dagostino_normal" in results:
            normal_tests.append(results["dagostino_normal"])
        
        if normal_tests:
            normal_count = sum(normal_tests)
            total_tests = len(normal_tests)
            if normal_count == total_tests:
                results["interpretation"] = "Normal (all tests agree)"
            elif normal_count == 0:
                results["interpretation"] = "Not normal (all tests agree)"
            else:
                results["interpretation"] = f"Mixed results ({normal_count}/{total_tests} tests suggest normality)"
        
        return results

    # ------------------------------------------------------------------
    # Core EDA pieces
    # ------------------------------------------------------------------
    def analyze_spread(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Spread distribution + time-series (Task T1 requirement)."""
        print("\n" + "=" * 60)
        print(f"SPREAD ANALYSIS - {ticker}")
        print("=" * 60)

        if "spread" not in df.columns:
            raise ValueError("DataFrame must contain 'spread' column for spread analysis.")
        if "spread_bps" not in df.columns:
            # derive if not present, fully data-driven
            if "index_price" in df.columns and "last_price" in df.columns:
                df["spread"] = df["last_price"] - df["index_price"]
                df["spread_bps"] = (df["spread"] / df["index_price"]) * 10000.0
            else:
                raise ValueError("Need 'spread_bps' or ('index_price','last_price') for spread analysis.")

        stats = pd.DataFrame(
            {
                "spread": df["spread"].describe(),
                "spread_bps": df["spread_bps"].describe(),
            }
        )
        print("\nSpread Statistics:")
        print(stats)

        # Save stats
        stats_path = self.output_dir / f"{ticker}_spread_stats.csv"
        stats.to_csv(stats_path)
        print(f"Saved: {stats_path}")

        # Time-series plots
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # spread in USD
        axes[0].plot(df["timestamp"], df["spread"], alpha=0.6, linewidth=0.7)
        axes[0].axhline(0.0, color="red", linestyle="--", alpha=0.5)
        axes[0].set_ylabel("Spread (USD)")
        axes[0].set_title(f"{ticker} - Spread over time")

        # spread in bps
        axes[1].plot(df["timestamp"], df["spread_bps"], alpha=0.6, linewidth=0.7, color="green")
        axes[1].axhline(0.0, color="red", linestyle="--", alpha=0.5)
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Spread (bps)")
        axes[1].set_title(f"{ticker} - Spread (bps) over time")

        plt.tight_layout()
        ts_path = self.output_dir / f"{ticker}_spread_timeseries.png"
        plt.savefig(ts_path, dpi=150)
        plt.close()
        print(f"Saved: {ts_path}")

        # Distribution plots
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(df["spread_bps"].dropna(), bins=80, alpha=0.7, edgecolor="black")
        axes[0].axvline(0.0, color="red", linestyle="--", alpha=0.5)
        axes[0].axvline(df["spread_bps"].mean(), color="orange", linestyle="-", alpha=0.7, label="mean")
        axes[0].set_title(f"{ticker} - Spread (bps) distribution")
        axes[0].set_xlabel("Spread (bps)")
        axes[0].set_ylabel("Frequency")
        axes[0].legend()

        axes[1].boxplot(df["spread_bps"].dropna(), vert=True)
        axes[1].set_title(f"{ticker} - Spread (bps) boxplot")
        axes[1].set_ylabel("Spread (bps)")

        plt.tight_layout()
        dist_path = self.output_dir / f"{ticker}_spread_distribution.png"
        plt.savefig(dist_path, dpi=150)
        plt.close()
        print(f"Saved: {dist_path}")

        return stats

    def analyze_stationarity(self, df: pd.DataFrame, ticker: str) -> dict:
        """
        Test stationarity of key time series variables.
        
        Tests:
        - ADF (Augmented Dickey-Fuller): H0 = non-stationary
        - KPSS: H0 = stationary
        
        For modeling, we want stationary series (predictable statistical properties).
        """
        print("\n" + "=" * 60)
        print(f"STATIONARITY ANALYSIS - {ticker}")
        print("=" * 60)
        
        # Variables to test
        test_vars = {
            "spread": "Spread (last_price - index_price)",
            "spread_bps": "Spread in basis points",
            "funding_rate": "Funding rate",
            "log_ret": "Log returns",
            "open_interest": "Open interest",
        }
        
        results = {}
        
        for var, description in test_vars.items():
            if var not in df.columns:
                continue
                
            print(f"\n{description} ({var}):")
            print("-" * 60)
            
            result = self.test_stationarity(df[var], name=var)
            results[var] = result
            
            if "error" in result:
                print(f"  Error: {result['error']}")
                continue
            
            # Print ADF results
            if "adf_statistic" in result:
                print(f"  ADF Test:")
                print(f"    Statistic: {result['adf_statistic']:.4f}")
                print(f"    P-value: {result['adf_pvalue']:.4f}")
                print(f"    Lags: {result['adf_lags']}")
                print(f"    Critical values: 1%={result['adf_critical_1%']:.4f}, "
                      f"5%={result['adf_critical_5%']:.4f}, 10%={result['adf_critical_10%']:.4f}")
                print(f"    Stationary (p<0.05): {'✓ YES' if result['adf_stationary'] else '✗ NO'}")
            
            # Print KPSS results
            if "kpss_statistic" in result:
                print(f"  KPSS Test:")
                print(f"    Statistic: {result['kpss_statistic']:.4f}")
                print(f"    P-value: {result['kpss_pvalue']:.4f}")
                print(f"    Lags: {result['kpss_lags']}")
                print(f"    Critical values: 1%={result['kpss_critical_1%']:.4f}, "
                      f"5%={result['kpss_critical_5%']:.4f}, 10%={result['kpss_critical_10%']:.4f}")
                print(f"    Stationary (p>=0.05): {'✓ YES' if result['kpss_stationary'] else '✗ NO'}")
            
            # Print interpretation
            if "interpretation" in result:
                print(f"  Conclusion: {result['interpretation']}")
        
        # Save results
        results_df = pd.DataFrame(results).T
        results_path = self.output_dir / f"{ticker}_stationarity_tests.csv"
        results_df.to_csv(results_path)
        print(f"\nSaved stationarity test results: {results_path}")
        
        return results

    def analyze_normality(self, df: pd.DataFrame, ticker: str) -> dict:
        """
        Test normality of key variables and residuals.
        
        Tests:
        - Shapiro-Wilk: Best for n < 5000
        - Jarque-Bera: Based on skewness and kurtosis
        - Anderson-Darling: General goodness-of-fit
        - D'Agostino's K²: Combines skew and kurtosis
        
        Important for understanding if parametric methods (e.g., OLS assumptions) are appropriate.
        """
        print("\n" + "=" * 60)
        print(f"NORMALITY ANALYSIS - {ticker}")
        print("=" * 60)
        
        # Variables to test
        test_vars = {
            "spread": "Spread (last_price - index_price)",
            "spread_bps": "Spread in basis points",
            "funding_rate": "Funding rate",
            "log_ret": "Log returns",
        }
        
        results = {}
        
        for var, description in test_vars.items():
            if var not in df.columns:
                continue
                
            print(f"\n{description} ({var}):")
            print("-" * 60)
            
            result = self.test_normality(df[var], name=var)
            results[var] = result
            
            if "error" in result:
                print(f"  Error: {result['error']}")
                continue
            
            print(f"  Sample size: {result['n_samples']:,}")
            
            # Descriptive stats
            if "skewness" in result:
                print(f"  Skewness: {result['skewness']:.4f} "
                      f"({'symmetric' if abs(result['skewness']) < 0.5 else 'skewed'})")
            if "kurtosis" in result:
                print(f"  Kurtosis: {result['kurtosis']:.4f} "
                      f"({'normal' if abs(result['kurtosis']) < 3 else 'heavy-tailed'})")
            
            # Print test results
            if "shapiro_pvalue" in result:
                print(f"  Shapiro-Wilk: p={result['shapiro_pvalue']:.4f} "
                      f"({'✓ Normal' if result['shapiro_normal'] else '✗ Not normal'})")
            
            if "jarque_bera_pvalue" in result:
                print(f"  Jarque-Bera: p={result['jarque_bera_pvalue']:.4f} "
                      f"({'✓ Normal' if result['jarque_bera_normal'] else '✗ Not normal'})")
            
            if "anderson_normal_5%" in result:
                print(f"  Anderson-Darling: stat={result['anderson_statistic']:.4f}, "
                      f"crit@5%={result['anderson_critical_5%']:.4f} "
                      f"({'✓ Normal' if result['anderson_normal_5%'] else '✗ Not normal'})")
            
            if "dagostino_pvalue" in result:
                print(f"  D'Agostino K²: p={result['dagostino_pvalue']:.4f} "
                      f"({'✓ Normal' if result['dagostino_normal'] else '✗ Not normal'})")
            
            # Print interpretation
            if "interpretation" in result:
                print(f"  Conclusion: {result['interpretation']}")
        
        # Save results
        results_df = pd.DataFrame(results).T
        results_path = self.output_dir / f"{ticker}_normality_tests.csv"
        results_df.to_csv(results_path)
        print(f"\nSaved normality test results: {results_path}")
        
        # Create Q-Q plots for visual inspection
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        plot_idx = 0
        for var, description in test_vars.items():
            if var not in df.columns or plot_idx >= 4:
                continue
            
            series_clean = df[var].dropna()
            if len(series_clean) < 3:
                continue
            
            stats.probplot(series_clean, dist="norm", plot=axes[plot_idx])
            axes[plot_idx].set_title(f"{description}\nQ-Q Plot")
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Hide unused subplots
        for idx in range(plot_idx, 4):
            axes[idx].axis('off')
        
        plt.tight_layout()
        qq_path = self.output_dir / f"{ticker}_normality_qq_plots.png"
        plt.savefig(qq_path, dpi=150)
        plt.close()
        print(f"Saved Q-Q plots: {qq_path}")
        
        return results

    def analyze_funding(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Funding rate dynamics.
        NO assumptions on payment frequency; we just describe what we see.
        """
        print("\n" + "=" * 60)
        print(f"FUNDING RATE ANALYSIS - {ticker}")
        print("=" * 60)

        if "funding_rate" not in df.columns:
            raise ValueError("DataFrame must contain 'funding_rate' column for funding analysis.")

        stats = df["funding_rate"].describe()
        print("\nFunding Rate Statistics:")
        print(stats)

        # Save stats
        stats_df = pd.DataFrame({"funding_rate": stats})
        stats_path = self.output_dir / f"{ticker}_funding_stats.csv"
        stats_df.to_csv(stats_path)
        print(f"Saved: {stats_path}")

        # Time-series of funding_rate (we keep it in raw units and %)
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df["timestamp"], df["funding_rate"] * 100.0, linewidth=0.7, alpha=0.7)
        ax.axhline(0.0, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Time")
        ax.set_ylabel("Funding rate (%)")
        ax.set_title(f"{ticker} - Funding rate over time")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        ts_path = self.output_dir / f"{ticker}_funding_timeseries.png"
        plt.savefig(ts_path, dpi=150)
        plt.close()
        print(f"Saved: {ts_path}")

        return stats_df

    def analyze_open_interest(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Open interest dynamics (purely descriptive)."""
        print("\n" + "=" * 60)
        print(f"OPEN INTEREST ANALYSIS - {ticker}")
        print("=" * 60)

        if "open_interest" not in df.columns:
            raise ValueError("DataFrame must contain 'open_interest' for OI analysis.")

        stats = df["open_interest"].describe()
        print("\nOpen Interest Statistics:")
        print(stats)

        stats_df = pd.DataFrame({"open_interest": stats})
        stats_path = self.output_dir / f"{ticker}_oi_stats.csv"
        stats_df.to_csv(stats_path)
        print(f"Saved: {stats_path}")

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df["timestamp"], df["open_interest"], alpha=0.7, linewidth=0.7)
        ax.set_xlabel("Time")
        ax.set_ylabel("Open interest (contract units)")
        ax.set_title(f"{ticker} - Open interest over time")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        ts_path = self.output_dir / f"{ticker}_oi_timeseries.png"
        plt.savefig(ts_path, dpi=150)
        plt.close()
        print(f"Saved: {ts_path}")

        return stats_df

    def analyze_prices(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Price dynamics (index / last / mark)."""
        print("\n" + "=" * 60)
        print(f"PRICE ANALYSIS - {ticker}")
        print("=" * 60)

        price_cols = [c for c in ["last_price", "index_price", "mark_price"] if c in df.columns]
        if not price_cols:
            raise ValueError("No price columns found for price analysis.")

        stats = df[price_cols].describe()
        print("\nPrice Statistics:")
        print(stats)

        stats_path = self.output_dir / f"{ticker}_price_stats.csv"
        stats.to_csv(stats_path)
        print(f"Saved: {stats_path}")

        fig, ax = plt.subplots(figsize=(14, 5))
        for col in price_cols:
            ax.plot(df["timestamp"], df[col], alpha=0.7, linewidth=0.6, label=col)
        ax.set_xlabel("Time")
        ax.set_ylabel("Price (USD)")
        ax.set_title(f"{ticker} - Price comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        ts_path = self.output_dir / f"{ticker}_prices_timeseries.png"
        plt.savefig(ts_path, dpi=150)
        plt.close()
        print(f"Saved: {ts_path}")

        return stats

    def correlation_and_vif(self, df: pd.DataFrame, ticker: str) -> dict:
        """
        Correlation matrix + VIF for numeric features relevant to T1/T2.

        This is still EDA: we only REPORT VIF, we do NOT modify the dataset or drop features.
        """
        print("\n" + "=" * 60)
        print(f"CORRELATION + VIF ANALYSIS - {ticker}")
        print("=" * 60)

        # Use only columns that actually exist in df; purely data-driven.
        candidate_cols = [
            "last_price",
            "index_price",
            "mark_price",
            "open_interest",
            "funding_rate",
            "predicted_funding_rate",
            "spread",
            "spread_bps",
            "rel_spread",
            "time_to_funding",
        ]
        num_cols = [c for c in candidate_cols if c in df.columns]

        if not num_cols:
            print("No numeric columns found for correlation/VIF.")
            return {}

        numeric_df = df[num_cols].select_dtypes(include=[np.number]).dropna()
        if numeric_df.empty:
            print("Numeric subset is empty after dropping NaNs; skipping correlation/VIF.")
            return {}

        corr = numeric_df.corr()
        print("\nCorrelation matrix (rounded):")
        print(corr.round(3))

        corr_path = self.output_dir / f"{ticker}_correlations.csv"
        corr.to_csv(corr_path)
        print(f"Saved: {corr_path}")

        # Heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".3f",
            cmap="RdYlBu_r",
            center=0.0,
            square=True,
            ax=ax,
        )
        ax.set_title(f"{ticker} - Correlation heatmap")
        plt.tight_layout()
        heat_path = self.output_dir / f"{ticker}_correlation_heatmap.png"
        plt.savefig(heat_path, dpi=150)
        plt.close()
        print(f"Saved: {heat_path}")

        # VIF
        vif_df = self.compute_vif(numeric_df, numeric_df.columns.tolist())
        print("\nVIF table:")
        print(vif_df)

        vif_path = self.output_dir / f"{ticker}_vif.csv"
        vif_df.to_csv(vif_path, index=False)
        print(f"Saved: {vif_path}")

        return {"corr": corr, "vif": vif_df}

    # ------------------------------------------------------------------
    # Full EDA run
    # ------------------------------------------------------------------
    def run_full_eda(self, df: pd.DataFrame, ticker: str) -> dict:
        """
        Run complete EDA pipeline for one ticker.

        This function does **only** descriptive analysis (Task T1(b) + T2 descriptive context).
        """
        df = self._ensure_timestamp(df)

        print("\n" + "=" * 60)
        print(f"RUNNING FULL EDA FOR {ticker}")
        print("=" * 60)
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Output dir: {self.output_dir}")

        # save raw input for traceability
        full_data_path = self.output_dir / f"{ticker}_full_data.csv"
        df.to_csv(full_data_path, index=False)
        print(f"\nSaved full EDA input: {full_data_path}")

        results = {}
        results["spread"] = self.analyze_spread(df, ticker)
        results["funding"] = self.analyze_funding(df, ticker)
        results["open_interest"] = self.analyze_open_interest(df, ticker)
        results["prices"] = self.analyze_prices(df, ticker)
        results["stationarity"] = self.analyze_stationarity(df, ticker)
        results["normality"] = self.analyze_normality(df, ticker)
        results["corr_vif"] = self.correlation_and_vif(df, ticker)

        print("\n" + "=" * 60)
        print("EDA COMPLETE")
        print("=" * 60)
        print(f"All outputs saved under: {self.output_dir}/")

        return results


# ----------------------------------------------------------------------
# Convenience CLI entry point
# ----------------------------------------------------------------------
def run_eda_all_tickers(resample: str = "1min", output_dir: str = "eda") -> dict:
    """
    Run EDA for all available tickers in ../DATA.
    
    Args:
        resample: Resampling frequency (e.g., "1min", "5min", "1H")
        output_dir: Directory to save EDA outputs
        
    Returns:
        Dictionary with results for each ticker
    """
    from data_loader_3 import DataLoader
    
    loader = DataLoader(data_root="../DATA")
    tickers = loader.available_tickers
    
    print(f"\n{'='*70}")
    print(f"RUNNING EDA FOR ALL TICKERS: {tickers}")
    print(f"{'='*70}\n")
    
    all_results = {}
    eda = EDA(output_dir=output_dir)
    
    for ticker in tickers:
        print(f"\n{'='*70}")
        print(f"Processing: {ticker}")
        print(f"{'='*70}")
        
        try:
            df = loader.load_ticker(ticker, resample=resample)
            results = eda.run_full_eda(df, ticker)
            all_results[ticker] = results
            print(f"✓ {ticker} completed successfully!")
        except Exception as e:
            print(f"✗ {ticker} failed: {e}")
            all_results[ticker] = {"error": str(e)}
    
    print(f"\n{'='*70}")
    print(f"EDA COMPLETE FOR ALL TICKERS")
    print(f"{'='*70}")
    print(f"Results saved in: {output_dir}/")
    
    return all_results


def main():
    """
    CLI:

        # Single ticker
        python eda_3.py TRUMP 1min
        python eda_3.py TRUMP

        # All tickers
        python eda_3.py ALL 1min

    Uses data_loader_3.py to load data directly from ../DATA.
    """
    import sys
    from data_loader_3 import DataLoader

    ticker = sys.argv[1] if len(sys.argv) > 1 else "TRUMP"
    resample = sys.argv[2] if len(sys.argv) > 2 else "1min"

    if ticker.upper() == "ALL":
        print(f"\nRunning EDA for ALL tickers (resample={resample})")
        run_eda_all_tickers(resample=resample, output_dir="eda")
    else:
        print(f"\nRunning EDA for {ticker} (resample={resample})")
        
        # Load data using DataLoader
        loader = DataLoader(data_root="../DATA")
        df = loader.load_ticker(ticker, resample=resample)

        # Run EDA
        eda = EDA(output_dir="eda")
        eda.run_full_eda(df, ticker)

    print("\n✓ EDA completed successfully!")


if __name__ == "__main__":
    main()
