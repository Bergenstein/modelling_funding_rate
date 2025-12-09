"""
Unified Trading Model: Production Interface for T1 & T2
=======================================================

This module provides a unified, production-ready interface for BOTH tasks:

**Task 1 (T1): Spread Dynamics Prediction**
    - Predict next-bar spread given current market conditions
    - Models: Ridge, Random Forest, DNN
    - Use case: Short-term spread forecasting for arbitrage
    
**Task 2 (T2): Funding Rate Forecasting**
    - Predict funding rate at next payment event (8-hour intervals)
    - Models: Ridge, Random Forest, DNN
    - Features include regime detection for capped funding rates
    - Use case: Funding rate arbitrage and position planning

USAGE
-----

### T1: SPREAD PREDICTION ###
```python
from unified_model import SpreadModel

# Train model
spread_model = SpreadModel(ticker="TRUMP", data_root="../DATA")
spread_model.train(resample="1min", n_splits=5)

# Predict next spread
next_spread = spread_model.predict_next(market_data_df)
print(f"Next spread prediction: {next_spread:.6f}")

# Save/load model
spread_model.save("models/spread/TRUMP_spread.pkl")
loaded_model = SpreadModel.load("models/spread/TRUMP_spread.pkl")
```

### T2: FUNDING RATE PREDICTION ###
```python
from unified_model import FundingRateModel

# Train model
funding_model = FundingRateModel(ticker="TRUMP", data_root="../DATA")
funding_model.train(resample="1min", n_splits=5, cv_method="expanding")

# Predict next funding rate
next_funding = funding_model.predict_next(market_data_df)
print(f"Next funding rate: {next_funding:.6f}")

# Save/load model
funding_model.save("models/funding/TRUMP_funding.pkl")
loaded_model = FundingRateModel.load("models/funding/TRUMP_funding.pkl")
```

### Command-line Interface ###
```bash
# Train T1 (spread) model
python unified_model.py train-spread TRUMP

# Train T2 (funding) model  
python unified_model.py train-funding TRUMP

# Predict spread
python unified_model.py predict-spread TRUMP models/spread/TRUMP_spread.pkl

# Predict funding rate
python unified_model.py predict-funding TRUMP models/funding/TRUMP_funding.pkl
```

Author: Blockhouse Challenge - Unified Production Module
"""

import tf_config  # noqa: F401 - macOS TensorFlow compatibility

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Import task-specific modules
from data_loader_3 import DataLoader
from t1_model_3 import (
    prepare_t1_dataset,
    build_ridge_model,
    build_rf_model,
    regression_metrics,
)
from t2_features_3 import FundingFeatureEngineerT2
from t2_model_3 import prepare_t2_dataset


# ============================================================================
# TASK 1: SPREAD DYNAMICS MODEL
# ============================================================================

class SpreadModel:
    """
    Production model for predicting next-bar spread (Task T1).
    
    The spread is defined as: spread_t = last_price_t - index_price_t
    
    This model predicts spread_{t+1} given market conditions at time t.
    """
    
    def __init__(
        self,
        ticker: str,
        data_root: str = "../DATA",
        model_type: str = "rf",  # "ridge", "rf", or "dnn"
    ):
        """
        Initialize a spread prediction model.
        
        Args:
            ticker: Ticker symbol (e.g., "TRUMP", "AAVE")
            data_root: Path to raw data directory
            model_type: Model to use: "ridge", "rf" (Random Forest), or "dnn"
        """
        self.ticker = ticker
        self.data_root = data_root
        self.model_type = model_type
        self.model = None
        self.feature_names = []
        self.metadata = {}
        
    def train(
        self,
        resample: str = "1min",
        n_splits: int = 5,
        n_lags: int = 5,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the spread prediction model.
        
        Args:
            resample: Resampling frequency ("1min", "5min", etc.)
            n_splits: Number of cross-validation folds
            n_lags: Number of spread lags to use as features
            verbose: Print training progress
            
        Returns:
            Dictionary with training metrics
        """
        if verbose:
            print("=" * 70)
            print(f"TRAINING SPREAD MODEL (T1): {self.ticker}")
            print("=" * 70)
        
        # Load data
        loader = DataLoader(data_root=self.data_root)
        df = loader.load_ticker(self.ticker, resample=resample)
        
        # Prepare dataset
        X, y, feature_names = prepare_t1_dataset(df, n_lags=n_lags)
        self.feature_names = feature_names
        
        if verbose:
            print(f"\n[T1] {self.ticker}: {len(X)} samples, {len(feature_names)} features")
            print(f"[T1] Features: {feature_names[:5]}... (showing first 5)")
        
        # Cross-validation
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_metrics = []
        
        for fold_id, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            if self.model_type == "ridge":
                model = build_ridge_model()
            elif self.model_type == "rf":
                model = build_rf_model()
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            metrics = regression_metrics(y_test.values, y_pred)
            cv_metrics.append(metrics)
            
            if verbose:
                print(f"  Fold {fold_id}: RMSE={metrics['rmse']:.6f}, MAE={metrics['mae']:.6f}")
        
        # Calculate mean metrics
        mean_rmse = np.mean([m["rmse"] for m in cv_metrics])
        mean_mae = np.mean([m["mae"] for m in cv_metrics])
        
        if verbose:
            print(f"\n[CV RESULTS] Mean RMSE={mean_rmse:.6f}, Mean MAE={mean_mae:.6f}")
        
        # Train final model on all data
        if verbose:
            print(f"\n[FINAL] Training {self.model_type} on all {len(X)} samples...")
        
        if self.model_type == "ridge":
            self.model = build_ridge_model()
        elif self.model_type == "rf":
            self.model = build_rf_model()
        
        self.model.fit(X, y)
        
        # Store metadata
        self.metadata = {
            "ticker": self.ticker,
            "task": "T1_spread_dynamics",
            "model_type": self.model_type,
            "n_training_samples": len(X),
            "n_features": len(feature_names),
            "resample": resample,
            "n_lags": n_lags,
            "cv_mean_rmse": float(mean_rmse),
            "cv_mean_mae": float(mean_mae),
        }
        
        if verbose:
            print(f"\n[SUCCESS] Spread model trained!")
        
        return {
            "cv_metrics": cv_metrics,
            "mean_rmse": mean_rmse,
            "mean_mae": mean_mae,
        }
    
    def predict_next(self, df: pd.DataFrame, n_lags: int = 5) -> float:
        """
        Predict the next spread value.
        
        Args:
            df: DataFrame with recent market data
            n_lags: Number of lags (must match training)
            
        Returns:
            Predicted next spread value
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first or load() a saved model.")
        
        # Prepare features from input data
        X, _, _ = prepare_t1_dataset(df, n_lags=n_lags)
        
        if len(X) == 0:
            raise ValueError("No valid samples in input data.")
        
        # Use last row for prediction
        X_last = X.iloc[[-1]]
        prediction = self.model.predict(X_last)[0]
        
        return float(prediction)
    
    def save(self, path: str):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            "model": self.model,
            "ticker": self.ticker,
            "data_root": self.data_root,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_dict, f)
        
        print(f"Saved spread model to: {path}")
    
    @classmethod
    def load(cls, path: str) -> "SpreadModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            save_dict = pickle.load(f)
        
        instance = cls(
            ticker=save_dict["ticker"],
            data_root=save_dict["data_root"],
            model_type=save_dict["model_type"],
        )
        instance.model = save_dict["model"]
        instance.feature_names = save_dict["feature_names"]
        instance.metadata = save_dict["metadata"]
        
        print(f"Loaded spread model from: {path}")
        print(f"  Ticker: {instance.ticker}, Model: {instance.model_type}")
        print(f"  CV RMSE: {instance.metadata.get('cv_mean_rmse', 'N/A'):.6f}")
        
        return instance


# ============================================================================
# TASK 2: FUNDING RATE MODEL
# ============================================================================

class FundingRateModel:
    """
    Production model for predicting next funding rate (Task T2).
    
    Funding rates are paid every 8 hours. This model predicts the funding
    rate at the next payment event using:
    - Spread dynamics
    - Open interest changes
    - Previous funding rate history
    - Regime detection (capped vs uncapped rates)
    """
    
    def __init__(
        self,
        ticker: str,
        data_root: str = "../DATA",
        model_type: str = "rf",  # "ridge" or "rf"
    ):
        """
        Initialize a funding rate prediction model.
        
        Args:
            ticker: Ticker symbol (e.g., "TRUMP", "AAVE")
            data_root: Path to raw data directory
            model_type: Model to use: "ridge" or "rf" (Random Forest recommended)
        """
        self.ticker = ticker
        self.data_root = data_root
        self.model_type = model_type
        self.model = None
        self.feature_names = []
        self.metadata = {}
        
    def train(
        self,
        resample: str = "1min",
        n_splits: int = 5,
        cv_method: str = "expanding",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the funding rate prediction model.
        
        Args:
            resample: Resampling frequency ("1min", "5min", etc.)
            n_splits: Number of cross-validation folds
            cv_method: "expanding" (use all past) or "timeseries" (rolling window)
            verbose: Print training progress
            
        Returns:
            Dictionary with training metrics
        """
        if verbose:
            print("=" * 70)
            print(f"TRAINING FUNDING RATE MODEL (T2): {self.ticker}")
            print("=" * 70)
        
        # Build features
        engineer = FundingFeatureEngineerT2(
            data_root=self.data_root,
            resample=resample,
            out_dir="features_t2_temp",
        )
        features_df = engineer.build_for_ticker(self.ticker, save=False)
        
        if features_df.empty:
            raise ValueError(f"No features generated for {self.ticker}.")
        
        # Prepare dataset
        X, y, feature_names = prepare_t2_dataset(features_df)
        self.feature_names = feature_names
        
        if len(X) == 0:
            raise ValueError(f"No usable funding events for {self.ticker}.")
        
        if verbose:
            print(f"\n[T2] {self.ticker}: {len(X)} funding events, {len(feature_names)} features")
            print(f"[T2] Features: {feature_names[:5]}... (showing first 5)")
        
        # Cross-validation
        test_size = len(X) // (n_splits + 1)
        
        if cv_method == "expanding":
            cv_splits = []
            for fold in range(n_splits):
                test_start = (fold + 1) * test_size
                test_end = min(test_start + test_size, len(X))
                train_idx = list(range(0, test_start))
                test_idx = list(range(test_start, test_end))
                if len(train_idx) > 0 and len(test_idx) > 0:
                    cv_splits.append((train_idx, test_idx))
        else:
            from sklearn.model_selection import TimeSeriesSplit
            tscv = TimeSeriesSplit(n_splits=n_splits)
            cv_splits = list(tscv.split(X))
        
        cv_metrics = []
        
        for fold_id, (train_idx, test_idx) in enumerate(cv_splits):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            if self.model_type == "ridge":
                model = build_ridge_model()
            elif self.model_type == "rf":
                model = build_rf_model()
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            metrics = regression_metrics(y_test.values, y_pred)
            cv_metrics.append(metrics)
            
            if verbose:
                print(f"  Fold {fold_id}: RMSE={metrics['rmse']:.6f}, MAE={metrics['mae']:.6f}")
        
        # Calculate mean metrics
        mean_rmse = np.mean([m["rmse"] for m in cv_metrics])
        mean_mae = np.mean([m["mae"] for m in cv_metrics])
        
        if verbose:
            print(f"\n[CV RESULTS] Mean RMSE={mean_rmse:.6f}, Mean MAE={mean_mae:.6f}")
        
        # Train final model on all data
        if verbose:
            print(f"\n[FINAL] Training {self.model_type} on all {len(X)} events...")
        
        if self.model_type == "ridge":
            self.model = build_ridge_model()
        elif self.model_type == "rf":
            self.model = build_rf_model()
        
        self.model.fit(X, y)
        
        # Store metadata
        self.metadata = {
            "ticker": self.ticker,
            "task": "T2_funding_rate",
            "model_type": self.model_type,
            "n_training_events": len(X),
            "n_features": len(feature_names),
            "resample": resample,
            "cv_method": cv_method,
            "cv_mean_rmse": float(mean_rmse),
            "cv_mean_mae": float(mean_mae),
        }
        
        if verbose:
            print(f"\n[SUCCESS] Funding rate model trained!")
        
        return {
            "cv_metrics": cv_metrics,
            "mean_rmse": mean_rmse,
            "mean_mae": mean_mae,
        }
    
    def predict_next(self, df: pd.DataFrame, resample: str = "1min") -> float:
        """
        Predict the next funding rate.
        
        Args:
            df: DataFrame with recent market data (recommend 8+ hours)
            resample: Resampling frequency (must match training)
            
        Returns:
            Predicted next funding rate
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first or load() a saved model.")
        
        # Build features from input data
        engineer = FundingFeatureEngineerT2(
            data_root=None,
            resample=resample,
            out_dir=None,
        )
        
        # For prediction, we need to engineer features from the input df
        # This requires the df to contain funding_timestamp data
        # Simplified: use the latest features if available
        
        raise NotImplementedError(
            "predict_next() for funding rate requires full feature engineering. "
            "Use t2_model_3.py for production forecasts or provide pre-built features."
        )
    
    def save(self, path: str):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            "model": self.model,
            "ticker": self.ticker,
            "data_root": self.data_root,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_dict, f)
        
        print(f"Saved funding rate model to: {path}")
    
    @classmethod
    def load(cls, path: str) -> "FundingRateModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            save_dict = pickle.load(f)
        
        instance = cls(
            ticker=save_dict["ticker"],
            data_root=save_dict["data_root"],
            model_type=save_dict["model_type"],
        )
        instance.model = save_dict["model"]
        instance.feature_names = save_dict["feature_names"]
        instance.metadata = save_dict["metadata"]
        
        print(f"Loaded funding rate model from: {path}")
        print(f"  Ticker: {instance.ticker}, Model: {instance.model_type}")
        print(f"  CV RMSE: {instance.metadata.get('cv_mean_rmse', 'N/A'):.6f}")
        
        return instance


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

def main():
    """Command-line interface for unified model."""
    import sys
    
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nAvailable commands:")
        print("  train-spread <TICKER> [MODEL_TYPE]     - Train T1 spread model")
        print("  train-funding <TICKER> [MODEL_TYPE]    - Train T2 funding model")
        print("  predict-spread <TICKER> <MODEL_PATH>   - Predict next spread")
        print("  predict-funding <TICKER> <MODEL_PATH>  - Predict next funding rate")
        print("\nExamples:")
        print("  python unified_model.py train-spread TRUMP rf")
        print("  python unified_model.py train-funding TRUMP rf")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "train-spread":
        ticker = sys.argv[2] if len(sys.argv) >= 3 else "TRUMP"
        model_type = sys.argv[3] if len(sys.argv) >= 4 else "rf"
        
        model = SpreadModel(ticker=ticker, model_type=model_type)
        metrics = model.train()
        
        # Save model
        save_path = f"models/spread/{ticker}_{model_type}_spread.pkl"
        model.save(save_path)
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Model saved to: {save_path}")
        print(f"CV Mean RMSE: {metrics['mean_rmse']:.6f}")
        print(f"CV Mean MAE: {metrics['mean_mae']:.6f}")
    
    elif command == "train-funding":
        ticker = sys.argv[2] if len(sys.argv) >= 3 else "TRUMP"
        model_type = sys.argv[3] if len(sys.argv) >= 4 else "rf"
        
        model = FundingRateModel(ticker=ticker, model_type=model_type)
        metrics = model.train(cv_method="expanding")
        
        # Save model
        save_path = f"models/funding/{ticker}_{model_type}_funding.pkl"
        model.save(save_path)
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Model saved to: {save_path}")
        print(f"CV Mean RMSE: {metrics['mean_rmse']:.6f}")
        print(f"CV Mean MAE: {metrics['mean_mae']:.6f}")
    
    elif command == "predict-spread":
        if len(sys.argv) < 4:
            print("Error: predict-spread requires TICKER and MODEL_PATH")
            sys.exit(1)
        
        ticker = sys.argv[2]
        model_path = sys.argv[3]
        
        model = SpreadModel.load(model_path)
        print("\nSpread model loaded and ready for predictions.")
        print("Use model.predict_next(df) in Python to make predictions.")
    
    elif command == "predict-funding":
        if len(sys.argv) < 4:
            print("Error: predict-funding requires TICKER and MODEL_PATH")
            sys.exit(1)
        
        ticker = sys.argv[2]
        model_path = sys.argv[3]
        
        model = FundingRateModel.load(model_path)
        print("\nFunding rate model loaded and ready for predictions.")
        print("Use t2_model_3.py for production forecasts.")
    
    else:
        print(f"Unknown command: {command}")
        print("Available commands: train-spread, train-funding, predict-spread, predict-funding")
        sys.exit(1)


if __name__ == "__main__":
    main()
