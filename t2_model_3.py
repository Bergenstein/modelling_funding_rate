"""
Task T2 Modeling: Funding Rate at Next Payment
==============================================

This utilises per-funding-event features from t2_features_3.py:

- Each row = one funding_timestamp
- Features = snapshot just befoe funding to prevent leakage
- Label= funding_rate at that particular funding_timestamp

We do:
    • TimeSeriesSplit over funding events (no shuffling)
    • Models: Ridge, RF, optional DNN (reused from T1)
    • Out-of-sample RMSE/MAE per fold
"""

import tf_config  # noqa: F401

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit

# Reuse models & metrics from T1 module
from t1_model_3 import (
    build_ridge_model,
    build_rf_model,
    build_dnn_model,
    regression_metrics,
    tf,
    keras,
)

from t2_features_3 import FundingFeatureEngineerT2


def prepare_t2_dataset(
    features_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Build (X, y) for T2 from per-funding-event features.
        - each row already does "only prior information" sono leakage
        - we only use columns from that row and as well as prior funding events (prev_funding_rate)
    """
    data = features_df.copy().sort_values("funding_timestamp").reset_index(drop=True)

    if "label_funding_rate" not in data.columns:
        raise ValueError("Expected 'label_funding_rate' column in T2 features.")

    # Candidate features (if they exist already)
    candidate_features = [
        "spread_last",
        "rel_spread_last",
        "spread_mean_long",
        "spread_std_long",
        "spread_zscore",
        "vol_20_last",
        "vol_60_last",
        "open_interest_last",
        "oi_change_last",
        "oi_pct_5m",
        "time_to_funding_hr",
        "predicted_funding_rate",
        "predicted_funding_missing",
        # Previous funding rates (autoregression)
        "prev_funding_rate",
        "prev2_funding_rate",
        "prev3_funding_rate",
        "prev4_funding_rate",
        "prev5_funding_rate",
        "prev6_funding_rate",
        # Regime features (these are new features!)
        "prev_is_capped",
        "prev2_is_capped",
        "prev3_is_capped",
        "capped_count_6",
        "regime_capped",
        "funding_delta",
        "funding_ma3",
    ]

    # spread lags at bar level
    for i in range(1, 7):
        col = f"spread_lag_{i}"
        candidate_features.append(col)

    features = [c for c in candidate_features if c in data.columns]

    # Fill NaN values  before modeling usiing 0 or ffill. I have picked 0 since predicting funding rate is missing 
    # 
    if "predicted_funding_rate" in data.columns:
        data["predicted_funding_rate"] = data["predicted_funding_rate"].fillna(0.0)
    
    # For prev_funding_rate, fill early NaNs with median or 0
    if "prev_funding_rate" in data.columns:
        data["prev_funding_rate"] = data["prev_funding_rate"].fillna(data["prev_funding_rate"].median())
    if "prev2_funding_rate" in data.columns:
        data["prev2_funding_rate"] = data["prev2_funding_rate"].fillna(data["prev2_funding_rate"].median())
    
    # For spread lags, forward fill or fill with 0
    for i in range(1, 7):
        col = f"spread_lag_{i}"
        if col in data.columns:
            data[col] = data[col].ffill().fillna(0.0)
    
    # Fill remaining NaNs in numeric features with median
    for col in features:
        if col in data.columns and data[col].dtype in ['float64', 'int64']:
            data[col] = data[col].fillna(data[col].median())
    
    # Now drop only rows with missing label (should be none)
    data_model = data.dropna(subset=["label_funding_rate"]).reset_index(drop=True)

    X = data_model[features]
    y = data_model["label_funding_rate"]

    return X, y, features


def plot_cv_metrics_t2(
    metrics_cv: Dict[str, List[Dict[str, float]]],
    out_dir: Path,
    ticker: str,
) -> None:
    """
    Plot CV metrics (RMSE/MAE) per model for T2.
    """
    rows = []
    for model_name, folds in metrics_cv.items():
        if not folds:
            continue
        for fold_idx, m in enumerate(folds):
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                }
            )

    if not rows:
        return

    df = pd.DataFrame(rows)

    # Mean bar plot and a lot more plotting here
    mean_df = df.groupby("model")[["rmse", "mae"]].mean().reset_index()

    plt.figure(figsize=(8, 4))
    x = np.arange(len(mean_df))
    width = 0.35
    plt.bar(x - width / 2, mean_df["rmse"], width, label="RMSE")
    plt.bar(x + width / 2, mean_df["mae"], width, label="MAE")
    plt.xticks(x, mean_df["model"])
    plt.ylabel("Error")
    plt.title(f"{ticker} - T2 CV: Mean RMSE/MAE per model")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    bar_path = out_dir / "t2_cv_metrics_bar.png"
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()

    # Calculating RMSE per fold
    plt.figure(figsize=(10, 5))
    for model_name in df["model"].unique():
        sub = df[df["model"] == model_name]
        plt.plot(sub["fold"], sub["rmse"], marker="o", label=f"{model_name} RMSE", alpha=0.8)
    plt.xlabel("Fold")
    plt.ylabel("RMSE")
    plt.title(f"{ticker} - T2 CV: RMSE per fold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    rmse_path = out_dir / "t2_cv_rmse_per_fold.png"
    plt.tight_layout()
    plt.savefig(rmse_path, dpi=150)
    plt.close()
    print(f"Saved T2 CV RMSE per-fold plot to: {rmse_path}")


def train_t2_for_ticker(
    ticker: str,
    resample: str = "1min",
    features_root: str = "features_t2",
    results_root: str = "results_t2",
    n_splits: int = 5,
    use_dnn: bool = True,
    cv_method: str = "expanding",  # using "expanding" or "timeseries". I haveoicked expanding 
) -> Dict:
    """
    Train T2 models for a single ticker using per-funding-event features.

    Workflow:
        1. Load / build features for T2
        2. Prepare X, y
        3. Walk-forward CV (expanding or rolling window)
        4. Save metrics and diagnostic plots
        cv_method: "expanding" (use all past data) or "timeseries" (fixed window)
    """
    features_root_path = Path(features_root)
    features_root_path.mkdir(parents=True, exist_ok=True)

    features_path = features_root_path / f"{ticker}_t2_features.csv"

    # Always have an engineer ready (we may need to rebuild features)
    engineer = FundingFeatureEngineerT2(
        data_root="../DATA",
        resample=resample,
        out_dir=features_root,
    )

    if features_path.exists():
        features_df = pd.read_csv(features_path, parse_dates=["funding_timestamp", "as_of_timestamp"])
        print(f"[T2] Loaded existing features: {features_path}")
        if features_df.empty:
            print(f"[T2] WARNING: {features_path} is empty. Rebuilding features from ../DATA ...")
            features_df = engineer.build_for_ticker(ticker, save=True)
    else:
        print(f"[T2] Features not found for {ticker}, building via FundingFeatureEngineerT2...")
        features_df = engineer.build_for_ticker(ticker, save=True)

    # Build dataset (X, y)
    X, y, feature_names = prepare_t2_dataset(features_df)

    # If still no samples => exit it isnt possible t train moel 
    if len(X) == 0:
        print(f"[T2] No usable funding events for {ticker} after feature preparation.")
        print("     Check raw data, safety_seconds, and min_history_bars in FundingFeatureEngineerT2.")
        return {}

    out_dir = Path(results_root) / ticker
    out_dir.mkdir(parents=True, exist_ok=True)

    # Choose an appropriate cross val  CV strategy
    if cv_method == "expanding":
        # Expanding window => use ALL past data for each fold
        # More robust for regime changes
        print(f"\n[T2] Using EXPANDING WINDOW cross-validation")
        test_size = len(X) // (n_splits + 1)
        cv_splits = []
        for fold in range(n_splits):
            test_start = (fold + 1) * test_size
            test_end = min(test_start + test_size, len(X))
            train_idx = list(range(0, test_start))
            test_idx = list(range(test_start, test_end))
            if len(train_idx) > 0 and len(test_idx) > 0:
                cv_splits.append((train_idx, test_idx))
    else:
        # TimeSeriesSplit => rolling window
        print(f"\n[T2] Using TIMESERIESSPLIT (rolling window)")
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_splits = list(tscv.split(X))
    
    metrics_cv: Dict[str, List[Dict[str, float]]] = {
        "ridge": [],
        "rf": [],
        "dnn": [] if use_dnn and tf is not None else None,
    }

    last_fold_info = {}
    fold_id = 0 # a counter for fold 
    # iterarting over CV splits 
    for train_idx, test_idx in cv_splits:
        print(f"\n[T2] Fold {fold_id} / {n_splits-1}: train={len(train_idx)}, test={len(test_idx)}")

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Ridge regressor is trained and build here 
        ridge = build_ridge_model()
        ridge.fit(X_train, y_train)
        y_pred_ridge = ridge.predict(X_test)
        # with meyrics calculated 
        m_ridge = regression_metrics(y_test.values, y_pred_ridge)
        metrics_cv["ridge"].append(m_ridge)

        # Random Forest  regressor is trained and built here 
        rf = build_rf_model()
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        m_rf = regression_metrics(y_test.values, y_pred_rf)
        metrics_cv["rf"].append(m_rf) #append rf metrics here 


        # DNN  used in (last fold only)
        if use_dnn and tf is not None and fold_id == n_splits - 1:
            from sklearn.preprocessing import StandardScaler #scaling for DNN 

            scaler = StandardScaler().fit(X_train) #fit to training 
            X_train_scaled = scaler.transform(X_train) #transofmr traint and test 
            X_test_scaled = scaler.transform(X_test)

            split = int(0.8 * len(X_train_scaled))
            X_tr, X_val = X_train_scaled[:split], X_train_scaled[split:]
            y_tr, y_val = y_train.values[:split], y_train.values[split:]

            dnn = build_dnn_model(input_dim=X_train.shape[1])
            callbacks = [
                keras.callbacks.EarlyStopping( #early stopping criteria to prevent overfitting
                    monitor="val_loss", patience=10, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", patience=5, factor=0.5
                ),
            ]
            history = dnn.fit(
                X_tr,
                y_tr,
                validation_data=(X_val, y_val),
                epochs=100, # total num epochs 
                batch_size=64, #minibach GD
                verbose=0,
                callbacks=callbacks,
            )

            y_pred_dnn = dnn.predict(X_test_scaled, verbose=0).flatten()
            m_dnn = regression_metrics(y_test.values, y_pred_dnn)
            metrics_cv["dnn"].append(m_dnn)

            last_fold_info["dnn_history"] = {
                "loss": [float(v) for v in history.history.get("loss", [])],
                "val_loss": [float(v) for v in history.history.get("val_loss", [])],
            }

            dnn.save(out_dir / "t2_dnn_model.h5")

        if fold_id == n_splits - 1:
            last_fold_info["y_test"] = y_test.values
            last_fold_info["y_pred_ridge"] = y_pred_ridge
            last_fold_info["y_pred_rf"] = y_pred_rf
            last_fold_info["funding_timestamp"] = features_df.iloc[y_test.index]["funding_timestamp"].values
            if use_dnn and tf is not None and "y_pred_dnn" in locals():
                last_fold_info["y_pred_dnn"] = y_pred_dnn

        fold_id += 1

    # Save metrics
    metrics_path = out_dir / "t2_metrics_cv.json"
    with open(metrics_path, "w") as f: # saving metrics to json 
        json.dump(metrics_cv, f, indent=2)
    print(f"\n[T2] Saved CV metrics to: {metrics_path}")

    # OOS predictions (last fold)
    preds_df = pd.DataFrame(
        {
            "funding_timestamp": last_fold_info["funding_timestamp"],
            "funding_rate_true": last_fold_info["y_test"],
            "pred_ridge": last_fold_info["y_pred_ridge"],
            "pred_rf": last_fold_info["y_pred_rf"],
        }
    )
    if use_dnn and tf is not None and "y_pred_dnn" in last_fold_info:
        preds_df["pred_dnn"] = last_fold_info["y_pred_dnn"]

    preds_path = out_dir / "t2_oos_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    print(f"[T2] Saved OOS predictions to: {preds_path}")

    # Plot true vs predicted funding_rate for last fold again hard to do because metrics are too small 
    plt.figure(figsize=(14, 6))
    t = preds_df["funding_timestamp"]
    plt.plot(t, preds_df["funding_rate_true"], label="true", linewidth=1.0, alpha=0.8)
    plt.plot(t, preds_df["pred_ridge"], label="ridge", linewidth=0.9, alpha=0.8)
    plt.plot(t, preds_df["pred_rf"], label="rf", linewidth=0.9, alpha=0.8)
    if "pred_dnn" in preds_df.columns:
        plt.plot(t, preds_df["pred_dnn"], label="dnn", linewidth=0.9, alpha=0.8)
    plt.title(f"{ticker} - T2: funding_rate at next payment (true vs predicted)")
    plt.xlabel("Funding timestamp")
    plt.ylabel("Funding rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = out_dir / "t2_oos_plot.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[T2] Saved OOS plot to: {plot_path}")

    # CV metrics plots
    plot_cv_metrics_t2(metrics_cv, out_dir, ticker)

    return metrics_cv


def train_t2_all_tickers(
    tickers: Optional[List[str]] = None,
    resample: str = "1min",
    results_root: str = "results_t2",
) -> Dict[str, Dict]:
    """
    Train T2 models for all tickers present in ../DATA if tickers=None.
    """
    from data_loader_3 import DataLoader

    loader = DataLoader(data_root="../DATA")
    if tickers is None:
        tickers = loader.available_tickers

    results = {}
    for ticker in tickers:
        print("\n" + "=" * 70)
        print(f"[T2] TRAINING FOR TICKER: {ticker}")
        print("=" * 70)
        metrics = train_t2_for_ticker(
            ticker=ticker,
            resample=resample,
            results_root=results_root,
        )
        results[ticker] = metrics

    summary_path = Path(results_root) / "t2_all_metrics.json"
    Path(results_root).mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[T2] Saved metrics for all tickers to: {summary_path}")

    return results


def main():
    """
    CLI examples (from project root): We can do either single ticker or all tickers as shown below

        # single ticker
        python t2_model_3.py TRUMP 1min

        # all tickers
        python t2_model_3.py ALL 1min
    """
    import sys

    ticker_arg = sys.argv[1] if len(sys.argv) >= 2 else "TRUMP"
    resample = sys.argv[2] if len(sys.argv) >= 3 else "1min"

    if ticker_arg.upper() == "ALL":
        train_t2_all_tickers(resample=resample, results_root="results_t2")
    else:
        train_t2_for_ticker(
            ticker=ticker_arg,
            resample=resample,
            results_root="results_t2",
        )


if __name__ == "__main__":
    main()
