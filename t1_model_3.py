

"""

CORE MODULE for TASK T1 MODELING: SPREAD DYNAMICS

ModelingSpread Dynamics
=================================
----------------
c) It builds a model that captures the dynamics of the spread as follows:
       spread_t = last_price_t - index_price_t.
   for example, given info at time t, learn how spread evolves at t+1.

d) Evaluate the model using RMSE, MAE and out-of-sample plots, then shows how well the captures basis behaviour.

The mdoling approac here is:
    - Features at bar t
    - Target = spread at bar t+1
    - TimeSeriesSplit (forward-in-time) for cross validation, expanding window

It uses the existing DataLoader (from data_loader_3.py) which:
    - loads Bybit tick data
    - computes spread, rel_spread, time_to_funding, etc.
    - optionally resamples to bars and computes vol_20/vol_60

Models Tried and tested here:
    - Ridge regression (with standardization)
    - Random Forest (trees-based, non-linear)
    - Optional DNN (tf.keras) with L2 & early stopping to preventoverfitting

Outputs:
    - results_t1/{ticker}/metrics_cv.json   (RMSE/MAE per fold)
    - results_t1/{ticker}/oos_predictions.csv (last fold)
"""

# Import TF config first 
import tf_config  # noqa: F401

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    tf = None # if we cannot import TF, we skip DNN parts

from data_loader_3 import DataLoader 


def prepare_t1_dataset(
    df: pd.DataFrame,
    n_lags: int = 5
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare a strictly time-causal dataset for Task T1 and does feature engineering.:

    and  Returns:
        X: feature matrix 
        y: target series (spread at {t+1})
        feature_names: list of df column names used as features
    """
    data = df.copy().sort_values("timestamp").reset_index(drop=True)

    if "spread" not in data.columns: #if missing calculate it 
        if "last_price" in data.columns and "index_price" in data.columns:
            data["spread"] = data["last_price"] - data["index_price"]
        else: # last prive is needed to calc spread 
            raise ValueError("Need 'spread' OR ('last_price','index_price') in df.")

    if "rel_spread" not in data.columns:
        data["rel_spread"] = data["spread"] / data["index_price"]

    # log_ret if missing => calc it 
    if "log_ret" not in data.columns and "last_price" in data.columns:
        data["log_ret"] = np.log(
            data["last_price"] / data["last_price"].shift(1)
        )

    if "vol_20" not in data.columns: # rolling vol if missing 
        data["vol_20"] = data["log_ret"].rolling(window=20, min_periods=5).std()
    if "vol_60" not in data.columns:
        data["vol_60"] = data["log_ret"].rolling(window=60, min_periods=10).std()

    if "open_interest" in data.columns and "oi_change" not in data.columns:
        data["oi_change"] = data["open_interest"].pct_change(fill_method=None)

    # ----------------------------------------------------------------
    # LAGS of SPREAD (all from past values -> no leakage)
    # ----------------------------------------------------------------
    for lag in range(1, n_lags + 1):
        data[f"spread_lag_{lag}"] = data["spread"].shift(lag)

    # Target: next-bar spread
    data["target_spread_next"] = data["spread"].shift(-1)

    # ----------------------------------------------------------------
    # Choose features (ALL at time t, to prevent leakage )
    # ----------------------------------------------------------------
    candidate_features = [
        "spread",
        "rel_spread",
        "log_ret",
        "vol_20",
        "vol_60",
        "time_to_funding",
        "open_interest",
        "funding_rate",
        "oi_change",
    ]
    # add whatever exists among candidates
    features = [f for f in candidate_features if f in data.columns]

    # add lags of spread 
    for lag in range(1, n_lags + 1):
        col = f"spread_lag_{lag}"
        if col in data.columns:
            features.append(col)

    # Drop fields instead of features with NaN in any feature or target
    data_model = data.dropna(subset=features + ["target_spread_next"]).reset_index(drop=True)

    X = data_model[features]
    y = data_model["target_spread_next"]

    return X, y, features


# --------------------------------------------------------------------
# 2. Models (Ridge, RF, with DNN if tf is avaialble)
# --------------------------------------------------------------------

def build_ridge_model() -> Pipeline:
    """Ridge regression with standardization and CV over alpha."""
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0] # regularization strengths
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas, store_cv_values=True)),
        ]
    )
    return model


def build_rf_model(random_state: int = 42) -> RandomForestRegressor:
    """
    Random Forest regressor. Params are chosen to prevent overfitting (bias-variance tradeoff):
      - limited depth
      - min_samples_leaf > 1
    """
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=8, #prevents overfitting 
        min_samples_leaf=50,
        n_jobs=-1,
        random_state=random_state,
    )


def build_dnn_model(input_dim: int) -> "keras.Model":
    """
    Simple DNN for regression with:
        - L2 regularization
        - Dropout is NOT used so that we can later on do gradient checking. Also, cost function isnt really properly defined with dropout
        - BatchNorm
        - Early stopping applied during training
    """
    if tf is None:
        raise ImportError("TensorFlow is not available, cannot build DNN model.")

    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-4),
    )(inp)
    x = layers.BatchNormalization()(x)
    # x = layers.Dropout(0.2)(x)

    x = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)
    # x = layers.Dropout(0.2)(x)

    out = layers.Dense(1, activation="linear")(x)
    model = keras.Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"], # the two metrics of interest in the task assigmed 
    )
    return model


# --------------------------------------------------------------------
# 3. Evaluation helper morphisms 
# --------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": rmse, "mae": mae}


# --------------------------------------------------------------------
# 4. Train & evaluate for one ticker
# --------------------------------------------------------------------

def train_t1_for_ticker(
    ticker: str,
    resample: str = "1min", #default to 1min bars because 5 min is too coarse for spread modeling
    results_root: str = "results_t1",
    n_splits: int = 5, #for TimeSeriesSplit
    use_dnn: bool = True,
) -> Dict:
    """
    Train T1 models (Ridge, RF, optional DNN) for a single ticker.

    The workflow looks like this:
        1. Load data using DataLoader().load_ticker(ticker, resample)
        2. Build X, y via prepare_t1_dataset while preventing leakage
        3. TimeSeriesSplit CV
        4. Metrics per fold for each model
        5. Save last-fold OOS predictions and plot

    Args:
        ticker: symbol (e.g., 'TRUMP')
        resample: e.g., '1min' or '5min', passed directly to DataLoader.
            This is not a market assumption; it is only a bar size to simplify the task
        n_splits: TimeSeriesSplit splits
        use_dnn: if True and and if TF available => trains DNN on last fold.

    Returns:
        metrics_all: dict with CV metrics for ridge, rf, (dnn if used)
    """
    # Load data  existing loader, which already computes spread etc.)
    loader = DataLoader(data_root="../DATA")
    df = loader.load_ticker(ticker, resample=resample)

    # Prepare dataset for T1 modeling
    X, y, feature_names = prepare_t1_dataset(df, n_lags=5)

    n = len(X)
    print(f"\nTicker {ticker}: prepared {n} samples for T1 modeling. resample={resample}")
    print(f"Features used ({len(feature_names)}): {feature_names}")

    # Set up output dirs
    out_dir = Path(results_root) / ticker
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Time-series CV
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics_cv = {"ridge": [], "rf": [], "dnn": [] if use_dnn and tf is not None else None}

    # We'll also keep last fold's predictions for plotting
    last_fold_info = {}

    fold_id = 0
    for train_idx, test_idx in tscv.split(X):
        print(f"\nFold {fold_id} / {n_splits-1}: train={len(train_idx)}, test={len(test_idx)}")

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # ---------------- Ridge Regressor ----------------
        ridge = build_ridge_model()
        ridge.fit(X_train, y_train)
        y_pred_ridge = ridge.predict(X_test)
        m_ridge = regression_metrics(y_test.values, y_pred_ridge)
        metrics_cv["ridge"].append(m_ridge)
        print(f"  Ridge: RMSE={m_ridge['rmse']:.6f}, MAE={m_ridge['mae']:.6f}")

        # ---------------- Random Forest regressor --------
        rf = build_rf_model()
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        m_rf = regression_metrics(y_test.values, y_pred_rf)
        metrics_cv["rf"].append(m_rf)
        print(f"  RF:    RMSE={m_rf['rmse']:.6f}, MAE={m_rf['mae']:.6f}")

        # ---------------- DNN Last Fold ---- 
        if use_dnn and tf is not None and fold_id == n_splits - 1:
            scaler = StandardScaler().fit(X_train)
            X_train_scaled = scaler.transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Use last 20% of train as validation to detect over/underfitting
            split = int(0.8 * len(X_train_scaled))
            X_tr, X_val = X_train_scaled[:split], X_train_scaled[split:]
            y_tr, y_val = y_train.values[:split], y_train.values[split:]

            dnn = build_dnn_model(input_dim=X_train.shape[1])
            callbacks = [ #early stopping to prevent overfitting 
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=10,
                    restore_best_weights=True,
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    patience=5,
                    factor=0.5,
                ),
            ]
            history = dnn.fit(
                X_tr,
                y_tr,
                validation_data=(X_val, y_val),
                epochs=100,
                batch_size=256, #mini batch GD
                verbose=0,
                callbacks=callbacks,
            )

            y_pred_dnn = dnn.predict(X_test_scaled, verbose=0).flatten()
            m_dnn = regression_metrics(y_test.values, y_pred_dnn)
            metrics_cv["dnn"].append(m_dnn)
            print(f"  DNN:   RMSE={m_dnn['rmse']:.6f}, MAE={m_dnn['mae']:.6f}")

            # store some training diagnostics for the last fold
            last_fold_info["dnn_history"] = {
                "loss": [float(v) for v in history.history.get("loss", [])],
                "val_loss": [float(v) for v in history.history.get("val_loss", [])],
            }

            # Save DNN model + scaler
            dnn.save(out_dir / "dnn_model.h5")
            np.save(out_dir / "dnn_scaler_mean.npy", scaler.mean_)
            np.save(out_dir / "dnn_scaler_scale.npy", scaler.scale_)

        # Keep last fold predictions for plotting (all models)
        if fold_id == n_splits - 1:
            last_fold_info["y_test"] = y_test.values
            last_fold_info["y_pred_ridge"] = y_pred_ridge
            last_fold_info["y_pred_rf"] = y_pred_rf
            last_fold_info["timestamps"] = df.iloc[y_test.index]["timestamp"].values
            if use_dnn and tf is not None and "y_pred_dnn" in locals():
                last_fold_info["y_pred_dnn"] = y_pred_dnn

        fold_id += 1

    # ----------------------------------------------------------------
    # Save metrics + OOS predictions & plot
    # ----------------------------------------------------------------
    metrics_path = out_dir / "metrics_cv.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_cv, f, indent=2)
    print(f"\nSaved CV metrics to: {metrics_path}")
    plot_cv_metrics(metrics_cv=metrics_cv, out_dir=out_dir, ticker=ticker)

    # Save OOS predictions from last fold (this is “out-of-sample plot” basis)
    preds_df = pd.DataFrame(
        {
            "timestamp": last_fold_info["timestamps"],
            "spread_next_true": last_fold_info["y_test"],
            "pred_ridge": last_fold_info["y_pred_ridge"],
            "pred_rf": last_fold_info["y_pred_rf"],
        }
    )
    if use_dnn and tf is not None and "y_pred_dnn" in last_fold_info:
        preds_df["pred_dnn"] = last_fold_info["y_pred_dnn"]

    preds_path = out_dir / "oos_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    print(f"Saved last-fold OOS predictions to: {preds_path}")

    # Plot: actual vs predicted spread (next bar). This may be hard to plot due to very small spread values 
    plt.figure(figsize=(14, 6))
    t = preds_df["timestamp"]
    plt.plot(t, preds_df["spread_next_true"], label="true", linewidth=1.0, alpha=0.8)
    plt.plot(t, preds_df["pred_ridge"], label="ridge", linewidth=0.9, alpha=0.8)
    plt.plot(t, preds_df["pred_rf"], label="rf", linewidth=0.9, alpha=0.8)
    if "pred_dnn" in preds_df.columns:
        plt.plot(t, preds_df["pred_dnn"], label="dnn", linewidth=0.9, alpha=0.8)

    plt.title(f"{ticker} - T1: next-bar spread (true vs predicted)")
    plt.xlabel("Time")
    plt.ylabel("Spread at t+1 (USD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = out_dir / "oos_plot.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved OOS plot to: {plot_path}")

    # Return summary
    return metrics_cv


# --------------------------------------------------------------------
# 5. train for ALL tickers
# --------------------------------------------------------------------

def train_t1_all_tickers(
    tickers: Optional[List[str]] = None,
    resample: str = "1min",
    results_root: str = "results_t1",
    use_dnn: bool = True,
) -> Dict[str, Dict]:
    """
    Train T1 models for all tickers.
    """
    loader = DataLoader(data_root="../DATA")
    if tickers is None:
        tickers = loader.available_tickers  # e.g. ['AAVE', 'BSV', 'LTC', 'SUI', 'TRUMP', 'ZORA']

    results = {}
    for ticker in tickers:
        print("\n" + "=" * 70)
        print(f"T1 TRAINING FOR TICKER: {ticker}")
        print("=" * 70)
        metrics = train_t1_for_ticker(
            ticker=ticker,
            resample=resample,
            results_root=results_root,
            use_dnn=use_dnn,
        )
        results[ticker] = metrics

    # Optionally, output a a global summary
    summary_path = Path(results_root) / "t1_all_metrics.json"
    Path(results_root).mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved T1 metrics for all tickers to: {summary_path}")

    return results

def plot_cv_metrics(metrics_cv: Dict[str, List[Dict[str, float]]],
                    out_dir: Path,
                    ticker: str) -> None:
    """
    Plot CV metrics (RMSE/MAE) per model.

    Reads directly from metrics_cv which is computed on out-of-sample validation folds (TimeSeriesSplit).
    """
    rows = []
    for model_name, folds in metrics_cv.items():
        # it is possible that folds can be None (for dnn) if not used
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
        print("No metrics to plot (metrics_cv is empty).")
        return

    df = pd.DataFrame(rows)

    # ---- BAR CHART: mean RMSE / MAE per model ----
    mean_df = df.groupby("model")[["rmse", "mae"]].mean().reset_index()

    plt.figure(figsize=(8, 4))
    x = np.arange(len(mean_df))
    width = 0.35

    plt.bar(x - width / 2, mean_df["rmse"], width, label="RMSE")
    plt.bar(x + width / 2, mean_df["mae"], width, label="MAE")

    plt.xticks(x, mean_df["model"])
    plt.ylabel("Error")
    plt.title(f"{ticker} - T1 CV: Mean RMSE / MAE per model")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    bar_path = out_dir / "cv_metrics_bar.png"
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f"Saved CV metrics bar plot to: {bar_path}")

    # ---- LINE PLOT: RMSE per fold per model ----
    plt.figure(figsize=(10, 5))
    for model_name in df["model"].unique():
        sub = df[df["model"] == model_name]
        plt.plot(
            sub["fold"],
            sub["rmse"],
            marker="o",
            label=f"{model_name} RMSE",
            alpha=0.8,
        )

    plt.xlabel("Fold")
    plt.ylabel("RMSE")
    plt.title(f"{ticker} - T1 CV: RMSE per fold")
    plt.legend()
    plt.grid(True, alpha=0.3)

    rmse_path = out_dir / "cv_rmse_per_fold.png"
    plt.tight_layout()
    plt.savefig(rmse_path, dpi=150)
    plt.close()

# --------------------------------------------------------------------
# CLI Entry point to main function
# --------------------------------------------------------------------

def main():
    """
    Example usages (from project root):

        # single ticker
        python t1_model.py TRUMP 1min

        # all tickers in ../DATA
        python t1_model.py ALL 1min
    """
    import sys

    if len(sys.argv) >= 2:
        ticker_arg = sys.argv[1]
    else:
        ticker_arg = "TRUMP"

    resample = sys.argv[2] if len(sys.argv) >= 3 else "1min"

    if ticker_arg.upper() == "ALL":
        train_t1_all_tickers(resample=resample, results_root="results_t1", use_dnn=True)
    else:
        train_t1_for_ticker(
            ticker=ticker_arg,
            resample=resample,
            results_root="results_t1",
            use_dnn=True,
        )


if __name__ == "__main__":
    main()
