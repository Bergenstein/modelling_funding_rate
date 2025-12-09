# Bybit Perpetual Futures: Funding Rate Prediction System

## Project Overview

This project implements a machine learning system for predicting funding rates in cryptocurrency perpetual futures markets using Bybit derivative data. The system uses time-series modeling with regime detection to forecast the next funding rate payment (occurring every 8 hours). It incorporates 32 engineered features including spread dynamics, volatility measures, open interest changes, autoregressive lags, and regime indicators that detect when funding rates are capped vs. volatile. The core prediction module (`funding_model.py`) provides a clean interface for training models and generating forecasts with proper walk-forward validation.

## Environment Setup

### Python Version
- **Python 3.9 - 3.11** (tested on Python 3.9)
- macOS, Linux, or Windows supported

### Installation

```bash
# Navigate to solution directory
cd solution_new

# Create virtual environment
python3 -m venv venv

# Activate environment
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
Core packages installed via `requirements.txt`:
- `pandas>=1.5.0` - Data manipulation
- `numpy>=1.23.0` - Numerical computing
- `scikit-learn>=1.2.0` - Machine learning models
- `matplotlib>=3.6.0` - Visualization
- `tensorflow-macos>=2.13.0` (macOS) or `tensorflow>=2.13.0` (other OS)
- `joblib>=1.2.0` - Model serialization

### Verify Installation

```bash
# Test TensorFlow configuration
python tf_config.py

# Should output: "TensorFlow configured successfully!"
```

### How to test:

To test the integration as a simple API use the following test:

  train-spread <TICKER> [MODEL_TYPE]     - Train T1 spread model
  train-funding <TICKER> [MODEL_TYPE]    - Train T2 funding model
  predict-spread <TICKER> <MODEL_PATH>   - Predict next spread
  predict-funding <TICKER> <MODEL_PATH>  - Predict next funding rate

```bash 
    python unified_model.py train-spread TRUMP rf
    python unified_model.py train-funding TRUMP rf
```

## More Granular Tests:

```bash 
python data_loader_3.py TICKERNAME 
python eda_3.py 
python funding_model.py 
python t1_model_3.py 
python t2_features_3.py 
python t2_model_3.py 
python unified_model.py 
```



## Data Format

### Expected Directory Structure

```
Block_House_Challenge/
├── DATA/
│   ├── TRUMP/
│   │   ├── bybit_derivative_ticker_2025-10-02_TRUMPUSDT.csv.gz
│   │   ├── bybit_derivative_ticker_2025-10-03_TRUMPUSDT.csv.gz
│   │   └── ...
│   ├── AAVE/
│   │   ├── bybit_derivative_ticker_2025-10-02_AAVEUSDT.csv.gz
│   │   └── ...
│   └── ... (other tickers: BSV, LTC, SUI, ZORA)
└── solution_new/
    ├── funding_model.py
    ├── data_loader_3.py
    └── ...
```

### Required Columns

Each daily `.csv.gz` file must contain these columns (as provided by Bybit):

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime | Event timestamp (UTC) |
| `last_price` | float | Perpetual contract price |
| `index_price` | float | Spot index price |
| `mark_price` | float | Mark price used for funding |
| `funding_rate` | float | Funding rate (when payment occurs) |
| `funding_timestamp` | datetime | Next/current funding payment time |
| `predicted_funding_rate` | float | Exchange's predicted rate (optional, often missing) |
| `open_interest` | float | Total open interest in contracts |
| `volume` | float | Trading volume |

**Notes:**
- `funding_rate` is populated only at 00:00, 08:00, 16:00 UTC (payment times)
- `predicted_funding_rate` may be missing as per instructions of the the task 
- Missing values have been handed to prevent data leakage. Feature engineering and Walkfoward non-anchored method as well as data normalisation have been done so that future isn't leaked.


## How to Train

The `funding_model.py` module provides a simple interface for training funding rate prediction models.

### Python API

```python
from funding_model import train_funding_model

# Train model for a ticker
result = train_funding_model(
    ticker="TRUMP",              # Ticker symbol
    data_root="../DATA",         # Path to raw data directory
    save_dir="models/funding",   # Where to save trained model
    cv_method="expanding",       # Use expanding window cross validation (recommended) or you can do timeseries 
    n_splits=5                   # Number of CV folds. Feel free to try sth else
)

# Check results
print(f"Model saved to: {result['model_path']}")
print(f"Features saved to: {result['features_path']}")
print(f"Mean CV RMSE: {result['mean_rmse']:.6f}")
print(f"Mean CV MAE: {result['mean_mae']:.6f}")
print(f"Best model: {result['best_model']}")
```

### Command Line

```bash
# Train model for TRUMP (simplest)
python funding_model.py train TRUMP

# Train with custom data location
python funding_model.py train AAVE ../DATA

# Train with custom save directory
python funding_model.py train BSV ../DATA models/my_models

```

### What Happens During Training

1. **Data Loading**: Loads all daily `.csv.gz` files for the ticker from `data_root`
2. **Feature Engineering**: Creates 32 features per funding event:
   - Spread dynamics (last, mean, std, z-score)
   - Volatility measures (20-bar, 60-bar)
   - Open interest changes
   - Time to next funding payment
   - Autoregressive lags (prev funding rates)
   - **Regime detection** (capped vs uncapped funding)
   - Momentum indicators
3. **Cross-Validation**: 5-fold expanding window walk-forward validation
   - Each fold uses all past data for training (robust to regime shifts)
   - Models: Ridge Regression, Random Forest, DNN
4. **Model Selection**: Saves best performing model (typically Random Forest)
5. **Outputs**: 
   - `{ticker}_funding_model.pkl` - Trained model + metadata
   - `{ticker}_t2_features.csv` - Computed features
   - CV metrics and diagnostic plots

### Output Files

```
models/funding/
├── TRUMP_funding_model.pkl      # Serialized model + scaler
└── features_t2/
    └── TRUMP_t2_features.csv    # Feature cache

results_t2/TRUMP/
├── t2_metrics_cv.json           # CV performance metrics
├── t2_oos_predictions.csv       # Last fold predictions
├── t2_oos_plot.png             # True vs predicted plot
├── t2_cv_metrics_bar.png       # Model comparison
└── t2_cv_rmse_per_fold.png     # Per-fold performance
```


## How to Forecast

Once a model is trained, you can it to generate predictions for the next funding rate.

### Python API

```python
from funding_model import predict_next_funding_rate
import pandas as pd

# Load recent market data (at least last 8 hours recommended)
df = pd.read_csv("recent_TRUMP_data.csv")

# Generate forecast
prediction = predict_next_funding_rate(
    df=df,
    ticker="TRUMP",
    model_dir="models/funding"
)

# View results
print(f"Predicted next funding rate: {prediction['funding_rate']:.6f}")
print(f"Model confidence: {prediction['confidence']}")
print(f"Last actual funding rate: {prediction['last_funding_rate']:.6f}")
print(f"Detected regime: {prediction['regime']}")
```

### Command Line

```bash
# Predict using recent data CSV
python funding_model.py predict TRUMP recent_data.csv

# With custom model directory
python funding_model.py predict TRUMP recent_data.csv models/my_models
```

### Input DataFrame Format

Your input DataFrame must contain these columns (standard Bybit format):

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `timestamp` | datetime/int64 | Yes | Event timestamp (UTC or unix ms) |
| `last_price` | float | Yes | Perpetual contract price |
| `index_price` | float | Yes | Spot index price |
| `mark_price` | float | Yes | Mark price |
| `funding_rate` | float | Yes | Historical funding rates |
| `funding_timestamp` | datetime | Yes | Next funding payment time |
| `open_interest` | float | Yes | Open interest |
| `predicted_funding_rate` | float | No | Bybit's prediction (optional) |

**Minimum Data Requirements:**
- At least 6-8 hours of recent data (to compute rolling features)
- Data up to the most recent funding payment
- Sorted by timestamp (ascending)

### Prediction Output

Returns a hash map (dictionary) with:

```python
{
    "funding_rate": 0.0001234,           # Predicted next funding rate
    "confidence": "high",                 # "high", "medium", "low"
    "last_funding_rate": 0.0001050,      # Most recent actual funding rate
    "regime": "uncapped",                 # "capped" or "uncapped"
    "features_used": 32,             # Number of features
    "prediction_timestamp": "2025-10-15 16:00:00"  # When prediction was made
}
```

### Example: End-to-End Workflow

```python
from funding_model import train_funding_model, predict_next_funding_rate
from data_loader_3 import DataLoader

# 1. Train model on historical data
print("Training model...")
train_result = train_funding_model(
    ticker="TRUMP",
    data_root="../DATA",
    save_dir="models/funding"
)
print(f"Model trained! CV RMSE: {train_result['mean_rmse']:.6f}")

# 2. Load recent data for prediction
loader = DataLoader(data_root="../DATA")
recent_df = loader.load_ticker("TRUMP", resample="1min")

# 3. Generate forecast
print("Generating forecast...")
forecast = predict_next_funding_rate(
    df=recent_df,
    ticker="TRUMP",
    model_dir="models/funding"
)

print(f"Next funding rate prediction: {forecast['funding_rate']:.6f}")
print(f"Regime: {forecast['regime']}")
```

## Repository Structure

### Core Modules

| File | Purpose |
|------|---------|
| **`funding_model.py`** | **Main interface** for training & prediction |
| `data_loader_3.py` | Loads and resamples Bybit derivative data |
| `t2_features_3.py` | Feature engineering for funding rate prediction |
| `t2_model_3.py` | Model training with walk-forward CV |
| `tf_config.py` | TensorFlow configuration (macOS compatibility) |
| `requirements.txt` | Python dependencies |

### Task T1 Modules (Spread Prediction)

| File | Purpose |
|------|---------|
| `t1_model_3.py` | Spread prediction models |


### Utility & Analysis

| File | Purpose |
|------|---------|
| `eda_3.py` | Exploratory data analysis |


### Output Directories

```
solution_new/
├── features_t2/              # Cached feature CSVs
│   ├── TRUMP_t2_features.csv
│   ├── AAVE_t2_features.csv
│   └── ...
├── results_t2/              # Model outputs & metrics
│   ├── TRUMP/
│   │   ├── t2_metrics_cv.json
│   │   ├── t2_oos_predictions.csv
│   │   └── *.png (plots)
│   └── ...
├── models/                  # Saved models (via funding_model.py)
│   └── funding/
│       ├── TRUMP_funding_model.pkl
│       └── ...
└── results_t1/             # T1 outputs (spread prediction)
```

### Key Design Patterns

1. **Modular Architecture**: 
   - `funding_model.py` = high-level interface
   - Feature engineering separated from modeling
   - Easy to swap models or add features

2. **No Data Leakage**:
   - Features use only data BEFORE funding timestamp
   - Walk-forward validation mimics production
   - Explicit `safety_seconds` buffer

3. **Additional Features**:
   - Serialised models include metadata
   - Consistent DataFrame interfaces
   - Error handling & validation

4. **Regime Detection**:
   - Detects when funding rates hit Bybit's ±0.00005 cap
   - Separate features for capped vs uncapped periods
   - Improves prediction during regime shifts

---

## Performance Metrics

### Funding Rate Prediction (Task T2)

Results from 5-fold expanding window cross-validation:

| Ticker | Events | Mean RMSE | Mean MAE | Best Model |
|--------|--------|-----------|----------|------------|
| TRUMP  | 186    | 0.000488  | 0.000203 | Random Forest |
| AAVE   | 93     | 0.000304  | 0.000129 | Random Forest |
| BSV    | 93     | 0.000292  | 0.000124 | Random Forest |
| SUI    | 93     | 0.000285  | 0.000119 | Random Forest |
| ZORA   | 93     | 0.000298  | 0.000126 | Random Forest |

**Notes:**
- Random Forest consistently outperforms Ridge & DNN
- Regime features improved most recent fold by 36%
- Low MAE indicates tight predictions around true values

---

