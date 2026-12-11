# PJM Hourly Electricity Demand Forecasting

Forecasting the hourly electricity demand of the **PJM East (PJME)** region using lag and calendar features. The notebook compares simple naive baselines against **XGBoost**, a **neural network (ANN)** and an average ensemble of the two.

## Dataset

`pjm_hourly_est.csv` contains hourly load data from PJM Interconnection for several regions. This project uses the `PJME` column (about 145,000 hourly readings, ending in August 2018). The file matches the *Hourly Energy Consumption* dataset on Kaggle; please check the license on the original dataset page before reusing the data.

## Approach

1. **Cleaning:** parse and sort timestamps, average duplicate timestamps, and fill gaps of up to 3 hours with time-based interpolation
2. **Features:** `lag_1` (previous hour), `lag_24` (same hour yesterday), `hour`, `month`, `dayofweek`
3. **Split:** time-based. Training data before 2015-01-01, test data from 2015-01-01 onward
4. **Models:** naive baselines, XGBoost, a two-hidden-layer ANN (64 and 32 units) and an XGBoost + ANN average
5. **Metrics:** MAE, RMSE, MAPE and R²

## Results

One-hour-ahead forecast (test set, 2015 onward):

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| Naive (previous hour) | 1062 | 1366 | 3.43% |
| Naive (same hour yesterday) | 2209 | 3025 | 6.96% |
| XGBoost | 317 | 430 | 1.00% |
| ANN | 355 | 458 | 1.14% |
| XGBoost + ANN (average) | 320 | 424 | 1.01% |

R² on the test set: XGBoost 0.9956, ANN 0.9950.

Day-ahead forecast (without `lag_1`, features: `lag_24`, `hour`, `month`, `dayofweek`):

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| Naive (same hour yesterday) | 2209 | 3025 | 6.96% |
| XGBoost | 1818 | 2451 | 5.71% |

The one-hour-ahead models benefit heavily from knowing the previous hour's demand. The day-ahead setting is the harder and more realistic forecasting task, and the improvement over the baseline there is smaller.

## Getting Started

```bash
git clone https://github.com/<your-username>/pjme-electricity-demand-forecasting.git
cd pjme-electricity-demand-forecasting
pip install -r requirements.txt
jupyter notebook electricity_demand_forecasting.ipynb
```

Keep `pjm_hourly_est.csv` in the same folder as the notebook and run all cells from top to bottom.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow / Keras, Matplotlib, seaborn

## Author

<Sufyan Akhatar
  >
