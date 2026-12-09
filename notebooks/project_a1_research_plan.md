# Project A1: Multi-Horizon PM2.5 Forecasting Benchmark for Bishkek

## 1. Research Question
How accurately do modern time-series neural architectures (`DLinear`, `PatchTST`, `GRU`) forecast hourly $\text{PM}_{2.5}$ concentrations in Bishkek across **1-, 3-, and 7-day horizons** compared to gradient boosting (`LightGBM`) and classical baselines (`persistence`, `AR`, `SARIMA`) when incorporating ERA5 meteorological reanalysis data?

## 2. Hypothesis
- **H1 (Horizons and decomposition):** Through explicit trend-seasonal decomposition and patch-level representation, `DLinear` and `PatchTST` will outperform `LightGBM` and `GRU` on medium and long horizons (3 and 7 days), whereas `LightGBM` with engineered lag and weather features will remain competitive or superior at the 1-day horizon.
- **H2 (Skill decay and seed stability):** All models will achieve a positive skill score over `persistence` at the 1-day horizon, with skill decaying substantially by day 7; `DLinear` will exhibit lower variance across **5 random seeds** than `PatchTST` and `GRU`.

## 3. Data / Source
- **Target Variable ($\text{PM}_{2.5}$):** Hourly $\text{PM}_{2.5}$ concentration ($\mu\text{g/m}^3$) recorded at the U.S. Embassy monitoring station in Bishkek, retrieved from the **AirNow** archive (U.S. EPA / Department of State; cited per source requirements).
  - *Period:* `2023-01-01 00:00 UTC` to `2024-06-30 23:00 UTC` (**13,128** total hours).
  - *Data Quality:* **12,990** valid hourly records (98.95%) and **138** missing hours (1.05%) distributed across **36 gap episodes** (30 short gaps of 1–3 hours and 6 longer gaps up to 22 and 45 hours in March 2024). Short gaps ($\le 3$ hours) are interpolated strictly within train/test splits without future leakage; longer gaps remain `NaN` and are masked during training and evaluation.
- **Meteorological Covariates:** Hourly **ERA5** reanalysis (*ERA5 hourly data on single levels*, **Copernicus CDS**, Copernicus licence; cited as ECMWF/C3S) over the $0.25^\circ$ grid covering Bishkek (`[43.00° N, 74.25° E, 42.50° S, 75.00° E]`) for the identical period. Selected variables: 2m temperature (`2m_temperature`), 10m wind components (`10m_u_component_of_wind`, `10m_v_component_of_wind`), surface pressure (`surface_pressure`), and total precipitation (`total_precipitation`).

## 4. Metrics
All models are evaluated under a strict **walk-forward validation** scheme across **5 random seeds** (`seed` 0–4) separately for **1-, 3-, and 7-day horizons** (`24h`, `72h`, `168h`):
- **MAE** ($\mu\text{g/m}^3$): Mean Absolute Error, measuring typical forecast error magnitude without excessive sensitivity to extreme outliers.
- **RMSE** ($\mu\text{g/m}^3$): Root Mean Squared Error, penalizing large errors during severe winter smog episodes in Bishkek.
- **Skill Score vs. Persistence** ($\text{SS}_{\text{MAE}}$ and $\text{SS}_{\text{RMSE}}$): Relative improvement over the naive `persistence` baseline:
  $$\text{Skill Score} = 1 - \frac{\text{Error}_{\text{model}}}{\text{Error}_{\text{persistence}}}$$
- **Stability and Statistical Significance:** Mean and standard deviation (`mean ± std`) across 5 seeds, paired with the **Diebold–Mariano (DM)** test to assess whether accuracy differences between deep models (`DLinear`, `PatchTST`) and baselines (`LightGBM`, `GRU`) are statistically significant.

## 5. Risks
- **Extended sensor outages (22h and 45h gaps) and extreme winter smog spikes:**
  - *Mitigation:* Avoid linear interpolation across gaps longer than 3 hours to prevent artificial trend artifacts, mask windows with missing targets during metric calculation, and break down errors by season (heating vs. non-heating months).
- **Data leakage during preprocessing and feature engineering:**
  - *Mitigation:* Compute lag features, rolling statistics, and scaling parameters (`StandardScaler` / `RevIN`) strictly inside each walk-forward training window.
- **Overfitting and seed sensitivity of neural networks (`PatchTST`, `GRU`) on a single-city series:**
  - *Mitigation:* Evaluate all stochastic models across 5 fixed seeds, tune hyperparameters strictly on validation folds without touching the test set, and verify gains with Diebold–Mariano p-values.
- **External API rate limits and queue delays (AirNow / Copernicus CDS):**
  - *Mitigation:* Cache chunked downloads locally and store the merged, aligned dataset in Apache Parquet (`data/processed/`).

## 6. Timeline
- **Week 1 (Dec 8–11, 2026):** Set up repository and `environment.yml`, ingest and align hourly AirNow $\text{PM}_{2.5}$ and ERA5 weather data, audit gaps and splits, implement `src/metrics.py`, and run initial baselines (`persistence`, `AR`, `SARIMA`, `LightGBM`, `GRU`).
- **Week 2 (Dec 14–18, 2026):** Integrate and train `DLinear` and `PatchTST` within the walk-forward pipeline for 1-, 3-, and 7-day horizons across 5 seeds, aggregate `mean ± std` metrics, and run Diebold–Mariano tests (`results/baseline.csv`).
- **Week 3 (Dec 21–25, 2026):** Tune `DLinear` and `PatchTST` hyperparameters (lookback window, patch length, regularization), conduct error analysis across horizons, seasons, and ERA5 weather regimes, and complete reproducibility and peer-review checks.
- **Week 4 (Dec 28, 2026 – Jan 1, 2027):** Draft the ~1,500-word Results section with summary tables and diagnostic plots, cross-check all reported numbers against code outputs, update `README.md`, prepare the final presentation, and tag release `v1.0`.