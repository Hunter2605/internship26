# Multi-Horizon Hourly PM2.5 Forecasting Benchmark for Bishkek (Task A1)

**Author:** Menishov Hantemir 
**Repository / Release:** `bishkek-pm25-a1` (`v1.0.1`)  
**Date:** December 2026

---

## 1. Setup & Data

We evaluate classical, tree-based, and neural models for hourly PM2.5 forecasting in Bishkek at **24h (`1d`)**, **72h (`3d`)**, and **168h (`7d`)** horizons.

- **Dataset:** 13,128 hourly rows (`2023-01-01` to `2024-06-30`) merging AirNow PM2.5 measurements with Copernicus ERA5 meteorological reanalysis.
- **Validation:** 3 expanding walk-forward folds (`fold_1`, `fold_2`, `fold_3`) with a **168-hour embargo** between train and test.
- **Gaps:** Short gaps (`<= 3h`) are interpolated strictly inside each split; longer gaps (including 45h and 22h March gaps) are masked via `target_valid_{1d,3d,7d}`.
- **Features:** 59 causal features, scaled with `StandardScaler` fit only on each fold's training set.
- **Metrics:** `MAE`, `RMSE`, skill scores vs. `persistence`, and pairwise Diebold–Mariano (DM) tests with Newey–West (HAC) variance correction.

---

## 2. Frozen Benchmark Results (`v1.0.1`, 207 Runs)

Seven models (`persistence`, `ar_24`, `sarima_24`, `lgbm`, `gru`, `dlinear`, `patchtst`) were evaluated across 3 folds and 3 horizons. ML/DL models were run with 5 seeds (`0–4`). No duplicate runs exist in `results/baseline.csv`.

| Horizon | Best MAE | Best RMSE | Notes |
| :--- | :--- | :--- | :--- |
| **24h (`1d`)** | `ar_24` (`14.71`) | `dlinear` (`49.09`) | `sarima_24` (`15.99`) and `dlinear` (`16.27`) are close on MAE. |
| **72h (`3d`)** | `sarima_24` (`16.33`) | `dlinear` (`48.72`) | `ar_24` (`17.32`) and `dlinear` (`17.55`) remain competitive with positive skill scores. |
| **168h (`7d`)** | `sarima_24` (`16.81`) | `dlinear` (`50.32`) | `dlinear` (`18.64`) is second on MAE; `gru`, `lgbm`, and `patchtst` fall behind `persistence`. |

- **DLinear stabilization:** Input clamping, normalization, gradient clipping, and lighter projections fixed earlier numerical instability, making `dlinear` the strongest neural model across all horizons.
- **Statistical testing:** Raw hourly predictions were saved for all 7 models and compared via pairwise HAC DM tests (`results/figures/dm_pvalues_heatmap.png`).

![Benchmark MAE (± std) by Horizon](results/figures/benchmark_mae_rmse.png)

---

## 3. DLinear Ablation (Separate from `v1.0.1`)

To test whether `dlinear` MAE improves without changing splits or masks, we ran a separate 5-seed ablation over 3 lookback windows (`96h`, `168h`, `336h`) and 3 losses (`huber_15`, `huber_5`, `l1`).

| Horizon | Best Config | MAE (`mean ± std`) | RMSE (`mean ± std`) | Skill MAE / RMSE | Ref `lb168_huber_15` (MAE / RMSE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **24h (`1d`)** | `dlinear_lb96_l1` | `17.08 ± 6.85` | `48.92 ± 4.61` | `+0.225` / `+0.427` | `17.80` / `49.75` |
| **72h (`3d`)** | `dlinear_lb96_l1` | `17.49 ± 6.79` | `49.77 ± 4.54` | `+0.278` / `+0.433` | `18.30` / `49.04` |
| **168h (`7d`)** | `dlinear_lb336_l1` | `17.12 ± 7.66` | `49.82 ± 3.86` | `+0.264` / `+0.280` | `18.57` / `50.41` |

- `l1` beat `huber_5` and `huber_15` on MAE in all 9 `(lookback, horizon)` pairs with little change in RMSE.
- Shorter lookback (`96h`) worked best at `24h` and `72h`, while `336h` improved `168h` MAE (`17.12` vs `18.57`).

---

## 4. Error Analysis & Limitations

- **Winter:** `dlinear` kept near-zero bias (`-1.61` at `1d`, `-0.48` at `3d`, `-3.20` at `7d`) and low RMSE (`48.82`, `50.72`, `40.44`), while `sarima_24` systematically underpredicted (`-28.20` to `-31.46`) and `gru`/`lgbm` overpredicted at `7d` (`+29.84` / `+41.31`).
- **Smog peaks (`PM2.5 > 100`):** All models underpredicted extreme peaks. `lgbm` had the lowest `1d` peak error (`MAE 70.92`, `RMSE 79.66`, `bias -61.69`), and `gru`/`lgbm` led at `3d`/`7d` (`MAE ~85–90`). `ar_24`, `sarima_24`, and `dlinear` had the largest negative bias (`-103` to `-141`).
- **Fold stability (`7d`):** `ar_24` and `dlinear` were consistent across folds (`fold_1`: `49.71 / 51.69`, `fold_2`: `45.27 / 46.50`, `fold_3`: `dlinear` `52.77`), whereas `lgbm` degraded on `fold_1` (`RMSE 95.74`) and `fold_2` (`77.11`).
- **Around gaps (`around_gaps.csv`, `gap_hours = 25.0`, `±24h`):** Around the March gap (`2024-03-30`), `1d` MAE stayed low (`persistence` `4.05`, `ar_24` `4.36`, `dlinear` `4.42`). Around the December gap (`2023-12-30`), errors spiked (`MAE 24.00–33.05`) with strong negative bias in `sarima_24` (`-32.63`), `ar_24` (`-23.30`), and `persistence` (`-22.20`).
- **Sample counts:** Multi-seed models (`dlinear`, `gru`, `lgbm`) aggregate 5 seeds in error-breakdown tables (`n` is 5× single-run baselines like `ar_24`, `sarima_24`, and `persistence`).

![Smog Peak (>100) Bias by Horizon](results/figures/regime_bias_smog.png)
![Diebold–Mariano p-values (168h / 7d, HAC)](results/figures/dm_pvalues_heatmap.png)

---

## 5. Reproducibility

- **Release & Notebook:** Tagged release `v1.0.1` contains the benchmark notebook, summary tables, raw predictions, and DM test outputs.
- **Week 3 Scripts:**
  - `src/ablation_dlinear.py` → `results/ablation_dlinear.csv`
  - `src/error_analysis.py` → `results/error_analysis/{by_fold,by_regime,by_season}.csv`
  - `src/gap_error_analysis.py` → `results/error_analysis/around_gaps.csv`
  - `src/make_final_plots.py` → `results/figures/`
