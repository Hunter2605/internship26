# bishkek-pm25-a1

Multi-horizon hourly PM2.5 forecasting benchmark for Bishkek (`2023-01-01` to `2024-06-30`) combining AirNow observations with Copernicus ERA5 meteorological reanalysis.

- **Horizons:** `24h` (`1d`), `72h` (`3d`), `168h` (`7d`)
- **Validation:** 3 expanding walk-forward folds with a `168h` embargo and split-isolated gap handling
- **Models:** `persistence`, `ar_24`, `sarima_24`, `lgbm`, `gru`, `dlinear`, `patchtst`
- **Full report:** [REPORT.md](REPORT.md)
- **Benchmark notebook:** [notebooks/bishkek_pm25_a1_benchmark.ipynb](notebooks/bishkek_pm25_a1_benchmark.ipynb)
- **Frozen release:** `v1.0.1`

## Project Structure

```text
bishkek-pm25-a1/
├── data/
│   ├── raw/                  # Raw AirNow JSON & ERA5 NetCDF files (gitignored)
│   └── processed/            # Hourly grids, merged dataset, walk-forward splits
│       ├── check.py
│       ├── merge.py
│       └── splits_a1/
├── notebooks/
│   └── bishkek_pm25_a1_benchmark.ipynb
├── results/
│   ├── baseline.csv          # 207 runs (7 models × 3 folds × 3 horizons, 5 seeds for ML/DL)
│   ├── week2_summary.csv     # Mean ± std and skill scores vs. persistence
│   ├── predictions.parquet   # Aligned hourly predictions (412,599 rows)
│   ├── ablation_dlinear.csv  # Separate DLinear lookback/loss ablation (405 rows)
│   ├── error_analysis/       # by_fold, by_regime, by_season, around_gaps CSVs
│   └── figures/              # Final PNG charts
├── src/                      # Data prep, features, modeling, DM tests, analysis, plots
├── environment.yml
├── REPORT.md
└── README.md
```

## Setup

Python 3.12 with a virtual environment or Conda:

```bash
conda env create -f environment.yml
conda activate bishkek-pm25-a1
```

Or with `venv` / `pip`:

```bash
python -m venv .venv
source .venv/Scripts/activate   # PowerShell: .\.venv\Scripts\Activate.ps1
pip install numpy pandas scipy scikit-learn matplotlib pyarrow requests statsmodels lightgbm xarray h5netcdf cdsapi torch neuralforecast darts jupyter ipykernel
```

*(For GPU training with PyTorch, install the `torch` wheel matching your CUDA driver from https://pytorch.org.)*

Note: `fetch_airnow_pm25.py` requires the `AIRNOW_API_KEY` environment variable, and `fetch_era5_bishkek.py` requires a configured `~/.cdsapirc` file. Processed datasets and splits are already committed under `data/processed/`.

## Reproducing the Results

Run from the repository root:

```bash
# 1. Build walk-forward splits (optional if using committed splits_a1/)
python src/prepare_splits.py

# 2. Frozen benchmark (v1.0.1)
python src/run_baselines.py
python src/run_lgbm.py
python src/run_gru.py
python src/run_dlinear_patchtst.py
python src/summarize_week2.py

# 3. DLinear ablation (separate from v1.0.1)
python src/ablation_dlinear.py

# 4. Error analysis & figures
python src/error_analysis.py
python src/gap_error_analysis.py
python src/make_final_plots.py
```

To re-execute the summary notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/bishkek_pm25_a1_benchmark.ipynb
```

## Key Outputs

- `results/baseline.csv` — per-fold, per-seed metrics for all 7 models (`207` rows, `0` duplicates)
- `results/week2_summary.csv` — aggregated `MAE`/`RMSE` (`mean ± std`) and persistence skill scores (`21` rows)
- `results/predictions.parquet` — aligned raw predictions used for Diebold–Mariano (HAC) tests
- `results/ablation_dlinear.csv` — controlled DLinear ablation (`lookback`: `96h`/`168h`/`336h`, `loss`: `huber_15`/`huber_5`/`l1`)
- `results/error_analysis/` — breakdowns by fold, PM2.5 regime, season, and around missing-data gaps
- `results/figures/` — `benchmark_mae_rmse.png`, `regime_bias_smog.png`, `dm_pvalues_heatmap.png`
