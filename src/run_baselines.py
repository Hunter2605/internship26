from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX

from metrics import evaluate_forecast, save_predictions

HORIZONS: Dict[str, int] = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
}


def fit_predict_ar(train_series: pd.Series, n_test: int, horizon: int, lags: int = 24) -> np.ndarray:
    y_tr = train_series.dropna().to_numpy(dtype=np.float64)
    model = AutoReg(y_tr, lags=min(lags, max(1, len(y_tr) // 4))).fit()
    fcast = model.forecast(steps=horizon)
    val = float(fcast[-1]) if np.isfinite(fcast[-1]) else float(y_tr[-1])
    return np.full(n_test, val, dtype=np.float64)


def fit_predict_sarima(train_series: pd.Series, n_test: int, horizon: int) -> np.ndarray:
    y_tr = train_series.dropna().to_numpy(dtype=np.float64)[-1440:]
    mod = SARIMAX(
        y_tr,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 0, 24),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = mod.fit(disp=False)
    fcast = res.forecast(steps=horizon)
    val = float(fcast[-1]) if np.isfinite(fcast[-1]) else float(y_tr[-1])
    return np.full(n_test, val, dtype=np.float64)


def main() -> None:
    splits_dir = Path("data/processed/splits_a1")
    results_path = Path("results/baseline.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    folds_meta = json.loads((splits_dir / "walk_forward_folds.json").read_text(encoding="utf-8"))
    rows: List[dict] = []
    pred_dfs: List[pd.DataFrame] = []

    for fold in folds_meta:
        fold_name = str(fold["name"])
        train_df = pd.read_parquet(splits_dir / fold_name / "train.parquet")
        test_df = pd.read_parquet(splits_dir / fold_name / "test.parquet")

        pm_train = train_df["pm25_causal"].astype(np.float64)
        pm_test_now = test_df["pm25_causal"].to_numpy(dtype=np.float64)

        for label, h in HORIZONS.items():
            valid_mask = test_df[f"target_valid_{label}"].to_numpy(dtype=bool)
            y_true_all = test_df[f"target_pm25_{label}"].to_numpy(dtype=np.float64)

            y_true = y_true_all[valid_mask]
            y_pers = pm_test_now[valid_mask]
            ts_valid = pd.to_datetime(test_df.index[valid_mask], utc=True)

            res_pers = evaluate_forecast(
                y_true=y_true,
                y_pred=y_pers,
                y_persistence=y_pers,
                model_name="persistence",
                horizon_hours=h,
                seed=0,
            )
            res_pers["fold"] = fold_name
            res_pers["horizon_label"] = label
            rows.append(res_pers)

            ar_pred_all = fit_predict_ar(pm_train, n_test=len(test_df), horizon=h, lags=24)
            res_ar = evaluate_forecast(
                y_true=y_true,
                y_pred=ar_pred_all[valid_mask],
                y_persistence=y_pers,
                model_name="ar_24",
                horizon_hours=h,
                seed=0,
            )
            res_ar["fold"] = fold_name
            res_ar["horizon_label"] = label
            rows.append(res_ar)

            sarima_pred_all = fit_predict_sarima(pm_train, n_test=len(test_df), horizon=h)
            res_sarima = evaluate_forecast(
                y_true=y_true,
                y_pred=sarima_pred_all[valid_mask],
                y_persistence=y_pers,
                model_name="sarima_24",
                horizon_hours=h,
                seed=0,
            )
            res_sarima["fold"] = fold_name
            res_sarima["horizon_label"] = label
            rows.append(res_sarima)

            for m_name, m_pred in [
                ("persistence", y_pers),
                ("ar_24", ar_pred_all[valid_mask]),
                ("sarima_24", sarima_pred_all[valid_mask]),
            ]:
                pred_dfs.append(pd.DataFrame({
                    "fold": fold_name,
                    "horizon_label": label,
                    "model": m_name,
                    "seed": 0,
                    "timestamp_utc": ts_valid,
                    "y_true": y_true,
                    "y_pred": m_pred,
                }))

    df_out = pd.DataFrame(rows)
    df_out.to_csv(results_path, index=False)
    save_predictions(pd.concat(pred_dfs, ignore_index=True), ["persistence", "ar_24", "sarima_24"])
    print(f"Сохранено {len(df_out)} строк метрик в {results_path}")
    print(df_out[["fold", "horizon_label", "model", "mae", "rmse", "skill_mae_vs_persistence"]].to_string(index=False))


if __name__ == "__main__":
    main()