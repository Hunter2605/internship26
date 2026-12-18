from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from features import add_causal_features
from metrics import evaluate_forecast, save_predictions, summarize_across_seeds

HORIZONS: Dict[str, int] = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
}
SEEDS: List[int] = [0, 1, 2, 3, 4]


def build_lgbm_model(seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50_000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def main() -> None:
    splits_dir = Path("data/processed/splits_a1")
    results_path = Path("results/baseline.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    folds_meta = json.loads((splits_dir / "walk_forward_folds.json").read_text(encoding="utf-8"))
    new_rows: List[dict] = []
    pred_dfs: List[pd.DataFrame] = []

    for fold in folds_meta:
        fold_name = str(fold["name"])
        train_raw = pd.read_parquet(splits_dir / fold_name / "train.parquet")
        test_raw = pd.read_parquet(splits_dir / fold_name / "test.parquet")

        train_feat, feature_cols = add_causal_features(train_raw)
        test_feat, _ = add_causal_features(test_raw)

        # Базовая каузальная история для persistence-ориентира
        pm_test_now = test_feat["pm25_causal"].to_numpy(dtype=np.float64)

        for label, h in HORIZONS.items():
            target_col = f"target_pm25_{label}"
            valid_col = f"target_valid_{label}"

            tr_valid = (
                test_mask_train := train_feat[valid_col].to_numpy(dtype=bool)
                & np.isfinite(train_feat[target_col].to_numpy(dtype=np.float64))
            )
            X_train = train_feat.loc[test_mask_train, feature_cols]
            y_train = train_feat.loc[test_mask_train, target_col].to_numpy(dtype=np.float64)

            te_valid = (
                test_feat[valid_col].to_numpy(dtype=bool)
                & np.isfinite(test_feat[target_col].to_numpy(dtype=np.float64))
            )
            X_test = test_feat.loc[te_valid, feature_cols]
            y_true = test_feat.loc[te_valid, target_col].to_numpy(dtype=np.float64)
            y_pers = pm_test_now[te_valid]
            ts_valid = pd.to_datetime(test_feat.index[te_valid], utc=True)

            for seed in SEEDS:
                model = build_lgbm_model(seed=seed)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                res = evaluate_forecast(
                    y_true=y_true,
                    y_pred=y_pred,
                    y_persistence=y_pers,
                    model_name="lgbm",
                    horizon_hours=h,
                    seed=seed,
                )
                res["fold"] = fold_name
                res["horizon_label"] = label
                new_rows.append(res)
                pred_dfs.append(pd.DataFrame({
                    "fold": fold_name,
                    "horizon_label": label,
                    "model": "lgbm",
                    "seed": seed,
                    "timestamp_utc": ts_valid,
                    "y_true": y_true,
                    "y_pred": y_pred,
                }))

    df_new = pd.DataFrame(new_rows)

    if results_path.exists():
        df_existing = pd.read_csv(results_path)
        # Удаляем прошлые запуски lgbm, если скрипт перезапускается, сохраняя остальные модели
        if {"model", "fold", "horizon_label", "seed"}.issubset(df_existing.columns):
            mask_replace = (df_existing["model"] == "lgbm")
            df_combined = pd.concat([df_existing[~mask_replace], df_new], ignore_index=True)
        else:
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(results_path, index=False)
    save_predictions(pd.concat(pred_dfs, ignore_index=True), ["lgbm"])

    summary = summarize_across_seeds(df_new)
    print(f"Добавлено {len(df_new)} строк LightGBM в {results_path}")
    print("\nСводка LightGBM по горизонтам (усреднение по фолдам и сидам 0..4):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()