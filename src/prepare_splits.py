from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

HORIZONS_HOURS: Dict[str, int] = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
}
MAX_HORIZON_HOURS: int = max(HORIZONS_HOURS.values())
SHORT_GAP_LIMIT: int = 3
DEFAULT_LOOKBACK_HOURS: int = 168
TIME_CANDIDATES: List[str] = ["timestamp_utc", "timestamp", "datetime", "date"]


def normalize_time_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    time_col = next((c for c in TIME_CANDIDATES if c in df.columns), None)

    if time_col is not None:
        ts = pd.to_datetime(df[time_col])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.set_index(ts.dt.floor("h"))
    else:
        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        df.index = idx.floor("h")

    df.index.name = "timestamp_utc"
    return df.sort_index()


def compute_hours_since_valid(is_valid: pd.Series) -> pd.Series:
    valid_arr = is_valid.to_numpy(dtype=bool)
    out = np.empty(len(valid_arr), dtype=np.int32)
    counter = 999_999
    for i, ok in enumerate(valid_arr):
        if ok:
            counter = 0
        else:
            counter += 1
        out[i] = counter
    return pd.Series(out, index=is_valid.index, name="hours_since_valid_pm25")


def impute_pm25_isolated(pm_raw: pd.Series, lookback_hours: int = DEFAULT_LOOKBACK_HOURS) -> pd.DataFrame:
    pm_raw = pm_raw.astype(float)
    pm_raw_valid = pm_raw.notna()

    pm_short_interp = pm_raw.interpolate(method="linear", limit=SHORT_GAP_LIMIT, limit_area="inside")
    pm_causal = pm_short_interp.ffill()
    is_missing_after_3h = pm_short_interp.isna().astype(np.uint8)

    long_gap_in_window = (
        is_missing_after_3h.rolling(window=lookback_hours, min_periods=lookback_hours).sum().fillna(1) > 0
    )

    return pd.DataFrame(
        {
            "pm25_raw": pm_raw,
            "pm25_raw_valid": pm_raw_valid,
            "pm25_short_interp": pm_short_interp,
            "pm25_causal": pm_causal,
            "pm25_is_missing_raw": (~pm_raw_valid).astype(np.uint8),
            "pm25_is_missing_after_3h": is_missing_after_3h,
            "hours_since_valid_pm25": compute_hours_since_valid(pm_raw_valid),
            f"input_clean_{lookback_hours}h": (~long_gap_in_window).to_numpy(dtype=bool),
        },
        index=pm_raw.index,
    )


def prepare_base_grid(df: pd.DataFrame, pm25_col: str = "pm25") -> pd.DataFrame:
    df = normalize_time_index(df)

    if df.index.has_duplicates:
        dups = df.index[df.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"Найдены дубликаты меток времени: {dups}")

    expected_idx = pd.date_range("2023-01-01 00:00:00", "2024-06-30 23:00:00", freq="1h")
    if len(df) != len(expected_idx) or not df.index.equals(expected_idx):
        diff_mask = df.index != expected_idx
        first_mismatch = list(zip(df.index[diff_mask][:3], expected_idx[diff_mask][:3]))
        raise ValueError(
            f"Ожидалась регулярная часовая сетка {len(expected_idx)} строк "
            f"(2023-01-01..2024-06-30), получено {len(df)} строк. "
            f"Первые расхождения: {first_mismatch}"
        )

    if pm25_col not in df.columns:
        raise KeyError(f"Колонка '{pm25_col}' не найдена. Доступные колонки: {list(df.columns)}")

    pm_raw = df[pm25_col].astype(float)
    pm_raw_valid = pm_raw.notna()
    df["pm25_raw"] = pm_raw
    df["pm25_raw_valid"] = pm_raw_valid

    for label, h in HORIZONS_HOURS.items():
        future_raw = pm_raw.shift(-h)
        future_valid = pm_raw_valid.shift(-h).fillna(False).to_numpy(dtype=bool)
        df[f"target_pm25_{label}"] = future_raw.where(future_valid, np.nan)
        df[f"target_valid_{label}"] = future_valid

    return df


def build_walk_forward_splits(
    df: pd.DataFrame,
    out_dir: Path,
    embargo_hours: int = MAX_HORIZON_HOURS,
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
) -> List[Dict[str, object]]:
    fold_specs = [
        ("fold_1", "2023-01-01 00:00:00", "2023-09-30 23:00:00", "2023-10-01 00:00:00", "2023-12-31 23:00:00"),
        ("fold_2", "2023-01-01 00:00:00", "2023-12-31 23:00:00", "2024-01-01 00:00:00", "2024-03-31 23:00:00"),
        ("fold_3", "2023-01-01 00:00:00", "2024-03-31 23:00:00", "2024-04-01 00:00:00", "2024-06-30 23:00:00"),
    ]

    folds_meta: List[Dict[str, object]] = []
    for name, tr_start, tr_end, te_start, te_end in fold_specs:
        tr_end_ts = pd.Timestamp(tr_end)
        te_start_ts = pd.Timestamp(te_start)
        effective_tr_end = min(tr_end_ts, te_start_ts - pd.Timedelta(hours=embargo_hours))

        train_df = df.loc[pd.Timestamp(tr_start) : effective_tr_end].copy()
        test_df = df.loc[te_start_ts : pd.Timestamp(te_end)].copy()

        train_imp = impute_pm25_isolated(train_df["pm25_raw"], lookback_hours=lookback_hours)
        test_imp = impute_pm25_isolated(test_df["pm25_raw"], lookback_hours=lookback_hours)

        for col in train_imp.columns:
            train_df[col] = train_imp[col]
            test_df[col] = test_imp[col]

        for label, h in HORIZONS_HOURS.items():
            in_bounds = (test_df.index + pd.Timedelta(hours=h)) <= pd.Timestamp(te_end)
            test_df[f"target_valid_{label}"] = test_df[f"target_valid_{label}"] & in_bounds
            test_df[f"target_pm25_{label}"] = test_df[f"target_pm25_{label}"].where(
                test_df[f"target_valid_{label}"], np.nan
            )

        fold_dir = out_dir / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(fold_dir / "train.parquet")
        test_df.to_parquet(fold_dir / "test.parquet")

        valid_counts = {
            f"test_valid_{lbl}": int(test_df[f"target_valid_{lbl}"].sum()) for lbl in HORIZONS_HOURS
        }
        folds_meta.append(
            {
                "name": name,
                "train_start": str(train_df.index[0]),
                "train_end_effective": str(train_df.index[-1]),
                "embargo_hours": embargo_hours,
                "test_start": str(test_df.index[0]),
                "test_end": str(test_df.index[-1]),
                "n_train_rows": len(train_df),
                "n_test_rows": len(test_df),
                **valid_counts,
            }
        )

    return folds_meta


def main() -> None:
    input_path = Path("data/processed/bishkek_pm25_era5_merged.parquet")
    out_dir = Path("data/processed/splits_a1")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)
    base_df = prepare_base_grid(df, pm25_col="pm25")
    base_df.to_parquet(out_dir / "bishkek_pm25_era5_base.parquet")

    folds_meta = build_walk_forward_splits(
        base_df,
        out_dir=out_dir,
        embargo_hours=MAX_HORIZON_HOURS,
        lookback_hours=DEFAULT_LOOKBACK_HOURS,
    )
    with open(out_dir / "walk_forward_folds.json", "w", encoding="utf-8") as f:
        json.dump(folds_meta, f, indent=2, ensure_ascii=False)

    print(f"Базовая сетка сохранена: {len(base_df)} ч, исходных пропусков PM2.5: {(~base_df['pm25_raw_valid']).sum()}")
    for meta in folds_meta:
        print(
            f"{meta['name']}: train={meta['train_start']}..{meta['train_end_effective']} ({meta['n_train_rows']} ч) | "
            f"embargo={meta['embargo_hours']} ч | test={meta['test_start']}..{meta['test_end']} ({meta['n_test_rows']} ч) | "
            f"valid targets: 1d={meta['test_valid_1d']}, 3d={meta['test_valid_3d']}, 7d={meta['test_valid_7d']}"
        )


if __name__ == "__main__":
    main()