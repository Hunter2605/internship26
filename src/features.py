from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PM_LAGS: List[int] = [1, 2, 3, 6, 12, 24, 48, 72, 168]
PM_ROLL_WINDOWS: List[int] = [6, 24, 72, 168]
METEO_COLS: List[str] = ["temp_c", "wind_speed_ms", "wind_dir_deg", "pressure_hpa"]
METEO_LAGS: List[int] = [1, 3, 6, 24]
METEO_ROLL_WINDOWS: List[int] = [6, 24]


def add_causal_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    if "timestamp_utc" in out.columns:
        ts = pd.to_datetime(out["timestamp_utc"])
    else:
        ts = pd.to_datetime(out.index)

    hour = ts.dt.hour.to_numpy(dtype=np.float64)
    dow = ts.dt.dayofweek.to_numpy(dtype=np.float64)
    doy = ts.dt.dayofyear.to_numpy(dtype=np.float64)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["is_weekend"] = (dow >= 5).astype(np.float64)

    feature_cols: List[str] = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
    ]

    if "pm25_is_missing_raw" in out.columns:
        out["pm25_is_missing_raw_f"] = out["pm25_is_missing_raw"].astype(np.float64)
        feature_cols.append("pm25_is_missing_raw_f")
    if "hours_since_valid_pm25" in out.columns:
        out["hours_since_valid_pm25_f"] = out["hours_since_valid_pm25"].astype(np.float64)
        feature_cols.append("hours_since_valid_pm25_f")

    base_pm = out["pm25_causal"].astype(np.float64)
    for lag in PM_LAGS:
        col_name = f"pm25_lag_{lag}h"
        out[col_name] = base_pm.shift(lag)
        feature_cols.append(col_name)

    for win in PM_ROLL_WINDOWS:
        roll = base_pm.rolling(window=win, min_periods=max(1, win // 2))
        mean_col = f"pm25_roll_mean_{win}h"
        std_col = f"pm25_roll_std_{win}h"
        out[mean_col] = roll.mean()
        out[std_col] = roll.std()
        feature_cols.extend([mean_col, std_col])

    out["pm25_diff_1h"] = base_pm - base_pm.shift(1)
    out["pm25_diff_24h"] = base_pm - base_pm.shift(24)
    feature_cols.extend(["pm25_diff_1h", "pm25_diff_24h"])

    available_meteo = [c for c in METEO_COLS if c in out.columns]
    for col in available_meteo:
        s = out[col].astype(np.float64)
        if col == "wind_dir_deg" and "wind_speed_ms" in out.columns:
            rad = np.deg2rad(s)
            spd = out["wind_speed_ms"].astype(np.float64)
            out["wind_u_calc"] = -spd * np.sin(rad)
            out["wind_v_calc"] = -spd * np.cos(rad)
            feature_cols.extend(["wind_u_calc", "wind_v_calc"])
            for lag in METEO_LAGS:
                for comp in ("wind_u_calc", "wind_v_calc"):
                    c_lag = f"{comp}_lag_{lag}h"
                    out[c_lag] = out[comp].shift(lag)
                    feature_cols.append(c_lag)
            continue

        out[col] = s
        feature_cols.append(col)
        for lag in METEO_LAGS:
            c_lag = f"{col}_lag_{lag}h"
            out[c_lag] = s.shift(lag)
            feature_cols.append(c_lag)
        for win in METEO_ROLL_WINDOWS:
            c_mean = f"{col}_roll_mean_{win}h"
            out[c_mean] = s.rolling(window=win, min_periods=max(1, win // 2)).mean()
            feature_cols.append(c_mean)

    feature_cols = list(dict.fromkeys(feature_cols))
    return out, feature_cols


def scale_fold_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scaler = StandardScaler()
    tr_scaled = train_df.copy()
    te_scaled = test_df.copy()

    tr_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float64))
    te_scaled[feature_cols] = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
    return tr_scaled, te_scaled


if __name__ == "__main__":
    sample_path = Path("data/processed/splits_a1/fold_1/train.parquet")
    if sample_path.exists():
        df_test = pd.read_parquet(sample_path)
        feat_df, cols = add_causal_features(df_test)
        print(f"Сформировано признаков: {len(cols)}, строк: {len(feat_df)}")