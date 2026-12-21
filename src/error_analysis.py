from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_predictions() -> pd.DataFrame:
    candidates = [
        Path("results/predictions.parquet"),
        Path("results/raw_predictions.parquet"),
        Path("results/predictions.csv"),
    ]
    for p in candidates:
        if p.exists():
            print(f"Loading predictions from {p}")
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(
        "Raw predictions file not found in results/. "
        "Specify the exact path in load_predictions()."
    )


def compute_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    g = df.copy()
    g["err"] = g["y_pred"] - g["y_true"]
    g["abs_err"] = g["err"].abs()
    g["sq_err"] = g["err"] ** 2

    out = (
        g.groupby(group_cols, dropna=False)
        .agg(
            n=("y_true", "size"),
            mae=("abs_err", "mean"),
            rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
            bias=("err", "mean"),
        )
        .reset_index()
    )
    return out


def assign_season(ts: pd.Series) -> pd.Series:
    month = pd.to_datetime(ts, utc=True).dt.month
    return np.select(
        [
            month.isin([12, 1, 2]),
            month.isin([3, 4, 5]),
            month.isin([6, 7, 8]),
            month.isin([9, 10, 11]),
        ],
        ["winter", "spring", "summer", "autumn"],
        default="unknown",
    )


def main() -> None:
    df = load_predictions()
    out_dir = Path("results/error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    rename_map = {}
    if "horizon" in df.columns and "horizon_label" not in df.columns:
        rename_map["horizon"] = "horizon_label"
    if "timestamp" in df.columns and "timestamp_utc" not in df.columns:
        rename_map["timestamp"] = "timestamp_utc"
    if rename_map:
        df = df.rename(columns=rename_map)

    key_models = ["dlinear", "sarima_24", "ar_24", "gru", "lgbm", "persistence"]
    df_sub = df[df["model"].isin(key_models)].copy()

    h_col = "horizon_label" if "horizon_label" in df_sub.columns else "horizon_hours"

    if "fold" in df_sub.columns:
        by_fold = compute_metrics(df_sub, [h_col, "fold", "model"]).sort_values([h_col, "fold", "rmse"])
        by_fold.to_csv(out_dir / "by_fold.csv", index=False)
        print("\n=== By fold (RMSE on 168h / 7d) ===")
        mask_7d = by_fold[h_col].astype(str).isin(["7d", "168"])
        print(by_fold[mask_7d].to_string(index=False))

    df_sub["regime"] = pd.cut(
        df_sub["y_true"],
        bins=[-np.inf, 35.0, 100.0, np.inf],
        labels=["normal (<=35)", "elevated (35-100)", "smog_peak (>100)"],
    ).astype(str)
    by_regime = compute_metrics(df_sub, [h_col, "regime", "model"]).sort_values([h_col, "regime", "rmse"])
    by_regime.to_csv(out_dir / "by_regime.csv", index=False)
    print("\n=== By PM2.5 regime (smog_peak > 100) ===")
    print(by_regime[by_regime["regime"] == "smog_peak (>100)"].to_string(index=False))

    if "timestamp_utc" in df_sub.columns:
        df_sub["season"] = assign_season(df_sub["timestamp_utc"])
        by_season = compute_metrics(df_sub, [h_col, "season", "model"]).sort_values([h_col, "season", "mae"])
        by_season.to_csv(out_dir / "by_season.csv", index=False)
        print("\n=== By season (winter) ===")
        print(by_season[by_season["season"] == "winter"].to_string(index=False))

    print(f"\nDone. Tables saved to {out_dir}")


if __name__ == "__main__":
    main()
