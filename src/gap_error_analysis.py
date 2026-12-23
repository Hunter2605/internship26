from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_predictions() -> pd.DataFrame:
    for p in [
        Path("results/predictions.parquet"),
        Path("results/raw_predictions.parquet"),
        Path("results/predictions.csv"),
    ]:
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError("Predictions file not found in results/.")


def main() -> None:
    df = load_predictions().copy()
    if "timestamp" in df.columns and "timestamp_utc" not in df.columns:
        df = df.rename(columns={"timestamp": "timestamp_utc"})
    if "horizon" in df.columns and "horizon_label" not in df.columns:
        df = df.rename(columns={"horizon": "horizon_label"})

    out_dir = Path("results/error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    if "timestamp_utc" not in df.columns:
        print("Missing timestamp_utc; skipping gap alignment.")
        return

    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    grid_ts = np.sort(df["ts"].drop_duplicates().to_numpy())
    diffs_h = np.diff(grid_ts) / np.timedelta64(1, "h")

    gap_idx = np.where(diffs_h >= 20.0)[0]
    gaps = [
        (pd.Timestamp(grid_ts[i]), pd.Timestamp(grid_ts[i + 1]), float(diffs_h[i]))
        for i in gap_idx
    ]

    if not gaps:
        print("No large gaps (>=20h) found in prediction coverage.")
        return

    rows = []
    h_col = "horizon_label" if "horizon_label" in df.columns else "horizon_hours"
    for g_start, g_end, gap_h in gaps:
        for win_h in (24, 72):
            win = df[
                ((df["ts"] >= g_start - pd.Timedelta(hours=win_h)) & (df["ts"] < g_start))
                | ((df["ts"] > g_end) & (df["ts"] <= g_end + pd.Timedelta(hours=win_h)))
            ].copy()
            if win.empty:
                continue
            win["err"] = win["y_pred"] - win["y_true"]
            grp = (
                win.groupby([h_col, "model"], dropna=False)
                .agg(
                    n=("y_true", "size"),
                    mae=("err", lambda s: float(np.abs(s).mean())),
                    rmse=("err", lambda s: float(np.sqrt(np.mean(s**2)))),
                    bias=("err", "mean"),
                )
                .reset_index()
            )
            grp["gap_start"] = g_start.isoformat()
            grp["gap_hours"] = gap_h
            grp["window_h"] = win_h
            rows.append(grp)

    if rows:
        res = pd.concat(rows, ignore_index=True)
        out_path = out_dir / "around_gaps.csv"
        res.to_csv(out_path, index=False)
        print(f"Saved {len(res)} rows to {out_path}")
        print(res.sort_values(["gap_hours", "window_h", h_col, "rmse"]).head(25).to_string(index=False))
    else:
        print("No rows found in windows around gaps.")


if __name__ == "__main__":
    main()
