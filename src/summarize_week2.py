from __future__ import annotations

from pathlib import Path
import pandas as pd

def main() -> None:
    df = pd.read_csv(Path("results/baseline.csv"))
    metric_cols = ["mae", "rmse", "skill_mae_vs_persistence", "skill_rmse_vs_persistence"]
    summary = (
        df.groupby(["horizon_hours", "model"], dropna=False)[metric_cols]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index().sort_values(["horizon_hours", "mae_mean"])

    out_path = Path("results/week2_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"Сохранена сводка Week 2 в {out_path}:\n")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
