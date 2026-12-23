from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from metrics import diebold_mariano_test


def find_dm_file() -> Path | None:
    for p in [
        Path("results/dm_tests.csv"),
        Path("results/diebold_mariano.csv"),
        Path("results/dm_summary.csv"),
    ]:
        if p.exists():
            return p
    return None


def main() -> None:
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    w2_path = Path("results/week2_summary.csv")
    if w2_path.exists():
        w2 = pd.read_csv(w2_path)
        horizons = sorted(w2["horizon_hours"].unique())
        fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 4.5), sharey=False)
        if len(horizons) == 1:
            axes = [axes]
        for ax, h in zip(axes, horizons):
            sub = w2[w2["horizon_hours"] == h].sort_values("mae_mean")
            y_pos = np.arange(len(sub))
            ax.barh(y_pos, sub["mae_mean"], xerr=sub["mae_std"], capsize=3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sub["model"])
            ax.invert_yaxis()
            ax.set_xlabel("MAE (± std)")
            ax.set_title(f"Horizon {h}h")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_dir / "benchmark_mae_rmse.png", dpi=200)
        plt.close()
        print("Saved benchmark_mae_rmse.png")

    reg_path = Path("results/error_analysis/by_regime.csv")
    if reg_path.exists():
        reg = pd.read_csv(reg_path)
        smog = reg[reg["regime"] == "smog_peak (>100)"]
        if not smog.empty:
            h_col = "horizon_label" if "horizon_label" in smog.columns else "horizon_hours"
            piv = smog.pivot(index="model", columns=h_col, values="bias")
            ax = piv.plot(kind="barh", figsize=(8, 4.8))
            ax.axvline(0.0, color="black", linewidth=1)
            ax.set_xlabel("Bias (y_pred - y_true)")
            ax.set_title("Smog Peak (>100) Bias by Horizon")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(fig_dir / "regime_bias_smog.png", dpi=200)
            plt.close()
            print("Saved regime_bias_smog.png")

    dm_path = find_dm_file()
    if dm_path is not None:
        dm = pd.read_csv(dm_path)
    elif Path("results/predictions.parquet").exists():
        preds = pd.read_parquet("results/predictions.parquet")
        ens = preds.groupby(["fold", "horizon_label", "model", "timestamp_utc"], as_index=False)[["y_true", "y_pred"]].mean()
        sub_h = ens[ens["horizon_label"].astype(str).isin(["7d", "168"])]
        models = ["dlinear", "sarima_24", "ar_24", "gru", "lgbm", "persistence"]
        models = [m for m in models if m in sub_h["model"].unique()]
        dm_rows = []
        for m1 in models:
            d1 = sub_h[sub_h["model"] == m1][["fold", "timestamp_utc", "y_true", "y_pred"]].rename(columns={"y_pred": "p1"})
            for m2 in models:
                if m1 == m2:
                    dm_rows.append({"model_1": m1, "model_2": m2, "horizon_label": "7d", "p_value": 1.0})
                    continue
                d2 = sub_h[sub_h["model"] == m2][["fold", "timestamp_utc", "y_pred"]].rename(columns={"y_pred": "p2"})
                merged = d1.merge(d2, on=["fold", "timestamp_utc"], how="inner").sort_values(["fold", "timestamp_utc"])
                _, p_val = diebold_mariano_test(merged["y_true"], merged["p1"], merged["p2"], horizon_hours=168, loss="mae")
                dm_rows.append({"model_1": m1, "model_2": m2, "horizon_label": "7d", "p_value": p_val})
        dm = pd.DataFrame(dm_rows)
    else:
        dm = None

    if dm is not None:
        p_col = next((c for c in ["p_value", "pvalue", "dm_pvalue"] if c in dm.columns), None)
        m1_col = next((c for c in ["model_1", "model_a", "lhs"] if c in dm.columns), None)
        m2_col = next((c for c in ["model_2", "model_b", "rhs"] if c in dm.columns), None)
        if p_col and m1_col and m2_col:
            h_col = "horizon_label" if "horizon_label" in dm.columns else ("horizon_hours" if "horizon_hours" in dm.columns else None)
            sub = dm[dm[h_col].astype(str).isin(["7d", "168"])] if h_col else dm
            mat = sub.pivot_table(index=m1_col, columns=m2_col, values=p_col, aggfunc="min")
            arr = mat.to_numpy(dtype=float, copy=True)
            if arr.shape[0] == arr.shape[1]:
                np.fill_diagonal(arr, np.nan)
            cmap = plt.get_cmap("viridis_r").copy()
            cmap.set_bad("#e5e7eb")
            fig, ax = plt.subplots(figsize=(6.5, 5))
            im = ax.imshow(arr, vmin=0.0, vmax=1.0, cmap=cmap)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    val = arr[i, j]
                    if np.isfinite(val):
                        txt = "<0.001" if val < 0.001 else f"{val:.2f}"
                        color = "white" if val > 0.5 else "black"
                        ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)
            ax.set_xticks(range(len(mat.columns)))
            ax.set_xticklabels(mat.columns, rotation=30, ha="right")
            ax.set_yticks(range(len(mat.index)))
            ax.set_yticklabels(mat.index)
            plt.colorbar(im, ax=ax, label="DM p-value")
            ax.set_title("Diebold–Mariano p-values (168h / 7d, HAC)")
            plt.tight_layout()
            plt.savefig(fig_dir / "dm_pvalues_heatmap.png", dpi=200)
            plt.close()
            src_label = dm_path.name if dm_path is not None else "predictions.parquet"
            print(f"Saved dm_pvalues_heatmap.png (from {src_label})")


if __name__ == "__main__":
    main()
