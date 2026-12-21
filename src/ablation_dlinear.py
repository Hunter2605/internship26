from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from features import add_causal_features, scale_fold_features
from metrics import evaluate_forecast, summarize_across_seeds
from run_dlinear_patchtst import DLinearForecaster, build_sequences

HORIZONS: Dict[str, int] = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
}
SEEDS: List[int] = [0, 1, 2, 3, 4]
LOOKBACKS: List[int] = [96, 168, 336]
LOSS_NAMES: List[str] = ["huber_15", "huber_5", "l1"]

BATCH_SIZE: int = 128
EPOCHS: int = 15
LR: float = 3e-4
WEIGHT_DECAY: float = 1e-2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_criterion(loss_name: str) -> nn.Module:
    if loss_name == "huber_15":
        return nn.HuberLoss(delta=15.0)
    if loss_name == "huber_5":
        return nn.HuberLoss(delta=5.0)
    if loss_name == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unknown loss function: {loss_name}")


def train_and_predict_dlinear(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    loss_name: str,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    set_seed(seed)
    model = DLinearForecaster(
        seq_len=X_tr.shape[1],
        num_channels=X_tr.shape[2],
        kernel_size=25,
        dropout=0.2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = make_criterion(loss_name)

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        te_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_te)),
            batch_size=BATCH_SIZE * 2,
            shuffle=False,
        )
        for (xb,) in te_loader:
            xb = xb.to(device)
            preds.append(model(xb).cpu().numpy())

    return np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float64)


def main() -> None:
    splits_dir = Path("data/processed/splits_a1")
    out_path = Path("results/ablation_dlinear.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device for DLinear ablation: {device}")

    folds_meta = json.loads((splits_dir / "walk_forward_folds.json").read_text(encoding="utf-8"))
    rows: List[dict] = []

    for fold in folds_meta:
        fold_name = str(fold["name"])
        train_raw = pd.read_parquet(splits_dir / fold_name / "train.parquet")
        test_raw = pd.read_parquet(splits_dir / fold_name / "test.parquet")

        train_feat, feature_cols = add_causal_features(train_raw)
        test_feat, _ = add_causal_features(test_raw)
        train_scaled, test_scaled = scale_fold_features(train_feat, test_feat, feature_cols)

        X_tr_all = train_scaled[feature_cols].to_numpy(dtype=np.float64)
        X_te_all = test_scaled[feature_cols].to_numpy(dtype=np.float64)
        pm_test_now = test_feat["pm25_causal"].to_numpy(dtype=np.float64)

        for label, h in HORIZONS.items():
            target_col = f"target_pm25_{label}"
            valid_col = f"target_valid_{label}"

            y_tr_all = train_feat[target_col].to_numpy(dtype=np.float64)
            v_tr_all = train_feat[valid_col].to_numpy(dtype=bool)
            y_te_all = test_feat[target_col].to_numpy(dtype=np.float64)
            v_te_all = test_feat[valid_col].to_numpy(dtype=bool)

            for lookback in LOOKBACKS:
                X_tr_seq, y_tr_seq, _ = build_sequences(X_tr_all, y_tr_all, v_tr_all, lookback=lookback)
                X_te_seq, y_true_seq, te_idxs = build_sequences(X_te_all, y_te_all, v_te_all, lookback=lookback)
                y_pers_seq = pm_test_now[te_idxs]

                for loss_name in LOSS_NAMES:
                    cfg_name = f"dlinear_lb{lookback}_{loss_name}"
                    for seed in SEEDS:
                        y_pred = train_and_predict_dlinear(
                            X_tr=X_tr_seq,
                            y_tr=y_tr_seq,
                            X_te=X_te_seq,
                            loss_name=loss_name,
                            seed=seed,
                            device=device,
                        )
                        res = evaluate_forecast(
                            y_true=y_true_seq,
                            y_pred=y_pred,
                            y_persistence=y_pers_seq,
                            model_name=cfg_name,
                            horizon_hours=h,
                            seed=seed,
                        )
                        res["fold"] = fold_name
                        res["horizon_label"] = label
                        res["lookback"] = lookback
                        res["loss_name"] = loss_name
                        rows.append(res)
                    print(f"[{fold_name} | {label}] {cfg_name}: finished 5 seeds")

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    summary = summarize_across_seeds(df).sort_values(["horizon_hours", "mae_mean"])
    print(f"\nSaved {len(df)} rows to {out_path}\n")
    print("DLinear ablation summary (sorted by horizon_hours, mae_mean):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
