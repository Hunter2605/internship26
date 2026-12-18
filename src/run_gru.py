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
from metrics import evaluate_forecast, save_predictions, summarize_across_seeds

HORIZONS: Dict[str, int] = {
    "1d": 24,
    "3d": 72,
    "7d": 168,
}
SEEDS: List[int] = [0, 1, 2, 3, 4]
LOOKBACK: int = 48
BATCH_SIZE: int = 128
EPOCHS: int = 12
LR: float = 1e-3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GRURegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        return self.head(last_step).squeeze(-1)


def build_sequences(
    X_scaled: np.ndarray,
    y_target: np.ndarray,
    valid_mask: np.ndarray,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Строит окна длины lookback для моментов t >= lookback - 1.
    Возвращает:
      X_seq: (N_win, lookback, F)
      y_seq: (N_win,)
      row_indices: индексы исходных строк t (для сопоставления с persistence и масками)
    """
    n_rows, n_feat = X_scaled.shape
    X_clean = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    seqs: List[np.ndarray] = []
    targets: List[float] = []
    idxs: List[int] = []

    for t in range(lookback - 1, n_rows):
        if not valid_mask[t] or not np.isfinite(y_target[t]):
            continue
        seqs.append(X_clean[t - lookback + 1 : t + 1])
        targets.append(float(y_target[t]))
        idxs.append(t)

    if not seqs:
        return (
            np.empty((0, lookback, n_feat), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return np.stack(seqs, axis=0), np.asarray(targets, dtype=np.float32), np.asarray(idxs, dtype=np.int64)


def train_and_predict_gru(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    set_seed(seed)
    model = GRURegressor(input_size=X_tr.shape[-1], hidden_size=64, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=15.0)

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
            optimizer.step()

    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te)), batch_size=BATCH_SIZE * 2, shuffle=False)
        for (xb,) in te_loader:
            xb = xb.to(device)
            preds.append(model(xb).cpu().numpy())

    return np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float64)


def main() -> None:
    splits_dir = Path("data/processed/splits_a1")
    results_path = Path("results/baseline.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для GRU: {device}")

    folds_meta = json.loads((splits_dir / "walk_forward_folds.json").read_text(encoding="utf-8"))
    new_rows: List[dict] = []
    pred_dfs: List[pd.DataFrame] = []

    for fold in folds_meta:
        fold_name = str(fold["name"])
        train_raw = pd.read_parquet(splits_dir / fold_name / "train.parquet")
        test_raw = pd.read_parquet(splits_dir / fold_name / "test.parquet")

        train_feat, feature_cols = add_causal_features(train_raw)
        test_feat, _ = add_causal_features(test_raw)

        # Скейлинг строго внутри фолда (fit на train, transform на test)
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

            X_tr_seq, y_tr_seq, _ = build_sequences(X_tr_all, y_tr_all, v_tr_all, lookback=LOOKBACK)
            X_te_seq, y_true_seq, te_idxs = build_sequences(X_te_all, y_te_all, v_te_all, lookback=LOOKBACK)
            y_pers_seq = pm_test_now[te_idxs]
            ts_valid = pd.to_datetime(test_feat.index[te_idxs], utc=True)

            for seed in SEEDS:
                y_pred = train_and_predict_gru(X_tr_seq, y_tr_seq, X_te_seq, seed=seed, device=device)
                res = evaluate_forecast(
                    y_true=y_true_seq,
                    y_pred=y_pred,
                    y_persistence=y_pers_seq,
                    model_name="gru",
                    horizon_hours=h,
                    seed=seed,
                )
                res["fold"] = fold_name
                res["horizon_label"] = label
                new_rows.append(res)
                pred_dfs.append(pd.DataFrame({
                    "fold": fold_name,
                    "horizon_label": label,
                    "model": "gru",
                    "seed": seed,
                    "timestamp_utc": ts_valid,
                    "y_true": y_true_seq,
                    "y_pred": y_pred,
                }))

    df_new = pd.DataFrame(new_rows)

    if results_path.exists():
        df_existing = pd.read_csv(results_path)
        if "model" in df_existing.columns:
            df_combined = pd.concat([df_existing[df_existing["model"] != "gru"], df_new], ignore_index=True)
        else:
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(results_path, index=False)
    save_predictions(pd.concat(pred_dfs, ignore_index=True), ["gru"])

    summary = summarize_across_seeds(df_new)
    print(f"Добавлено {len(df_new)} строк GRU в {results_path}")
    print("\nСводка GRU по горизонтам (seed 0..4):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()