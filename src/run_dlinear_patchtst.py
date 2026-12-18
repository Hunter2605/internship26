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
LOOKBACK: int = 168
BATCH_SIZE: int = 128
EPOCHS: int = 15
LR: float = 1e-3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, 0:1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        out = self.avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)
        return out


class DLinearForecaster(nn.Module):

    def __init__(self, seq_len: int, num_channels: int, kernel_size: int = 25, dropout: float = 0.2) -> None:
        super().__init__()
        self.decomp = MovingAvg(kernel_size=kernel_size)
        self.norm = nn.LayerNorm(num_channels)
        self.time_seasonal = nn.Linear(seq_len, 1)
        self.time_trend = nn.Linear(seq_len, 1)
        self.dropout = nn.Dropout(dropout)
        self.channel_head = nn.Linear(num_channels * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        x = torch.clamp(x, -10.0, 10.0)
        x = self.norm(x)
        trend = self.decomp(x)
        seasonal = x - trend

        # (B, L, C) -> (B, C, L) -> (B, C, 1) -> (B, C)
        s_out = self.time_seasonal(seasonal.permute(0, 2, 1)).squeeze(-1)
        t_out = self.time_trend(trend.permute(0, 2, 1)).squeeze(-1)
        feat = self.dropout(torch.cat([s_out, t_out], dim=-1))
        return self.channel_head(feat).squeeze(-1)


class PatchTSTForecaster(nn.Module):
    def __init__(
        self,
        seq_len: int,
        num_channels: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_channels = num_channels
        self.num_patches = (seq_len - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(num_channels * self.num_patches * d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B, C, L)
        b, _, c = x.shape
        x_ch = x.permute(0, 2, 1)
        # unfold -> (B, C, num_patches, patch_len)
        patches = x_ch.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches.reshape(b * c, self.num_patches, self.patch_len)

        z = self.patch_proj(patches) + self.pos_embed
        z = self.encoder(z)  # (B*C, num_patches, d_model)
        z = z.reshape(b, c, self.num_patches, -1)
        return self.head(z).squeeze(-1)


def build_sequences(
    X_scaled: np.ndarray,
    y_target: np.ndarray,
    valid_mask: np.ndarray,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def make_model(model_name: str, seq_len: int, num_channels: int) -> nn.Module:
    if model_name == "dlinear":
        return DLinearForecaster(seq_len=seq_len, num_channels=num_channels, kernel_size=25)
    if model_name == "patchtst":
        return PatchTSTForecaster(
            seq_len=seq_len,
            num_channels=num_channels,
            patch_len=16,
            stride=8,
            d_model=64,
            n_heads=4,
            num_layers=2,
            dropout=0.2,
        )
    raise ValueError(f"Unknown model: {model_name}")


def train_and_predict(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    set_seed(seed)
    model = make_model(model_name, seq_len=X_tr.shape[1], num_channels=X_tr.shape[2]).to(device)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
    print(f"Device for DLinear and PatchTST: {device}")

    folds_meta = json.loads((splits_dir / "walk_forward_folds.json").read_text(encoding="utf-8"))
    new_rows: List[dict] = []
    pred_dfs: List[pd.DataFrame] = []
    target_models = ["dlinear", "patchtst"]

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

            X_tr_seq, y_tr_seq, _ = build_sequences(X_tr_all, y_tr_all, v_tr_all, lookback=LOOKBACK)
            X_te_seq, y_true_seq, te_idxs = build_sequences(X_te_all, y_te_all, v_te_all, lookback=LOOKBACK)
            y_pers_seq = pm_test_now[te_idxs]
            ts_valid = pd.to_datetime(test_feat.index[te_idxs], utc=True)

            for model_name in target_models:
                for seed in SEEDS:
                    y_pred = train_and_predict(
                        model_name=model_name,
                        X_tr=X_tr_seq,
                        y_tr=y_tr_seq,
                        X_te=X_te_seq,
                        seed=seed,
                        device=device,
                    )
                    res = evaluate_forecast(
                        y_true=y_true_seq,
                        y_pred=y_pred,
                        y_persistence=y_pers_seq,
                        model_name=model_name,
                        horizon_hours=h,
                        seed=seed,
                    )
                    res["fold"] = fold_name
                    res["horizon_label"] = label
                    new_rows.append(res)
                    pred_dfs.append(pd.DataFrame({
                        "fold": fold_name,
                        "horizon_label": label,
                        "model": model_name,
                        "seed": seed,
                        "timestamp_utc": ts_valid,
                        "y_true": y_true_seq,
                        "y_pred": y_pred,
                    }))
                print(f"[{fold_name} | {label}] {model_name}: finished 5 seeds")

    df_new = pd.DataFrame(new_rows)

    if results_path.exists():
        df_existing = pd.read_csv(results_path)
        if "model" in df_existing.columns:
            keep_mask = ~df_existing["model"].isin(target_models)
            df_combined = pd.concat([df_existing[keep_mask], df_new], ignore_index=True)
        else:
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(results_path, index=False)
    save_predictions(pd.concat(pred_dfs, ignore_index=True), target_models)

    summary = summarize_across_seeds(df_new)
    print(f"\nAdded {len(df_new)} rows (DLinear + PatchTST) to {results_path}")
    print("\nDLinear and PatchTST summary by horizon (seeds 0..4):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()