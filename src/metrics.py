from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd


def _valid_pair(
    y_true: Iterable[float], y_pred: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
  y_t = np.asarray(list(y_true), dtype=np.float64)
  y_p = np.asarray(list(y_pred), dtype=np.float64)
  if y_t.shape != y_p.shape:
    raise ValueError(
        f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}"
    )
  mask = np.isfinite(y_t) & np.isfinite(y_p)
  return y_t[mask], y_p[mask]


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
  y_t, y_p = _valid_pair(y_true, y_pred)
  if y_t.size == 0:
    return float("nan")
  return float(np.mean(np.abs(y_t - y_p)))


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
  y_t, y_p = _valid_pair(y_true, y_pred)
  if y_t.size == 0:
    return float("nan")
  return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def skill_score(model_score: float, baseline_score: float) -> float:
  if not (np.isfinite(model_score) and np.isfinite(baseline_score)):
    return float("nan")
  if baseline_score == 0.0:
    return float("nan")
  return float(1.0 - (model_score / baseline_score))


def evaluate_forecast(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    y_persistence: Iterable[float] | None = None,
    model_name: str = "model",
    horizon_hours: int | None = None,
    seed: int | None = None,
) -> dict[str, float | int | str | None]:
  m_mae = mae(y_true, y_pred)
  m_rmse = rmse(y_true, y_pred)

  out: dict[str, float | int | str | None] = {
      "model": model_name,
      "horizon_hours": horizon_hours,
      "seed": seed,
      "mae": m_mae,
      "rmse": m_rmse,
      "skill_mae_vs_persistence": None,
      "skill_rmse_vs_persistence": None,
  }

  if y_persistence is not None:
    p_mae = mae(y_true, y_persistence)
    p_rmse = rmse(y_true, y_persistence)
    out["persistence_mae"] = p_mae
    out["persistence_rmse"] = p_rmse
    out["skill_mae_vs_persistence"] = skill_score(m_mae, p_mae)
    out["skill_rmse_vs_persistence"] = skill_score(m_rmse, p_rmse)

  return out


def summarize_across_seeds(df_runs: pd.DataFrame) -> pd.DataFrame:
  metric_cols = [
      c
      for c in [
          "mae",
          "rmse",
          "skill_mae_vs_persistence",
          "skill_rmse_vs_persistence",
      ]
      if c in df_runs.columns
  ]
  group_cols = [
      c for c in ["model", "horizon_hours"] if c in df_runs.columns
  ]
  if not group_cols:
    return df_runs[metric_cols].agg(["mean", "std"])

  grouped = df_runs.groupby(group_cols, dropna=False)[metric_cols].agg(
      ["mean", "std"]
  )
  grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
  return grouped.reset_index()