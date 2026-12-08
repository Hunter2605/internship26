from pathlib import Path
import pandas as pd


def main() -> None:
  raw_path = Path("data/raw/airnow_bishkek_pm25_raw.json")
  out_dir = Path("data/processed")
  out_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_json(raw_path)
  if df.empty:
    raise ValueError(f"Input file is empty: {raw_path}")

  df["timestamp_utc"] = pd.to_datetime(df["UTC"], utc=True, errors="coerce")
  df = df.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")

  dups = int(df["timestamp_utc"].duplicated().sum())
  print(f"Raw rows: {len(df)} | Duplicate timestamps: {dups}")
  if dups > 0:
    df = df.drop_duplicates(subset=["timestamp_utc"], keep="first")

  df["pm25"] = pd.to_numeric(df["Value"], errors="coerce")
  series_df = df.set_index("timestamp_utc")[["pm25", "AQI", "Category"]]

  start_ts = pd.Timestamp("2023-01-01T00:00:00Z")
  end_ts = pd.Timestamp("2024-06-30T23:00:00Z")
  full_grid = pd.date_range(start=start_ts, end=end_ts, freq="h", tz="UTC")

  aligned = series_df.reindex(full_grid)
  aligned.index.name = "timestamp_utc"

  total_hours = len(aligned)
  missing_hours = int(aligned["pm25"].isna().sum())
  print(
      f"Grid hours: {total_hours} | Missing PM2.5 hours (NaN): {missing_hours}"
      f" ({missing_hours / total_hours:.2%})"
  )

  is_na = aligned["pm25"].isna()
  gap_ids = (is_na != is_na.shift()).cumsum()
  gap_lengths = is_na[is_na].groupby(gap_ids[is_na]).size()
  if not gap_lengths.empty:
    print("Gap length counts (hours):", gap_lengths.value_counts().to_dict())
    print("Max gap length (hours):", int(gap_lengths.max()))

  aligned["pm25_interp_3h"] = aligned["pm25"].interpolate(
      method="time", limit=3, limit_area="inside"
  )

  out_file = out_dir / "bishkek_pm25_hourly_grid.parquet"
  aligned.reset_index().to_parquet(out_file, index=False)
  print(f"Saved grid dataset to {out_file}")


if __name__ == "__main__":
  main()