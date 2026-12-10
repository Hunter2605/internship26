from pathlib import Path
import pandas as pd


def main() -> None:
  grid_path = Path("data/processed/bishkek_pm25_era5_merged.parquet")
  if not grid_path.exists():
    raise FileNotFoundError(f"Grid file not found: {grid_path}")

  df = pd.read_parquet(grid_path)
  df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
  df = df.sort_values("timestamp_utc").reset_index(drop=True)

  test_start = pd.Timestamp("2023-01-01T00:00:00Z")
  test_end = pd.Timestamp("2024-06-30T23:59:59Z")

  in_test = (df["timestamp_utc"] >= test_start) & (
      df["timestamp_utc"] <= test_end
  )
  print(f"Total rows: {len(df)}")
  print(f"Min timestamp: {df['timestamp_utc'].min()}")
  print(f"Max timestamp: {df['timestamp_utc'].max()}")
  print(f"Rows inside test window (2023-01-01..2024-06-30): {int(in_test.sum())}")
  print(
      f"Missing PM2.5 in test window: {int(df.loc[in_test, 'pm25'].isna().sum())}"
  )

  is_na = df["pm25"].isna()
  gap_group = (is_na != is_na.shift()).cumsum()
  gap_episodes = []

  for _, grp in df[is_na].groupby(gap_group[is_na]):
    gap_episodes.append({
        "start_utc": grp["timestamp_utc"].iloc[0],
        "end_utc": grp["timestamp_utc"].iloc[-1],
        "length_hours": len(grp),
    })

  gaps_df = pd.DataFrame(gap_episodes).sort_values(
      "length_hours", ascending=False
  )
  print("\nTop 8 longest PM2.5 missing episodes:")
  print(gaps_df.head(8).to_string(index=False))

  era5_candidates = list(Path("data").rglob("*era5*")) + list(
      Path("data").rglob("*weather*")
  )
  print(
      "\nERA5/weather files found:",
      [str(p) for p in era5_candidates] if era5_candidates else "None yet",
  )


if __name__ == "__main__":
  main()