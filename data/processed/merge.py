from pathlib import Path
import pandas as pd

base_dir = Path(__file__).resolve().parent

df_pm25 = pd.read_parquet(base_dir / "bishkek_pm25_hourly_grid.parquet")
df_era5_parts = [
    pd.read_parquet(base_dir / "era5_instant_bishkek_2023_01.parquet"),
    pd.read_parquet(base_dir / "era5_bishkek_raw_merged.parquet"),
]
df_era5 = pd.concat(df_era5_parts, ignore_index=True)

df_pm25["timestamp_utc"] = pd.to_datetime(df_pm25["timestamp_utc"], utc=True)
df_era5["timestamp_utc"] = pd.to_datetime(df_era5["timestamp_utc"], utc=True)
df_era5 = (
    df_era5.drop_duplicates(subset=["timestamp_utc"])
    .sort_values("timestamp_utc")
    .reset_index(drop=True)
)

merged = pd.merge(
    df_pm25.sort_values("timestamp_utc"),
    df_era5,
    on="timestamp_utc",
    how="left",
)

print("Строк в PM2.5:", len(df_pm25), "| Строк после merge:", len(merged))
print("Часов с ERA5:", merged["temp_c"].notna().sum(), "| без ERA5:", merged["temp_c"].isna().sum())
print("Диапазон дат:", merged["timestamp_utc"].min(), "->", merged["timestamp_utc"].max())

merged.to_parquet(base_dir / "bishkek_pm25_era5_merged.parquet", index=False)