from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr


def load_era5_instant_point(
    nc_path: str | Path,
    lat: float = 42.75,
    lon: float = 74.5,
) -> pd.DataFrame:
    with xr.open_dataset(nc_path, engine="h5netcdf") as ds:
        if "expver" in ds.dims:
            ds = ds.bfill("expver").isel(expver=0)

        sub = ds.sel(latitude=lat, longitude=lon, method="nearest")
        df = sub[["t2m", "u10", "v10", "sp"]].to_dataframe().reset_index()

    df["timestamp_utc"] = pd.to_datetime(df["valid_time"], utc=True)
    df["temp_c"] = df["t2m"] - 273.15
    df["pressure_hpa"] = df["sp"] / 100.0
    df["wind_speed_ms"] = np.hypot(df["u10"], df["v10"])
    df["wind_dir_deg"] = (
        np.degrees(np.arctan2(-df["u10"], -df["v10"])) + 360.0
    ) % 360.0

    cols = [
        "timestamp_utc",
        "t2m",
        "temp_c",
        "u10",
        "v10",
        "wind_speed_ms",
        "wind_dir_deg",
        "sp",
        "pressure_hpa",
    ]
    return (
        df[cols]
        .drop_duplicates(subset=["timestamp_utc"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )


def load_era5_raw_dir(
    raw_dir: str | Path = "data/raw",
    lat: float = 42.75,
    lon: float = 74.5,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    nc_files = sorted(Path(raw_dir).rglob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in {raw_dir}")

    frames = [load_era5_instant_point(p, lat=lat, lon=lon) for p in nc_files]
    df_all = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["timestamp_utc"])
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df_all.to_parquet(out_file, index=False)

    return df_all


if __name__ == "__main__":
    df_era5 = load_era5_raw_dir(
        raw_dir="data/raw",
        lat=42.75,
        lon=74.5,
        out_path="data/processed/era5_bishkek_raw_merged.parquet",
    )
    print(f"Rows: {len(df_era5)}")
    print(
        f"Range: {df_era5['timestamp_utc'].min()} ->"
        f" {df_era5['timestamp_utc'].max()}"
    )
    print("Missing:\n", df_era5.isna().sum())