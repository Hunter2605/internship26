from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr


def load_era5_instant_point(
    nc_path: str | Path,
    lat: float = 42.845,
    lon: float = 74.596,
) -> pd.DataFrame:
    ds = xr.open_dataset(nc_path, engine="h5netcdf")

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