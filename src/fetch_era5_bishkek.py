import time
from pathlib import Path
import cdsapi
import xarray as xr


def main() -> None:
  out_dir = Path("data/raw/era5")
  months_dir = out_dir / "monthly"
  months_dir.mkdir(parents=True, exist_ok=True)

  client = cdsapi.Client()

  # [North, West, South, East] вокруг Бишкека
  area_bishkek = [43.25, 74.25, 42.50, 75.00]

  variables = [
      "2m_temperature",
      "10m_u_component_of_wind",
      "10m_v_component_of_wind",
      "surface_pressure",
      "total_precipitation",
  ]
  hours = [f"{h:02d}:00" for h in range(24)]
  days = [f"{d:02d}" for d in range(1, 32)]

  year_months = [
      ("2023", [f"{m:02d}" for m in range(1, 13)]),
      ("2024", [f"{m:02d}" for m in range(1, 7)]),
  ]

  # 1. Скачиваем помесячно (меньше нагрузка на запрос -> нет cost limits exceeded)
  for year, months in year_months:
    for month in months:
      m_file = months_dir / f"era5_bishkek_{year}_{month}.nc"
      if m_file.exists():
        print(f"Skip (exists): {m_file.name}")
        continue

      request = {
          "product_type": ["reanalysis"],
          "variable": variables,
          "year": [year],
          "month": [month],
          "day": days,
          "time": hours,
          "area": area_bishkek,
          "data_format": "netcdf",
      }
      print(f"Requesting ERA5 {year}-{month} -> {m_file.name}...")
      client.retrieve("reanalysis-era5-single-levels", request, str(m_file))
      print(f"Saved: {m_file.name}")
      time.sleep(2.0)

  # 2. Склеиваем месяцы в три итоговых файла под полугодия
  bundles = [
      (
          "era5_bishkek_2023_h1.nc",
          [f"2023_{m:02d}" for m in ["01", "02", "03", "04", "05", "06"]],
      ),
      (
          "era5_bishkek_2023_h2.nc",
          [f"2023_{m:02d}" for m in ["07", "08", "09", "10", "11", "12"]],
      ),
      (
          "era5_bishkek_2024_h1.nc",
          [f"2024_{m:02d}" for m in ["01", "02", "03", "04", "05", "06"]],
      ),
  ]

  for out_name, ym_list in bundles:
    paths = [months_dir / f"era5_bishkek_{ym}.nc" for ym in ym_list]
    if all(p.exists() for p in paths):
      ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords")
      target = out_dir / out_name
      ds.to_netcdf(target)
      ds.close()
      print(f"Merged -> {target}")


if __name__ == "__main__":
  main()