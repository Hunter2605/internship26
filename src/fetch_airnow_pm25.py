import os
import time
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import requests


def fetch_airnow_pm25(
    api_key: str,
    start_dt: datetime,
    end_dt: datetime,
    bbox: str = "74.45,42.78,74.75,42.95",
    max_retries: int = 4,
    timeout: int = 60,
) -> list[dict]:
  url = "https://www.airnowapi.org/aq/data/"
  params = {
      "startDate": start_dt.strftime("%Y-%m-%dT%H"),
      "endDate": end_dt.strftime("%Y-%m-%dT%H"),
      "parameters": "PM25",
      "BBOX": bbox,
      "dataType": "B",
      "format": "application/json",
      "API_KEY": api_key,
  }

  for attempt in range(1, max_retries + 1):
    try:
      resp = requests.get(url, params=params, timeout=timeout)
      if resp.status_code == 429:
        sleep_s = 15 * attempt
        print(f"Rate limit (429), sleeping {sleep_s}s...")
        time.sleep(sleep_s)
        continue
      resp.raise_for_status()
      data = resp.json()
      return data if isinstance(data, list) else []
    except requests.RequestException as exc:
      sleep_s = 5 * attempt
      print(
          f"Attempt {attempt}/{max_retries} failed"
          f" ({start_dt:%Y-%m-%d %H}..{end_dt:%Y-%m-%d %H}): {exc} -> retry in"
          f" {sleep_s}s"
      )
      time.sleep(sleep_s)

  raise RuntimeError(
      f"Failed to fetch {start_dt}..{end_dt} after {max_retries} attempts."
  )


def main() -> None:
  api_key = os.getenv("AIRNOW_API_KEY", "").strip()
  if not api_key:
    raise RuntimeError("Set AIRNOW_API_KEY environment variable first.")

  raw_dir = Path("data/raw")
  chunks_dir = raw_dir / "airnow_chunks"
  chunks_dir.mkdir(parents=True, exist_ok=True)

  start = datetime(2023, 1, 1, 0, 0)
  end = datetime(2024, 6, 30, 23, 0)
  chunk_days = 2

  cur = start
  while cur <= end:
    chunk_end = min(cur + timedelta(days=chunk_days) - timedelta(hours=1), end)
    chunk_file = (
        chunks_dir
        / f"pm25_{cur:%Y%m%d%H}_{chunk_end:%Y%m%d%H}.json"
    )

    if chunk_file.exists():
      print(f"Skip (already cached): {chunk_file.name}")
      cur = chunk_end + timedelta(hours=1)
      continue

    chunk = fetch_airnow_pm25(api_key, cur, chunk_end)
    chunk_file.write_text(
        pd.DataFrame(chunk).to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(chunk)} rows -> {chunk_file.name}")

    cur = chunk_end + timedelta(hours=1)
    time.sleep(1.5)

  all_rows: list[dict] = []
  for p in sorted(chunks_dir.glob("pm25_*.json")):
    part = pd.read_json(p)
    if not part.empty:
      all_rows.extend(part.to_dict(orient="records"))

  merged_file = raw_dir / "airnow_bishkek_pm25_raw.json"
  pd.DataFrame(all_rows).to_json(merged_file, orient="records", indent=2)
  print(f"Merged {len(all_rows)} total rows into {merged_file}")


if __name__ == "__main__":
  main()