import pandas as pd

df = pd.read_parquet("data/processed/bishkek_pm25_era5_merged.parquet")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True).sort_values()
df = df.sort_values("timestamp_utc").reset_index(drop=True)

# 1. Общая целостность сетки и дублей
expected_rows = 13128
diffs = df["timestamp_utc"].diff().dropna()
print("Всего строк:", len(df), "(ожидалось:", expected_rows, ")")
print("Дублей по времени:", df["timestamp_utc"].duplicated().sum())
print("Уникальные шаги времени:", diffs.value_counts().to_dict())

# 2. Покрытие ERA5 (ожидаем 6552 часа за янв–сен 2023, если все 9 месяцев полные)
era5_valid = df["temp_c"].notna()
print("Заполнено часов ERA5:", era5_valid.sum(), "| Не заполнено:", (~era5_valid).sum())
print(
    "Фактический диапазон ERA5:",
    df.loc[era5_valid, "timestamp_utc"].min(),
    "->",
    df.loc[era5_valid, "timestamp_utc"].max(),
)

# 3. Разбивка заполненных часов ERA5 по месяцам
by_month = (
    df.assign(ym=df["timestamp_utc"].dt.to_period("M"))
    .groupby("ym")
    .agg(
        total_hours=("timestamp_utc", "count"),
        era5_non_null=("temp_c", lambda s: s.notna().sum()),
    )
)
print(by_month)

# 4. Проверка пропусков и аномалий внутри заполненного окна ERA5
era5_slice = df.loc[era5_valid]
print("NaN внутри окна ERA5 по признакам:\n", era5_slice[["temp_c", "wind_speed_ms", "wind_dir_deg", "pressure_hpa"]].isna().sum())
print("Мин/макс temp_c:", era5_slice["temp_c"].min(), "->", era5_slice["temp_c"].max())
print("Мин/макс wind_speed_ms:", era5_slice["wind_speed_ms"].min(), "->", era5_slice["wind_speed_ms"].max())
print("Мин/макс pressure_hpa:", era5_slice["pressure_hpa"].min(), "->", era5_slice["pressure_hpa"].max())
may = df[df["timestamp_utc"].dt.to_period("M").astype(str) == "2023-05"]
missing_may = may[may["temp_c"].isna()]["timestamp_utc"]
print("Пропусков в мае:", len(missing_may))
print(missing_may.to_list())