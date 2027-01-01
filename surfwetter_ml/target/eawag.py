import io
import logging
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.datalakes-eawag.ch"
HEADERS = {"Accept": "application/json"}

logger = logging.getLogger(__name__)


def download(year: str, lake: str, abbr: str) -> None:
    """Download weather forecast from EAWAG weather stations

    Parameters
    ----------
    year : str
        Year to load
    lake : str
        Lake
    abbr : str
        Abbreviation used to store observation

    Raises
    ------
    ValueError
        _description_
    """

    # 1. Find the dataset ID for "Lake Greifen Meteostation"
    res = requests.get(f"{BASE_URL}/datasets", headers=HEADERS)
    res.raise_for_status()
    datasets = res.json()

    meteo_ds = next(d for d in datasets if lake in d.get("title", "") and "Meteostation" in d.get("title", ""))
    logger.info("Found %s", meteo_ds["title"])
    dataset_id = meteo_ds["id"]

    # 2. List files and filter for L2 files that overlap with your date range
    response = requests.get(f"{BASE_URL}/files", params={"datasets_id": dataset_id}, headers=HEADERS)
    response.raise_for_status()
    datasets = response.json()
    load_datasets = [d for d in datasets if "json" in d.get("filelink") and year in d.get("mindatetime")]

    if not load_datasets:
        raise ValueError("No files found for the specified date range.")

    # 3. Download matching files and combine them and drop duplicates
    dfs = []
    for d in sorted(load_datasets, key=lambda x: x["mindatetime"]):
        csv_res = requests.get(f"{BASE_URL}/download/csv/{d['id']}")
        csv_res.raise_for_status()
        dfs.append(pd.read_csv(io.StringIO(csv_res.text)))
    df = pd.concat(dfs, ignore_index=True, verify_integrity=True)
    df = df.drop_duplicates()

    # 4. Parse timestamps, slice exact window, and resample to nearest hour
    time_col = "time" if "time" in df.columns else df.columns[0]
    df[time_col] = pd.to_datetime(df[time_col], utc=True, format="ISO8601")
    df = df.set_index(time_col).sort_index()
    hourly_df = df.select_dtypes(include="number").resample("1h").nearest()

    # Drop unused columns
    hourly_df = hourly_df.drop(
        ["Absolute Humidity (%)", "Air Pressure (hPa)", "Rainfall - cumulative (mm)", "Solar Irradiance (mW m-2 sr-1 nm-1)"], axis=1
    )

    # Update column names and index name
    hourly_df = hourly_df.rename(
        columns={
            "Air Temperature (°C)": "T_2M",
            "Relative Humidity (%)": "RELHUM_2M",
            "Air Pressure Mean Sea Level (hPa)": "PMSL",
            "Wind Speed (m/s)": "WIND_SPEED",
            "Wind Direction (degree)": "WIND_DIR",
            "Rainfall Intensity (mm/h)": "TOT_PREC",
            "Dew Point (°C)": "TD_2M",
            "Wind Speed Gust (m/s)": "VMAX_10M",
        }
    )
    hourly_df.index.names = ["valid_time"]

    logger.info("Loaded %s hourly rows from %s to %s", len(hourly_df), hourly_df.index.min(), hourly_df.index.max())

    # Write to parquet
    out_folder = f"/mnt/nwp3/target/{abbr}"
    Path(out_folder).mkdir(parents=True, exist_ok=True)
    hourly_df.to_parquet(f"{out_folder}/{abbr}_{year}.parquet")


download("2025", "Lake Greifen", "GRE")
download("2026", "Lake Greifen", "GRE")

# No data for Murten in 2025 and 2026 anymore :()
download("2025", "Murten", "MUR")
download("2026", "Murten", "MUR")
