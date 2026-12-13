"""Module to load wind observations from WindGuru"""

import datetime as dt
import json
import logging
from time import sleep

import numpy as np
import pandas as pd
import requests
from requests import HTTPError

from surfwetter_ml import CONFIG

logger = logging.getLogger(__name__)


def get_historic_obs():
    pass


def load_obs(start: dt.datetime, end: dt.datetime = dt.datetime.now(tz=dt.UTC)):

    # Define and make request
    end_str = end.strftime("%Y-%m-%dT%H:%M:%SZ")
    start_str = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    response = requests.get(
        f"{CONFIG.guru.url}/{CONFIG.guru.id}/data",
        headers={"X-API-Key": CONFIG.guru.token},
        params={"from": start_str, "to": end_str, "step": "1h", "vars": "wind_avg, wind_max, wind_min, wind_direction"},
    )
    response_dict = json.loads(response.content)

    # Convert response to dataframe
    out = pd.DataFrame(response_dict["data"], index=response_dict["time"])
    out.index.name = "valid_time"
    out.index = pd.to_datetime(out.index)
    return out


def convert_wind(wind_dir: pd.Series) -> pd.Series:

    data = []

    for entry in wind_dir.items():
        match entry[1]:
            case "N":
                data.append(0.0)
            case "N-NO":
                data.append(22.5)
            case "NO":
                data.append(45.0)
            case "O-NO":
                data.append(67.5)
            case "O":
                data.append(90.0)
            case "O-SO":
                data.append(112.5)
            case "SO":
                data.append(135.0)
            case "S-SO":
                data.append(157.5)
            case "S":
                data.append(180.0)
            case "S-SW":
                data.append(202.5)
            case "SW":
                data.append(225.0)
            case "W-SW":
                data.append(247.5)
            case "W":
                data.append(270.0)
            case "W-NW":
                data.append(292.5)
            case "NW":
                data.append(315.0)
            case "N-NW":
                data.append(337.5)
            case _:
                raise ValueError("Unknown wind direction")

    return pd.Series(data)


def load_historic_gre(year: int, week: int) -> None:
    """Load historic data from Greifensee Wetterstation

    Parameters
    ----------
    year : int
        Year to load
    week : int
        Week to load
    """

    url = f"https://www.greifenseewetter.ch/Wetter/{year}/w{year}_{week:02d}.htm"
    logger.info("Loading %s", url)
    try:
        raw_data = pd.read_html(url, encoding="windows-1252")
    except HTTPError as e:
        logger.info("URL not found")
        return

    raw_obs = raw_data[1]  # Observations are in the second table
    remove_from = raw_obs.loc[raw_obs["Datum"] == "Min-Datum"].index  # At the bottom, there are some summaries
    raw_obs = raw_obs.iloc[: remove_from.values[0]]  # Remove summaries

    # Parse rows and add them to a dataframe
    obs = pd.DataFrame()
    obs["valid_time"] = pd.to_datetime(raw_obs["Datum"] + " " + raw_obs["Zeit"], dayfirst=True)
    obs["T_2M"] = raw_obs["Luft-Temp."].apply(lambda x: x.rstrip(" °C")).astype("float")
    obs["TWATER"] = raw_obs["Wasser"].apply(lambda x: x.rstrip(" °C")).astype("float")
    obs["HUM"] = raw_obs["Feuchte A."].apply(lambda x: x.rstrip(" %")).astype("float")
    obs["PMSL"] = raw_obs["Luftdruck"].apply(lambda x: x.rstrip(" hPa")).astype("float")
    if "Regen" in raw_obs.keys():  # Sometimes, rain amounts are missing...
        obs["PRECIP"] = raw_obs["Regen"].apply(lambda x: x.rstrip(" l/m²")).astype("float")
    else:
        obs["PRECIP"] = np.nan * len(obs["valid_time"])
    wind_speed = raw_obs["Wind"].apply(lambda x: x.split("km/h")[0]).astype("float")
    obs["WIND_SPEED"] = round(wind_speed / 3.6, 3)  # Convert from km/h to m/s
    obs["WIND_DIR"] = convert_wind(raw_obs["Richtung"])  # Convert from string to float
    vmax = raw_obs["Windböen"].apply(lambda x: x.split("km/h")[0]).astype("float")
    obs["VMAX_10M"] = round(vmax / 3.6, 3)  # Convert from km/h to m/s

    # Set time as index and pay attention during transitions from and into summer time!
    obs.set_index("valid_time", inplace=True)  # Set valid_time as index
    if week > 40:
        obs = obs.tz_localize(tz="Europe/Zurich", ambiguous=True)  # Transition from summer to winter time
    else:
        obs = obs.tz_localize(tz="Europe/Zurich", ambiguous=False)  # Transition from winter to summer time

    # Save daily dataframes to disk
    for day in obs.index.day.unique():
        date = obs[obs.index.day == day].index[0].strftime("%Y%m%d")
        obs[obs.index.day == day].to_parquet(f"{CONFIG.data}/target/GRE/GRE_{date}.parquet")


def greifensee_loader():
    years = [2025, 2026]
    for year in years:
        for week in range(1, 53):
            load_historic_gre(year, week)
            sleep(1)  # Avoid sending too many requests in short time to remote sever
