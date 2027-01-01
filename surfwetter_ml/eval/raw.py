"""Script to score raw forecasts"""

import datetime as dt
import json
import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from surfwetter_ml import CONFIG

DATA_DIRS = {"2025": "/mnt/nwp2", "2026": "/mnt/nwp3"}
MS_TO_KNOTS = 1.94384
logger = logging.getLogger(__name__)


def load_forecast(year: int, model_init: str, parameter: str, quantile: float = 0.5) -> pd.DataFrame:
    """Load a single forecast

    Parameters
    ----------
    year : int
        _description_
    model_init : str
        _description_
    parameter : str
        _description_
    quantile : float, optional
        _description_, by default 0.5

    Returns
    -------
    pd.DataFrame
        _description_
    """

    # Load files in folder
    files = [p.name for p in Path(DATA_DIRS[f"{year}"], model_init).iterdir()]
    files = [f for f in files if f.endswith("json")]
    files = [f for f in files if parameter in f]

    if not files:
        logger.info("No %s files in %s", parameter, model_init)
        return None

    files.sort()
    file = files[-1]  # When multiple forecasts contain the forecast, take the last one

    # Load forecast
    fc_file = Path(DATA_DIRS[f"{year}"], model_init, file)
    logger.info("Loading %s", fc_file)
    with Path.open(fc_file) as f:
        data = f.read()
        fcst = json.loads(data)

    # Check which quantile to load
    extract_ind = np.nonzero(np.array(fcst["coords"]["quantile"]["data"]) == quantile)[0][0]

    # Define data and index
    fcst_quantile = [quantiles[extract_ind] for quantiles in fcst["data"]]
    init_dt = dt.datetime.strptime(model_init, "%Y%m%d%H").replace(tzinfo=dt.UTC)
    init_time = pd.to_datetime(init_dt)
    init_time = init_time.tz_convert(tz="Europe/Zurich")
    valid_time = pd.to_datetime(fcst["coords"]["valid_time"]["data"])
    valid_time = valid_time.tz_localize(tz="Europe/Zurich")
    indices = [[init_time] * len(valid_time), valid_time]

    # Build dataframe with index
    df = pd.DataFrame(data=list(map(list, zip(*fcst_quantile))), index=indices, columns=fcst["coords"]["site"]["data"])
    df.index.names = ["init_time", "valid_time"]

    return df * MS_TO_KNOTS


def load_obs(valid_times: pd.DatetimeIndex, station: str, parameter: str) -> pd.DataFrame:

    # Set obs to none and initialze list of observations
    obs = None
    obs_list = []

    for valid_time in valid_times:
        if obs is None or valid_time not in obs.index:
            logger.info("Loading %s", f"{station}_{valid_time.strftime('%Y%m%d')}.parquet")
            obs = pd.read_parquet(f"/mnt/nwp3/target/{station}/{station}_{valid_time.strftime('%Y')}.parquet", columns=[parameter])
        obs_list.append(obs.loc[[valid_time]] * MS_TO_KNOTS)

    return pd.concat(obs_list)


def score(parameter: str, station: str, years: list = [2026], months: list = [9]) -> None:

    site = next(iter([site for site in CONFIG.forecast.sites if site.name == station]))

    fcst_list = []

    # Load forecasts into pandas dataframe
    for year in years:
        for month in months:
            # Get forecasts
            forecasts = [p.name for p in Path(DATA_DIRS[f"{year}"]).iterdir()]
            forecasts = [f for f in forecasts if f"{year}{month:02d}" in f]
            forecasts.sort()

            # Load forecasts
            for model_init in forecasts:
                ds = load_forecast(year, model_init, parameter)
                if ds is None:  # Only append if we don't get none
                    continue
                fcst_list.append(ds)

            fcst_ds = pd.concat(fcst_list)

    # Load correspnding targets into pandas dataframe
    valid_times = fcst_ds.index.get_level_values("valid_time").unique()
    valid_times = valid_times.sort_values()

    obs_ds = load_obs(valid_times, station)

    me = []
    me_q25 = []
    me_q75 = []

    # Score each lead-time
    max_lt = 60
    for lead_time in range(max_lt):
        # Select relevant rows
        fcst_lt = [fcst_ds.loc[[init]].iloc[[lead_time]][[station]] for init in fcst_ds.index.get_level_values("init_time").unique()]
        fcst_lt_ds = pd.concat(fcst_lt)
        obs_lt_ds = obs_ds.loc[fcst_lt_ds.index.get_level_values("valid_time")][[parameter]]
        error = (fcst_lt_ds.values - obs_lt_ds.values) * MS_TO_KNOTS
        me.append(np.mean(error))  # convert speed to knots
        me_q25.append(np.quantile(error, 0.25))
        me_q75.append(np.quantile(error, 0.75))
        # plot_calibration(fcst_lt_ds.values * MS_TO_KNOTS, obs_lt_ds.values * MS_TO_KNOTS, site, lead_time)

        # plt.scatter(fcst_lt_ds.values, obs_lt_ds.values, s=0.2)

    # Plot scores
    plt.plot(range(max_lt), me, "-b", label="AE: ICON-CH1 / ICON-CH2")
    # plt.plot(range(max_lt), me_q25, "-o", label="AE Q25")
    # plt.plot(range(max_lt), me_q75, "-o", label="AE Q75")
    plt.legend(loc="lower left")
    plt.fill_between(range(max_lt), me_q25, me_q75, alpha=0.2, label="IQR")
    plt.suptitle(f"Absolute Error - {parameter} - {site.desc}")
    plt.title(f"Years: {years} Months: {months}", fontsize=10, y=1.005)
    plt.ylabel("Knots")
    plt.xlabel("Forecast lead time")
    plt.grid(True)
    plt.savefig(f"/mnt/nwp3/eval/{station}/{station}_{parameter}_AE.png")


def plot_calibration(forecasted: np.ndarray, observed: np.ndarray, site, lead_time: int):

    # Get max value from either forecast or observation
    max_val = max(observed.max(), forecasted.max())

    _, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(forecasted, observed, s=0.2)
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_aspect("equal", adjustable="box")
    ax.axline((0, 0), slope=1, color="gray", linestyle="--", label="1:1")
    ax.set_xlabel("Forecasted (knots)")
    ax.set_ylabel("Observed (knots)")
    ax.set_title(f"Calibration {site.desc} - T+{lead_time:02d}h")
    ax.grid(True)


def plot_forecast(model_init: str, station: str, max_lt: int = 30):
    """Fucntion to plot a single forecast

    Parameters
    ----------
    model_init : str
        Model initialization of the format %Y%m%d%H
    station : str
        Station to evaluate
    max_lt : int, optional
        Maximum lead-time to plot, by default 30
    """

    site = next(iter([site for site in CONFIG.forecast.sites if site.name == station]))

    fcst_init = dt.datetime.strptime(model_init, "%Y%m%d%H")

    # Load speed
    parameter = "WIND_SPEED"
    fcst_speed_q25 = load_forecast(fcst_init.year, model_init, parameter, 0.25)
    fcst_speed_q50 = load_forecast(fcst_init.year, model_init, parameter, 0.5)
    fcst_speed_q75 = load_forecast(fcst_init.year, model_init, parameter, 0.75)
    valid_times = fcst_speed_q50.index.get_level_values("valid_time")
    obs_speed = load_obs(valid_times, station, parameter)

    # Load gust
    parameter = "VMAX_10M"
    fcst_gust_q25 = load_forecast(fcst_init.year, model_init, parameter, 0.25)
    fcst_gust_q50 = load_forecast(fcst_init.year, model_init, parameter, 0.5)
    fcst_gust_q75 = load_forecast(fcst_init.year, model_init, parameter, 0.75)
    obs_gust = load_obs(valid_times, station, parameter)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(valid_times[:max_lt], fcst_speed_q50[:max_lt][station], "-", color="#ffc107", label="ICON-CH1 Speed")

    ax.plot(valid_times[:max_lt], fcst_gust_q50[:max_lt][station], "-", color="#03a9f4", label="ICON-CH1 Gust")

    ax.fill_between(
        valid_times[:max_lt], fcst_gust_q25[:max_lt][station], fcst_gust_q75[:max_lt][station], alpha=0.2, label="IQR Gust"
    )
    ax.fill_between(
        valid_times[:max_lt], fcst_speed_q25[:max_lt][station], fcst_speed_q75[:max_lt][station], alpha=0.2, label="IQR Speed"
    )
    ax.plot(valid_times[:max_lt], obs_speed[:max_lt], "-", color="red", label="Observed Speed")
    ax.plot(valid_times[:max_lt], obs_gust[:max_lt], "-", color="blue", label="Observed Gust")
    # ax.suptitle(f"Forecast analysis - {site.desc}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(loc="upper right")
    ax.set_title(f"{site.desc} Forecast Analysis - Model Init: {model_init}")
    ax.set_ylabel("Knots")
    ax.set_xlabel("Hour of Day (Local Time)")
    ax.grid(True)
    fig.savefig(f"/mnt/nwp3/eval/{station}/{station}_{model_init}.png")


    # diff = []

    # # Score each lead-time
    # max_lt = 30
    # for lead_time in range(max_lt):
    #     # Select relevant rows
    #     fcst_gro = [fcst_ds.loc[[init]].iloc[[lead_time]][["GRO"]] for init in fcst_ds.index.get_level_values("init_time").unique()]
    #     fcst_gro_ds = pd.concat(fcst_gro)
    #     fcst_gro_shore = [fcst_ds.loc[[init]].iloc[[lead_time]][["GRO_shore"]] for init in fcst_ds.index.get_level_values("init_time").unique()]
    #     fcst_gro_shore_ds = pd.concat(fcst_gro_shore)
    #     dev = (fcst_gro_shore_ds.values - fcst_gro_ds.values) * MS_TO_KNOTS
    #     diff.append(np.mean(dev))  # convert speed to knots
