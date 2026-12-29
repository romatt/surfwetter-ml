"""This module provides simple functionality to extract direct model output parameters at defined sites and
derive a defined number of forecast targets.

Currently predicting temperature, precipitation, wind speed, wind direction, wind gusts and duration of sunshine.

For each parameter, a defined number of quantiles is extracted from the full model ensemble, e.g. 0.5Q = Median

Wind data is pre-processed and accumulated field de-aggregated.
"""

import copy
import datetime as dt
import json
import logging
import math
import os
import re
from ftplib import FTP
from pathlib import Path
from time import sleep

import click
import numpy as np
import pandas as pd
import pytz
import requests
import xarray as xr

from surfwetter_ml import CONFIG
from surfwetter_ml.config.setting import DiffSettings
from surfwetter_ml.config.setting import SiteSettings
from surfwetter_ml.config.setting import TargetSettings
from surfwetter_ml.plot import plot_ICON1
from surfwetter_ml.util import set_timezone
from surfwetter_ml.util import valid_time_da
from surfwetter_ml.util import write_forecast

logger = logging.getLogger(__name__)


@click.command()
@click.option("--init_icon1", "-i1")
@click.option("--init_icon2", "-i2")
def predict(init_icon1: str | None = None, init_icon2: str | None = None):
    """Make predictions for latest forecast (if argumenst are None) or specific model initializations

    Parameters
    ----------
    init_icon1 : str | None, optional
        Model initialization for ICON-CH1, by default None
    init_icon2 : str | None, optional
        Model initialization for ICON-CH2, by default None
    """
    if init_icon1 is None:
        # Load the latest fully available ICON1 & ICON2 forecast
        init_icon1, init_icon2 = lookup_latest_forecast()

    # Perform pre-processing steps
    pre_process_forecast(init_icon1, init_icon2)

    # Process forecast targets
    valid_time = process_targets(init_icon1, init_icon2)

    # Generate aggregated wind forecast
    file_name = f"{init_icon1}-{init_icon2}-DAILY_WIND.json"
    if not Path.is_file(Path(CONFIG.data, init_icon1, file_name)):
        daily_forecast = aggregate_wind(init_icon1, init_icon2)
        # Save daily forecast to disk and upload
        daily_forecast.to_json(Path(CONFIG.data, init_icon1, file_name))
        upload_file(Path(CONFIG.data, init_icon1), file_name, "DAILY_WIND.json")
    else:
        logging.warning("File %s already exists", file_name)

    # Process lake forecast
    process_lake_forecast(init_icon1, init_icon2, valid_time)

    # Generate plots last as this takes longest
"""     logging.info("Plot forecast")
    locations = [cfg.location for cfg in CONFIG.plot]
    for location in locations:
        file_name = f"lake_{location}.webp"
        if Path.is_file(Path(CONFIG.data, init_icon1, file_name)):
            logging.warning("Plot %s already exists", file_name)
            continue
        plot_ICON1(init_icon1, location)
        upload_file(Path(CONFIG.data, init_icon1), file_name, file_name) """


def lookup_latest_forecast() -> tuple[str, str]:
    """Find the latest fully downloaded forecasts for ICON1 & ICON2

    Returns
    -------
    tuple[str, str]
        Folder with forecasts
    """

    # List all folders in data directory
    folders = os.listdir(CONFIG.data)

    # Only keep folders that follow the pattern YYYYMMDDHH
    pattern = re.compile("[0-9]{10}")
    folders = [folder for folder in folders if pattern.match(folder)]
    folders.sort(reverse=True)

    # Check if all requried files are available
    init_icon1 = ""
    init_icon2 = ""
    for folder in folders:
        files = os.listdir(Path(CONFIG.data, folder))
        if init_icon2 == "" and match_files("ICON2", files):
            init_icon2 = folder
        if init_icon1 == "" and match_files("ICON1", files):
            init_icon1 = folder

    logging.info("Latest forecasts ICON1: %s ICON2: %s", init_icon1, init_icon2)

    return init_icon1, init_icon2


def process_targets(init_icon1: str, init_icon2: str) -> xr.DataArray:
    """Process and upload forecasts for targets

    Parameters
    ----------
    init_icon1 : str
        Latest ICON-CH1-EPS initialization
    init_icon2 : str
        Latest ICON-CH2-EPS initialization

    Returns
    -------
    valid_time : xr.DataArray
        Forecast valid time
    """

    # Iterate over forecast parameters
    for target in CONFIG.forecast.targets:
        # Define file name and check if forecast has already been processed
        file_name = f"{init_icon1}-{init_icon2}-{target.parameter}.json"
        if Path.is_file(Path(CONFIG.data, init_icon1, file_name)):
            logging.warning("Prediction %s already exists", target.parameter)
            continue

        # Load target data
        icon1_fcst = xr.open_dataset(Path(CONFIG.data, init_icon1, f"ICON1-{init_icon1}-{target.parameter}.nc"))
        icon2_fcst = xr.open_dataset(Path(CONFIG.data, init_icon2, f"ICON2-{init_icon2}-{target.parameter}.nc"))

        # De-aggregate forecast if needed
        if target.accumulated:
            icon1_fcst = icon1_fcst.diff(dim="valid_time", label="lower")
            icon2_fcst = icon2_fcst.diff(dim="valid_time", label="lower")

        # Set NA values for first valid_time of VMAX
        if target.parameter == "VMAX_10M":
            icon1_fcst = icon1_fcst.where(icon1_fcst.valid_time > icon1_fcst.valid_time[0], np.nan)

        # Process first forecast sites, then forecast differences
        for sites in [CONFIG.forecast.sites, CONFIG.forecast.differences]:
            target_fcst_sites = []
            for site in sites:
                # Compute PMSL only for pressure difference locations
                if target.parameter == "PMSL" and "QFF" not in site.name:
                    continue

                # Do not process other parameters for pressure difference locations
                if "QFF" in site.name and target.parameter != "PMSL":
                    continue

                logging.info("Extracting %s predictions for %s", target.parameter, site.name)

                # Compute statistics
                icon1_quant = compute_quantiles(icon1_fcst, site, target)
                icon2_quant = compute_quantiles(icon2_fcst, site, target)

                # Combine short and mid-term forecast
                forecast = combine_forecasts(icon1_quant, icon2_quant)

                # Add metadata to forecast
                forecast = add_metadata(forecast, target, init_icon1, init_icon2)

                # Set timezone to Zurich
                forecast = set_timezone(forecast, "valid_time")

                # Append forecast to list
                target_fcst_sites.append(forecast)

            if len(target_fcst_sites) > 0:  # Concatenate all forecasts for this parameter
                target_fcst = xr.concat(target_fcst_sites, pd.Index([site.name for site in sites], name="site"))
                upload_save_da(target_fcst.copy(deep=True), file_name)  # Upload forecast to FTP server

    # Return the valid time of the forecast or None if forecast was already processed
    if "forecast" in locals():
        return forecast.valid_time

    # Load a forecast and derive the valid time
    return valid_time_da(file_name)


def process_lake_forecast(init_icon1: str, init_icon2: str, valid_time: xr.DataArray) -> None:
    """_summary_

    Parameters
    ----------
    init_icon1 : str
        Latest ICON-CH1-EPS initialization
    init_icon2 : str
        Latest ICON-CH2-EPS initialization
    valid_time : xr.DataArray
        Forecast valid time
    """

    # Load lake forecast only if the object `forecast` exists in local space
    file_name = f"{init_icon1}-{init_icon2}-laketemp.json"
    if not Path.is_file(Path(CONFIG.data, init_icon1, file_name)):
        lake_fcsts = [site.eawag for site in CONFIG.forecast.sites]
        lake_fcsts = list(set(lake_fcsts))  # Only keep one entry per lake
        lake_fcsts = [lake for lake in lake_fcsts if len(lake) > 0]  # Remove empty entry
        lake_fcst_list = []
        for lake in lake_fcsts:
            lake_forecast = load_lake_forecast(lake, valid_time)
            lake_fcst_list.append(lake_forecast)
        lake_fcst = xr.concat(lake_fcst_list, pd.Index(lake_fcsts, name="lake"))
        upload_save_da(lake_fcst.copy(deep=True), file_name)


def aggregate_wind(init_icon1: str, init_icon2: str) -> pd.DataFrame:

    with Path.open(Path(CONFIG.data, init_icon1, f"{init_icon1}-{init_icon2}-VMAX_10M.json")) as f:
        vmax = json.load(f)

    with Path.open(Path(CONFIG.data, init_icon1, f"{init_icon1}-{init_icon2}-WIND_DIR.json")) as f:
        direction = json.load(f)

    data_list = []
    for ind, site in enumerate(vmax["coords"]["site"]["data"]):
        # if we don't pass a list as columns, fucking pandas complains about the index being set to 0.5 for some unbeliavile stupid reason
        vmax_q50 = pd.DataFrame(
            data=np.transpose(np.array(vmax["data"][ind][1])),
            index=pd.to_datetime(vmax["coords"]["valid_time"]["data"]),
            columns=[vmax["coords"]["quantile"]["data"][1]],
        )
        dir_q50 = pd.DataFrame(
            data=np.transpose(np.array(direction["data"][ind])),
            index=pd.to_datetime(direction["coords"]["valid_time"]["data"]),
            columns=direction["coords"]["quantile"]["data"],
        )

        vmax_na = copy.deepcopy(vmax_q50)
        vmax_na.loc[vmax_na.index[(vmax_na.index.hour < 7) | (vmax_na.index.hour > 18)]] = np.nan
        dir_na = copy.deepcopy(dir_q50)
        dir_na.loc[dir_na.index[(dir_na.index.hour < 7) | (dir_na.index.hour > 18)]] = np.nan
        mean_q50 = vmax_na.rolling(dt.timedelta(hours=3), center=True).mean().round(1)  # Compute 3-hour rolling mean
        mean_dir_q50 = dir_na.rolling(dt.timedelta(hours=3), center=True).mean().round(1)  # Compute 3-hour rolling mean
        # mean_wrong_q50 = vmax_q50.rolling(dt.timedelta(hours=3), center=True).mean().round(1)  # Compute 3-hour rolling mean

        # Drop hours during the night from DF
        vmax_q50 = vmax_q50.drop(vmax_q50.index[(vmax_q50.index.hour < 7) | (vmax_q50.index.hour > 18)])
        dir_q50 = dir_q50.drop(dir_q50.index[(dir_q50.index.hour < 7) | (dir_q50.index.hour > 18)])
        mean_q50 = mean_q50.drop(mean_q50.index[(mean_q50.index.hour < 7) | (mean_q50.index.hour > 18)])
        mean_dir_q50 = mean_dir_q50.drop(mean_dir_q50.index[(mean_dir_q50.index.hour < 7) | (mean_dir_q50.index.hour > 18)])

        # Get maxima per day
        idx_max = vmax_q50.groupby(vmax_q50.index.day)[0.5].agg(["idxmax"]).stack()
        idx_mean = mean_q50.groupby(mean_q50.index.day)[0.5].agg(["idxmax"]).stack()

        # Combine speed and direction and get max value per day
        maximum = pd.DataFrame({f"{site}-vmax": vmax_q50.loc[idx_max][0.5], f"{site}-vmax-dir": dir_q50.loc[idx_max][0.5]})
        mean = pd.DataFrame({f"{site}-mean": mean_q50.loc[idx_mean][0.5], f"{site}-mean-dir": mean_dir_q50.loc[idx_mean][0.5]})
        maximum = maximum.resample("1D").max()  # Get max each day
        mean = mean.resample("1D").max()  # Get max each day
        data_list.append(pd.concat([maximum, mean], axis=1))
    return pd.concat(data_list, axis=1)


def pre_process_forecast(init_icon1: str, init_icon2: str) -> None:
    """Run pre-processing steps for foreacst, only needed once per forecast

    Parameters
    ----------
    init_icon1 : str
        Latest ICON-CH1-EPS initialization
    init_icon2 : str
        Latest ICON-CH2-EPS initialization
    """
    pre_process_wind("ICON1", init_icon1)
    pre_process_wind("ICON2", init_icon2)


def pre_process_wind(model: str, init: str) -> None:
    if Path.is_file(Path(CONFIG.data, init, f"{model}-{init}-WIND_DIR.nc")) and Path.is_file(
        Path(CONFIG.data, init, f"{model}-{init}-WIND_SPEED.nc")
    ):
        logging.warning("Wind for %s init %s is already pre-processed", model, init)
        return

    logging.info("Pre-processing wind for %s init %s", model, init)
    u = xr.open_dataset(Path(CONFIG.data, init, f"{model}-{init}-U_10M.nc"))
    v = xr.open_dataset(Path(CONFIG.data, init, f"{model}-{init}-V_10M.nc"))

    # Compute and store wind direction
    wind_dir = np.degrees(np.arctan2(u.U_10M.values, v.V_10M.values)) % 360

    # Flip direction
    wind_dir = np.where(wind_dir > 180, wind_dir - 180, 360 + (wind_dir - 180))
    icon_dir = xr.zeros_like(u)
    icon_dir["WIND_DIR"] = (icon_dir.dims, wind_dir)
    icon_dir = icon_dir.drop_vars("U_10M")
    write_forecast(icon_dir, model, "WIND_DIR", dt.datetime.strptime(init, CONFIG.dtfmt))

    # Compute and store wind speed
    wind_speed = np.sqrt((u.U_10M.values) ** 2 + (v.V_10M.values) ** 2)
    icon_speed = xr.zeros_like(u)
    icon_speed["WIND_SPEED"] = (icon_speed.dims, wind_speed)
    icon_speed = icon_speed.drop_vars("U_10M")
    write_forecast(icon_speed, model, "WIND_SPEED", dt.datetime.strptime(init, CONFIG.dtfmt))


def combine_forecasts(icon1: xr.DataArray, icon2: xr.DataArray) -> xr.DataArray:
    icon1_valid = icon1.valid_time.values
    icon2_valid = icon2.valid_time.values
    combined_valid_time = np.intersect1d(icon1_valid, icon2_valid)
    icon2_select = np.setxor1d(combined_valid_time, icon2_valid)

    # Compute weighted averages for the last 3 hours of overlap (25%, 50%, 75%)
    overlap = []
    weights = [0.25, 0.5, 0.75]
    for i, overlap_time in enumerate(combined_valid_time[-3:]):
        overlap.append(icon1.sel(valid_time=overlap_time) * (1 - weights[i]) + icon2.sel(valid_time=overlap_time) * weights[i])

    overlap_da = xr.concat(overlap, dim="valid_time")
    return xr.concat([icon1.sel(valid_time=icon1_valid[:-3]), overlap_da, icon2.sel(valid_time=icon2_select)], dim="valid_time")


def add_metadata(forecast: xr.DataArray, target: TargetSettings, init_icon1: str, init_icon2: str) -> xr.DataArray:
    """Add meta data to xarray

    Parameters
    ----------
    forecast : xr.DataArray
        The forecast
    target : TargetSettings
        The target settings

    Returns
    -------
    xr.DataArray
        Updated xarray
    """
    init_icon1_dt = dt.datetime.strptime(init_icon1, "%Y%m%d%H").astimezone(tz=dt.UTC)
    init_icon2_dt = dt.datetime.strptime(init_icon2, "%Y%m%d%H").astimezone(tz=dt.UTC)
    init_icon1_dt = init_icon1_dt.astimezone(tz=pytz.timezone("Europe/Zurich"))
    init_icon2_dt = init_icon2_dt.astimezone(tz=pytz.timezone("Europe/Zurich"))
    forecast.attrs["unit"] = target.unit
    forecast.attrs["description"] = target.description
    forecast.attrs["ICON-CH1-init"] = init_icon1_dt.strftime("%d.%m.%Y %H:%M")
    forecast.attrs["ICON-CH2-init"] = init_icon2_dt.strftime("%d.%m.%Y %H:%M")
    return forecast


def clean_list(val):
    """Replace `np.nan` values with `null` so that JS can work with those values"""
    if isinstance(val, list):
        return [clean_list(x) for x in val]
    return None if isinstance(val, float) and math.isnan(val) else val


def upload_save_da(forecast: xr.DataArray, file_name: str) -> None:
    """Convert forecast from xarray to JSON and upload bytes to FTP server. Additionally, store JSON file locally

    Parameters
    ----------
    forecast : xr.DataArray
        Dataarray holding the forecast
    file_name : str
        Name of JSON file to generate
    """

    # Define time format format
    forecast["valid_time"] = forecast.valid_time.data.strftime("%Y-%m-%dT%H:%M:%S")

    # Convert forecast to JSON
    forecast_dict = forecast.to_dict()

    # Replace NA values only for forecast data
    if "data" in forecast_dict.keys():
        forecast_dict["data"] = clean_list(forecast_dict["data"])
    forecast_json = json.dumps(forecast_dict)

    # Store file locally
    with Path.open(Path(CONFIG.data, file_name.split("-", maxsplit=1)[0], file_name), "w") as f:
        f.write(forecast_json)

    # Define remote file name
    rname = file_name
    date_strings = re.findall("[0-9]{10}-", file_name)
    for date_string in date_strings:
        rname = rname.replace(date_string, "")

    upload_file(Path(CONFIG.data, file_name.split("-", maxsplit=1)[0]), file_name, rname)


def upload_file(folder: str, lname: str, rname: str) -> None:
    """Upload file using FTP

    Parameters
    ----------
    folder : str
        Path to file
    lname : str
        Local file name
    rname : str
        Remote file name
    """
    # Upload image
    logger.info("Uploading %s as %s to FTP server", lname, rname)
    ftp_server = FTP(CONFIG.ftp.host, CONFIG.ftp.user, CONFIG.ftp.password)
    with Path.open(Path(folder, lname), "rb") as file:
        ftp_server.storbinary(f"STOR {rname}", file)
    ftp_server.quit()


def match_files(model: str, files: list) -> bool:
    """Check if required forecast parameters are available in directory

    Parameters
    ----------
    model : str
        Model name, either 'ICON1' or 'ICON2'
    files : list
        List of files in directory

    Returns
    -------
    bool
        Whether all files are available or not
    """
    icon1_files = [file for file in files if file.startswith(model)]
    icon1_params = [file.split("-")[-1].replace(".nc", "") for file in icon1_files]  # Get list of parameters, remove trailing .nc
    if set(icon1_params) >= set(CONFIG.nwp.parameters):
        return True
    else:
        return False


def compute_quantiles(data: xr.Dataset, site: SiteSettings | DiffSettings, target: TargetSettings) -> xr.DataArray:
    """Extract parameter at required station and compute quantiles from forecast ensemble

    Parameters
    ----------
    data : xr.Dataset
        Model forecast ensemble
    site : SiteSettings or DiffSettings
        Settings with `lon` and `lat` attributes
    target : TargetSettings
        Target settings with information about quantiles to compute

    Returns
    -------
    xr.DataArray
        Requested quantiles of parameter extracted at required station
    """
    logger.debug("Extracting %s for %s at lon: %s, lat: %s", target.parameter, site.name, site.lon, site.lat)
    if isinstance(site.lon, list):
        location_1 = data[target.parameter].sel(lon=site.lon[0], lat=site.lat[0], method="nearest")  # Get first location
        location_2 = data[target.parameter].sel(lon=site.lon[1], lat=site.lat[1], method="nearest")  # Get second location
        local_forecast = location_1 - location_2  # Subtract members at locations such that quantile computation works correctly
    else:
        local_forecast = data[target.parameter].sel(lon=site.lon, lat=site.lat, method="nearest")  # Select location and parameter
    statistics = []
    for quantile in target.quantiles:
        local_statistic = local_forecast.quantile(q=quantile, dim="eps").round(target.nround)
        statistics.append(local_statistic)

    return xr.concat(statistics, dim="quantile")


def load_lake_forecast(lake: str, dates: xr.DataArray) -> xr.Dataset:
    """Load lake temperature forecast from eawag for for `lake` and interpolate temperatures on provided `dates`.
    Lake forecasts are only available at 00 LT 03 LT etc.

    Check if we could also load from here: https://www.zh.ch/de/umwelt-tiere/wasser-gewaesser/messdaten/wassertemperaturen.html

    Parameters
    ----------
    lake : str
        Lake to load temperatures for
    dates : xr.DataArray
        Dates contained in forecast

    Returns
    -------
    xr.DataSet
        DataSet with lake temperatures
    """

    # Convert from local to UTC time
    dates_index = dates.valid_time.to_index()
    dates_utc = dates_index.tz_convert(pytz.timezone("UTC"))
    # Add a buffer before and after the expected valid times to ensure we cover all dates
    start_date = (dates_utc[0] - dt.timedelta(hours=3)).strftime("%Y%m%d%H%M")
    end_date = (dates_utc[-1] + dt.timedelta(hours=3)).strftime("%Y%m%d%H%M")

    # Load lake forecast, try 3 times
    for wait in range(3):
        get_url = f"https://alplakes-api.eawag.ch/simulations/1d/point/simstrat/{lake}/{start_date}/{end_date}/1?variables=T"
        logger.info("Requesting %s", get_url)
        response = requests.get(get_url, timeout=10)
        logger.info("Request stats %s", response.status_code)
        response_dict = json.loads(response.content)
        if response.status_code == 200:
            break
        else:
            sleep(wait + 1)

    # Convert to dataframe
    df = pd.DataFrame(
        {
            "valid_time": pd.DatetimeIndex(response_dict["time"], tz=dt.UTC).round(freq="1h"),
            "laketemp": response_dict["variables"]["T"]["data"],
        }
    )

    # Fill missing hours and interpolate forecast
    dates_range = pd.date_range(df.valid_time.min(), df.valid_time.max(), freq="1h")
    df.set_index("valid_time", inplace=True)
    df_large = pd.DataFrame({"valid_time": dates_range}).set_index("valid_time")
    df_filled = df_large.join(df)
    df_filled.interpolate(method="linear", inplace=True)
    df_rounded = df_filled.round(1)

    # Select only matching valid times from ICON forecast
    df_final = df_rounded.loc[dates_utc[0] :]

    # Convert from dict to xarray
    ds = df_final.to_xarray()
    # da = xr.DataArray(data=response_dict["variables"]["T"]["data"], dims="valid_time")
    # da = da.assign_coords({"valid_time": pd.DatetimeIndex(response_dict["time"], tz=dt.UTC).round(freq="1h")})
    # da.reindex(time=dates_utc).interpolate_na(dim="valid_time")

    # Fill holes and interpolate between data

    # Set timezone to Zurich
    ds = set_timezone(ds, "valid_time")

    return ds


if __name__ == "__main__":
    predict()
