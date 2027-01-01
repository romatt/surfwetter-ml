"""Module for cropping ICON-CH1 forecasts to the domain relevant for a given station"""

import gc
import logging
from pathlib import Path

import click
import xarray as xr
from surfwetter_ml import CONFIG

logger = logging.getLogger(__name__)


def find_nearest_idx(ds: xr.Dataset, lat: float, lon: float):
    nearest = ds.sel(lat=lat, lon=lon, method="nearest")
    lat_idx = ds.indexes["lat"].get_indexer([nearest.lat.item()], method="nearest")[0]
    lon_idx = ds.indexes["lon"].get_indexer([nearest.lon.item()], method="nearest")[0]
    return lat_idx, lon_idx


def crop_station(name: str, data_dir: str, model_init: str, out_dir: str = "/mnt/nwp3/features") -> None:
    """Crop NWP data around station

    Parameters
    ----------
    name : str
        Station name
    data_dir : str
        Input data directory
    model_init : str
        Model initialization (expects the forecast to be stored in a folder with this name)
    out_dir : str, optional
        Output directory, by default "/mnt/nwp3/features"
    """

    of = f"{out_dir}/{name}/raw/{model_init}.nc"
    if Path.exists(Path(of)):
        logger.info("File %s already processed", of)

    site = next(iter([site for site in CONFIG.forecast.sites if name == site.name]))
    out_list = []
    lat_idx = None
    lon_idx = None

    for parameter in CONFIG.nwp.parameters:
        fn = f"{data_dir}/{model_init}/ICON1-{model_init}-{parameter}.nc"
        logger.info("Loading %s", fn)
        try:
            nwp_field = xr.open_dataset(fn)
        except FileNotFoundError:
            logger.info("Missing %s, skipping %s", fn, model_init)
            return

        if lat_idx is None:
            lat_idx, lon_idx = find_nearest_idx(nwp_field, site.lat, site.lon)
        # Note: previously we converted to float16. NetCDF does not natively support float16 though.
        # Additionally, some variable would lead to overflow in float16 (such as pressure in Pa) as largest possible
        # value is 65'504. Therefore, it makes sense to first standardize the variables before storing them in
        # float16 and zarr.
        nwp_trunc = nwp_field.isel(lon=slice(lon_idx - 64, lon_idx + 64), lat=slice(lat_idx - 64, lat_idx + 64))
        out_list.append(nwp_trunc)
        nwp_trunc.close()
        nwp_field.close()

    da_list = [ds.to_dataarray(dim="parameter") for ds in out_list]
    da = xr.concat(da_list, dim="parameter")
    da = da.expand_dims(init_time=[da.ref_time.values])
    da = da.transpose("init_time", "eps", "parameter", "valid_time", "lat", "lon")
    ds = da.to_dataset(name="features")
    # Need some compression sadly
    encoding = {var: {"zlib": True, "complevel": 4} for var in ds.data_vars}
    ds.to_netcdf(of, encoding=encoding)

    # Explicit cleanup
    da.close()
    ds.close()
    del ds, da, nwp_trunc, nwp_field, da_list
    gc.collect()

    # Chunking and saving as zarr only for final data...
    # da_list = [ds.to_dataarray(dim="parameter") for ds in out_list]
    # da = xr.concat(da_list, dim="parameter")
    # da = da.expand_dims(init_time=[da.ref_time.values])
    # da = da.transpose("init_time", "eps", "parameter", "valid_time", "lat", "lon")
    # da = da.chunk({"init_time": 1, "eps": 1, "parameter": -1, "valid_time": -1, "lat": -1, "lon": -1})

    # # Append if store already exists, otherwise create a new store
    # store = f"/mnt/nwp3/features/{name}/raw"  # Zarr store
    # if os.path.exists(store):
    #     written_inits = xr.open_zarr(store)["init_time"].values
    #     if da.ref_time.values in written_inits:
    #         logger.info("Forecast %s already written to store", model_init)
    #         return
    #     da.to_dataset(name="features").to_zarr(store, mode="a", append_dim="init_time")
    # else:
    #     da.to_dataset(name="features").to_zarr(store, mode="w")


@click.command()
@click.option("--name", "-n")
@click.option("--period", "-p", default="all")
@click.option("--data-dir", "-d", default="/mnt/nwp2")
def process(name: str, period: str, data_dir: str = "/mnt/nwp2") -> None:
    """CLI function to crop data around given station

    Parameters
    ----------
    name : str
        Station name, like "GRE"
    period : str, optional
        Restrict processing to a period, either YYYY or YYYYMM or YYYYMMDD, by default "all"
    data_dir : str, optional
        _description_, by default "/mnt/nwp2"
    """

    folders = [p.name for p in Path(data_dir).iterdir()]
    folders.sort()
    if period != "all":
        model_inits = [f for f in folders if f.startswith(period)]
    else:
        model_inits = folders

    if not model_inits:
        logger.warning("No model initializations left!")
        return

    for model_init in model_inits:
        crop_station(name, data_dir, model_init)


if __name__ == "__main__":
    process()
