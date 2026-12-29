import datetime as dt
import json
import logging
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import pyproj
import pytz
import shapely.wkt
import xarray as xr
from shapely.geometry import MultiPolygon
from shapely.geometry import Polygon
from shapely.geometry import box

from surfwetter_ml import CONFIG

logger = logging.getLogger(__name__)


def write_forecast(data: xr.Dataset, model: Literal["ICON1", "ICON2"], param: str, init_time: dt.datetime) -> None:
    # Store file on disk
    store_dir = Path(CONFIG.data, init_time.strftime(CONFIG.dtfmt))
    Path(store_dir).mkdir(parents=True, exist_ok=True)

    # test writing to zarr
    # file_name = f"{store_dir}/{model}-{init_time.strftime(CONFIG.dtfmt)}-{param}.zarr"
    # ds.to_zarr(file_name)

    file_name = f"{store_dir}/{model}-{init_time.strftime(CONFIG.dtfmt)}-{param}.nc"
    logger.info("Writing %s to disk", file_name)

    # Define datatypes
    encoding_dict = {}
    coord_names = list(data.coords)
    if "ref_time" in coord_names:
        encoding_dict["ref_time"] = {"dtype": np.double}
    if "valid_time" in coord_names:
        encoding_dict["valid_time"] = {"dtype": np.double}
    if "lead_time" in coord_names:
        encoding_dict["lead_time"] = {"dtype": np.double}
    if "eps" in coord_names:
        encoding_dict["eps"] = {"dtype": np.double}

    # Use float32 and compress param
    for variable in list(data.data_vars):
        encoding_dict[variable] = {"dtype": np.float32, "zlib": True}

    data.to_netcdf(path=file_name, engine="h5netcdf", encoding=encoding_dict)


def da_to_ds(data: xr.DataArray, param: str) -> xr.Dataset:
    logger.info("Converting dataarray to dataset for %s", param)
    # Strip unnecessary dimensions and re-order
    data = data.squeeze()
    data = data.transpose("lead_time", "eps", "y", "x")

    # Generate nice dataset
    ds = xr.Dataset(
        {
            param: (("valid_time", "eps", "lat", "lon"), data.data),
        },
        coords={
            "valid_time": data.valid_time.data,
            "eps": data.eps.data,
            "lat": data.lat[:, 0].data,
            "lon": data.lon[0].data,
            "ref_time": data.ref_time.data,
        },
    )

    # Add attributes for ensemble members
    ds["eps"].attrs = data["eps"].attrs

    return ds


def process_shapes():
    import geopandas as gpd

    # Load raw data
    lines = gpd.read_file("src/TLM_GEWAESSER/swissTLM3D_TLM_STEHENDES_GEWAESSER.shp")

    # Convert linestrings to polygons
    polygons = lines.polygonize()

    # Keep only lakes with a certain area
    large_lakes = polygons[polygons.area > 10000]

    # Re-project
    large_lakes = large_lakes.to_crs(4326)

    # Store to disk
    large_lakes.to_file("src/lakes")


# Drop tiny islands/holes smaller than 5,000 m² (e.g., rocks, small piers)
def drop_small_holes(geom, min_area=5000):
    if geom.geom_type == "Polygon":
        interiors = [
            ring for ring in geom.interiors if Polygon(ring).area >= min_area
        ]
        return Polygon(geom.exterior, interiors)
    elif geom.geom_type == "MultiPolygon":
        return MultiPolygon([drop_small_holes(p, min_area) for p in geom.geoms])
    return geom


def load_lac_du_rosel() -> gpd.GeoDataFrame:

    martigny_water = ox.features_from_place(
        "Martigny, Switzerland", tags={"natural": "water"}
    )
    martigny_water = martigny_water[
        martigny_water.geometry.type.isin(["Polygon", "MultiPolygon"])
    ].copy()

    # Filter to pond-sized polygons (between 10,000 m² and 200,000 m² in EPSG:2056)
    # This automatically excludes the huge Rhône river and tiny fountain/pool polygons
    martigny_ch = martigny_water.to_crs(2056)
    martigny_water["area_m2"] = martigny_ch.geometry.area
    rosel = (
        martigny_water[
            (martigny_water["area_m2"] > 10000)
            & (martigny_water["area_m2"] < 200000)
        ]
        .sort_values("area_m2", ascending=False)
        .iloc[[0]]
        .copy()
    )

    rosel["Name"] = "Lac du Rosel"
    return rosel


def subdivison_lakes(lakes_gdf):
    """For some lakes we only want sub-basins"""

    basins = {
        "Urnersee": Polygon([(8.594800944209592,47.00085968534008),
                             (8.631369351082423,46.99294401141058),
                             (8.64471059056974,46.88316765375449),
                             (8.535842169985298,46.87528035034688),
                             (8.594800944209592,47.00085968534008)]),
        "Alpnachersee": Polygon([(8.330851286623991,46.97870289371834),
                                 (8.356826459572437,46.971828173457205),
                                 (8.303263396694035,46.938092545721446),
                                 (8.245516093136494,46.95870554066881),
                                 (8.330851286623991,46.97870289371834)]),
        # Cuts off at Konstanz Rhine bridge (everything west of 9.175° E)
        "Untersee": Polygon([(9.131480931666362,47.659201836262525),
                             (9.154038293509656,47.69418478183555),
                             (8.938262920778646,47.79403333828155),
                             (8.761516444290367,47.62205681952604),
                             (9.131480931666362,47.659201836262525)]),
        # The otherway around for Bodensee
        "Bodensee": Polygon([(9.17538357071624,47.66166940396705),
                             (9.186254726828603,47.6756109490988),
                             (8.969274266399422,47.814639969758794),
                             (9.126422354848147,47.86892664762791),
                             (10.01216290763786,47.55092195920823),
                             (9.120050789121153,47.339672193077504),
                             (9.17538357071624,47.66166940396705)]),
        }

    # Apply the intersection clip to those three rows
    for lake_name, clip_box in basins.items():
        mask = lakes_gdf["Name"] == lake_name
        lakes_gdf.loc[mask, "geometry"] = lakes_gdf.loc[mask, "geometry"].intersection(
            clip_box
        )

    return lakes_gdf


def load_lakes_openstreetmap():

    ox.settings.use_cache = True
    ox.settings.log_console = False

    # 1. Lakes that work cleanly via Nominatim name search
    named_lakes = [
        ("Ägerisee", "Ägerisee, Switzerland"),
        ("Bielersee", "Bielersee, Switzerland"),
        ("Bodensee", "Bodensee"),
        ("Comersee", "Lago di Como, Italy"),
        ("Gardasee", "Lago di Garda, Italy"),
        ("Hallwilersee", "Hallwilersee, Switzerland"),
        ("Lago Maggiore", "Lago Maggiore"),
        ("Murtensee", "Murtensee, Switzerland"),
        ("Neuenburgersee", "Neuenburgersee, Switzerland"),
        ("Obersee", "Obersee, Rapperswil-Jona, Switzerland"),
        ("Sempachersee", "Sempachersee, Switzerland"),
        ("Sihlsee", "Sihlsee, Switzerland"),
        ("Silvaplanersee", "Silvaplanersee, Switzerland"),
        ("Thunersee", "Thunersee, Switzerland"),
        ("Walensee", "Walensee, Switzerland"),
        ("Zugersee", "Zugersee, Switzerland"),
        ("Zürichsee", "Zürichsee, Switzerland"),
    ]

    # 2. Lakes/basins fetched directly from Overpass via a coordinate inside the water
    # Format: ("Clean Name", (lat, lon))
    point_lakes = [
        ("Alpnachersee", (46.9660, 8.3080)),
        ("Greifensee", (47.3525, 8.6871)),
        ("Urnersee", (46.9250, 8.6050)),
        ("Untersee", (47.6900, 9.0700)),
    ]

    gdfs = []

    for name, query in named_lakes:
        try:
            gdf = ox.geocode_to_gdf(query)
            gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
            if not gdf.empty:
                gdf = gdf.iloc[[0]].copy()
                gdf["Name"] = name
                gdfs.append(gdf[["Name", "geometry"]])
                print(f"[OK]     {name}")
            else:
                print(f"[EMPTY]  {name}")
        except Exception as e:
            print(f"[FAILED] {name} -> {e}")

    for name, coords in point_lakes:
        try:
            gdf = ox.features_from_point(coords, tags={"natural": "water"}, dist=500)
            gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
            if not gdf.empty:
                # Pick the largest water body touching that point
                gdf["area"] = gdf.geometry.area
                gdf = gdf.sort_values("area", ascending=False).iloc[[0]]
                gdf["Name"] = name
                gdfs.append(gdf[["Name", "geometry"]])
                print(f"[OK]     {name}")
            else:
                print(f"[EMPTY]  {name}")
        except Exception as e:
            print(f"[FAILED] {name} -> {e}")

    rosel = load_lac_du_rosel()
    gdfs.append(rosel[["Name", "geometry"]])

    lakes_gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs="EPSG:4326")

    # Reproject to Swiss meters (EPSG:2056), simplify, and drop tiny holes
    lakes_gdf = lakes_gdf.to_crs(2056)
    lakes_gdf["geometry"] = lakes_gdf["geometry"].simplify(
        tolerance=15, preserve_topology=True
    )
    lakes_gdf["geometry"] = lakes_gdf["geometry"].apply(drop_small_holes)

    # Reproject back to WGS84 (EPSG:4326)
    lakes_gdf = lakes_gdf.to_crs(4326)

    # Divide lakes into smaller parts
    lakes_gdf = subdivison_lakes(lakes_gdf)

    # Export with 5 decimal places (~1.1 m accuracy) instead of GeoPandas' default 15 decimals
    output_path = "/home/roman/projects/surfwetter-ml/src/lakes_osm_wgs84.geojson"
    lakes_gdf.to_file(
        output_path,
        driver="GeoJSON",
        COORDINATE_PRECISION=5,  # Cuts file size by ~50% on its own
    )


def lake_outlines():
    """
    Additional shapefiles:
    - https://deims.org/f30007c4-8a6e-4f11-ab87-569db54638fe
    - https://deims.org/58036d71-8141-40c3-a0f2-50b8bd1bcddc
    """

    # Enable pyproj network to fetch swisstopo's high-accuracy grid shift!
    pyproj.network.set_network_enabled(True)

    # Load swiss lakes
    with open("/home/roman/projects/surfwetter-ml/src/Lakes_new.json") as f:
        lakes_list = json.load(f)

    # Keep only lakes that have predictions
    keep_lakes = [
        "Ägerisee",
        "Alpnachersee",
        "Bielersee",
        "Bodensee",
        "Greifensee",
        "Hallwilersee",
        "Lago Maggiore",
        "Murtensee",
        "Neuenburgersee",
        "Obersee",
        "Sempachersee",
        "Sihlsee",
        "Silvaplanersee",
        "Thunersee",
        "Untersee",
        "Urnersee",
        "Walensee",
        "Zugersee",
        "Zürichsee"
    ]
    lakes_forecasted = [lake for lake in lakes_list if lake["Name"] in keep_lakes]

    # Convert to geopandas DF
    df = pd.DataFrame(lakes_forecasted)
    gdf_lakes = gpd.GeoDataFrame(df["Name"], geometry=shapely.wkt.loads(df["GeometryCH1903+"]), crs="EPSG:2056")

    # Re-project to WGGS84
    gdf_lakes = gdf_lakes.to_crs(4326)

    # Add Gardasee
    garda_json = open("/home/roman/projects/surfwetter-ml/src/gardasee.geojson")
    gdf_garda = gpd.read_file(garda_json, columns="geometry")
    gdf_garda.insert(1, "Name", ["Gardasee"])
    #    gdf_garda.drop(["deimsid", "id", "field_elevation_avg_value"], axis=1, inplace=True)
    #    gdf_garda.rename(columns={"name": "Name"}, inplace=True)
    gdf_combined = pd.concat([gdf_lakes, gdf_garda])

    # Add Comersee
    como_json = open("/home/roman/projects/surfwetter-ml/src/como.geojson")
    gdf_como = gpd.read_file(como_json, columns="geometry")
    gdf_como.insert(1, "Name", ["Comersee"])
    gdf_combined = pd.concat([gdf_combined, gdf_como])

    # Add Lac du Rosel
    add_json = open("/home/roman/projects/surfwetter-ml/src/rosel.geojson")
    gdf_add = gpd.read_file(add_json, columns="geometry")
    gdf_add.insert(1, "Name", ["Lac du Rosel"])
    gdf_combined = pd.concat([gdf_combined, gdf_add])

    # Reduce decimals
    gdf_combined.geometry = gdf_combined.geometry.set_precision(grid_size=0.000001)

    # Save objects
    gdf_combined.to_file("/home/roman/projects/surfwetter-ml/src/fcst_lakes_raw.geojson", driver="GeoJSON")


def set_timezone(ds: xr.Dataset | xr.DataArray, time_var: str, timezone: str = "Europe/Zurich") -> xr.Dataset | xr.DataArray:
    time_index = ds.valid_time.to_index()
    try:
        time_utc = time_index.tz_localize(dt.UTC)
    except TypeError:
        logger.info("Object already tz-aware")
        time_utc = time_index
    time_lt = time_utc.tz_convert(pytz.timezone(timezone))
    ds[time_var] = time_lt
    return ds


def valid_time_da(file_name: str) -> xr.DataArray:
    with Path.open(Path(CONFIG.data, file_name.split("-", maxsplit=1)[0], file_name)) as f:
        d = json.load(f)
    valid_time_list = d["coords"]["valid_time"]["data"]
    valid_time = pd.to_datetime(valid_time_list).tz_localize("Europe/Zurich")
    da = xr.DataArray(
        np.arange(len(valid_time)),
        coords={"valid_time": valid_time},
        dims="valid_time",
    )
    return da
