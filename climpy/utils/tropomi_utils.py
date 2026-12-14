import glob
import os
import re
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
import xarray as xr
from cartopy import crs as ccrs, feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib import pyplot as plt
from matplotlib import ticker
from netCDF4 import Dataset
from pystac_client import Client
from wrf import geo_bounds

from climpy.utils.file_path_utils import get_root_storage_path_on_hpc
from examples.regridding.regrid_tropomi_on_wrf_grid import regrid_tropomi_on_wrf_grid

SENTINEL_DATA_ROOT_PATH = get_root_storage_path_on_hpc() + '/Data/Copernicus/Sentinel-5P/'
TROPOMI_in_WRF_KEYS = ['ch4', 'o3', 'hcho', 'chocho', 'so2', 'co', 'no2', 'o3_pr']

# Define QA mapping for different keys. Default to 0.5 if key is not found, as it's the standard for most species
QA_THRESHOLDS = {
    'nitrogendioxide_tropospheric_column': 0.75,
    'methane_mixing_ratio_bias_corrected': 0.8,
    'formaldehyde_tropospheric_vertical_column': 0.5,
    'sulfurdioxide_total_vertical_column': 0.75,  # 0.75 is stricter, otherwise 0.5
    'carbonmonoxide_total_column_corrected': 0.5,
    'ozone_profile': 0.5
}


def get_tropomi_species_configs(include_o3_pr: bool = False):
    '''
    cdse_tropomi_key: used in online request to CDSE
    tropomi_key: variable name in the TROPOMI netcdf file
    :return:
    '''
    ch4_settings = SimpleNamespace(diag_key='ch4', tropomi_key='methane_mixing_ratio_bias_corrected', cdse_tropomi_key='L2__CH4___')
    no2_settings = SimpleNamespace(diag_key='no2', tropomi_key='nitrogendioxide_tropospheric_column', cdse_tropomi_key='L2__NO2___')
    so2_settings = SimpleNamespace(diag_key='so2', tropomi_key='sulfurdioxide_total_vertical_column', cdse_tropomi_key='L2__SO2___')
    o3_settings = SimpleNamespace(diag_key='o3_pr', tropomi_key='ozone_profile', cdse_tropomi_key='L2__O3__PR')
    co_settings = SimpleNamespace(diag_key='co', tropomi_key='carbonmonoxide_total_column_corrected', cdse_tropomi_key='L2__CO____')
    hcho_settings = SimpleNamespace(diag_key='hcho', tropomi_key='formaldehyde_tropospheric_vertical_column', cdse_tropomi_key='L2__HCHO__')
    chocho_settings = SimpleNamespace(diag_key='chocho', tropomi_key='glyoxal_tropospheric_vertical_column', cdse_tropomi_key='L2__CHOCHO__')
    configs = [ch4_settings, no2_settings, so2_settings, co_settings, hcho_settings, chocho_settings]
    if include_o3_pr:
        configs.append(o3_settings)
    return configs


def get_wrf_polygon(wrf_file_path):
    """Extracts the domain boundary from a wrfout file as a WKT Polygon."""
    # wrf-python returns a GeoBounds object with bottom_left and top_right
    bounds = geo_bounds(wrfin=Dataset(wrf_file_path))

    west = bounds.bottom_left.lon
    south = bounds.bottom_left.lat
    east = bounds.top_right.lon
    north = bounds.top_right.lat

    # Format as a closed POLYGON for the Copernicus OData API
    # Order: (Lon Lat, Lon Lat, ...)
    wkt_polygon = (f"POLYGON(({west} {south}, {east} {south}, "
                   f"{east} {north}, {west} {north}, {west} {south}))")
    return wkt_polygon


def configure_tropomi_credentials():
    '''
    Setup Access Keys from environment variables or ~/.config/cdse/credentials.env.
    Credentials for access: https://eodata-s3keysmanager.dataspace.copernicus.eu/panel/s3-credentials
    '''
    if os.environ.get('CDSE_S3_ACCESS') and os.environ.get('CDSE_S3_SECRET'):
        return

    env_path = Path.home() / '.config' / 'cdse' / 'credentials.env'
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding='utf-8').splitlines():
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key in ('CDSE_S3_ACCESS', 'CDSE_S3_SECRET') and val and key not in os.environ:
                os.environ[key] = val

    if not (os.environ.get('CDSE_S3_ACCESS') and os.environ.get('CDSE_S3_SECRET')):
        raise FileNotFoundError(
            f"CDSE S3 credentials not found in environment variables (CDSE_S3_ACCESS, CDSE_S3_SECRET) "
            f"or {env_path}."
        )


def _deduplicate_tropomi_products(df: pd.DataFrame) -> pd.DataFrame:
    """Keep OFFL and RPRO products and deduplicate per 5-digit orbit (RPRO > OFFL, newest version)."""
    if df.empty or 'Name' not in df.columns:
        return df
    out = df[df['Name'].str.contains('OFFL|RPRO', case=False, na=False)].copy()
    if out.empty:
        return out

    pat = re.compile(r'S5P_(RPRO|OFFL|NRTI)_L2__\w+_+\d{8}T\d{6}_\d{8}T\d{6}_(\d{5})_(\d{2})_(\d{6})')

    def _sort_key(name: str):
        m = pat.search(str(name))
        if not m:
            return ('', 0, 0, 0)
        pclass, orbit, coll, proc = m.groups()
        rank = {'RPRO': 3, 'OFFL': 2, 'NRTI': 1}.get(pclass, 0)
        return (orbit, rank, int(coll), int(proc))

    keys = out['Name'].apply(_sort_key)
    out['_orbit'] = [k[0] for k in keys]
    out['_rank'] = [k[1] for k in keys]
    out['_coll'] = [k[2] for k in keys]
    out['_proc'] = [k[3] for k in keys]
    out = out.sort_values(['_orbit', '_rank', '_coll', '_proc'], ascending=[True, False, False, False])
    has_orb = out['_orbit'] != ''
    dedup_orb = out[has_orb].drop_duplicates(subset=['_orbit'], keep='first')
    rest = out[~has_orb]
    return pd.concat([dedup_orb, rest], ignore_index=True).drop(columns=['_orbit', '_rank', '_coll', '_proc'])


def fetch_tropomi_metadata_online(start_date, end_date, wkt_polygon, cdse_tropomi_key):
    # 4. Construct OData Query
    base_url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

    query_filter = (
        f"$filter=Collection/Name eq 'SENTINEL-5P' "
        f"and ContentDate/Start gt {start_date}T00:00:00.000Z "
        f"and ContentDate/Start lt {end_date}T23:59:59.000Z "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt_polygon}') "
        f"and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' "
        f"and (att/OData.CSC.StringAttribute/Value eq '{cdse_tropomi_key}'))"
    )

    full_url = f"{base_url}?{query_filter}&$top=1000&$expand=Attributes&$orderby=ContentDate/Start"

    # 5. Execute Request
    response = requests.get(full_url)
    if response.status_code != 200:
        print(f"API Error: {response.status_code}")
        return pd.DataFrame()

    df = pd.DataFrame.from_dict(response.json()['value'])
    return _deduplicate_tropomi_products(df)


def fetch_tropomi_chocho_metadata_online(start_time, end_time, bbox, download_dir=None):
    """
    Queries the S5P-PAL STAC API for CHOCHO orbits.
    Defaults perfectly match the THOFA CDSE OData query:
    Time: June 2023
    Bounding Box: [min_lon, min_lat, max_lon, max_lat] = [44, 22, 57, 35]
    """
    # Debug
    # start_time = "2023-06-01T00:00:00Z"
    # end_time = "2023-07-01T00:00:00Z"
    # bbox = [44.0, 22.0, 57.0, 35.0]

    if download_dir is None:
        download_dir = SENTINEL_DATA_ROOT_PATH

    # Connect to the S5P-PAL STAC Catalog
    catalog_url = "https://data-portal.s5p-pal.com/api/s5p-l2"
    client = Client.open(catalog_url)

    # Format datetime exactly as requested by the STAC API (Start/End)
    time_filter = f"{start_time}/{end_time}"

    print(f"Searching S5P-PAL for l2__chocho between {time_filter} in bbox {bbox}...")

    search = client.search(
        datetime=time_filter,
        bbox=bbox,
        collections=['L2__CHOCHO'],
        limit=100  # Matches your &$top=100 filter
    )

    items = list(search.items())
    meta_records = []
    for item in items:
        # --- OFFICIAL S5P-PAL ASSET PARSING ---
        product = item.assets["product"]
        extra_fields = product.extra_fields

        download_url = product.href
        safe_filename = extra_fields["file:local_path"]
        expected_size = extra_fields["file:size"]
        # --------------------------------------

        filepath = os.path.join(download_dir, safe_filename)

        meta_records.append({
            'Name': safe_filename,
            'safe_filename': safe_filename,
            'download_url': download_url,
            'tropomi_granule_fp': filepath,
            'expected_size': expected_size
        })

    meta_df = pd.DataFrame(meta_records)

    if not meta_df.empty:
        print(f"Successfully loaded {len(meta_df)} CHOCHO orbits.")
    else:
        print("No CHOCHO orbits found for this query.")

    return meta_df


def fetch_tropomi_from_wrf_folder(config, wrf_date_format='%Y-%m-%d_%H_%M_%S'):
    '''
    The goal: Given the folder with WRF output, get the list of overlapping TROPOMI files
    '''

    # 1. Get list of wrfout files
    fps = sorted(glob.glob(os.path.join(config.wrf_output_folder_path, "wrfout_d*")))
    if not fps:
        print("No wrfout files found in the directory.")
        return None

    # 2. Determine Spatial Bounds (using the first file)
    nc_sample = Dataset(fps[0])
    bounds = geo_bounds(wrfin=nc_sample)

    west, south = bounds.bottom_left.lon, bounds.bottom_left.lat
    east, north = bounds.top_right.lon, bounds.top_right.lat

    wkt_polygon = (f"POLYGON(({west} {south}, {east} {south}, "
                   f"{east} {north}, {west} {north}, {west} {south}))")

    wrf_dates = sorted([datetime.strptime(f[-19:], wrf_date_format) for f in fps])
    start_date = min(wrf_dates).strftime('%Y-%m-%d')
    end_date = max(wrf_dates).strftime('%Y-%m-%d')

    print(f"Searching {config.cdse_tropomi_key} from {start_date} to {end_date}")
    print(f"Bounds: {west}, {south} to {east}, {north}")

    if config.diag_key == 'chocho':
        bbox = [west, south, east, north]
        df = fetch_tropomi_chocho_metadata_online(start_date, end_date, bbox)  # config.download_dir)
    else:
        df = fetch_tropomi_metadata_online(start_date, end_date, wkt_polygon, config.cdse_tropomi_key)

    add_dates_to_metadata(df)

    return df


def fetch_online_tropomi_metadata_TBD(key):  # TBD
    '''
    TODO:TBD

    ask for Reprocessing (RPRO) rather than Offline (OFFL)
    Request for L2__SO2___ L2__CH4___ L2__HCHO__ L2__CO____ L2__NO2___ L2__O3____
    :param key:
    :return:
    '''

    tropomi_key = 'L2__{}___'.format(key)

    url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter=Collection/Name eq 'SENTINEL-5P' and ContentDate/Start gt 2023-06-01T00:00:00.000Z and ContentDate/Start lt 2023-06-03T00:00:00.000Z and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON((44 22, 57 22, 57 35, 44 35, 44 22))') and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productClass' and att/OData.CSC.StringAttribute/Value eq 'RPRO') and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'processingLevel' and att/OData.CSC.StringAttribute/Value eq 'L2') and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and (att/OData.CSC.StringAttribute/Value eq '{}'))&$top=100&$expand=Attributes&$orderby=ContentDate/Start".format(tropomi_key)

    url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter=Collection/Name eq 'SENTINEL-5P' and ContentDate/Start gt 2023-06-01T00:00:00.000Z and ContentDate/Start lt 2023-07-01T00:00:00.000Z and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON((44 22, 57 22, 57 35, 44 35, 44 22))') and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and (att/OData.CSC.StringAttribute/Value eq '{}'))&$top=100&$expand=Attributes&$orderby=ContentDate/Start".format(tropomi_key)

    print('Getting a request for {} at:\n{}'.format(key, url))
    json = requests.get(url).json()
    df = pd.DataFrame.from_dict(json['value'])
    return _deduplicate_tropomi_products(df)


def add_dates_to_metadata(df):
    # derive dates and them as a separate column
    dates = df.Name.apply(derive_dates_from_filename)
    df['start_date'] = dates.apply(lambda x: x[0])
    df['end_date'] = dates.apply(lambda x: x[1])


def get_tropomi_files_metadata(fp):
    df = pd.read_csv(fp)
    add_dates_to_metadata(df)
    return df


def prepare_tropomi_meta_data(config):
    print(config.tropomi_meta_data_fps[config.diag_key])
    # initialize_config(config)
    meta_df = get_tropomi_files_metadata(config.tropomi_meta_data_fps[config.diag_key])
    print('meta size before filtering: {}'.format(meta_df.index.size))

    # Only keep orbits with enough data
    derive_information_fraction(meta_df, config.tropomi_key, config.wrf_grid_id)
    meta_df = meta_df[(meta_df['Information_fraction'] > 0.15)]
    print('meta size after filtering: {}'.format(meta_df.index.size))
    return meta_df


def reconstruct_tm5_interfaces_from_midpoints(a_mid_b2t, b_mid_b2t):
    """Reconstruct ``(N, 2)`` TM5 ``[bot, top]`` hybrid coefficients from ``(N,)`` midpoints."""
    a_mid = np.asarray(a_mid_b2t, dtype=np.float64).ravel()
    b_mid = np.asarray(b_mid_b2t, dtype=np.float64).ravel()
    n_lay = len(a_mid)
    a_if = np.empty((n_lay, 2), dtype=np.float64)
    b_if = np.empty((n_lay, 2), dtype=np.float64)

    a_bot, b_bot = 0.0, 1.0
    for idx in range(n_lay):
        a_top = 2.0 * a_mid[idx] - a_bot
        b_top = 2.0 * b_mid[idx] - b_bot
        a_if[idx, 0], a_if[idx, 1] = a_bot, a_top
        b_if[idx, 0], b_if[idx, 1] = b_bot, b_top
        a_bot, b_bot = a_top, b_top
    return a_if, b_if


def _reconstruct_sat_edges_from_decreasing_midpoints(p_mid_da: xr.DataArray, psfc_da: xr.DataArray | None, z_dim: str = 'layer'):
    """Given decreasing pressure midpoints (surface -> top along ``z_dim``), return ``(p_top, p_bot)``."""
    ax = p_mid_da.dims.index(z_dim)
    p_mid = np.moveaxis(np.asarray(p_mid_da.values, dtype=np.float64), ax, 0)
    n_lay = p_mid.shape[0]
    p_edge = np.empty((n_lay + 1, *p_mid.shape[1:]), dtype=np.float64)
    p_edge[1:-1] = 0.5 * (p_mid[:-1] + p_mid[1:])
    if psfc_da is not None:
        ps_arr = np.broadcast_to(np.asarray(psfc_da.values, dtype=np.float64), p_mid.shape[1:])
        p_edge[0] = np.maximum(ps_arr, p_mid[0] + 0.5 * (p_mid[0] - p_mid[1]))
    else:
        p_edge[0] = p_mid[0] + 0.5 * (p_mid[0] - p_mid[1])
    p_edge[-1] = np.maximum(0.0, p_mid[-1] - 0.5 * abs(p_mid[-2] - p_mid[-1]))

    # Surface -> top: edge[i] is bottom (> top), edge[i+1] is top (< bottom)
    p_bot = np.moveaxis(p_edge[:-1], 0, ax)
    p_top = np.moveaxis(p_edge[1:], 0, ax)
    da_top = xr.DataArray(p_top, coords=p_mid_da.coords, dims=p_mid_da.dims, name='p_sat_top')
    da_bot = xr.DataArray(p_bot, coords=p_mid_da.coords, dims=p_mid_da.dims, name='p_sat_bot')
    return da_top, da_bot


def derive_tropomi_ch4_pressure_grid(tropomi_ds):
    with xr.set_options(keep_attrs=True):
        # level=0..12 corresponds to bottom..top in this formula; layer=0..11 is top..bottom in L2 files
        p_stag = (tropomi_ds.surface_pressure - tropomi_ds.level * tropomi_ds.pressure_interval).clip(min=0.0)
        tropomi_ds['p_stag'] = p_stag
        tropomi_ds.p_stag.attrs['long_name'] = 'pressure grid'
        p_asc = p_stag.sel(level=slice(None, None, -1))
        layer_coord = tropomi_ds.layer if 'layer' in tropomi_ds.coords else np.arange(p_asc.sizes['level'] - 1)
        tropomi_ds['p_sat_top'] = p_asc.isel(level=slice(0, -1)).rename({'level': 'layer'}).assign_coords(layer=layer_coord)
        tropomi_ds['p_sat_bot'] = p_asc.isel(level=slice(1, None)).rename({'level': 'layer'}).assign_coords(layer=layer_coord)


def derive_tropomi_no2_pressure_grid(tropomi_ds):
    with xr.set_options(keep_attrs=True):
        # a staggered grid depends on dim vertices=[bot, top] (surface -> TOA)
        tropomi_ds['p_stag'] = tropomi_ds.tm5_constant_a + tropomi_ds.tm5_constant_b * tropomi_ds.surface_pressure
        tropomi_ds.p_stag.attrs['units'] = tropomi_ds.surface_pressure.attrs.get('units', 'Pa')
        tropomi_ds.p_stag.attrs['long_name'] = 'staggered pressure grid'
        tropomi_ds['p_sat_bot'] = tropomi_ds.p_stag.isel(vertices=0)
        tropomi_ds['p_sat_top'] = tropomi_ds.p_stag.isel(vertices=1)
        tropomi_ds['p_rho'] = tropomi_ds.p_stag.mean(dim='vertices')
        tropomi_ds.p_rho.attrs['long_name'] = 'rho pressure grid'


def derive_tropomi_so2_pressure_grid(tropomi_ds):
    '''
    Vertical Grid: DLR/BIRA TM5 hybrid midpoints reconstructed to 34 [bot, top] interfaces.
    '''
    with xr.set_options(keep_attrs=True):
        a_if, b_if = reconstruct_tm5_interfaces_from_midpoints(
            tropomi_ds.tm5_constant_a.values, tropomi_ds.tm5_constant_b.values
        )
        n_lay = a_if.shape[0]
        layer_coord = tropomi_ds.layer if 'layer' in tropomi_ds.coords else np.arange(n_lay)
        a_da = xr.DataArray(a_if, dims=('layer', 'vertices'), coords={'layer': layer_coord, 'vertices': [0, 1]})
        b_da = xr.DataArray(b_if, dims=('layer', 'vertices'), coords={'layer': layer_coord, 'vertices': [0, 1]})
        p_stag = (a_da + b_da * tropomi_ds.surface_pressure).clip(min=0.0)
        tropomi_ds['p_stag'] = p_stag
        tropomi_ds['p_sat_bot'] = p_stag.isel(vertices=0)
        tropomi_ds['p_sat_top'] = p_stag.isel(vertices=1)
        tropomi_ds['p_rho'] = tropomi_ds.tm5_constant_a + tropomi_ds.tm5_constant_b * tropomi_ds.surface_pressure
        tropomi_ds.p_rho.attrs['units'] = tropomi_ds.surface_pressure.attrs.get('units', 'Pa')
        tropomi_ds.p_rho.attrs['long_name'] = 'rho pressure grid'


def derive_tropomi_o3_pr_pressure_grid(tropomi_ds):
    with xr.set_options(keep_attrs=True):
        p_var = tropomi_ds.pressure
        z_dim = 'layer' if 'layer' in p_var.dims else 'level'
        if z_dim != 'layer':
            p_var = p_var.rename({z_dim: 'layer'})
        tropomi_ds['p_rho'] = p_var
        tropomi_ds.p_rho.attrs['long_name'] = 'rho pressure grid'
        psfc = tropomi_ds.surface_pressure if 'surface_pressure' in tropomi_ds else None
        p_top, p_bot = _reconstruct_sat_edges_from_decreasing_midpoints(p_var, psfc, z_dim='layer')
        tropomi_ds['p_sat_top'] = p_top
        tropomi_ds['p_sat_bot'] = p_bot


def derive_tropomi_co_pressure_grid(tropomi_ds):
    '''
    pressure_levels: Pressure at the bottom interface of each of the 50 layers (TOA -> surface).
    Topmost layer extends to TOA (0 Pa).
    '''
    with xr.set_options(keep_attrs=True):
        toa_pressure = xr.zeros_like(tropomi_ds.pressure_levels.isel(layer=0)).expand_dims('layer', axis=-1)
        p_stag_grid = xr.concat([toa_pressure, tropomi_ds.pressure_levels], dim='layer').rename({'layer': 'level'})
        tropomi_ds['p_stag'] = p_stag_grid
        tropomi_ds.p_stag.attrs['long_name'] = 'staggered pressure grid'

        layer_coord = tropomi_ds.layer if 'layer' in tropomi_ds.coords else np.arange(tropomi_ds.sizes['layer'])
        tropomi_ds['p_sat_top'] = p_stag_grid.isel(level=slice(0, -1)).rename({'level': 'layer'}).assign_coords(layer=layer_coord)
        tropomi_ds['p_sat_bot'] = p_stag_grid.isel(level=slice(1, None)).rename({'level': 'layer'}).assign_coords(layer=layer_coord)
        tropomi_ds['p_rho'] = 0.5 * (tropomi_ds['p_sat_top'] + tropomi_ds['p_sat_bot'])
        tropomi_ds.p_rho.attrs['long_name'] = 'rho pressure grid'


def derive_tropomi_hcho_pressure_grid(tropomi_ds):
    '''
    Vertical Grid: Same as SO2 (TM5 hybrid midpoints reconstructed to 34 interfaces).
    '''
    derive_tropomi_so2_pressure_grid(tropomi_ds)


def derive_tropomi_chocho_pressure_grid(tropomi_ds):
    with xr.set_options(keep_attrs=True):
        tropomi_ds['p_rho'] = tropomi_ds.glyoxal_profile_apriori_pressure
        psfc = tropomi_ds.surface_pressure if 'surface_pressure' in tropomi_ds else None
        p_top, p_bot = _reconstruct_sat_edges_from_decreasing_midpoints(tropomi_ds['p_rho'], psfc, z_dim='layer')
        tropomi_ds['p_sat_top'] = p_top
        tropomi_ds['p_sat_bot'] = p_bot

def prep_tropomi_data(fp):
    ds = xr.open_dataset(fp, group='PRODUCT')
    if 'latitude' in ds.coords or 'latitude' in ds.data_vars:
        ds = ds.rename({'latitude': 'lat', 'longitude': 'lon'})
    ds = ds.set_coords(['lat', 'lon'])
    ds = ds.squeeze()

    meta_ds = xr.open_dataset(fp, group='METADATA')
    return ds, meta_ds


def derive_dates_from_filename(file_name):
    start_date = pd.to_datetime(file_name[20:35], format='%Y%m%dT%H%M%S')
    end_date = pd.to_datetime(file_name[36:51], format='%Y%m%dT%H%M%S')
    return start_date, end_date


def derive_information_fraction(meta_df, tropomi_key, wrf_grid_id=None):
    names_df = meta_df.Name

    # Get the specific threshold or use 0.5 as a safe fallback
    current_qa_limit = QA_THRESHOLDS.get(tropomi_key, 0.5)

    fractions = []
    for filename in names_df:  # .iloc[0:2]:
        print(filename, end='\r')
        fp = SENTINEL_DATA_ROOT_PATH + '/{}/{}'.format(wrf_grid_id, filename)  # Original or regridded TROPOMI onto WRF grid
        # ds, meta_ds = prep_tropomi_data(fp)  # regridded products do not use the groups in netcdf file
        ds = xr.open_dataset(fp)

        # Original DS
        qa_da = ds.qa_value
        da = ds[tropomi_key].where(qa_da > current_qa_limit)

        information_fraction = 1 - da.isnull().sum() / da.size
        fractions.append(information_fraction.item())

    meta_df['Information_fraction'] = fractions


def visualize_pcolormesh(data_array, longitude, latitude, projection, color_scale, unit, long_name, vmin, vmax, set_global=True, lonmin=-180, lonmax=180, latmin=-90, latmax=90, ax=None, fig=None):
    if ax is None:
        fig = plt.figure()  # figsize=(6.4, 4.8))
        ax = plt.axes(projection=projection)

    img = ax.pcolormesh(longitude, latitude, data_array, cmap=plt.get_cmap(color_scale), transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax, shading='auto')

    ax.add_feature(cfeature.BORDERS, edgecolor='black', linewidth=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)

    if projection==ccrs.PlateCarree():
        ax.set_extent([lonmin, lonmax, latmin, latmax], projection)
        gl = ax.gridlines(draw_labels=True, linestyle='--')
        gl.top_labels=False
        gl.right_labels=False
        gl.xformatter=LONGITUDE_FORMATTER
        gl.yformatter=LATITUDE_FORMATTER
        gl.xlabel_style={'size':14}
        gl.ylabel_style={'size':14}

    if set_global:
        ax.set_global()
        ax.gridlines()

    cbar = fig.colorbar(img, ax=ax, orientation='horizontal', fraction=0.04, pad=0.1)

    # Format the ticks to use scientific notation
    formatter = ticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, 3))  # Triggers notation if < 0.001 or > 1000
    cbar.ax.xaxis.set_major_formatter(formatter)

    cbar.set_label(unit, fontsize=16)
    cbar.ax.tick_params(labelsize=14)
    cbar.ax.xaxis.get_offset_text().set_fontsize(16)  # # 2. Increase the size of the multiplier (e.g., the 10^-6)

    ax.set_title(long_name, fontsize=20, pad=20.0)

    return fig, ax, cbar


def _resolve_raw_tropomi_granule(name: str, sentinel_root: str = SENTINEL_DATA_ROOT_PATH) -> Path:
    """Resolve raw TROPOMI L2 granule in ``sentinel_root`` or ``L2_raw/<PRODUCT>/`` preferring RPRO."""
    root = Path(sentinel_root)
    direct = root / name
    if direct.is_file():
        return direct

    species_map = {
        'L2__CH4': 'CH4',
        'L2__CO_': 'CO',
        'L2__NO2': 'NO2',
        'L2__SO2': 'SO2',
        'L2__HCH': 'HCHO',
        'L2__CHO': 'CHOCHO',
        'L2__O3_': 'O3_PR',
    }
    sub_dir = next((v for tok, v in species_map.items() if tok in name), '')
    if sub_dir:
        in_raw = root / 'L2_raw' / sub_dir / name
        if in_raw.is_file():
            return in_raw
        m_orb = re.search(r'_(\d{8}T\d{6}_\d{8}T\d{6}_\d{5})_', name)
        if m_orb and (root / 'L2_raw' / sub_dir).is_dir():
            cands = sorted((root / 'L2_raw' / sub_dir).glob(f"*{m_orb.group(1)}*.nc"))
            if cands:
                # Prefer reprocessed (RPRO) or PAL products over older OFFL versions
                cands.sort(key=lambda p: (0 if '_RPRO_' in p.name else (1 if '_PAL__' in p.name else 2), p.name))
                return cands[0]
    return direct


def regrid_tropomi_on_wrf_grid_in_batch(tropomi_meta_df: pd.DataFrame, wrf_grid: str = 'AQABA_d01', tropomi_key: str = 'methane_mixing_ratio_bias_corrected'):
    '''

    :param tropomi_meta_df: csv saved via fetch_tropomi_from_wrf_folder
    :param wrf_grid: Unique grid ID. Also a folder in SENTINEL_DATA_ROOT_PATH. Link geo_em file to uniquely identify WRF grid
    :param regridded_tropomi_folder_path:
    :param tropomi_key:
    :return:
    '''

    # Get Path to the regridding script
    climpy_dir = os.environ.get('ClimPy')
    if climpy_dir:
        script_path = os.path.join(climpy_dir, 'regrid_tropomi_on_wrf_grid.py')
        print(f"Full Path: {script_path}")
    else:
        script_path = '/home/osipovs/PycharmProjects/ClimPy/examples/regridding/regrid_tropomi_on_wrf_grid.py'
        print("Error: Environment variable 'ClimPy' is not set. Assume Workstation {}".format(script_path))

    # regridding args
    regridded_tropomi_folder_path = SENTINEL_DATA_ROOT_PATH + '/{}/'.format(wrf_grid)
    os.makedirs(regridded_tropomi_folder_path, exist_ok=True)

    names_ps = tropomi_meta_df.Name
    for index, name in names_ps.items():
        print('\n{}, Processing {}'.format(index, name))
        wrf_in = regridded_tropomi_folder_path + '/geo_em.nc'
        raw_fp = _resolve_raw_tropomi_granule(name)
        tropomi_in = str(raw_fp)
        tropomi_out = regridded_tropomi_folder_path + '/{}'.format(raw_fp.name)

        if os.path.exists(tropomi_out):
            print(f"  -> Skipping: Output already exists at {tropomi_out}")
            continue

        # Jupyter Notebook version
        # %run $script_path - -wrf_in = {wrf_in} - -tropomi_in = {tropomi_in} - -tropomi_out = {tropomi_out} - -tropomi_key = {tropomi_key}

        # print(f'--wrf_in={wrf_in} --tropomi_in={tropomi_in} --tropomi_out={tropomi_out} --tropomi_key={tropomi_key}')

        # Pure python version
        args = Namespace(
            wrf_in=wrf_in,
            tropomi_in=tropomi_in,
            tropomi_out=tropomi_out,
            tropomi_key=tropomi_key
        )
        regrid_tropomi_on_wrf_grid(args)


def download_tropomi(meta_df):
    '''
    Getting List of TROPOMI files, CDSE Approach
    Alternative way to Download TROPOMI: https://gist.github.com/nicholasbalasus/008b34590fbc55b757fbd879bb64ccc0
    :param meta_df:
    :return:
    '''
    import eofetch

    sentinel_data_root_path = SENTINEL_DATA_ROOT_PATH
    display('Downloading TROPOMI files to: {}'.format(sentinel_data_root_path))
    configure_tropomi_credentials()

    for index, row in meta_df.iterrows():
        print('downloading {}'.format(row.Name), end='\r')
        eofetch.download(row.Name, target_directory=sentinel_data_root_path)

    print("Done")


def download_tropomi_chocho(meta_df):
    """
    Step 2: Takes the metadata DataFrame and downloads the missing L2 orbit files.
    """

    if meta_df.empty:
        print("Metadata DataFrame is empty. Nothing to download.")
        return meta_df

    print(f"Checking and downloading {len(meta_df)} CHOCHO files...")

    # Using itertuples to match your existing tropomi_utils loop style
    for row in meta_df.itertuples():
        filepath = row.tropomi_granule_fp
        download_url = row.download_url
        safe_filename = row.safe_filename

        # Ensure the target directory exists before writing
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        if os.path.exists(filepath):
            print(f"  -> Skipping: {safe_filename} (already downloaded)")
            continue

        print(f"  -> Downloading: {safe_filename}...")
        try:
            # Stream the large NetCDF file in chunks to save RAM
            with requests.get(download_url, stream=True) as r:
                r.raise_for_status()
                with open(filepath, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
        except Exception as e:
            print(f"     Failed to download {safe_filename}: {e}")

    print("Download sequence complete.")
    return meta_df


def prepare_tropomi_metadata(config):
    diag_fp = config.tropomi_meta_data_fps[config.diag_key]
    if os.path.exists(diag_fp):
        print('Reading existing metadata from {}'.format(diag_fp))
        meta_df = pd.read_csv(diag_fp)
    else:
        meta_df = fetch_tropomi_from_wrf_folder(config)#, wrf_date_format='%Y-%m-%d_%H:%M:%S')

        if config.wrf_filter_dates: meta_df = meta_df[meta_df['start_date'].between(config.wrf_filter_dates[0], config.wrf_filter_dates[1])]

        # Use midpoint UTC date of orbit granule so late-orbit timestamps align with daily wrfout
        mid_dates = meta_df['start_date'] + (meta_df['end_date'] - meta_df['start_date']) / 2
        meta_df['wrfin_file'] = mid_dates.apply(lambda x: x.strftime('wrfout_d01_%Y-%m-%d_00_00_00'))
        meta_df['wrfout_file'] = mid_dates.apply(lambda x: x.strftime('wrfout_d01_%Y-%m-%d_%H_%M_%S'))

        # Save list of files for processing
        print('Saving metadata to \n{}'.format(diag_fp))
        Path(diag_fp).parent.mkdir(parents=True, exist_ok=True)  # # 2. Extract the parent directory and create it
        meta_df.to_csv(diag_fp, index=False)#, header=['Name'])

    if 'Id' in meta_df.columns:
        print(meta_df[['Name', 'start_date', 'wrfin_file', 'wrfout_file']].head(3))

    return meta_df


def process_metadata_deriving_tropomi_like_diags(meta_df, config):
    pp_root = Path(getattr(config, 'pp_output_folder_path', config.wrf_output_folder_path))
    meta_df['wrf_tropomi_like_diag_fp'] = meta_df.wrfout_file.apply(lambda x: pp_root / 'pp/tropomi_like_{}/'.format(config.diag_key.lower()) / x)  # add file name of the wrf output sampled at station locations
    meta_df['wrfout_fp'] = meta_df.wrfin_file.apply(lambda x: Path(config.wrf_output_folder_path) / x)  # add file name of the wrf output sampled at station locations
    meta_df['tropomi_granule_fp'] = meta_df.Name.apply(
        lambda x: Path(SENTINEL_DATA_ROOT_PATH) / '{}'.format(config.wrf_grid_id) / _resolve_raw_tropomi_granule(x).name
    )

    for row in meta_df.itertuples():
        wrf_in = row.wrfout_fp
        wrf_out = row.wrf_tropomi_like_diag_fp
        tropomi_in = row.tropomi_granule_fp

        if os.path.exists(wrf_out):
            print(f"  -> Skipping: Output already exists at {wrf_out}")
            continue

        # %run /home/osipovs/PycharmProjects/ClimPy/climpy/wrf/pp_wrf_like_tropomi_ch4.py --wrf_in={wrf_in} --wrf_out={wrf_out} --tropomi_in={tropomi_in}

        # Pure python version
        args = Namespace(
            wrf_in=wrf_in,
            wrf_out=wrf_out,
            tropomi_in=tropomi_in,
            tropomi_key=getattr(config, 'tropomi_key', 'ozone_profile'),
        )

        from climpy.wrf.pp_wrf_like_tropomi_ch4 import pp_wrf_like_tropomi_ch4
        from climpy.wrf.pp_wrf_like_tropomi_co import pp_wrf_like_tropomi_co
        from climpy.wrf.pp_wrf_like_tropomi_hcho import pp_wrf_like_tropomi_hcho
        from climpy.wrf.pp_wrf_like_tropomi_no2 import pp_wrf_like_tropomi_no2
        from climpy.wrf.pp_wrf_like_tropomi_o3_profile import pp_wrf_like_tropomi_o3_profile
        from climpy.wrf.pp_wrf_like_tropomi_so2 import pp_wrf_like_tropomi_so2
        from climpy.wrf.pp_wrf_like_tropomi_chocho import pp_wrf_like_tropomi_chocho

        processors = {
            'ch4': pp_wrf_like_tropomi_ch4,
            'no2': pp_wrf_like_tropomi_no2,
            'so2': pp_wrf_like_tropomi_so2,
            'co' : pp_wrf_like_tropomi_co,
            'hcho': pp_wrf_like_tropomi_hcho,
            'chocho': pp_wrf_like_tropomi_chocho,
            'o3_pr': pp_wrf_like_tropomi_o3_profile,
        }
        pp_wrf_like_tropomi_impl = processors[config.diag_key.lower()]
        pp_wrf_like_tropomi_impl(args)

        # print('\nNext item in meta_df\n')
