import netCDF4 as nc
import numpy as np
import xarray as xr
import argparse
import pandas as pd
import os
import xesmf as xe

'''
Conservatively regrid Sentinel-5P dataset onto WRF grid 

Run Template:
data_root=/Users/osipovs/Data/Copernicus/Sentinel-5P/
python -u ${CLIMPY}/examples/regridding/regrid_tropomi_on_wrf_grid.py --tropomi_in=$data_root/S5P_OFFL_L2__CH4____20230601T081351_20230601T095521_29183_03_020500_20230603T044522 --tropomi_out=$data_root/d02/S5P_OFFL_L2__CH4____20230601T081351_20230601T095521_29183_03_020500_20230603T044522 --tropomi_key=methane_mixing_ratio_bias_corrected
'''

DEFAULT_QA_THRESHOLDS = {
    'CH4': 0.8,
    'NO2': 0.75,
    'SO2': 0.5,
    'CO': 0.5,
    'HCHO': 0.5,
    'CHOCHO': 0.5,
    'O3__PR': 0.5,
}


def _compute_regional_overpass_time(tropomi_in: str, lat_arr: np.ndarray, lon_arr: np.ndarray, lon_bounds, lat_bounds) -> pd.Timestamp:
    """Extract regional UTC overpass midpoint over the WRF domain from scanline time_utc or delta_time."""
    with nc.Dataset(tropomi_in, 'r') as root:
        prod = root.groups['PRODUCT']
        scan_dt = None
        if 'time_utc' in prod.variables:
            raw = np.asarray(prod.variables['time_utc'][:]).squeeze()
            if raw.ndim == 0:
                raw = raw.reshape(1)
            strs = []
            for entry in raw:
                if isinstance(entry, bytes):
                    s = entry.decode('ascii', errors='ignore').strip()
                elif isinstance(entry, str):
                    s = entry.strip()
                elif getattr(entry, 'ndim', 0) > 0:
                    s = b''.join(entry).decode('ascii', errors='ignore').strip()
                else:
                    s = str(entry).strip()
                strs.append(s)
            parsed = pd.to_datetime(strs, utc=True, errors='coerce').tz_localize(None)
            if not parsed.isna().all():
                scan_dt = parsed

        if scan_dt is None and 'delta_time' in prod.variables:
            dt_var = prod.variables['delta_time']
            raw_ms = np.asarray(np.ma.filled(dt_var[0], np.nan), dtype=np.float64)
            if raw_ms.ndim == 2:
                raw_ms = np.nanmedian(raw_ms, axis=1)
            units_s = str(getattr(dt_var, 'units', ''))
            if 'since' in units_s:
                ref_ts = pd.to_datetime(units_s.split('since', 1)[1].strip(), utc=True).tz_localize(None)
            else:
                t_var = prod.variables['time']
                cft = nc.num2date(float(t_var[0]), units=t_var.units, calendar=getattr(t_var, 'calendar', 'standard'))
                ref_ts = pd.Timestamp(cft.strftime('%Y-%m-%d %H:%M:%S'))
            scan_dt = ref_ts + pd.to_timedelta(raw_ms, unit='ms')

        if scan_dt is not None:
            in_dom = (
                (lat_arr >= lat_bounds[0]) & (lat_arr <= lat_bounds[1])
                & (lon_arr >= lon_bounds[0]) & (lon_arr <= lon_bounds[1])
            )
            scan_mask = np.any(in_dom, axis=1)
            sel_dt = scan_dt[scan_mask].dropna() if np.any(scan_mask) else scan_dt.dropna()
            if len(sel_dt) > 0:
                return pd.Timestamp(sel_dt.mean()).to_pydatetime()

        t_start = root.getncattr('time_coverage_start')
        return pd.to_datetime(t_start, utc=True).tz_localize(None).to_pydatetime()


def regrid_tropomi_on_wrf_grid(args):
    print('Regridding TROPOMI onto WRF grid')
    print(f'--wrf_in={args.wrf_in} --tropomi_in={args.tropomi_in} --tropomi_out={args.tropomi_out} --tropomi_key={args.tropomi_key}')
    # %% Build target WRF grid & corners
    wrf_grid_ds = xr.open_dataset(args.wrf_in).isel(Time=0)
    xlong_m = wrf_grid_ds['XLONG_M']
    xlat_m = wrf_grid_ds['XLAT_M']
    xlong_c = wrf_grid_ds['XLONG_C']
    xlat_c = wrf_grid_ds['XLAT_C']
    print('Lon[0,0]: {}, Lon[-1,-1]: {}'.format(xlong_m[0, 0].item(), xlong_m[-1, -1].item()))
    print('Lat[0,0]: {}, Lat[-1,-1]: {}'.format(xlat_m[0, 0].item(), xlat_m[-1, -1].item()))

    ####### Build TROPOMI ds from NetCDF groups
    product_ds = xr.open_dataset(args.tropomi_in, group='PRODUCT')
    product_ds = product_ds.rename_vars({'latitude': 'lat', 'longitude': 'lon'}).set_coords(['lat', 'lon'])

    geo_ds = xr.open_dataset(args.tropomi_in, group='/PRODUCT/SUPPORT_DATA/GEOLOCATIONS')
    geo_ds = geo_ds[['latitude_bounds', 'longitude_bounds']].squeeze()
    geo_ds = geo_ds.rename({'latitude_bounds': 'lat_b', 'longitude_bounds': 'lon_b'})

    # Build staggered pixel corners for conservative remapping
    lat_b = xr.concat((geo_ds.lat_b[:, :, 0], geo_ds.lat_b[:, -1, 1]), dim='ground_pixel')
    lon_b = xr.concat((geo_ds.lon_b[:, :, 0], geo_ds.lon_b[:, -1, 1]), dim='ground_pixel')
    row = xr.concat((geo_ds.lat_b[-1, :, 3], geo_ds.lat_b[-1, -1, 2]), dim='ground_pixel')
    lat_b = xr.concat((lat_b, row), dim='scanline')
    row = xr.concat((geo_ds.lon_b[-1, :, 3], geo_ds.lon_b[-1, -1, 2]), dim='ground_pixel')
    lon_b = xr.concat((lon_b, row), dim='scanline')
    lat_b = lat_b.rename({'ground_pixel': 'ground_pixel_stag', 'scanline': 'scanline_stag'})
    lon_b = lon_b.rename({'ground_pixel': 'ground_pixel_stag', 'scanline': 'scanline_stag'})

    details_ds = xr.open_dataset(args.tropomi_in, group='/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS')
    input_data_ds = xr.open_dataset(args.tropomi_in, group='/PRODUCT/SUPPORT_DATA/INPUT_DATA')

    bname = os.path.basename(args.tropomi_in)
    diag_key = bname[11:20].strip('_')
    if diag_key == 'CH4':
        print('Processing CH4 switch')
        keys = ['methane_mixing_ratio_bias_corrected', 'qa_value']
        in_vars = ['methane_profile_apriori', 'dry_air_subcolumns', 'altitude_levels', 'pressure_interval', 'surface_pressure']
        in_vars = [k for k in in_vars if k in input_data_ds]
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, details_ds.column_averaging_kernel, input_data_ds[in_vars]])
    elif diag_key == 'NO2':
        print('Processing NO2 switch')
        keys = ['nitrogendioxide_tropospheric_column', 'qa_value', 'averaging_kernel', 'air_mass_factor_troposphere', 'air_mass_factor_total', 'tm5_constant_a', 'tm5_constant_b', 'tm5_tropopause_layer_index']
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, input_data_ds[['surface_pressure']]])
    elif diag_key == 'SO2':
        print('Processing SO2 switch')
        keys = ['sulfurdioxide_total_vertical_column', 'qa_value']
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, details_ds[['averaging_kernel', 'sulfurdioxide_profile_apriori']], input_data_ds[['surface_pressure', 'tm5_constant_a', 'tm5_constant_b']]])
    elif diag_key == 'O3__PR':
        print('Processing O3 Profile switch')
        keys = ['ozone_profile', 'qa_value', 'pressure']
        in_vars = [k for k in ('ozone_profile_apriori', 'surface_pressure', 'pressure_at_tropopause', 'temperature') if k in input_data_ds]
        with nc.Dataset(args.tropomi_in, 'r') as r_raw:
            ak_arr = np.ma.filled(r_raw.groups['PRODUCT'].groups['SUPPORT_DATA'].groups['DETAILED_RESULTS'].variables['averaging_kernel'][0], np.nan)
        ak_da = xr.DataArray(ak_arr, dims=('scanline', 'ground_pixel', 'layer', 'layer_in'))
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, ak_da.rename('averaging_kernel'), input_data_ds[in_vars]])
    elif diag_key == 'CO':
        print('Processing CO switch')
        keys = ['carbonmonoxide_total_column', 'carbonmonoxide_total_column_corrected', 'qa_value']
        det_vars = [k for k in ('column_averaging_kernel', 'pressure_levels', 'water_total_column') if k in details_ds]
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, details_ds[det_vars], input_data_ds[['surface_pressure', 'carbonmonoxide_profile_apriori']]])
    elif diag_key == 'HCHO':
        print('Processing HCHO switch')
        keys = ['formaldehyde_tropospheric_vertical_column', 'qa_value']
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, details_ds[['averaging_kernel', 'formaldehyde_profile_apriori']], input_data_ds[['surface_pressure', 'tm5_constant_a', 'tm5_constant_b', 'tm5_tropopause_layer_index']]])
    elif diag_key == 'CHOCHO':
        print('Processing CHOCHO switch')
        keys = ['glyoxal_tropospheric_vertical_column', 'qa_value']
        ds_in = xr.merge([product_ds[keys], lat_b, lon_b, details_ds[['averaging_kernel', 'glyoxal_profile_apriori', 'glyoxal_profile_apriori_pressure']], input_data_ds[['surface_pressure']]])
    else:
        raise Exception(f'diag key {diag_key!r} is not recognized')

    ds_in = ds_in.squeeze()
    if 'tm5_constant_a' in ds_in.data_vars:
        ds_in = ds_in.set_coords(['tm5_constant_a', 'tm5_constant_b'])

    # Compute regional overpass UTC timestamp BEFORE cropping scanline so indices match raw time_utc
    overpass_dt = _compute_regional_overpass_time(
        args.tropomi_in,
        np.asarray(ds_in['lat'].values, dtype=np.float64),
        np.asarray(ds_in['lon'].values, dtype=np.float64),
        lon_bounds=(float(xlong_m.min()), float(xlong_m.max())),
        lat_bounds=(float(xlat_m.min()), float(xlat_m.max())),
    )

    # Crop the global pole-to-pole S5P swath to a +/-2.5 deg buffer around the WRF domain
    # (plus +/-3 scanlines margin) before building ESMF conservative weights: local spherical
    # cell overlap inside the regional domain is mathematically identical, while polar /
    # +/-180 deg antimeridian degenerate polygons are bypassed and regridding runs ~10x faster.
    lat_min, lat_max = float(xlat_m.min()) - 2.5, float(xlat_m.max()) + 2.5
    lon_min, lon_max = float(xlong_m.min()) - 2.5, float(xlong_m.max()) + 2.5
    lat_arr = np.asarray(ds_in['lat'].values, dtype=np.float64)
    lon_arr = np.asarray(ds_in['lon'].values, dtype=np.float64)
    in_reg = (lat_arr >= lat_min) & (lat_arr <= lat_max) & (lon_arr >= lon_min) & (lon_arr <= lon_max)
    scan_idx = np.nonzero(np.any(in_reg, axis=1))[0]
    if scan_idx.size > 0:
        s0 = max(0, int(scan_idx[0]) - 3)
        s1 = min(lat_arr.shape[0], int(scan_idx[-1]) + 4)
        ds_in = ds_in.isel(scanline=slice(s0, s1), scanline_stag=slice(s0, s1 + 1))

    ds_in = ds_in.assign_coords(time=overpass_dt)

    # Filter bad QA pixels BEFORE regridding (retaining valid negative DOAS columns!)
    qa_min = DEFAULT_QA_THRESHOLDS.get(diag_key, 0.5)
    valid_px = ds_in['qa_value'] > qa_min if diag_key != 'CH4' else ds_in['qa_value'] >= qa_min
    int_vars = [v for v in ('tm5_tropopause_layer_index',) if v in ds_in.data_vars]
    other_vars = [v for v in ds_in.data_vars if v not in int_vars and v != 'qa_value']
    for v in other_vars:
        if {'scanline', 'ground_pixel'}.issubset(ds_in[v].dims):
            ds_in[v] = ds_in[v].where(valid_px)

    ####### Regrid onto WRF domain (ensure C-contiguous coordinate buffers for xESMF)
    ds_out_grid = xr.Dataset(
        {
            'lat': (['south_north', 'west_east'], np.ascontiguousarray(xlat_m.data)),
            'lon': (['south_north', 'west_east'], np.ascontiguousarray(xlong_m.data)),
            'lat_b': (['south_north_stag', 'west_east_stag'], np.ascontiguousarray(xlat_c.data)),
            'lon_b': (['south_north_stag', 'west_east_stag'], np.ascontiguousarray(xlong_c.data)),
        }
    ).set_coords(['lat', 'lon', 'lat_b', 'lon_b'])

    # Separate integer index vars so they are never fractionally interpolated
    ds_cont = ds_in.drop_vars(int_vars, errors='ignore')
    for cname in ('lat', 'lon', 'lat_b', 'lon_b'):
        if cname in ds_cont:
            ds_cont[cname] = xr.DataArray(
                np.ascontiguousarray(ds_cont[cname].values),
                dims=ds_cont[cname].dims,
            )
    corners_ok = (
        np.all(np.isfinite(ds_cont['lat_b'].values))
        and np.all(np.isfinite(ds_cont['lon_b'].values))
    )
    if corners_ok:
        regridder = xe.Regridder(ds_cont, ds_out_grid, method='conservative_normed')
        ds_out = regridder(ds_cont, skipna=True)
    else:
        ds_cont_nolb = ds_cont.drop_vars(['lat_b', 'lon_b'], errors='ignore')
        regridder = xe.Regridder(ds_cont_nolb, ds_out_grid, method='bilinear')
        ds_out = regridder(ds_cont_nolb, skipna=True)

    for v in int_vars:
        nn_regridder = xe.Regridder(ds_in[[v]].drop_vars(['lat_b', 'lon_b'], errors='ignore'), ds_out_grid, method='nearest_s2d')
        ds_out[v] = nn_regridder(ds_in[[v]].where(valid_px))[v]

    for key in ds_out.data_vars:
        if key in ds_in:
            ds_out[key].attrs.update(ds_in[key].attrs)

    ds_out['lat'] = wrf_grid_ds.XLAT_M
    ds_out['lon'] = wrf_grid_ds.XLONG_M
    ds_out = ds_out.set_coords(['lat', 'lon'])

    encoding = {'time': {'units': 'seconds since 2010-01-01', 'dtype': 'float64'}}
    ds_out.to_netcdf(path=args.tropomi_out, mode='w', encoding=encoding)
    print(args.tropomi_out)
    print("DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", help="pycharm")
    parser.add_argument("--host", help="pycharm")
    parser.add_argument("--port", help="pycharm")
    parser.add_argument("--wrf_in", help="wrf geo_em input file path")#, default='/work/mm0062/b302074/Data/AirQuality/AQABA/IC_BC/geo_em.d01.nc')
    parser.add_argument("--tropomi_in", help="TROPOMI file path")#, default='/work/mm0062/b302074/Data/NASA/SEDAC/population_density/gpw_v4_population_density_rev11_2pt5_min.nc')  # '/work/mm0062/b302074/Data/NASA/SEDAC/gpw_v4_population_count_adjusted_rev11_2pt5_min.nc')
    parser.add_argument("--tropomi_out", help="regridded TROPOMI output file path")#, default='/work/mm0062/b302074/Data/AirQuality/AQABA/IC_BC/aux/gpw_v4_population_density_rev11_2pt5_min.nc_regrid.nc')
    parser.add_argument("--tropomi_key", help="TROPOMI variable to regrid")#, default='/work/mm0062/b302074/Data/AirQuality/AQABA/IC_BC/aux/gpw_v4_population_density_rev11_2pt5_min.nc_regrid.nc')
    args = parser.parse_args()

    #%% local use case for WRF EMME sim & GHS population dataset
    # THOFA d02
    # data_root = '/project/k10048/osipovs//Data/Copernicus/Sentinel-5P/'
    # args.wrf_in = data_root + '/THOFA_d02/geo_em.nc'
    # args.tropomi_in = data_root + 'S5P_OFFL_L2__SO2____20230601T081351_20230601T095521_29183_03_020401_20230603T102223.nc'  # regional
    # args.tropomi_out = data_root + 'THOFA_d02/S5P_OFFL_L2__SO2____20230601T081351_20230601T095521_29183_03_020401_20230603T102223.nc'
    # args.tropomi_key = 'sulfurdioxide_total_vertical_column'
    
    # data_root = '/project/k10048/osipovs//Data/Copernicus/Sentinel-5P/'
    # args.wrf_in = data_root + '/THOFA_d02/geo_em.nc'
    # args.tropomi_in = data_root + 'S5P_OFFL_L2__O3__PR_20230601T081351_20230601T095521_29183_03_020500_20230603T044544.nc'  # regional
    # args.tropomi_out = data_root + 'THOFA_d02/S5P_OFFL_L2__O3__PR_20230601T081351_20230601T095521_29183_03_020500_20230603T044544.nc'
    # args.tropomi_key = 'ozone_profile'

    # args.tropomi_in = data_root + 'S5P_OFFL_L2__HCHO___20230601T081351_20230601T095521_29183_03_020401_20230603T044522.nc'  # regional
    # args.tropomi_out = data_root + 'd02/S5P_OFFL_L2__HCHO___20230601T081351_20230601T095521_29183_03_020401_20230603T044522.nc'
    # args.tropomi_key = 'formaldehyde_tropospheric_vertical_column'
    #
    # d01 case
    # args.wrf_in = '/Users/osipovs/Data/AirQuality/THOFA/IC_BC/geo_em.d01.nc'
    # data_root = '/Users/osipovs/Data/Copernicus/Sentinel-5P/'
    # args.tropomi_in = data_root + 'S5P_OFFL_L2__NO2____20230601T081351_20230601T095521_29183_03_020500_20230603T044537.nc'  # regional
    # args.tropomi_out = data_root + 'd01/S5P_OFFL_L2__NO2____20230601T081351_20230601T095521_29183_03_020500_20230603T044537.nc'
    # args.tropomi_key = 'nitrogendioxide_tropospheric_column'

    regrid_tropomi_on_wrf_grid(args)