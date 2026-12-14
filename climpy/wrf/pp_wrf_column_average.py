import argparse
import os

import netCDF4
import wrf as wrf
import xarray as xr

from climpy.utils.tropomi_utils import TROPOMI_in_WRF_KEYS
from climpy.utils.wrf_utils import calculate_air_mass_dry, compute_stag_pressure

__author__ = 'Sergey Osipov <Serega.Osipov@gmail.com>'

WRF_SPECIES_ALIASES = {
    'chocho': 'gly',
    'o3_pr': 'o3',
}

'''
Script derives dry-air column-averaged WRF VMR diagnostics.
'''


def export_to_netcdf(var, wrf_out, time_dim='Time'):
    if 'projection' in var.attrs:
        del var.attrs['projection']
    if 'coordinates' in var.attrs:
        del var.attrs['coordinates']
    mode = 'a' if os.path.exists(wrf_out) else 'w'
    var.load().to_netcdf(wrf_out, mode=mode, unlimited_dims=time_dim, format='NETCDF4_CLASSIC')


def pp_wrf_column_average(args):
    nc_in = netCDF4.Dataset(args.wrf_in)
    xr_in = xr.open_dataset(args.wrf_in, engine='netcdf4')

    time_index = wrf.ALL_TIMES
    time_dim = xr_in['XLAT'].dims[0] if 'XLAT' in xr_in else 'Time'
    print('output will be saved into {}'.format(args.wrf_out))
    os.makedirs(os.path.dirname(args.wrf_out), exist_ok=True)

    z_rho = wrf.getvar(nc_in, "z", timeidx=time_index, squeeze=False)
    export_to_netcdf(z_rho, args.wrf_out, time_dim=time_dim)

    # Dry-air weights independent of QVAPOR (Bug #6 fix)
    calculate_air_mass_dry(xr_in)
    w_dry = xr_in['air_mass_dry'] / xr_in['air_mass_dry'].sum(dim='bottom_top')

    processed_wrf_vars = set()
    for var_key in TROPOMI_in_WRF_KEYS:
        wrf_var = WRF_SPECIES_ALIASES.get(var_key, var_key)
        if wrf_var in processed_wrf_vars or wrf_var not in xr_in.data_vars:
            continue
        processed_wrf_vars.add(wrf_var)
        gas_ppmv = wrf.getvar(nc_in, wrf_var, timeidx=time_index, squeeze=False)
        w_aligned = xr.DataArray(w_dry.values, dims=gas_ppmv.dims, coords=gas_ppmv.coords)
        gas_column_da = gas_ppmv.weighted(w_aligned).sum(dim='bottom_top')
        gas_column_da.name = '{}'.format(var_key)
        gas_column_da.attrs['units'] = xr_in[wrf_var].attrs.get('units', 'ppmv')
        gas_column_da.attrs['description'] = 'dry-air column average {}, mimics TROPOMI diag'.format(var_key)
        export_to_netcdf(gas_column_da, args.wrf_out, time_dim=time_dim)

    print('DONE')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", help="pycharm", default=None)
    parser.add_argument("--host", help="pycharm", default=None)
    parser.add_argument("--port", help="pycharm", default=None)
    parser.add_argument("--wrf_in", required=True, help="wrf input file path")
    parser.add_argument("--wrf_out", required=True, help="wrf output file path")
    args = parser.parse_args(argv)
    pp_wrf_column_average(args)


if __name__ == "__main__":
    main()