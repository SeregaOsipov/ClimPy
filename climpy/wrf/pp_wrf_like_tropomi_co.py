import argparse
import os

import numpy as np
import xarray as xr

from climpy.utils.atmos_utils import DRY_AIR_MOLAR_MASS, STANDARD_GRAVITY, WATER_MOLAR_MASS
from climpy.utils.tropomi_utils import derive_tropomi_co_pressure_grid
from climpy.utils.wrf_utils import (
    calculate_air_mass_dry,
    compute_dz,
    compute_p,
    compute_stag_p,
    integrate_wrf_dry_air_to_sat_layers,
    integrate_wrf_vmr_to_sat_layers,
    open_wrf_for_tropomi_time,
)

__author__ = 'Sergey Osipov <Serega.Osipov@gmail.com>'

'''
Script derives TROPOMI-specific diagnostics to enable WRF-Chem-TROPOMI comparison.
'''


def pp_wrf_like_tropomi_co(args):
    print('pp_wrf_like_tropomi_co')
    print(f'--wrf_in={args.wrf_in} --wrf_out={args.wrf_out} --tropomi_in={args.tropomi_in}')
    tropomi_ds = xr.open_dataset(args.tropomi_in)
    derive_tropomi_co_pressure_grid(tropomi_ds)

    keys = ['PH', 'PHB', 'P', 'PB', 'PSFC', 'ZNW', 'ZNU', 'MUB', 'MU', 'P_TOP', 'QVAPOR', 'co']
    wrf_ds = open_wrf_for_tropomi_time(args.wrf_in, tropomi_ds.time, keys)
    compute_dz(wrf_ds)
    compute_p(wrf_ds)
    compute_stag_p(wrf_ds)
    calculate_air_mass_dry(wrf_ds)

    if 'QVAPOR' not in wrf_ds and 'water_total_column' in tropomi_ds:
        dp = (tropomi_ds['p_sat_bot'] - tropomi_ds['p_sat_top']).clip(min=0.0)
        dp_sum = dp.sum(dim='layer').clip(min=1.0)
        n_tot = tropomi_ds['surface_pressure'] / (STANDARD_GRAVITY * DRY_AIR_MOLAR_MASS)
        h2o = tropomi_ds['water_total_column'].clip(min=0.0).fillna(0.0)
        n_dry = (n_tot - (WATER_MOLAR_MASS / DRY_AIR_MOLAR_MASS) * h2o).clip(min=0.5 * n_tot)
        dvair = dp * (n_dry / dp_sum)
    else:
        dvair = integrate_wrf_dry_air_to_sat_layers(wrf_ds, tropomi_ds['p_sat_top'], tropomi_ds['p_sat_bot'])

    apriori_vmr_ppmv = 1e6 * (tropomi_ds['carbonmonoxide_profile_apriori'] / dvair.clip(min=1e-12))
    active_mask = tropomi_ds['qa_value'] > 0.5 if 'qa_value' in tropomi_ds else None
    sat_co_ppmv = integrate_wrf_vmr_to_sat_layers(
        wrf_ds,
        'co',
        tropomi_ds['p_sat_top'],
        tropomi_ds['p_sat_bot'],
        apriori_vmr=apriori_vmr_ppmv,
        species='CO',
        active_layer_mask=active_mask,
    )

    wrf_ds['xco'] = sat_co_ppmv
    wrf_ds['dvair'] = dvair
    wrf_ds['dvco'] = 1e-6 * sat_co_ppmv * dvair
    valid_px = np.isfinite(tropomi_ds['carbonmonoxide_profile_apriori']).all(dim='layer') & np.isfinite(wrf_ds['dvco']).all(dim='layer')
    wrf_ds['vco'] = (
        tropomi_ds.carbonmonoxide_profile_apriori.sum(dim='layer', skipna=False)
        + (tropomi_ds.column_averaging_kernel * (wrf_ds['dvco'] - tropomi_ds.carbonmonoxide_profile_apriori)).sum(dim='layer', skipna=False)
    ).where(valid_px)

    wrf_ds['xco_like_tropomi'] = wrf_ds['vco']
    wrf_ds.xco_like_tropomi.attrs['units'] = 'mol m-2'
    wrf_ds = wrf_ds.rename_vars({'xco_like_tropomi': 'carbonmonoxide_total_column_corrected'})

    print('Saving to:\n{}'.format(args.wrf_out))
    os.makedirs(os.path.dirname(args.wrf_out), exist_ok=True)
    export_keys = ['carbonmonoxide_total_column_corrected']
    wrf_ds[export_keys].transpose('time', ...).to_netcdf(args.wrf_out)
    print('Done')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", help="pycharm", default=None)
    parser.add_argument("--host", help="pycharm", default=None)
    parser.add_argument("--port", help="pycharm", default=None)
    parser.add_argument("--wrf_in", required=True, help="wrf input file path")
    parser.add_argument("--wrf_out", required=True, help="wrf output file path")
    parser.add_argument("--tropomi_in", required=True, help="File path to TROPOMI L2 orbit")
    args = parser.parse_args(argv)
    pp_wrf_like_tropomi_co(args)


if __name__ == "__main__":
    main()
