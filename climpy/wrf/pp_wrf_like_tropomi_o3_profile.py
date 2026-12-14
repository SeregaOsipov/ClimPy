import argparse
import os

import numpy as np
import scipy.constants as spc
import xarray as xr

from climpy.utils.atmos_utils import STANDARD_GRAVITY
from climpy.utils.tropomi_utils import derive_tropomi_o3_pr_pressure_grid
from climpy.utils.wrf_utils import (
    calculate_air_mass_dry,
    compute_dz,
    compute_p,
    compute_stag_p,
    integrate_wrf_vmr_to_sat_layers,
    open_wrf_for_tropomi_time,
)

__author__ = 'Sergey Osipov <Serega.Osipov@gmail.com>'

RD_DRY_AIR = 287.058  # J kg-1 K-1
CP_DRY_AIR = 1004.64  # J kg-1 K-1


'''
Script derives TROPOMI-specific diagnostics to enable WRF-Chem-TROPOMI comparison for Ozone Profile.
'''


def _compute_wrf_o3_molar_concentration(wrf_ds) -> xr.DataArray:
    """Convert WRF dry O3 VMR [ppmv] to molar concentration [mol m-3]."""
    p_mid = wrf_ds['pressure']  # Pa
    if 'T' in wrf_ds:
        temp_k = (wrf_ds['T'] + 300.0) * (p_mid / 1.0e5) ** (RD_DRY_AIR / CP_DRY_AIR)
    else:
        p_bot = wrf_ds['pressure_stag'].isel(bottom_top_stag=slice(0, -1)).rename({'bottom_top_stag': 'bottom_top'})
        p_top = wrf_ds['pressure_stag'].isel(bottom_top_stag=slice(1, None)).rename({'bottom_top_stag': 'bottom_top'})
        ln_ratio = np.log((p_bot / p_top.clip(min=1.0)).clip(min=1.0001))
        temp_v = (STANDARD_GRAVITY * wrf_ds['dz']) / (RD_DRY_AIR * ln_ratio)
        if 'QVAPOR' in wrf_ds:
            temp_k = temp_v / (1.0 + 0.61 * wrf_ds['QVAPOR'].clip(min=0.0))
        else:
            temp_k = temp_v

    if 'QVAPOR' in wrf_ds:
        # Wet air pressure / dry pressure conversion: p_dry = p / (1 + 1.6078 * qv)
        p_dry = p_mid / (1.0 + 1.6078 * wrf_ds['QVAPOR'].clip(min=0.0))
    else:
        p_dry = p_mid

    c_air_dry = p_dry / (spc.R * temp_k.clip(min=120.0))  # mol m-3
    return 1e-6 * wrf_ds['o3'] * c_air_dry


def pp_wrf_like_tropomi_o3_profile(args):
    print('pp_wrf_like_tropomi_o3_profile')
    print(f'--wrf_in={args.wrf_in} --wrf_out={args.wrf_out} --tropomi_in={args.tropomi_in} --tropomi_key={args.tropomi_key}')
    tropomi_ds = xr.open_dataset(args.tropomi_in)
    derive_tropomi_o3_pr_pressure_grid(tropomi_ds)

    keys = ['PH', 'PHB', 'P', 'PB', 'PSFC', 'ZNW', 'ZNU', 'MUB', 'MU', 'P_TOP', 'QVAPOR', 'T', 'o3']
    wrf_ds = open_wrf_for_tropomi_time(args.wrf_in, tropomi_ds.time, keys)
    compute_dz(wrf_ds)
    compute_p(wrf_ds)
    compute_stag_p(wrf_ds)
    calculate_air_mass_dry(wrf_ds)

    wrf_ds['c_o3'] = _compute_wrf_o3_molar_concentration(wrf_ds)

    apriori_raw = tropomi_ds['ozone_profile_apriori'] if 'ozone_profile_apriori' in tropomi_ds else None
    if apriori_raw is not None and 'level' in apriori_raw.dims and 'layer' not in apriori_raw.dims:
        apriori_for_int = apriori_raw.rename({'level': 'layer'})
    else:
        apriori_for_int = apriori_raw

    active_mask = tropomi_ds['qa_value'] > 0.5 if 'qa_value' in tropomi_ds else None
    c_o3_mod = integrate_wrf_vmr_to_sat_layers(
        wrf_ds,
        'c_o3',
        tropomi_ds['p_sat_top'],
        tropomi_ds['p_sat_bot'],
        apriori_vmr=apriori_for_int,
        species='O3_PR',
        active_layer_mask=active_mask,
    )

    if 'averaging_kernel' in tropomi_ds and apriori_for_int is not None:
        # Ensure AK matrix axes ('layer', 'layer_in') are trailing so matrix-vector product aligns with (..., 'layer')
        ak = tropomi_ds['averaging_kernel'].transpose(..., 'layer', 'layer_in')
        ak_values = np.asarray(ak.values, dtype=np.float64)
        diff_trans = (c_o3_mod - apriori_for_int).transpose(..., 'layer')
        diff_values = np.asarray(diff_trans.values, dtype=np.float64)
        term_values = np.einsum('...ij,...j->...i', ak_values, diff_values)
        term = xr.DataArray(term_values, coords=diff_trans.coords, dims=diff_trans.dims)
        o3_like = apriori_for_int + term
    else:
        print("Warning: averaging_kernel or ozone_profile_apriori not found. Returning integrated molar concentration profile.")
        o3_like = c_o3_mod

    wrf_ds['ozone_profile_like_tropomi'] = o3_like
    wrf_ds.ozone_profile_like_tropomi.attrs['long_name'] = 'TROPOMI-like Ozone Profile, derived from WRF output'
    wrf_ds.ozone_profile_like_tropomi.attrs['units'] = 'mol m-3'
    wrf_ds = wrf_ds.rename_vars({'ozone_profile_like_tropomi': args.tropomi_key})

    print('Saving to:\n{}'.format(args.wrf_out))
    os.makedirs(os.path.dirname(args.wrf_out), exist_ok=True)
    export_keys = [args.tropomi_key]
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
    parser.add_argument("--tropomi_key", default="ozone_profile", help="Target TROPOMI output variable name")
    args = parser.parse_args(argv)
    pp_wrf_like_tropomi_o3_profile(args)


if __name__ == "__main__":
    main()
