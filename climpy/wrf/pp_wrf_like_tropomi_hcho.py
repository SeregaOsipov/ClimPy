import argparse
import os

import numpy as np
import xarray as xr

from climpy.utils.tropomi_utils import derive_tropomi_hcho_pressure_grid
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


def pp_wrf_like_tropomi_hcho(args):
    print('pp_wrf_like_tropomi_hcho')
    print(f'--wrf_in={args.wrf_in} --wrf_out={args.wrf_out} --tropomi_in={args.tropomi_in}')
    tropomi_ds = xr.open_dataset(args.tropomi_in)
    derive_tropomi_hcho_pressure_grid(tropomi_ds)

    keys = ['PH', 'PHB', 'P', 'PB', 'PSFC', 'ZNW', 'ZNU', 'MUB', 'MU', 'P_TOP', 'QVAPOR', 'hcho']
    wrf_ds = open_wrf_for_tropomi_time(args.wrf_in, tropomi_ds.time, keys)
    compute_dz(wrf_ds)
    compute_p(wrf_ds)
    compute_stag_p(wrf_ds)
    calculate_air_mass_dry(wrf_ds)

    ltp = tropomi_ds['tm5_tropopause_layer_index']
    layer_idx = xr.DataArray(np.arange(tropomi_ds.sizes['layer']), dims=('layer',), coords={'layer': tropomi_ds.layer})
    qa_ok = (tropomi_ds['qa_value'] > 0.5) if 'qa_value' in tropomi_ds else xr.ones_like(ltp, dtype=bool)
    ltp_ok = qa_ok & (ltp >= 0) & (ltp < tropomi_ds.sizes['layer'])
    trop_mask = ltp_ok & (layer_idx <= ltp)

    ap_vmr_ppmv = 1e6 * tropomi_ds['formaldehyde_profile_apriori'] if 'formaldehyde_profile_apriori' in tropomi_ds else None
    xhcho_ppmv = integrate_wrf_vmr_to_sat_layers(
        wrf_ds,
        'hcho',
        tropomi_ds['p_sat_top'],
        tropomi_ds['p_sat_bot'],
        apriori_vmr=ap_vmr_ppmv,
        species='HCHO',
        active_layer_mask=trop_mask,
    )
    dvair = integrate_wrf_dry_air_to_sat_layers(wrf_ds, tropomi_ds['p_sat_top'], tropomi_ds['p_sat_bot'])

    # DLR/BIRA HCHO averaging_kernel is already normalized by M_trop (De Smedt et al., 2018, Eqs. C1-C2).
    # Mask stratospheric layers above l_tp BEFORE finiteness check so stratospheric _FillValue does not drop pixels!
    ak_trop = tropomi_ds['averaging_kernel'].where(trop_mask, 0.0)
    valid_ak = np.isfinite(ak_trop).all(dim='layer')
    valid_px = ltp_ok & valid_ak

    wrf_ds['xhcho'] = xhcho_ppmv
    wrf_ds['dvair'] = dvair
    wrf_ds['trop_hcho_column_like_tropomi'] = (1e-6 * xhcho_ppmv * dvair * ak_trop).sum(dim='layer', skipna=False).where(valid_px)
    wrf_ds.trop_hcho_column_like_tropomi.attrs['long_name'] = 'TROPOMI-like tropospheric HCHO, derived from WRF output'
    wrf_ds.trop_hcho_column_like_tropomi.attrs['units'] = 'mol m-2'
    wrf_ds = wrf_ds.rename_vars({'trop_hcho_column_like_tropomi': 'formaldehyde_tropospheric_vertical_column'})

    print('Saving to:\n{}'.format(args.wrf_out))
    os.makedirs(os.path.dirname(args.wrf_out), exist_ok=True)
    export_keys = ['formaldehyde_tropospheric_vertical_column']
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
    pp_wrf_like_tropomi_hcho(args)


if __name__ == "__main__":
    main()
