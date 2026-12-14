import argparse
import os

import numpy as np
import xarray as xr

from climpy.utils.tropomi_utils import derive_tropomi_ch4_pressure_grid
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

TROPOMI User Guide: SRON-S5P-LEV2-MA-001 (Sec. 9.1.1 / Sec. 8.4.1, Eqs. 2-4):
  XCH4_mod = sum_l [ m_l * x_{a,l} + A_l * (m_l * x_{mod,l} - m_l * x_{a,l}) ] / sum_l m_l
where m_l is dry_air_subcolumns [mol m-2], A_l is the column averaging kernel, and
x_{a,l} is the SRON prior VMR profile (methane_profile_apriori / m_l).

Dry-air source choice (--dvair_source):
  - 'tropomi' (default, RECOMMENDED): Uses SRON's native `dry_air_subcolumns` as m_l.
    Preserves the exact Bayesian averaging-kernel closure identity (when x_mod == x_a,
    XCH4_mod == XCH4_apriori identically) and covers the full stratosphere up to ~0.10 hPa
    even when WRF stops at p_top = 50 hPa.
  - 'wrf': Integrates WRF dry-air mass (`integrate_wrf_dry_air_to_sat_layers`) from QVAPOR
    and pressure interfaces. Use ONLY for air-mass / Psfc / topography sensitivity tests
    or as a fallback for legacy NetCDFs lacking `dry_air_subcolumns`, because P_sfc^{WRF}
    != P_sfc^{TROPOMI} introduces surface-pressure mismatch into both x_{a,l} and 1/sum(m_l).

# Individual run
wrf_in=/scratch/osipovs/Data/AirQuality/THOFA/inversion/v5/run_srs_ref/wrfout_d01_2023-06-10_00_00_00
wrf_out=/scratch/osipovs/Data/AirQuality/THOFA/inversion/v5/run_srs_ref/pp/tropomi_like_ch4/wrfout_d01_2023-06-10_00_00_00
tropomi_in=/project/k10048/osipovs/Data/Copernicus/Sentinel-5P/THOFA_d02/S5P_OFFL_L2__CH4____20230610T084541_20230610T102711_29311_03_020500_20230612T004748.nc
python -u ${CLIMPY}climpy/wrf/pp_wrf_like_tropomi_ch4.py --wrf_in=${wrf_in} --wrf_out=${wrf_out} --tropomi_in=${tropomi_in}
'''


def pp_wrf_like_tropomi_ch4(args):
    print('pp_wrf_like_tropomi_ch4')
    print(f'--wrf_in={args.wrf_in} --wrf_out={args.wrf_out} --tropomi_in={args.tropomi_in}')
    # %% Prep TROPOMI
    tropomi_ds = xr.open_dataset(args.tropomi_in)
    derive_tropomi_ch4_pressure_grid(tropomi_ds)
    # %% Prep WRF (midnight-safe time interpolation, no hardcoded no2 dependency)
    keys = ['PH', 'PHB', 'P', 'PB', 'PSFC', 'ZNW', 'ZNU', 'MUB', 'MU', 'P_TOP', 'QVAPOR', 'ch4']
    wrf_ds = open_wrf_for_tropomi_time(args.wrf_in, tropomi_ds.time, keys)
    # %% Deriving intermediate diagnostics
    compute_dz(wrf_ds)
    compute_p(wrf_ds)
    compute_stag_p(wrf_ds)
    calculate_air_mass_dry(wrf_ds)

    # Dry-air subcolumn weights m_l [mol m-2] enter BOTH the prior VMR conversion
    # (x_{a,l} = methane_profile_apriori / m_l) and the final XCH4 column normalization
    # (1 / sum_l m_l) in SRON-S5P-LEV2-MA-001 Sec. 9.1.1 / 8.4.1, Eqs. 2-4:
    #   - 'tropomi' (default): guarantees exact closure XCH4(x_mod == x_a) == XCH4_apriori
    #     and avoids spurious Psfc/orography mismatch between coarse 7x5.5 km satellite
    #     footprints and WRF terrain, while natively covering strata above WRF p_top (~50 hPa).
    #   - 'wrf': conservative dry-air integration from WRF QVAPOR/dP; intended for
    #     dry-air mass sensitivity studies or fallback when `dry_air_subcolumns` is absent.
    dvair_source = getattr(args, 'dvair_source', 'tropomi')
    if dvair_source == 'tropomi' and 'dry_air_subcolumns' in tropomi_ds:
        dvair = tropomi_ds['dry_air_subcolumns']
    else:
        if dvair_source == 'tropomi':
            print('[CH4] INFO: dry_air_subcolumns not present in input granule; computing integrated WRF dvair.')
        dvair = integrate_wrf_dry_air_to_sat_layers(wrf_ds, tropomi_ds['p_sat_top'], tropomi_ds['p_sat_bot'])

    apriori_vmr_ppmv = 1e6 * (tropomi_ds['methane_profile_apriori'] / dvair.clip(min=1e-12))
    active_mask = tropomi_ds['qa_value'] >= 0.8 if 'qa_value' in tropomi_ds else None
    sat_ch4_ppmv = integrate_wrf_vmr_to_sat_layers(
        wrf_ds,
        'ch4',
        tropomi_ds['p_sat_top'],
        tropomi_ds['p_sat_bot'],
        apriori_vmr=apriori_vmr_ppmv,
        species='CH4',
        active_layer_mask=active_mask,
    )

    wrf_ds['xch4'] = sat_ch4_ppmv
    wrf_ds['dvair'] = dvair
    wrf_ds['dvch4'] = 1e-6 * sat_ch4_ppmv * dvair
    valid_px = np.isfinite(tropomi_ds['methane_profile_apriori']).all(dim='layer') & np.isfinite(wrf_ds['dvch4']).all(dim='layer')
    wrf_ds['vch4'] = (
        tropomi_ds.methane_profile_apriori.sum(dim='layer', skipna=False)
        + (tropomi_ds.column_averaging_kernel * (wrf_ds['dvch4'] - tropomi_ds.methane_profile_apriori)).sum(dim='layer', skipna=False)
    )
    wrf_ds['xch4_like_tropomi'] = (1e9 * wrf_ds['vch4'] / dvair.sum(dim='layer', skipna=False)).where(valid_px)
    wrf_ds.xch4_like_tropomi.attrs['units'] = '1e-9'
    wrf_ds = wrf_ds.rename_vars({'xch4_like_tropomi': 'methane_mixing_ratio_bias_corrected'})
    # %% Save the output
    print('Saving to:\n{}'.format(args.wrf_out))
    os.makedirs(os.path.dirname(args.wrf_out), exist_ok=True)
    export_keys = ['methane_mixing_ratio_bias_corrected']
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
    parser.add_argument(
        "--dvair_source",
        choices=["tropomi", "wrf"],
        default="tropomi",
        help="Source of dry_air_subcolumns: 'tropomi' (recommended for exact SRON kernel/prior closure and Psfc consistency) or 'wrf' (dry-air sensitivity tests / fallback if missing).",
    )
    args = parser.parse_args(argv)
    pp_wrf_like_tropomi_ch4(args)


if __name__ == "__main__":
    main()