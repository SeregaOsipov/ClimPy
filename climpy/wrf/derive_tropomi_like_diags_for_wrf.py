import argparse
from datetime import datetime
import os
from pathlib import Path
from types import SimpleNamespace

import xarray as xr

from climpy.configs.inversion_settings import initialize_tropomi_section_of_wrf_config
from climpy.utils.common_utils import regularize_display_in_terminal
from climpy.utils.tropomi_utils import (
    download_tropomi,
    download_tropomi_chocho,
    get_tropomi_species_configs,
    prepare_tropomi_metadata,
    process_metadata_deriving_tropomi_like_diags,
    regrid_tropomi_on_wrf_grid_in_batch,
)


def _strtobool(val: str) -> bool:
    v = str(val).strip().lower()
    if v in {'y', 'yes', 't', 'true', 'on', '1'}:
        return True
    if v in {'n', 'no', 'f', 'false', 'off', '0'}:
        return False
    raise ValueError(f"invalid truth value {val!r}")


def main(argv=None):
    regularize_display_in_terminal()

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", help="pycharm", default=None)
    parser.add_argument("--host", help="pycharm", default=None)
    parser.add_argument("--port", help="pycharm", default=None)
    parser.add_argument("--wrf_output_folder_path", required=True, help="wrf input file path")
    parser.add_argument(
        "--pp_output_folder_path",
        default=None,
        help="Optional output base folder for pp/tropomi_like_*.nc (defaults to --wrf_output_folder_path).",
    )
    parser.add_argument("--tropomi_meta_data_folder_path", required=True, help="Overrides default path with metadata files.")
    parser.add_argument("--overwrite_existing_files", type=_strtobool, default=True)
    parser.add_argument("--species", nargs='+', help="List of species to process (e.g., ch4 no2 co)", default=None)
    args = parser.parse_args(argv)

    all_species_configs = get_tropomi_species_configs(include_o3_pr=True)

    if args.species:
        print('Species Filter: {}'.format(args.species))
        selected_species = [s.lower() for s in args.species]
        tropomi_species_configs = [cfg for cfg in all_species_configs if cfg.diag_key in selected_species]
        found_keys = [cfg.diag_key for cfg in tropomi_species_configs]
        for s in selected_species:
            if s not in found_keys:
                raise Exception(f"Warning: Species '{s}' not recognized. Available: {found_keys}")
    else:
        tropomi_species_configs = get_tropomi_species_configs(include_o3_pr=False)

    wrf_config = SimpleNamespace(
        wrf_grid_id='THOFA_d02',
        wrf_output_folder_path=Path(args.wrf_output_folder_path),
        pp_output_folder_path=Path(args.pp_output_folder_path) if args.pp_output_folder_path else Path(args.wrf_output_folder_path),
        tropomi_meta_data_folder_path=Path(args.tropomi_meta_data_folder_path),
        wrf_filter_dates=[datetime(2023, 6, 1), datetime(2023, 6, 25)],
    )
    initialize_tropomi_section_of_wrf_config(wrf_config, tropomi_species_configs)

    configs = []
    for specie_settings in tropomi_species_configs:
        config = SimpleNamespace(**{**vars(wrf_config), **vars(specie_settings)})
        configs.append(config)

    aggregate_individual_tropomi_like_files = True

    for config in configs:
        print('Processing config: {}'.format(config.diag_key))
        time_aggregated_diag_fp = config.wrf_tropomi_like_diag_fps[config.diag_key]
        if not args.overwrite_existing_files and aggregate_individual_tropomi_like_files and time_aggregated_diag_fp.exists():
            print('Skipping. Result already exists: {}'.format(config.wrf_tropomi_like_diag_fps[config.diag_key]))
            continue

        meta_df = prepare_tropomi_metadata(config)
        need_to_download_tropomi = False
        if need_to_download_tropomi:
            download_tropomi_impl = download_tropomi_chocho if config.diag_key == 'chocho' else download_tropomi
            download_tropomi_impl(meta_df)
        regrid_tropomi_on_wrf_grid_in_batch(meta_df, config.wrf_grid_id, config.tropomi_key)
        process_metadata_deriving_tropomi_like_diags(meta_df, config)

        if aggregate_individual_tropomi_like_files:
            print('Merging individual files into one via xarray')
            processed_files = [Path(fp) for fp in meta_df.wrf_tropomi_like_diag_fp.tolist() if Path(fp).is_file()]
            if processed_files:
                datasets = []
                for fp in processed_files:
                    with xr.open_dataset(fp) as ds_orb:
                        datasets.append(ds_orb.load())
                merged = xr.concat(datasets, dim='time').sortby('time')
                Path(time_aggregated_diag_fp).parent.mkdir(parents=True, exist_ok=True)
                merged.to_netcdf(time_aggregated_diag_fp)
                print('Saved to {}'.format(time_aggregated_diag_fp))

                for fp in processed_files:
                    os.remove(fp)
                intermediate_folder = processed_files[0].parent
                if intermediate_folder.exists() and not any(intermediate_folder.iterdir()):
                    os.rmdir(intermediate_folder)

    print('derive_tropomi_like_diags_for_wrf.py completed successfully.')


if __name__ == "__main__":
    main()