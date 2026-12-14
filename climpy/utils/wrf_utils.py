from datetime import datetime
import logging
from pathlib import Path
import warnings

import numpy as np
import xoak
import climpy.utils.netcdf_utils as nc_utils
from climpy.utils.atmos_utils import DRY_AIR_MOLAR_MASS, STANDARD_GRAVITY
import matplotlib.pyplot as plt
import xarray as xr
import wrf as wrf
from wrf import Constants
import pandas as pd
from scipy import interpolate

__author__ = 'Sergey Osipov <Serega.Osipov@gmail.com>'

LOGGER = logging.getLogger(__name__)


class ClimPyDeprecationError(RuntimeError):
    """Python 3.12+ replacement for removed ``numba.DeprecationError``."""


class ModelTopCoverageError(ValueError):
    """Raised when WRF/model lid pressure ``p_top`` is inadequate for satellite comparison."""


def infer_wrf_p_top_pa(wrf_ds) -> float:
    """
    Infer WRF model lid pressure ``p_top`` [Pa].

    Uses ``P_TOP`` when present, otherwise reconstructs exact hydrostatic
    ``PB[-1] - ZNU[-1] * MUB`` (accurate even when ``P_TOP`` is stripped by
    ``iofields``), falling back to ``0.9 * min(pressure[-1])``.
    """
    if 'P_TOP' in wrf_ds:
        p_top = float(np.nanmedian(wrf_ds['P_TOP'].values))
        if np.isfinite(p_top) and p_top > 0:
            return p_top
    if 'PB' in wrf_ds and ('ZNU' in wrf_ds or 'ZNW' in wrf_ds):
        if 'ZNU' in wrf_ds:
            znu = np.asarray(wrf_ds['ZNU'].values, dtype=np.float64)
            znu_1d = znu[0] if znu.ndim > 1 else znu
        else:
            znw = np.asarray(wrf_ds['ZNW'].values, dtype=np.float64)
            znw_1d = znw[0] if znw.ndim > 1 else znw
            znu_1d = 0.5 * (znw_1d[:-1] + znw_1d[1:])
        pb = wrf_ds['PB']
        if pb.sizes.get('bottom_top', 0) >= 2 and len(znu_1d) >= 2:
            # Two-level linear elimination of the column-weight factor:
            #   - Under HYBRID_OPT=2 (etac=0.2), top levels with eta <= etac are purely
            #     isobaric: PB(k) = P_TOP + ZNU(k) * (P00 - P_TOP), whereas naive
            #     PB[-1] - ZNU[-1]*MUB has ~30 Pa terrain error because MUB != (P00 - P_TOP).
            #   - Under HYBRID_OPT=0, PB(k) = P_TOP + ZNU(k) * MUB.
            # Eliminating the second term across k=-1 and k=-2 recovers exact P_TOP in both modes.
            pb1 = np.asarray(pb.isel(bottom_top=-1).values, dtype=np.float64)
            pb2 = np.asarray(pb.isel(bottom_top=-2).values, dtype=np.float64)
            z1, z2 = float(znu_1d[-1]), float(znu_1d[-2])
            if z2 != z1:
                p_top = float(np.nanmedian((pb1 * z2 - pb2 * z1) / (z2 - z1)))
                if np.isfinite(p_top) and p_top > 0:
                    return p_top
        if 'MUB' in wrf_ds:
            pb_top = np.asarray(pb.isel(bottom_top=-1).values, dtype=np.float64)
            mub = np.asarray(wrf_ds['MUB'].values, dtype=np.float64)
            p_top = float(np.nanmedian(pb_top - float(znu_1d[-1]) * mub))
            if np.isfinite(p_top) and p_top > 0:
                return p_top
    if 'pressure' in wrf_ds:
        p_mid_top = np.asarray(wrf_ds['pressure'].isel(bottom_top=-1).values, dtype=np.float64)
        return 0.9 * float(np.nanmin(p_mid_top))
    raise ModelTopCoverageError("Cannot infer WRF model top pressure p_top: missing P_TOP, PB/MUB, and pressure.")


def validate_and_report_ptop_coverage(
    wrf_ds,
    sat_top_pa,
    *,
    species: str = "",
    has_apriori: bool = True,
    apriori_valid_above_ptop: bool = True,
    max_stitchable_ptop_pa: float = 10000.0,
    allow_stitching: bool = True,
    psfc_pa: float | None = None,
) -> dict:
    """
    Validate model lid ``p_top`` coverage against satellite pressure layers.

    Prints and logs an explicit notification if upper-air stratospheric stitching
    is used, or raises ``ModelTopCoverageError`` when ``p_top`` is inadequate
    without valid a-priori closure or lies below ``max_stitchable_ptop_pa``.
    """
    p_top_pa = infer_wrf_p_top_pa(wrf_ds)
    sat_top_arr = np.asarray(sat_top_pa, dtype=np.float64)
    finite_tops = sat_top_arr[np.isfinite(sat_top_arr) & (sat_top_arr >= 0.0)]
    if finite_tops.size == 0:
        raise ModelTopCoverageError(f"[{species or 'TROPOMI'}] Satellite top pressure contains no finite non-negative values.")
    req_top_pa = float(np.min(finite_tops))

    if not np.isfinite(p_top_pa) or p_top_pa <= 0.0:
        raise ModelTopCoverageError(f"[{species or 'TROPOMI'}] Invalid model lid pressure p_top={p_top_pa!r} Pa.")

    tag = species or "TROPOMI"
    if p_top_pa <= req_top_pa:
        msg = (
            f"[p_top check] {tag}: model p_top = {p_top_pa / 100.0:.2f} hPa <= "
            f"required satellite top {req_top_pa / 100.0:.2f} hPa -> 100% native vertical coverage (no stitching needed)."
        )
        LOGGER.info(msg)
        print(msg)
        return {"p_top_pa": p_top_pa, "req_top_pa": req_top_pa, "stitched": False, "stitched_mass_pct": 0.0}

    if not allow_stitching or not has_apriori:
        raise ModelTopCoverageError(
            f"[{tag}] Inadequate model lid p_top = {p_top_pa / 100.0:.2f} hPa > required satellite top "
            f"{req_top_pa / 100.0:.2f} hPa, and stratospheric stitching is unavailable "
            f"(has_apriori={has_apriori}, allow_stitching={allow_stitching})."
        )
    if p_top_pa > max_stitchable_ptop_pa:
        raise ModelTopCoverageError(
            f"[{tag}] Model lid p_top = {p_top_pa / 100.0:.2f} hPa exceeds maximum stitchable threshold "
            f"{max_stitchable_ptop_pa / 100.0:.2f} hPa; refusing invalid model-satellite comparison."
        )
    if not apriori_valid_above_ptop:
        raise ModelTopCoverageError(
            f"[{tag}] Model p_top = {p_top_pa / 100.0:.2f} hPa requires stitching "
            f"[{req_top_pa / 100.0:.2f}..{p_top_pa / 100.0:.2f} hPa], but satellite a-priori is missing/NaN above p_top."
        )

    if psfc_pa is not None:
        ref_ps = float(psfc_pa)
    elif 'PSFC' in wrf_ds:
        ref_ps = float(np.nanmedian(wrf_ds['PSFC'].values))
    else:
        ref_ps = 101325.0
    stitched_pct = 100.0 * max(0.0, p_top_pa - req_top_pa) / max(ref_ps - req_top_pa, 1.0)
    msg = (
        f"[p_top stitching] {tag}: model p_top = {p_top_pa / 100.0:.2f} hPa > satellite top "
        f"{req_top_pa / 100.0:.2f} hPa -> stitching upper [{req_top_pa / 100.0:.2f}..{p_top_pa / 100.0:.2f} hPa] "
        f"(~{stitched_pct:.2f}% of column mass) with satellite a-priori profile."
    )
    LOGGER.info(msg)
    print(msg)
    return {"p_top_pa": p_top_pa, "req_top_pa": req_top_pa, "stitched": True, "stitched_mass_pct": stitched_pct}


def _reconstruct_monotone_edges_1d(p_mid_1d, p_sfc_val, p_top_val=None):
    """Reconstruct strictly monotone layer edges from layer midpoints."""
    n_z = len(p_mid_1d)
    edges = np.empty(n_z + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (p_mid_1d[:-1] + p_mid_1d[1:])
    edges[0] = np.maximum(p_sfc_val, p_mid_1d[0] + 0.5 * (p_mid_1d[0] - p_mid_1d[1]))
    top_guess = 0.95 * p_mid_1d[-1] if p_top_val is None else min(float(p_top_val), 0.95 * p_mid_1d[-1])
    edges[-1] = top_guess
    return edges


def _integrate_profile_overlap_np(mod_val, mod_p_edge, sat_p_top, sat_p_bot, upper_fill, use_surface_hold=True):
    """
    Conservatively integrate intensive ``mod_val`` over pressure intervals
    ``[sat_p_top, sat_p_bot]`` with optional ``upper_fill`` above model ``p_top``.

    Supports arbitrary leading broadcast dimensions and orientation of ``mod_p_edge``
    (bottom->top decreasing or top->bottom increasing) and ``sat_p_top < sat_p_bot``.
    """
    n_z = mod_val.shape[-1]
    n_lay = sat_p_top.shape[-1]
    bshape = np.broadcast_shapes(
        mod_val.shape[:-1],
        mod_p_edge.shape[:-1],
        sat_p_top.shape[:-1],
        sat_p_bot.shape[:-1],
        upper_fill.shape[:-1],
    )
    mv = np.broadcast_to(np.asarray(mod_val, dtype=np.float64), (*bshape, n_z)).reshape(-1, n_z)
    me = np.broadcast_to(np.asarray(mod_p_edge, dtype=np.float64), (*bshape, n_z + 1)).reshape(-1, n_z + 1)
    st = np.broadcast_to(np.asarray(sat_p_top, dtype=np.float64), (*bshape, n_lay)).reshape(-1, n_lay)
    sb = np.broadcast_to(np.asarray(sat_p_bot, dtype=np.float64), (*bshape, n_lay)).reshape(-1, n_lay)
    uf = np.broadcast_to(np.asarray(upper_fill, dtype=np.float64), (*bshape, n_lay)).reshape(-1, n_lay)

    # Ensure model axis is ordered top -> bottom (increasing pressure)
    if np.nanmean(me[:, 0]) > np.nanmean(me[:, -1]):
        me = me[:, ::-1]
        mv = mv[:, ::-1]

    # Partition each satellite layer [sat_top, sat_bot] into three exact pressure regimes
    # rather than interpolating across layer midpoints, so total column mass and layer
    # thickness dP = sat_bot - sat_top are strictly conserved:
    # 1) Interior overlap (ov_dp): pressure-weighted mean over overlapping WRF levels.
    mod_top = me[:, :-1]
    mod_bot = me[:, 1:]

    ov_top = np.maximum(st[:, :, None], mod_top[:, None, :])
    ov_bot = np.minimum(sb[:, :, None], mod_bot[:, None, :])
    ov_dp = np.maximum(0.0, ov_bot - ov_top)

    mv_safe = np.where(np.isfinite(mv), mv, 0.0)
    mod_num = np.sum(ov_dp * mv_safe[:, None, :], axis=2)
    mod_dp = np.sum(ov_dp, axis=2)

    # 2) Stratospheric closure above WRF p_top (strat_dp): regional WRF typically stops at
    # p_top = 50 hPa (~5% of total atmospheric mass lies at 0..50 hPa). Filling this gap
    # with the satellite a-priori (x_mod == x_a) forces zero spurious stratospheric kernel
    # increment A_l*(x_mod - x_a) instead of truncating the column or inserting NaNs.
    strat_bot = np.minimum(sb, me[:, :1])
    strat_dp = np.maximum(0.0, strat_bot - st)
    uf_safe = np.where(np.isfinite(uf), uf, 0.0)

    # 3) Near-surface orography mismatch (sfc_dp): when a coarse satellite footprint sits at
    # higher surface pressure than WRF terrain (P_sfc^{sat} > P_sfc^{WRF}), hold the
    # lowest model PBL concentration constant across [P_sfc^{WRF}, P_sfc^{sat}] so the
    # satellite layer thickness (strat_dp + mod_dp + sfc_dp == sb - st) stays conserved.
    if use_surface_hold:
        sfc_top = np.maximum(st, me[:, -1:])
        sfc_dp = np.maximum(0.0, sb - sfc_top)
        sfc_num = sfc_dp * mv_safe[:, -1:]
    else:
        sfc_dp = 0.0
        sfc_num = 0.0

    total_num = strat_dp * uf_safe + mod_num + sfc_num
    total_dp = strat_dp + mod_dp + sfc_dp
    out = np.where(np.isfinite(st) & np.isfinite(sb) & (sb > st), total_num / np.maximum(total_dp, 1e-6), np.nan)
    return out.reshape(*bshape, n_lay)


def integrate_wrf_vmr_to_sat_layers(
    wrf_ds,
    wrf_key: str,
    sat_p_top: xr.DataArray,
    sat_p_bot: xr.DataArray,
    *,
    apriori_vmr: xr.DataArray | None = None,
    species: str = "",
    max_stitchable_ptop_pa: float = 10000.0,
    allow_stitching: bool = True,
    active_layer_mask: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Conservatively integrate intensive WRF VMR ``wrf_ds[wrf_key]`` onto
    ``[sat_p_top, sat_p_bot]`` layers, checking ``p_top`` coverage and stitching
    stratospheric pressures above WRF ``p_top`` with ``apriori_vmr``.
    """
    if wrf_key == 'air_mass_dry':
        raise ValueError("Extensive layer mass 'air_mass_dry' must not be averaged as VMR; use integrate_wrf_dry_air_to_sat_layers().")
    if 'pressure_stag' not in wrf_ds:
        compute_p(wrf_ds)
        compute_stag_p(wrf_ds)

    sat_top_check = sat_p_top.where(active_layer_mask) if active_layer_mask is not None else sat_p_top
    sat_top_arr = np.asarray(sat_top_check.values, dtype=np.float64)
    has_active_pixels = bool(np.any(np.isfinite(sat_top_arr) & (sat_top_arr >= 0.0)))

    if not has_active_pixels:
        msg = f"[p_top check] {species or wrf_key}: 0 active QA-valid satellite pixels in orbit; emitting all-NaN slice."
        LOGGER.info(msg)
        print(msg)
    else:
        ap_valid = True
        if apriori_vmr is not None:
            p_top_pa = infer_wrf_p_top_pa(wrf_ds)
            upper_sel = (sat_p_top < p_top_pa) & sat_p_top.notnull() & sat_p_bot.notnull()
            if active_layer_mask is not None:
                upper_sel = upper_sel & active_layer_mask
            ap_b, sel_b = xr.broadcast(apriori_vmr, upper_sel)
            sel_arr = np.asarray(sel_b.values, dtype=bool)
            if np.any(sel_arr):
                vals = np.asarray(ap_b.values, dtype=np.float64)[sel_arr]
                ap_valid = bool(vals.size > 0 and np.all(np.isfinite(vals)))

        validate_and_report_ptop_coverage(
            wrf_ds,
            sat_top_arr,
            species=species or wrf_key,
            has_apriori=(apriori_vmr is not None),
            apriori_valid_above_ptop=ap_valid,
            max_stitchable_ptop_pa=max_stitchable_ptop_pa,
            allow_stitching=allow_stitching,
        )

    ap_da = apriori_vmr if apriori_vmr is not None else xr.zeros_like(sat_p_top)
    da = xr.apply_ufunc(
        _integrate_profile_overlap_np,
        wrf_ds[wrf_key],
        wrf_ds['pressure_stag'],
        sat_p_top,
        sat_p_bot,
        ap_da,
        kwargs={'use_surface_hold': True},
        input_core_dims=[['bottom_top'], ['bottom_top_stag'], ['layer'], ['layer'], ['layer']],
        output_core_dims=[['layer']],
        vectorize=False,
        dask='parallelized',
        output_dtypes=[np.float64],
        keep_attrs=True,
    )
    return da


def integrate_wrf_dry_air_to_sat_layers(wrf_ds, sat_p_top: xr.DataArray, sat_p_bot: xr.DataArray) -> xr.DataArray:
    """
    Integrate WRF dry-air mass onto satellite pressure layers ``[sat_p_top, sat_p_bot]``
    returning ``mol m^-2`` per layer using CIPM-2007 ``DRY_AIR_MOLAR_MASS``.

    Uses specific dry-air pressure fraction ``1 / (1 + QVAPOR)`` (or
    ``g * air_mass_dry / dP`` if ``QVAPOR`` is unavailable) over WRF levels,
    with dry stratospheric closure (fraction = 1.0) above WRF ``p_top``.
    """
    if 'pressure_stag' not in wrf_ds:
        compute_p(wrf_ds)
        compute_stag_p(wrf_ds)

    # Apply hydrostatic dry-air partition m_dry = dP * (1 / (1 + QVAPOR)) / (g * M_dry):
    # `dry_frac` is an INTENSIVE dimensionless ratio, integrated onto [sat_p_top, sat_p_bot]
    # with stratospheric dry closure (q_v -> 0 => dry_frac = 1.0 above p_top) and then
    # multiplied by exact satellite layer thickness dp_sat = sat_p_bot - sat_p_top.
    if 'QVAPOR' in wrf_ds:
        dry_frac = 1.0 / (1.0 + wrf_ds['QVAPOR'].clip(min=0.0))
    else:
        if 'air_mass_dry' not in wrf_ds:
            calculate_air_mass_dry(wrf_ds)
        dry_frac = ((STANDARD_GRAVITY * wrf_ds['air_mass_dry']) / wrf_ds['dP'].clip(min=1.0)).clip(min=0.90, max=1.0)

    sat_dry_frac = xr.apply_ufunc(
        _integrate_profile_overlap_np,
        dry_frac,
        wrf_ds['pressure_stag'],
        sat_p_top,
        sat_p_bot,
        xr.ones_like(sat_p_top),
        kwargs={'use_surface_hold': True},
        input_core_dims=[['bottom_top'], ['bottom_top_stag'], ['layer'], ['layer'], ['layer']],
        output_core_dims=[['layer']],
        vectorize=False,
        dask='parallelized',
        output_dtypes=[np.float64],
    )
    dp_sat = (sat_p_bot - sat_p_top).clip(min=0.0)
    dvair = (dp_sat * sat_dry_frac) / (STANDARD_GRAVITY * DRY_AIR_MOLAR_MASS)
    dvair.attrs['units'] = 'mol m-2'
    dvair.attrs['long_name'] = 'integrated WRF dry air subcolumn'
    return dvair


def open_wrf_for_tropomi_time(wrf_in, target_time_da, keys):
    """
    Open WRF file (and adjacent daily files if ``target_time_da`` falls outside its
    time bounds, e.g. ``23:00–23:59 UTC``) and linearly interpolate in time.
    """
    wrf_path = Path(wrf_in)
    with xr.open_dataset(wrf_path) as ds_raw:
        wrf_ds = fix_time_variable_in_wrf_output(ds_raw)
        # Preserve spatial coordinates (XLAT/XLONG) alongside requested physical variables
        req_keys = list(dict.fromkeys([*keys, 'XLAT', 'XLONG']))
        sel_keys = [k for k in req_keys if k in wrf_ds.variables]
        wrf_ds = wrf_ds[sel_keys].load()

    coord_keys = [k for k in ('XLAT', 'XLONG') if k in wrf_ds]
    if coord_keys:
        wrf_ds = wrf_ds.set_coords(coord_keys)

    # Handle both 0-D scalar DataArray time (from regional swath) and 1-D vector time arrays
    raw_t = np.atleast_1d(np.asarray(target_time_da.values)).ravel()
    tgt_vals = pd.DatetimeIndex(pd.to_datetime(raw_t)).dropna()
    if len(tgt_vals) > 0:
        wrf_all = sorted(p for p in wrf_path.parent.glob('wrfout_d*') if p.is_file())
        min_wrf_t = pd.Timestamp(wrf_ds.time.min().values)
        max_wrf_t = pd.Timestamp(wrf_ds.time.max().values)
        min_tgt_t = pd.Timestamp(tgt_vals.min())
        max_tgt_t = pd.Timestamp(tgt_vals.max())

        chunks = [wrf_ds]
        # Prepend preceding file tail if an early orbit timestamp precedes min_wrf_t
        if min_tgt_t < min_wrf_t:
            prev_candidates = [p for p in wrf_all if p.name < wrf_path.name]
            if prev_candidates:
                with xr.open_dataset(prev_candidates[-1]) as ds_prev_raw:
                    ds_prev = fix_time_variable_in_wrf_output(ds_prev_raw)
                    ds_prev = ds_prev[[k for k in sel_keys if k in ds_prev.variables]].sel(
                        time=slice(min_tgt_t - pd.Timedelta(hours=2), None)
                    ).load()
                if ds_prev.sizes.get('time', 0) > 0:
                    chunks.insert(0, ds_prev)

        # Append next file head so late orbits between last hourly frame and 00:00Z interpolate cleanly
        if max_tgt_t > max_wrf_t:
            next_candidates = [p for p in wrf_all if p.name > wrf_path.name]
            if next_candidates:
                with xr.open_dataset(next_candidates[0]) as ds_next_raw:
                    ds_next = fix_time_variable_in_wrf_output(ds_next_raw)
                    ds_next = ds_next[[k for k in sel_keys if k in ds_next.variables]].sel(
                        time=slice(None, max_tgt_t + pd.Timedelta(hours=2))
                    ).load()
                if ds_next.sizes.get('time', 0) > 0:
                    chunks.append(ds_next)

        if len(chunks) > 1:
            wrf_ds = xr.concat(chunks, dim='time')
            _, uniq_idx = np.unique(wrf_ds['time'].values, return_index=True)
            wrf_ds = wrf_ds.isel(time=np.sort(uniq_idx))

    wrf_ds = wrf_ds.interp(time=target_time_da, method='linear', kwargs={'bounds_error': True})
    if 'time' not in wrf_ds.dims:
        wrf_ds = wrf_ds.expand_dims('time').transpose('time', ...)
    wrf_ds.encoding['unlimited_dims'] = {'time'}
    return wrf_ds


def column_averaging_1d_impl(wrf_da_1d, wrf_pressure_1d, tropomi_pressure_bins_1d):
    '''
    Conservatively average 1D WRF profile between monotonic increasing ``tropomi_pressure_bins_1d``.
    Returns exact ``len(tropomi_pressure_bins_1d) - 1`` layers (e.g. 12 for 13 edges).
    '''
    n_out = len(tropomi_pressure_bins_1d) - 1
    if tropomi_pressure_bins_1d[0] < 0 or np.isnan(tropomi_pressure_bins_1d).any():
        return np.full(n_out, np.nan, dtype=float)

    w_p = np.asarray(wrf_pressure_1d, dtype=np.float64)
    w_v = np.asarray(wrf_da_1d, dtype=np.float64)
    if np.nanmean(w_p[:1]) > np.nanmean(w_p[-1:]):
        w_p = w_p[::-1]
        w_v = w_v[::-1]
    w_edge = _reconstruct_monotone_edges_1d(w_p[::-1], p_sfc_val=w_p[-1] + 0.5 * abs(w_p[-1] - w_p[-2]))[::-1]
    sat_top = np.asarray(tropomi_pressure_bins_1d[:-1], dtype=np.float64)
    sat_bot = np.asarray(tropomi_pressure_bins_1d[1:], dtype=np.float64)
    return _integrate_profile_overlap_np(w_v, w_edge, sat_top, sat_bot, np.full(n_out, np.nan), use_surface_hold=True)


def average_wrf_diag_between_tropomi_staggered_pressure_grid(wrf_ds, wrf_key, tropomi_ds):
    """Conservatively average intensive WRF diagnostic between TROPOMI CH4 staggered pressure levels."""
    if wrf_key == 'air_mass_dry':
        raise ValueError("Extensive layer mass 'air_mass_dry' must not be averaged; use integrate_wrf_dry_air_to_sat_layers().")
    p_stag_asc = tropomi_ds.p_stag.sel(level=slice(None, None, -1))
    sat_top = p_stag_asc.isel(level=slice(0, -1)).rename({'level': 'layer'})
    sat_bot = p_stag_asc.isel(level=slice(1, None)).rename({'level': 'layer'})
    return integrate_wrf_vmr_to_sat_layers(wrf_ds, wrf_key, sat_top, sat_bot, species='CH4_legacy')


def interpolation_in_pressure_1d_impl(wrf_da_1d, wrf_pressure_1d, tropomi_pressure_1d, tropomi_qa_value_1d):
    '''
    This function interpolates intensive wrf profile to tropomi pressure levels
    '''
    if tropomi_qa_value_1d == 0:
        return np.full_like(tropomi_pressure_1d, np.nan, dtype=float)

    interp_func = interpolate.interp1d(wrf_pressure_1d, wrf_da_1d, kind='linear', bounds_error=False, fill_value=np.nan)
    return interp_func(tropomi_pressure_1d)


def interpolate_wrf_diag_to_tropomi_rho_pressure_grid(wrf_ds, wrf_key, tropomi_ds):
    if wrf_key == 'air_mass_dry':
        raise ValueError("Extensive layer mass 'air_mass_dry' must not be linearly interpolated; use integrate_wrf_dry_air_to_sat_layers().")
    print('Remember that interpolated DIAG profile will contain NaNs if TROPOMI top is above WRF top; prefer integrate_wrf_vmr_to_sat_layers().')
    da = xr.apply_ufunc(interpolation_in_pressure_1d_impl, wrf_ds[wrf_key], wrf_ds.pressure, tropomi_ds.p_rho, tropomi_ds.qa_value,
                        input_core_dims=[['bottom_top'], ['bottom_top'], ['layer'],[]],
                        output_core_dims=[['layer']],
                        vectorize=True,
                        dask='parallelized',
                        output_dtypes=[wrf_ds[wrf_key].dtype],
                        keep_attrs=True,
                        )
    return da


## PP section


def calculate_air_mass_dry(wrf_ds):
    '''
    Calculate dry air mass per unit area in kg / m^2
    Divide by dz to get air density
    '''
    d_eta = -1 * wrf_ds.ZNW.diff(dim='bottom_top_stag').rename({'bottom_top_stag': 'bottom_top'})
    d_eta.name = 'd_eta'
    d_eta.attrs['description'] = 'layers thickness in eta coordinates'
    d_eta.attrs['units'] = '1'

    wrf_ds['air_mass_dry'] = (wrf_ds.MUB + wrf_ds.MU) / STANDARD_GRAVITY * d_eta  # kg / m^2
    wrf_ds['air_mass_dry'].attrs['units'] = 'kg m-2'


def compute_dz(wrf_ds):
    wrf_ds['z_stag'] = (wrf_ds.PH+wrf_ds.PHB) / Constants.G

    wrf_ds['dz'] = wrf_ds.z_stag.diff(dim='bottom_top_stag').rename({'bottom_top_stag': 'bottom_top'})  # m
    wrf_ds.dz.name = 'dZ'
    wrf_ds.dz.attrs['description'] = 'layers thickness dZ'
    wrf_ds.dz.attrs['units'] = 'm'


def compute_stag_z(nc_in, time_index=None, squeeze=False):
    z_stag = wrf.getvar(nc_in, "zstag", timeidx=time_index, squeeze=squeeze)

    dz = z_stag.diff(dim='bottom_top_stag').rename({'bottom_top_stag': 'bottom_top'})  # m
    dz.name = 'dZ'
    dz.attrs['description'] = 'layers thickness dZ'
    dz.attrs['units'] = 'm'

    return z_stag, dz


def compute_p(wrf_ds):
    wrf_ds['pressure'] = wrf_ds.P + wrf_ds.PB  # Pa


def compute_stag_p(wrf_ds):
    '''
    Monotonically reconstruct staggered pressure interfaces from mid-layer pressures
    anchored at PSFC (surface) and ``infer_wrf_p_top_pa(wrf_ds)`` (top), eliminating
    sawtooth (-1)^k oscillations.
    '''
    if 'pressure' not in wrf_ds:
        compute_p(wrf_ds)
    p_top_pa = infer_wrf_p_top_pa(wrf_ds)
    pressure_stag, dp = compute_stag_pressure_impl(wrf_ds.pressure, wrf_ds.PSFC, wrf_ds.z_stag, p_top=p_top_pa)
    wrf_ds['pressure_stag'] = pressure_stag
    wrf_ds['dP'] = dp


def compute_stag_pressure(nc_in, time_index=None, squeeze=False):
    pressure = wrf.getvar(nc_in, "pressure", timeidx=time_index, squeeze=False)
    p_sfc = wrf.getvar(nc_in, 'PSFC', timeidx=time_index, squeeze=False) / 10 ** 2
    z_stag, dz = compute_stag_z(nc_in, time_index, squeeze)
    p_top_hpa = None
    if hasattr(nc_in, 'variables') and 'P_TOP' in nc_in.variables:
        p_top_hpa = float(np.nanmedian(nc_in.variables['P_TOP'][:])) / 100.0
    pressure_stag, dp = compute_stag_pressure_impl(pressure, p_sfc, z_stag, p_top=p_top_hpa)

    return pressure, pressure_stag, p_sfc, dp, z_stag, dz


def compute_stag_pressure_impl(pressure, p_sfc, z_stag, p_top=None):
    """Monotonically reconstruct staggered interface pressures (units match ``pressure`` and ``p_sfc``)."""
    z_dim = 'bottom_top'
    stag_dim = 'bottom_top_stag'
    p_ax = pressure.dims.index(z_dim)
    if z_stag is not None:
        s_ax = z_stag.dims.index(stag_dim)
        out_dims = z_stag.dims
        out_coords = z_stag.coords
    else:
        s_ax = p_ax
        out_dims = tuple(stag_dim if d == z_dim else d for d in pressure.dims)
        out_coords = {k: v for k, v in pressure.coords.items() if z_dim not in v.dims}

    p_mid = np.moveaxis(np.asarray(pressure.values, dtype=np.float64), p_ax, 0)
    # Ensure p_sfc broadcasts to p_mid[0] shape
    psfc_arr = np.broadcast_to(np.asarray(p_sfc.values, dtype=np.float64), p_mid.shape[1:])

    n_z = p_mid.shape[0]
    p_edge = np.empty((n_z + 1, *p_mid.shape[1:]), dtype=np.float64)
    p_edge[1:-1] = 0.5 * (p_mid[:-1] + p_mid[1:])
    p_edge[0] = np.maximum(psfc_arr, p_mid[0] + 0.5 * (p_mid[0] - p_mid[1]))
    top_bound = 0.95 * p_mid[-1]
    if p_top is not None and np.isfinite(p_top) and p_top > 0:
        p_edge[-1] = np.minimum(float(p_top), top_bound)
    else:
        p_edge[-1] = top_bound

    p_edge_aligned = np.moveaxis(p_edge, 0, s_ax)
    pressure_stag = xr.DataArray(p_edge_aligned, coords=out_coords, dims=out_dims, name='pressure_stag')

    dp = -1 * pressure_stag.diff(dim=stag_dim).rename({stag_dim: z_dim})
    dp.name = 'dP'
    dp.attrs['description'] = 'layers thickness dP'
    dp.attrs['units'] = pressure.attrs.get('units', 'Pa')

    return pressure_stag, dp


# Utils Section


def inject_geo_em_coordinates(ds, geo_em_fp):
    # Supplements the missing the coordinates in emissions from geo_em file
    geo_em_ds = xr.open_dataset(geo_em_fp)
    geo_em_ds = geo_em_ds.isel(Time=0)

    ds['XLONG'] = geo_em_ds.XLONG_M
    ds['XLAT'] = geo_em_ds.XLAT_M
    ds = ds.set_coords(['XLAT', 'XLONG'])
    ds.xoak.set_index(['XLAT', 'XLONG'], 'sklearn_geo_balltree')

    return ds


def plot_domain(nc, subplot_config=111):
    """
    quick way to plot the WRF simulation domain
    :param nc:
    :return:
    """
    # import to work with WRF output
    import wrf as wrf  # wrf-python library https://wrf-python.readthedocs.io/en/latest/

    projection = wrf.get_cartopy(wrfin=nc)  # Set the GeoAxes to the projection used by WRF
    ax = plt.subplot(subplot_config, projection=projection)  # axes
    ax.coastlines('50m', linewidth=0.8)

    # Set the map bounds
    ax.set_xlim(wrf.cartopy_xlim(wrfin=nc))
    ax.set_ylim(wrf.cartopy_ylim(wrfin=nc))

    # Add the gridlines
    # ax.gridlines(color="black", linestyle="dotted")
    # gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, x_inline=False, y_inline=False)

    return ax


def derive_wrf_net_flux_from_accumulated_value(nc, acc_down_name, acc_up_name, tyxSlicesArray, dt):
    down_accumulated = nc.variables[acc_down_name][tyxSlicesArray]
    up_accumulated = nc.variables[acc_up_name][tyxSlicesArray]

    down = down_accumulated[1:] - down_accumulated[:-1]
    up = up_accumulated[1:] - up_accumulated[:-1]

    # convert J to W
    dt_second = dt.days*24*60*60+dt.seconds
    down /= dt_second
    up /= dt_second
    net = down - up

    # net_masked = np.ma.array(np.empty(down_accumulated.shape))
    # net_masked[0] = np.NaN
    # net_masked.mask = land_mask[np.newaxis, :, :]
    # net_masked.data[1:] = net

    return net, down, up


def derive_wrf_net_flux_from_instanteneous_value(nc, down_name, up_name, tyxSlicesArray, dt): #, land_mask, daily_mean_number_of_steps):
    down_flux = nc.variables[down_name][tyxSlicesArray]
    up_flux = nc.variables[up_name][tyxSlicesArray]
    net_flux = down_flux - up_flux

    # net_masked = np.ma.array(net_flux)
    # net_masked.mask = land_mask[np.newaxis, :, :]

    # down_masked = np.ma.array(down_flux)
    # down_masked.mask = land_mask[np.newaxis, :, :]

    # up_masked = np.ma.array(up_flux)
    # up_masked.mask = land_mask[np.newaxis, :, :]

    # return compute_wrf_daily_data(net_masked, daily_mean_number_of_steps), compute_wrf_daily_data(down_masked, daily_mean_number_of_steps), compute_wrf_daily_data(up_masked, daily_mean_number_of_steps)

    return net_flux, down_flux, up_flux


def compute_wrf_daily_data(data, daily_mean_number_of_steps):
    data = data.reshape((-1, daily_mean_number_of_steps) + data.shape[1:])
    data = np.nanmean(data, axis=1)
    return data


def prepare_wrf_net_flux(nc, acc_down_name, acc_up_name, tyxSlicesArray, land_mask, daily_mean_number_of_steps):
    down = nc.variables[acc_down_name][tyxSlicesArray]
    up = nc.variables[acc_up_name][tyxSlicesArray]
    net = down - up
    # convert J to W
    net /= 3 * 60 * 60

    net = compute_wrf_daily_data(net, daily_mean_number_of_steps)
    net = np.ma.array(net)
    net.mask = land_mask[np.newaxis, :, :]

    return net


def fix_time_variable_in_wrf_output(ds):
    if 'XTIME' in ds.dims:
        ds = ds.rename({'XTIME': 'time'})
    else:
        time_datetime = pd.to_datetime(ds.Times.astype(str).str.replace('_', ' '))
        ds = ds.assign(Time=time_datetime)
        if 'Times' in ds.data_vars.keys():
            ds = ds.drop_vars('Times')
        ds = ds.rename({'Time': 'time'})

    if ds.time.dtype != 'datetime64[ns]':  # Fix the issue when WRF time data is treated as US instead of NS
        ds['time'] = ds.time.astype('datetime64[ns]')

    return ds


def generate_netcdf_uniform_time_data(time_variable, td1=None, td2=None):
    warnings.warn("generate_netcdf_uniform_time_data is deprecated; use fix_time_variable_in_wrf_output", DeprecationWarning)
    raise ClimPyDeprecationError("This logic is no longer compatible. Replace with fix_time_variable_in_wrf_output")
    if td1 is None:
        # td1 = dt.datetime.strptime(str(netCDF4.chartostring(time_variable[0])), '%Y-%m-%d_%H:%M:%S')
        td1 = datetime.strptime(''.join([char.decode("utf-8") for char in time_variable[0]]), '%Y-%m-%d_%H:%M:%S')
    if td2 is None:
        td2 = datetime.strptime(''.join([char.decode("utf-8") for char in time_variable[1]]), '%Y-%m-%d_%H:%M:%S')
    rawTimeData = nc_utils.generate_netcdf_uniform_time_data(time_variable, td1, td2)

    return rawTimeData


def generate_xarray_uniform_time_data(time_variable, td1=None, td2=None):
    warnings.warn("generate_xarray_uniform_time_data is deprecated; use fix_time_variable_in_wrf_output", DeprecationWarning)
    raise ClimPyDeprecationError("This logic is no longer compatible. Replace with fix_time_variable_in_wrf_output")
    if td1 is None:
        td1 = datetime.strptime(time_variable[0].values.tobytes().decode("utf-8"), '%Y-%m-%d_%H:%M:%S')
    if td2 is None:
        td2 = datetime.strptime(time_variable[1].values.tobytes().decode("utf-8"), '%Y-%m-%d_%H:%M:%S')
    rawTimeData = nc_utils.generate_netcdf_uniform_time_data(time_variable, td1, td2)

    return rawTimeData


def create_times_var(dates):
    """
    Convert dates to WRF Times string

    Write like this:
    dates = pd.date_range(dt.datetime(2050, 1, 1), dt.datetime(2050, 1, 1) + dt.timedelta(hours=1*nc['Times'].shape[0]-1),freq='h')
    aux_times = create_times_var(dates)
    nc.variables['Times'][:] = aux_times
    nc.close()

    :return:
    """

    aux_times = np.chararray((len(dates), 19), itemsize=1)
    for i, date in enumerate(dates):
        aux_times[i] = list(date.strftime("%Y-%m-%d_%H:%M:%S"))
    return aux_times


def derive_wrf_cells_area(ds):
    cell_area = ds.DX / ds.MAPFAC_MX * ds.DY /ds.MAPFAC_MY
    return cell_area


def derive_wrf_pressure_from_met_and_input_files(wrf_met_ds, wrf_ic_ds):
    with xr.set_options(keep_attrs=True):
        wrf_met_ds['p_rho'] = wrf_ic_ds.P_TOP + (wrf_met_ds.PSFC - wrf_ic_ds.P_TOP) * wrf_ic_ds.ZNU
    wrf_met_ds.p_rho.attrs['description'] = 'Pressure at eta values on half (mass) levels'
