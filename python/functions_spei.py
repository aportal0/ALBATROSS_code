import calendar
import numpy as np
import xarray as xr
import pandas as pd
from scipy.special import gamma
from scipy.stats import norm
import os
from multiprocessing import Pool
import socket
import glob

# ---------------------------------------------------------------- utilities
def get_scratch_path():
    """Return the scratch root directory based on the current cluster.

    Dispatches on the machine hostname. Returns the path as a string, or
    None if the hostname is not recognised (the caller must handle it —
    note that the original `return print(...)` silently returned None).
    """
    hostname = socket.gethostname()
    if hostname == "ophfe1":
        return "/home/PERSONALE/alice.portal2/scratch/"
    elif "ac6" in hostname:
        return "/ec/res4/scratch/ecme4047/"
    return None


def boxes_african_countries(name_country):
    """Return the lon/lat bounding box for a supported country name.

    Bounds are in degrees; the box is given as lon_min/lon_max/lat_min/
    lat_max and is consumed by `subset_box`. Raises KeyError for an
    unsupported country.
    """
    boxes = {
        'ghana':      {'lon_min': -4, 'lon_max': 2,  'lat_min': 4,   'lat_max': 12},
        'madagascar': {'lon_min': 42, 'lon_max': 51, 'lat_min': -27, 'lat_max': -11},
    }
    return boxes[name_country.lower()]


# ------------------------------------------------------------------ box
# A box is used as a single reduced series rather than a masked map: the
# water balance is averaged over the box's LAND cells and SPEI is then
# fitted on that one series.
#
# WHICH box -- and whether to compute one at all -- is decided in the main
# script, not here. `box_spec` is a plain dict passed down from there:
#
#     box_spec = {"name": "east_coast",          # added last in filenames
#                 "lat": (-18.5, -17.5),          # closed latitude band
#                 "lon": (49.0, 50.0)}            # closed longitude band
#
# Nothing below reads a module-level box constant, so changing the box is
# an edit in one place: the main script.
DEFAULT_BOX_SPEC = {
    "name": None,
    "lat": (-18.5, -17.5),
    "lon": (49.0, 50.0),
}


def _resolve_box_specs(box_specs):
    """Normalise the main script's box list into resolved specs.

    Accepts a single dict, a list of dicts, a name string, or None. Names
    that do not resolve are dropped with a message, so a missing name
    never silently writes files with an empty suffix.
    """
    if box_specs is None:
        return []
    if isinstance(box_specs, dict) or isinstance(box_specs, str):
        box_specs = [box_specs]

    out = []
    for spec in box_specs:
        r = resolve_box_spec(spec)
        if r is None:
            print(f"[box] no name for {spec!r}; skipped", flush=True)
            continue
        out.append(r)
    return out


def resolve_box_spec(box_spec=None, name=None):
    """Fill in a box spec from the main script, or return None for no box.

    `box_spec` may be a dict as above, or True/False/None for backwards
    compatibility. `name` overrides the spec's name when given. A spec
    with no name means the box is not written.
    """
    if box_spec in (None, False):
        return None
    if box_spec is True:
        spec = dict(DEFAULT_BOX_SPEC)
    elif isinstance(box_spec, dict):
        spec = {**DEFAULT_BOX_SPEC, **box_spec}
    elif isinstance(box_spec, str):
        spec = {**DEFAULT_BOX_SPEC, "name": box_spec}
    else:
        raise TypeError("box_spec must be a dict, a name string, or None")

    if name:
        spec["name"] = name
    spec["name"] = prepare_box_name(spec.get("name"))
    if spec["name"] is None:
        return None
    return spec


def lon_lat_names(da):
    """Coordinate names, tolerant of both spellings."""
    lon_name = "lon" if "lon" in da.coords else "longitude"
    lat_name = "lat" if "lat" in da.coords else "latitude"
    return lon_name, lat_name


def land_mask_2d(ref):
    """Boolean LAND mask (True on land) from a field's not-NaN pattern.

    A grid point that carries a value is land; NaN points are ocean. Any
    non-spatial dimension is squeezed, so a 2-D or 3-D field both work.
    """
    lon_name, lat_name = lon_lat_names(ref)
    coords = {n: 0 for n in ref.dims if n not in (lon_name, lat_name)}
    v = np.asarray(ref.isel(coords, drop=True).values
                   if coords else ref.values, dtype=float)
    while v.ndim > 2:
        v = v[0]
    return np.isfinite(v.squeeze())


def box_mask_and_coords(ref, spec, verbose=True):
    """(mask, lon, lat, bounds) for the box's LAND cells.

    The box is the plain lat/lon rectangle in `spec` -- `lat` and `lon`
    are each a closed (min, max) pair -- and the cells inside it are then
    restricted to LAND. Ocean points are removed with the grid's land
    mask, so the box holds no ocean cell even where the rectangle covers
    open water.

    Returns the mask, the coordinate arrays, and the rectangle's bounds as
    a dict, so nothing downstream has to re-derive them.
    """
    lon_name, lat_name = lon_lat_names(ref)
    lon = np.asarray(ref[lon_name].values, dtype=float)
    lat = np.asarray(ref[lat_name].values, dtype=float)

    lat_lo, lat_hi = min(spec["lat"]), max(spec["lat"])
    lon_lo, lon_hi = min(spec["lon"]), max(spec["lon"])

    land = land_mask_2d(ref)
    if land.shape != (lat.size, lon.size):
        raise ValueError(
            f"land mask shape {land.shape} does not match grid "
            f"({lat.size}, {lon.size})"
        )

    # the lat/lon rectangle ...
    in_box = ((lat[:, None] >= lat_lo) & (lat[:, None] <= lat_hi) &
              (lon[None, :] >= lon_lo) & (lon[None, :] <= lon_hi))
    # ... then the ocean points are dropped, leaving land cells only
    msk = in_box & land
    bounds = {"lat_min": lat_lo, "lat_max": lat_hi,
              "lon_min": lon_lo, "lon_max": lon_hi}

    if verbose:
        print(f"[box] {int(msk.sum())} land cells of {int(in_box.sum())} "
              f"in the rectangle; lat {lat_lo}..{lat_hi}, "
              f"lon {lon_lo}..{lon_hi}", flush=True)
        if not msk.any():
            print(f"[box] the rectangle holds no land cells (of "
                  f"{int(in_box.sum())}); nothing will be averaged",
                  flush=True)
    return msk, lon, lat, bounds


def box_mean_series(da, spec, ref=None, weights=None, verbose=False):
    """cos(lat)-weighted land mean of `da` over the box, along time.

    `da` may carry a `time` axis, or `lead` for the forecast balance. All
    other axes are collapsed by the same weighted mean, so a
    (lead, number, init_year, lat, lon) field reduces to
    (lead, number, init_year).

    `ref` supplies the land mask when `da` is not itself masked (pass the
    forecast field carrying the grid's NaN pattern).
    Returns (reduced, meta) where meta records the box for saving.
    """
    if ref is None:
        ref = da
    msk, lon, lat, bounds = box_mask_and_coords(ref, spec, verbose=verbose)

    lat_name = lon_lat_names(da)[1]
    da_lat = np.asarray(da[lat_name].values, dtype=float)
    if da_lat.size != lat.size:
        raise ValueError("box mask and field are on different latitude axes")

    w = np.cos(np.deg2rad(lat))
    w2d = np.broadcast_to(w[:, None], msk.shape)
    # share the box's land cells across all leading (non-spatial) axes
    w_full = np.broadcast_to(w2d, da.shape)
    good = np.broadcast_to(msk, da.shape) & np.isfinite(da.values)

    num = np.where(good, da.values * w_full, 0.0).sum(axis=(-2, -1))
    den = np.where(good, w_full, 0.0).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        reduced = np.where(den > 0, num / den, np.nan)

    dims = [d for d in da.dims if d not in (lon_lat_names(da))]
    out = xr.DataArray(reduced, dims=dims,
                       coords={d: da[d] for d in dims},
                       name=da.name or "balance_box")
    out.attrs["box"] = "cos-lat land mean, east-coast box"
    meta = {
        "lat_min": float(min(spec["lat"])), "lat_max": float(max(spec["lat"])),
        "lon_min": float(min(spec["lon"])), "lon_max": float(max(spec["lon"])),
        "n_cells": int(msk.sum()),
        "lon_width": float(abs(max(spec["lon"]) - min(spec["lon"]))),
        "name": spec["name"],
        "weights": "cos(latitude)",
    }
    return out, meta


def prepare_box_name(name, env_var="SPEI_BOX_NAME"):
    """Normalise the user-set box name for use in filenames.

    The name is set by hand in the driver (BOX_NAME) -- it is not derived
    and not prompted for, so the same name is used across runs and the
    files stay comparable. `$SPEI_BOX_NAME` is used when `name` is empty,
    so a batch run can set it once.

    The name is appended LAST in every box filename, after an underscore:

        SPEI_Mod-Hargreaves_1m_1993-2026_Madagascar_<BOX_NAME>.nc

    Returns None when no name is available, which means the box is not
    written at all.
    """
    if name is True:
        name = None
    if not name:
        name = os.environ.get(env_var, "")
    name = str(name).strip().lstrip("_").strip() if name else ""
    if not name:
        print("[box] no BOX_NAME set; the box will not be written",
              flush=True)
        return None
    # keep filenames sane: no path separators or whitespace
    for bad in (os.sep, os.altsep, " "):
        if bad:
            name = name.replace(bad, "-")
    return name


def box_stem_with(name, stem):
    """Append the box name LAST, after an underscore, before ".nc".

    Every box output filename ends in `_{name}.nc`:

        SPEI_Mod-Hargreaves_1m_1993-2026_Madagascar_east_coast.nc
        balance_Mod-Hargreaves_monthly_1993-2026_Madagascar_east_coast.nc
        box_definition_Madagascar_east_coast.nc
        fitparams_Mod-Hargreaves_1m_1993-2026_Madagascar_east_coast.nc

    A `stem` that already ends in ".nc" has the suffix inserted before it,
    so callers may pass either form.
    """
    if stem.endswith(".nc"):
        stem = stem[:-3]
    return f"{stem}_{name}.nc"


def save_box_definition(meta, path, extra=None):
    """Write the box definition and its per-cell mask to a NetCDF file."""
    ds = xr.Dataset({
        "land_mask": (("lat", "lon"), meta["mask"]),
    }, coords={"lat": meta["lat"], "lon": meta["lon"]})
    for k in ("lat_min", "lat_max", "lon_min", "lon_max",
              "n_cells", "lon_width", "name"):
        if k in meta:
            ds.attrs[k] = meta[k]
    ds.attrs["weights"] = meta["weights"]
    if extra:
        ds.attrs.update(extra)
    ds.to_netcdf(path)
    return path


def append_params_csv(path, rows, verbose=True):
    """Append parameter rows to a CSV, writing a header on first creation.

    `rows` is a list of dicts sharing one column set. Appending rather
    than rewriting keeps every lead month and init month in one file
    across runs.
    """
    if not rows:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)
    if verbose:
        print(f"[box] params appended to {path} ({len(rows)} rows)", flush=True)
    return path


def subset_box(da, box):
    """Subset a DataArray to a geographic box, handling both coord namings.

    Accepts 'longitude'/'latitude' or 'lon'/'lat'. The array is sorted by
    longitude first so that the slice is always increasing; latitude is
    sliced in descending order (lat_max -> lat_min) as is conventional for
    atmospheric fields. The result inherits the original coordinate names.
    """
    lon_name = "longitude" if "longitude" in da.dims or "longitude" in da.coords else "lon"
    lat_name = "latitude" if "latitude" in da.dims or "latitude" in da.coords else "lat"

    da = da.sortby(lon_name)
    return da.sel(
        {lat_name: slice(box['lat_max'], box['lat_min']),
         lon_name: slice(box['lon_min'], box['lon_max'])}
    )


def standardize_latlon(da):
    """Rename 'latitude'/'longitude' coords to the short 'lat'/'lon'.

    Applied after `subset_box` so all downstream code can assume the short
    names. Returns the renamed DataArray (a no-op if already short).
    """
    rename_dict = {}
    if "latitude" in da.dims or "latitude" in da.coords:
        rename_dict["latitude"] = "lat"
    if "longitude" in da.dims or "longitude" in da.coords:
        rename_dict["longitude"] = "lon"
    if rename_dict:
        da = da.rename(rename_dict)
    return da


# ---------------------------------------------------------------- extraterrestrial Ra
def _ra_daily(lat_rad, doys):
    """Daily extraterrestrial radiation Ra in MJ m-2 day-1, vectorised.

    Implements FAO-56 Eq. 21. lat_rad is (L,) in radians and doys is (D,)
    day-of-year, giving a (D, L) result. The solar constant is 0.0820
    MJ m-2 min-1, `dr` is the inverse relative Earth-Sun distance and
    `delta` the solar declination. The sunset hour angle `ws` is clipped to
    [-1, 1] to keep arccos defined through polar day/night.
    """
    doys = np.asarray(doys, dtype=float)
    dr    = 1 + 0.033 * np.cos(2 * np.pi * doys / 365)[:, None]
    delta = 0.409 * np.sin(2 * np.pi * doys / 365 - 1.39)[:, None]
    sin_lat, cos_lat = np.sin(lat_rad)[None, :], np.cos(lat_rad)[None, :]

    ws = np.arccos(np.clip(-np.tan(lat_rad)[None, :] * np.tan(delta), -1, 1))  # (D, L)
    Gsc = 0.0820
    Ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * sin_lat * np.sin(delta) + cos_lat * np.cos(delta) * np.sin(ws)
    )
    return Ra  # (D, L)


def _ra_monthly_cached(times, lat_deg, _cache={}):
    """Monthly mean Ra (MJ m-2 day-1) for each timestamp, memoised per (year, month).

    Ra varies with day-of-year and latitude, so for a monthly series we take
    the mean daily Ra over the calendar days of each month. `_cache` keys on
    (year, month) and is safe to share across calls because Ra for a given
    month and latitude is identical in every call. Returns (T, L).
    """
    lat_rad = np.radians(np.asarray(lat_deg, dtype=float))
    times = pd.DatetimeIndex(times)
    out = np.empty((len(times), len(lat_rad)), dtype=float)

    for i, t in enumerate(times):
        key = (t.year, t.month)
        if key not in _cache:
            y, m = key
            n_days = calendar.monthrange(y, m)[1]
            first_doy = sum(calendar.monthrange(y, mm)[1] for mm in range(1, m)) + 1
            doys = np.arange(first_doy, first_doy + n_days)
            _cache[key] = _ra_daily(lat_rad, doys).mean(axis=0)
        out[i] = _cache[key]
    return out


def _ra_dataarray(ds, time_dim='time', lat_dim='lat'):
    """Wrap `_ra_monthly_cached` output as a DataArray aligned to `ds`.

    Carries the time and latitude coordinates from `ds` so the result can be
    multiplied directly with the temperature variables in the ET0 functions.
    """
    Ra = _ra_monthly_cached(ds[time_dim].values, ds[lat_dim].values)
    return xr.DataArray(
        Ra, dims=[time_dim, lat_dim],
        coords={time_dim: ds[time_dim], lat_dim: ds[lat_dim]},
    )


# ---------------------------------------------------------------- Hargreaves
def hargreaves_modified(ds, Ra=None, tmin_var='tmin', tmax_var='tmax',
                        precip_var='precip', time_dim='time', lat_dim='lat'):
    """Modified Hargreaves ET0 (Droogers & Allen 2002), in mm/day.

    Uses the precipitation-corrected temperature range,
        Td_adj = (Tmax - Tmin) - 0.0123 * P,
    floored at zero, with coefficients 0.0013 and 0.76 and the +17.0 offset.
    Requires tmin, tmax and precip in `ds` (units: degC and mm/month).
    Ra is (T, L) in MJ m-2 day-1 via `_ra_dataarray`; 0.408 converts to
    mm/day equivalent.
    """
    if Ra is None:
        Ra = _ra_dataarray(ds, time_dim, lat_dim)
    tmin, tmax, precip = ds[tmin_var], ds[tmax_var], ds[precip_var]

    tmean  = (tmax + tmin) / 2
    td_adj = (tmax - tmin) - 0.0123 * precip
    td_safe = xr.where(td_adj < 0, 0, td_adj)
    Ra_mm  = 0.408 * Ra

    ET0 = 0.0013 * (tmean + 17.0) * (td_safe ** 0.76) * Ra_mm
    ET0.name = 'ET0'
    ET0.attrs['units'] = 'mm/day'
    return ET0


def hargreaves(ds, Ra=None, tmin_var='tmin', tmax_var='tmax',
               time_dim='time', lat_dim='dim'):
    """Classic Hargreaves-Samani ET0, in mm/day.

    The original formulation: 0.0023 * (Tmean + 17.8) * sqrt(Tmax - Tmin)
    * Ra_mm. Not called anywhere in this module — kept as a reference
    implementation for comparison against `hargreaves_modified`. Note the
    default `lat_dim` differs from the modified version's.
    """
    if Ra is None:
        Ra = _ra_dataarray(ds, time_dim, lat_dim)
    tmin, tmax = ds[tmin_var], ds[tmax_var]

    tmean = (tmax + tmin) / 2
    td    = tmax - tmin
    Ra_mm = 0.408 * Ra

    ET0 = 0.0023 * (tmean + 17.8) * (td ** 0.5) * Ra_mm
    ET0.name = 'ET0'
    ET0.attrs['units'] = 'mm/day'
    return ET0


# ---------------------------------------------------------------- spei
def _fit_loglogistic_pwm(series):
    """Fit a 3-parameter log-logistic by unbiased probability-weighted moments.

    Follows the parameterisation used by the SPEI R package
    (Vicente-Serrano et al. 2010, Appendix). PWM are computed with the
    unbiased plotting positions (i-1)/(n-1) and (i-1)(i-2)/((n-1)(n-2)),
    then inverted to shape `beta`, location `loc` and scale `scale`:

        beta  = (2*w1 - w0) / (6*w1 - w0 - 6*w2)
        gg    = gamma(1 + 1/beta) * gamma(1 - 1/beta)
        scale = (w0 - 2*w1) * beta / gg
        loc   = w0 - scale * gg

    Returns (nan, nan, nan) when the sample is too small, or a moment is
    degenerate.
    """
    vals = np.asarray(series, dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size < 3:
        return np.nan, np.nan, np.nan

    vals = np.sort(vals)
    n = vals.size
    i = np.arange(1, n + 1, dtype=float)

    w0 = np.mean(vals)
    w1 = np.sum(((i - 1) / (n - 1)) * vals) / n
    w2 = np.sum(((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * vals) / n)

    denom = 6.0 * w1 - w0 - 6.0 * w2
    if not np.isfinite(denom) or np.isclose(denom, 0.0):
        return np.nan, np.nan, np.nan

    beta = (2.0 * w1 - w0) / denom
    if not np.isfinite(beta):
        return np.nan, np.nan, np.nan

    gg = gamma(1.0 + 1.0 / beta) * gamma(1.0 - 1.0 / beta)
    if not np.isfinite(gg) or np.isclose(gg, 0.0):
        return np.nan, np.nan, np.nan

    scale = ((w0 - 2.0 * w1) * beta) / gg
    loc = w0 - scale * gg

    if not np.isfinite(scale) or not np.isfinite(loc):
        return np.nan, np.nan, np.nan

    return beta, loc, scale


def _loglogistic_cdf(x, beta, loc, scale):
    """Log-logistic CDF F(x) = 1 / (1 + (scale / (x - loc))**-beta).

    x may be any shape; a matching array of probabilities is returned with
    NaN where x is not finite.

    """
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)

    base = scale / (x - loc) 
    valid = np.isfinite(x) & (base>=0)
    if np.any(valid):
        z = base[valid] ** (-beta)
        out[valid] = 1.0 / (1.0 + z)

    return out


def _spei_1d(values, months, cal_mask):
    """Compute SPEI for a single grid point.

    `values` is the accumulated water balance (1-D, time ordered), `months`
    the corresponding month numbers and `cal_mask` a boolean selecting the
    calibration period. A separate log-logistic is fitted for each calendar
    month on the calibration sample only, removing the seasonal cycle; that
    month's fitted parameters are then applied to every year of that month
    across the whole record.

    Probabilities are transformed with the standard normal quantile, exactly
    as the R package does — a fitted CDF of 0.5 maps to SPEI 0. Months whose
    calibration sample is too small to fit are left as NaN.
    """
    out = np.full(values.shape, np.nan, dtype=float)
    # one (beta, loc, scale) per calendar month, NaN where unfitted.
    # Returned so the box SPEI's parameters can be saved.
    params = np.full((12, 3), np.nan, dtype=float)

    for m in range(1, 13):
        idx = (months == m)
        idx_cal = idx & cal_mask

        cal_vals = values[idx_cal]
        cal_vals = cal_vals[np.isfinite(cal_vals)]

        if cal_vals.size < 8:
            continue

        beta, loc, scale = _fit_loglogistic_pwm(cal_vals)
        if np.isnan(beta):
            continue
        params[m - 1] = (beta, loc, scale)

        vals = values[idx]
        good = np.isfinite(vals)
        if not np.any(good):
            continue

        probs = np.full(vals.shape, np.nan, dtype=float)
        probs[good] = _loglogistic_cdf(vals[good], beta, loc, scale)

        out_month = np.full(vals.shape, np.nan, dtype=float)
        out_month[good] = norm.ppf(probs[good])
        out[idx] = out_month

    return out, params


def _fit_loglogistic_pwm_diagnostic(series):
    """Diagnostic wrapper around the PWM fit, reporting the failure reason.

    Returns a dict with `ok` plus, on failure, a `reason` of
    'too_few_values', 'bad_denom', 'bad_beta', 'bad_gamma_product',
    'bad_scale' or 'bad_loc'. On success it also carries `n` and every
    intermediate moment (w0/w1/w2, denom, beta, g1/g2, gg, loc, scale) so a
    failed month can be inspected without re-deriving the arithmetic.
    """
    vals = np.asarray(series, dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size < 3:
        return {
            "ok": False, "reason": "too_few_values",
            "beta": np.nan, "loc": np.nan, "scale": np.nan,
        }

    vals = np.sort(vals)
    n = vals.size
    i = np.arange(1, n + 1, dtype=float)

    w0 = np.mean(vals)
    w1 = np.sum(((i - 1) / (n - 1)) * vals) / n
    w2 = np.sum(((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * vals) / n)

    denom = 6.0 * w1 - w0 - 6.0 * w2
    if not np.isfinite(denom) or np.isclose(denom, 0.0):
        return {
            "ok": False, "reason": "bad_denom",
            "w0": w0, "w1": w1, "w2": w2, "denom": denom,
            "beta": np.nan, "loc": np.nan, "scale": np.nan,
        }

    beta = (2.0 * w1 - w0) / denom
    if not np.isfinite(beta):
        return {
            "ok": False, "reason": "bad_beta",
            "w0": w0, "w1": w1, "w2": w2, "denom": denom,
            "beta": beta, "loc": np.nan, "scale": np.nan,
        }

    g1 = gamma(1.0 + 1.0 / beta)
    g2 = gamma(1.0 - 1.0 / beta)
    gg = g1 * g2

    if not np.isfinite(gg) or np.isclose(gg, 0.0):
        return {
            "ok": False, "reason": "bad_gamma_product",
            "w0": w0, "w1": w1, "w2": w2, "denom": denom,
            "beta": beta, "g1": g1, "g2": g2, "gg": gg,
            "loc": np.nan, "scale": np.nan,
        }

    scale = ((w0 - 2.0 * w1) * beta) / gg
    loc = w0 - scale * gg

    if not np.isfinite(scale):
        return {
            "ok": False, "reason": "bad_scale",
            "w0": w0, "w1": w1, "w2": w2, "denom": denom,
            "beta": beta, "g1": g1, "g2": g2, "gg": gg,
            "loc": loc, "scale": scale,
        }

    if not np.isfinite(loc):
        return {
            "ok": False, "reason": "bad_loc",
            "w0": w0, "w1": w1, "w2": w2, "denom": denom,
            "beta": beta, "g1": g1, "g2": g2, "gg": gg,
            "loc": loc, "scale": scale,
        }

    return {
        "ok": True, "reason": "ok",
        "n": n,
        "w0": w0, "w1": w1, "w2": w2, "denom": denom,
        "beta": beta, "g1": g1, "g2": g2, "gg": gg,
        "loc": loc, "scale": scale,
    }


def _spei_point_worker(args):
    """Multiprocessing entry point: run `_spei_1d` for one grid point.

    Takes a single tuple so it can be dispatched via `Pool.imap_unordered`,
    which only passes one argument. Returns (index, float32 array) so the
    parent can scatter results back without pickling the whole field. Points
    with fewer than `min_valid` finite values are returned all-NaN early,
    skipping the per-month fits entirely.
    """
    j, vals, months, cal_mask, min_valid = args

    if np.isfinite(vals).sum() < min_valid:
        return j, np.full(vals.shape, np.nan, dtype=np.float32), None

    out, params = _spei_1d(vals, months, cal_mask)
    return j, out.astype(np.float32), params


def compute_spei(balance, scale, cal_start, cal_end,
                 time_dim='time', lat_dim='lat', lon_dim='lon',
                 n_workers=None, chunk_size=200):
    """Compute the SPEI field at a given accumulation scale.

    `balance` is the climatic water balance (P - ET0), monthly. The series is
    accumulated over a `scale`-month window with min_periods=scale, so the
    leading scale-1 steps are NaN rather than partial sums. A log-logistic is
    fitted per grid point and per calendar month on the `cal_start`-`cal_end`
    window, then applied to the whole record, and the resulting probability
    is transformed to a standard normal score.

    Space is stacked into a single `point` dimension before the loop so the
    per-point work parallelises cleanly; points with any finite value are
    kept and the rest are filled back with NaN at the end. `n_workers`
    defaults to SLURM_CPUS_PER_TASK (1 if unset), and runs serially in that
    case.

    Returns a DataArray named 'SPEI' with the original space restored,
    carrying scale, calibration window and units in its attrs.
    """
    # Rolling accumulation of climatic water balance
    accum = balance.rolling({time_dim: scale}, min_periods=scale).sum()

    months = accum[time_dim].dt.month.values
    cal_mask = (
        (accum[time_dim] >= np.datetime64(cal_start)) &
        (accum[time_dim] <= np.datetime64(cal_end))
    ).values

    # Stack space into one dimension
    accum_stacked = accum.stack(point=(lat_dim, lon_dim))
    arr = accum_stacked.values  # shape: (time, point)

    valid_points = np.isfinite(arr).any(axis=0)
    arr_valid = arr[:, valid_points]

    out_valid = np.full(arr_valid.shape, np.nan, dtype=np.float32)
    # (point, month, 3) fitted parameters, NaN where a month was unfitted
    par_valid = np.full((arr_valid.shape[1], 12, 3), np.nan, dtype=float)

    min_valid = max(8, scale + 6)

    if n_workers is None:
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

    if n_workers <= 1:
        for k in range(arr_valid.shape[1]):
            vals = arr_valid[:, k]
            if np.isfinite(vals).sum() < min_valid:
                continue
            res, par = _spei_1d(vals, months, cal_mask)
            out_valid[:, k] = res
            par_valid[k] = par
    else:
        tasks = [
            (k, arr_valid[:, k], months, cal_mask, min_valid)
            for k in range(arr_valid.shape[1])
        ]
        with Pool(processes=n_workers) as pool:
            for k, out, par in pool.imap_unordered(_spei_point_worker, tasks,
                                                   chunksize=chunk_size):
                out_valid[:, k] = out
                if par is not None:
                    par_valid[k] = par

    out = np.full(arr.shape, np.nan, dtype=np.float32)
    out[:, valid_points] = out_valid

    spei = xr.DataArray(
        out,
        dims=accum_stacked.dims,
        coords=accum_stacked.coords,
        name="SPEI",
    ).unstack("point")

    spei.attrs["units"] = "-"
    spei.attrs["scale_months"] = scale
    spei.attrs["calibration_start"] = cal_start
    spei.attrs["calibration_end"] = cal_end

    # Fitted parameters on the original grid, one set per calendar month.
    n_lat, n_lon = int(balance.sizes[lat_dim]), int(balance.sizes[lon_dim])
    par_flat = np.full((12, 3, n_lat * n_lon), np.nan, dtype=float)
    par_flat[:, :, valid_points] = np.moveaxis(par_valid, 0, -1)

    par_ds = xr.Dataset(
        {
            "beta":  (("month", lat_dim, lon_dim),
                      par_flat[:, 0].reshape(12, n_lat, n_lon)),
            "loc":   (("month", lat_dim, lon_dim),
                      par_flat[:, 1].reshape(12, n_lat, n_lon)),
            "scale": (("month", lat_dim, lon_dim),
                      par_flat[:, 2].reshape(12, n_lat, n_lon)),
        },
        coords={"month": np.arange(1, 13),
                lat_dim: balance[lat_dim], lon_dim: balance[lon_dim]},
    )
    par_ds.attrs["fit"] = "log-logistic PWM, per calendar month"
    par_ds.attrs["scale_months"] = scale
    par_ds.attrs["calibration_start"] = cal_start
    par_ds.attrs["calibration_end"] = cal_end

    return spei, par_ds


# ==========================================================================
# I/O, regridding and ET0/SPEI pipeline helpers
# ==========================================================================
#
# Added to keep the driver script thin. Nothing here changes the behaviour of
# the ET0 / SPEI routines above; it only wraps them.
#
# Requires `xesmf` for the regridding helper. The import is deferred to the
# call site so this module still imports on a machine without xesmf.
# ==========================================================================

KELVIN_OFFSET = 273.15

# Visible name of each ET0 formulation -> the function above that computes it.
ET0_FUNCS = {
    "Hargreaves": "hargreaves",
    "Mod-Hargreaves": "hargreaves_modified",
}
FORECAST_VARS = {
        "tmin": ["mn2t24","ERA5-Land"],
        "tmax": ["mx2t24","ERA5-Land"],
        "precip": ["tp","MSWEP"]}


def resolve_paths(country, scratch_root=None):
    """All input/output locations for the ET0 + SPEI pipeline.

    `scratch_root` overrides `get_scratch_path()` for testing or for running
    off-cluster. Raises RuntimeError when no root can be determined.
    """
    d = scratch_root if scratch_root is not None else get_scratch_path()
    if d is None:
        raise RuntimeError(
            "get_scratch_path() returned None: this hostname is not "
            "recognised. Pass scratch_root explicitly or run on the cluster."
        )
    root = f"{d}MSWEP/MSWEP_V316_test/"
    return {
        "t2m": f"{d}ERA5-Land/t2m/monthly/",
        "mswep": [f"{root}Past/Monthly/", f"{root}NRT/Monthly/"],
        "et0": f"{d}ERA5-Land/ET0/monthly/",
        "precip": f"{root}Past/Monthly/regridded_ERA5-Land/",
        "spei": f"{d}ERA5-Land/SPEI/monthly/",
        "weights": f"{root}Past/Daily/regridded_ERA5-Land/"
                   f"weights_mswep_to_era5land_{country}.nc",
        "mask": f"{d}ERA5-Land/land_mask_ERA5-Land.nc",
        "forecast_root": f"{d}C3S_seasonal/ecmwf51/monthly/",
    }


def to_celsius(da, sensor):
    """Convert a temperature field to degC if it looks like Kelvin.

    Checks the `units` attribute first; samples a single value only when the
    attribute is missing, and only that one value (not the whole grid).
    """
    units = (sensor.attrs.get("units") or "").strip().lower()
    if units in {"k", "kelvin", "degk", "degrees_k"}:
        return da - KELVIN_OFFSET
    if units and ("c" in units or "celsius" in units):
        return da
    probe = float(np.atleast_1d(sensor.isel({sensor.dims[0]: 0}).values)[0])
    return da - KELVIN_OFFSET if probe > 100.0 else da


def standardize_dims(ds):
    """Rename ERA5-Land's verbose dims to the short names used downstream.

    `standardize_latlon` above handles lat/lon only; this also maps
    `valid_time` to `time`.
    """
    rename = {}
    for old, new in (("valid_time", "time"),
                     ("latitude", "lat"),
                     ("longitude", "lon")):
        if old in ds.dims or old in ds.coords:
            rename[old] = new
    return ds.rename(rename) if rename else ds


def grid_shape(da):
    """(n_lat, n_lon) for either naming convention."""
    lat = "latitude" if "latitude" in da.dims else "lat"
    lon = "longitude" if "longitude" in da.dims else "lon"
    return da.sizes[lat], da.sizes[lon]


def get_regridder(src, target, weights_path=None, force=False):
    """Build a conservative regridder, caching weights on disk.

    xesmf reuses cached weights via `filename=` + `reuse_weights=True`, and
    raises on a grid mismatch rather than silently mis-regridding.
    """
    try:
        import xesmf as xe
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "xesmf is required for the regridding stage but is not importable."
        ) from exc

    reuse = bool(weights_path) and os.path.exists(weights_path) and not force
    if reuse:
        return xe.Regridder(src, target, method="conservative", periodic=False,
                            filename=weights_path, reuse_weights=True)

    regridder = xe.Regridder(src, target, method="conservative",
                             periodic=False, reuse_weights=False)
    if weights_path:
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        regridder.to_netcdf(weights_path)
    return regridder


def build_et0_and_precip(paths, country, years, methods,
                         force_regrid=False, verbose=True):
    """Loop the years; return (et0, precip) as multi-year datasets.

    ET0 is returned in mm/day (as the functions above produce it); precip as
    mm/month. Dims are time/lat/lon throughout.

    Precip arrives as one file per month (12 files per year); the twelve are
    opened together with open_mfdataset, so each year is one continuous
    time series comparable to the temperature files. Precip is regridded to
    the ERA5-Land grid of the first year, and the regridder is rebuilt
    whenever a year's source grid differs, rather than silently applying
    mismatched weights.
    """
    box = boxes_african_countries(country)
    y0, y1 = years
    years_iter = range(y0, y1 + 1)

    # Target grid: the ERA5-Land grid of the first year. Rename on the
    # Dataset, then select "t2m" -- indexing a DataArray by a variable name
    # fails, because [...] on a DataArray only reaches the coords.
    with xr.open_dataset(f"{paths['t2m']}t2m_maximum_monthly_{y0}.nc",
                         chunks={"valid_time": 12}) as ds_t:
        target = standardize_dims(
            subset_box(ds_t.rename({"valid_time": "time"}), box))["t2m"]
    target = target.load()  # the file handle closes before get_regridder runs

    regridder = None
    regridder_shape = None

    et0_parts = {m: [] for m in methods}
    precip_parts = []

    for year in years_iter:
        # The twelve monthly MSWEP files of this year, opened as one dataset.
        precip_paths = sorted([
            file for i in range(2) 
            for file in glob.glob(f"{paths['mswep'][i]}{year}*.nc")
            ])
        n_chunks = len(precip_paths)

        with xr.open_dataset(f"{paths['t2m']}t2m_minimum_monthly_{year}.nc",
                             chunks={"valid_time": n_chunks}) as ds_tmin, \
             xr.open_dataset(f"{paths['t2m']}t2m_maximum_monthly_{year}.nc",
                             chunks={"valid_time": n_chunks}) as ds_tmax, \
             xr.open_mfdataset(precip_paths, combine="by_coords",
                               chunks={"time": n_chunks}) as ds_p:

            tmin = to_celsius(ds_tmin["t2m"], ds_tmin["t2m"])
            tmax = to_celsius(ds_tmax["t2m"], ds_tmin["t2m"])  # same units
            precip = ds_p["precipitation"]

            tmin_c = standardize_latlon(subset_box(
                tmin.rename({"valid_time": "time"}), box))
            tmax_c = standardize_latlon(subset_box(
                tmax.rename({"valid_time": "time"}), box))

            src_shape = grid_shape(precip)
            if regridder is None or src_shape != regridder_shape:
                regridder = get_regridder(precip, target, paths.get("weights"),
                                          force_regrid)
                regridder_shape = src_shape

            precip_c = (regridder(precip)
                        .resample(time="1MS").sum()
                        .rename("precipitation"))
            precip_c = standardize_latlon(precip_c)
            precip_c.attrs["units"] = "mm/month"

            tmin_m = tmin_c.resample(time="1MS").mean()
            tmax_m = tmax_c.resample(time="1MS").mean()

            ds_monthly = xr.Dataset({"tmin": tmin_m, "tmax": tmax_m,
                                     "precip": precip_c})
            Ra = _ra_dataarray(ds_monthly)

            for method in methods:
                fn = globals()[ET0_FUNCS[method]]
                et0_parts[method].append(fn(ds_monthly, Ra=Ra))

            precip_parts.append(precip_c)
            if verbose:
                print(f"[ET0] {year} done", flush=True)

    del regridder

    et0 = xr.Dataset({m: xr.concat(parts, dim="time")
                      for m, parts in et0_parts.items()})
    for m in methods:
        et0[m].attrs["units"] = "mm/day"

    precip_ds = xr.Dataset(
        {"precipitation": xr.concat(precip_parts, dim="time")})
    precip_ds["precipitation"].attrs["units"] = "mm/month"
    return et0, precip_ds


def land_fraction(paths, country, ref):
    """Land-sea mask interpolated onto the grid of `ref`."""
    with xr.open_dataset(paths["mask"]) as ds_mask:
        lsm = standardize_latlon(
            subset_box(ds_mask["lsm"], boxes_african_countries(country)))
        lsm = lsm.load()  # close the file before interpolating
    return lsm.interp(lat=ref.lat, lon=ref.lon, method="nearest")


def water_balance(precip, et0_daily, lsm=None):
    """P - ET0 in mm/month.

    ET0 is mm/day, so it is multiplied by days-in-month; precip is already a
    monthly total. With `lsm` given, the result is masked to land.
    """
    days = xr.DataArray(et0_daily["time"].dt.days_in_month,
                        coords={"time": et0_daily["time"]}, dims=["time"])
    pet = (et0_daily * days).rename("pet")
    pet.attrs["units"] = "mm/month"

    precip, pet = xr.align(precip.rename("precip"), pet, join="inner")
    balance = (precip - pet).rename("balance")
    balance.attrs["units"] = "mm/month"
    balance.attrs["long_name"] = "climatic water balance (P - ET0)"

    if lsm is not None:
        balance = balance.where(lsm > 0.5)
    return balance


def write_spei(balance, out_dir, method, years, scales, country,
               verbose=True, box_specs=None, run_map=True, csv_path=None):
    """Compute SPEI at each scale and write it, plus the balance, to `out_dir`.

    `run_map` writes the whole-grid SPEI; `box_specs` is the list of boxes
    to write, each a dict with keys `name`, `lat` and `lon`, each pair a
    closed (min, max) range (see `resolve_box_spec`), as set in the main
    script.
    Passing an empty list for `box_specs`, or `run_map=False`, is how the
    domain option selects "map", "box" or "both".

    For each box the water balance is reduced to that box's
    cos(lat)-weighted land mean and SPEI is fitted on that one series per
    calendar month. The name is appended LAST in every box filename, after
    an underscore.

    Returns the dict of {scale: surname} written.
    """
    y0, y1 = years
    cal_start, cal_end = f"{y0}-01-01", f"{y1}-12-31"
    os.makedirs(out_dir, exist_ok=True)
    written = {}

    boxes = _resolve_box_specs(box_specs)

    # ---- whole map: unchanged, one fit per grid point ------------------
    for scale in (scales if run_map else []):
        spei, par_ds = compute_spei(balance, scale=scale,
                                    cal_start=cal_start, cal_end=cal_end)
        name = f"SPEI_{method}_{scale}m_{y0}-{y1}_{country}.nc"
        spei.to_netcdf(os.path.join(out_dir, name))
        written[scale] = name
        if verbose:
            print(f"[SPEI] saved scale {scale}", flush=True)
        par_name = f"fitparams_{method}_{scale}m_{y0}-{y1}_{country}.nc"
        par_ds.to_netcdf(os.path.join(out_dir, par_name))
        written[f"fitparams_map_{scale}"] = par_name
        if verbose:
            print(f"[SPEI] saved {par_name}", flush=True)

    if run_map:
        balance.to_netcdf(os.path.join(
            out_dir, f"water-balance_{method}_monthly_{y0}-{y1}_{country}.nc"))

    if not boxes:
        return written

    # One balance file per box is written below, so the map balance is
    # skipped when the map itself was not asked for.
    for box in boxes:
        _write_box_spei(balance, out_dir, method, years, scales, country,
                        box, written, csv_path=csv_path, verbose=verbose)

    return written


def _write_box_spei(balance, out_dir, method, years, scales, country,
                    box, written, csv_path=None, verbose=True):
    """The box branch for one box: balance, definition, SPEI and params."""
    y0, y1 = years
    cal_start, cal_end = f"{y0}-01-01", f"{y1}-12-31"
    print(f"[box] '{box['name']}' lat {box['lat']}, "
          f"lon {min(box['lon'])}..{max(box['lon'])}", flush=True)

    # ---- the box: ONE series, so ONE set of parameters per month ------
    balance_box, meta = box_mean_series(balance, box, verbose=verbose)
    meta["mask"] = box_mask_and_coords(balance, box, verbose=False)[0]
    meta["lat"] = np.asarray(balance[lon_lat_names(balance)[1]].values)
    meta["lon"] = np.asarray(balance[lon_lat_names(balance)[0]].values)
    box_balance_name = box_stem_with(
        box["name"], f"water-balance_{method}_monthly_{y0}-{y1}_{country}")
    balance_box.to_netcdf(os.path.join(out_dir, box_balance_name))
    written["balance_box"] = box_balance_name
    if verbose:
        print(f"[box] saved {box_balance_name}", flush=True)

    box_def_name = box_stem_with(
        box["name"], f"box_definition_{country}")
    save_box_definition(meta, os.path.join(out_dir, box_def_name),
                        extra={"method": method, "years": f"{y0}-{y1}"})
    written["box_definition"] = box_def_name

    rows = []
    for scale in scales:
        # The box is ONE series: fit it with _spei_1d directly.
        #
        # compute_spei cannot be used here. It ends with
        # `accum.stack(point=(lat_dim, lon_dim))`, which needs a spatial
        # grid to stack; the reduced box balance has only `time`, so it
        # raised KeyError: 'lat'. _spei_1d is the routine compute_spei
        # calls per grid point, and it takes exactly this series shape.
        accum = balance_box.rolling({"time": scale},
                                    min_periods=scale).sum()
        months = accum["time"].dt.month.values
        cal_mask = ((accum["time"] >= np.datetime64(cal_start)) &
                    (accum["time"] <= np.datetime64(cal_end))).values
        box_vals = np.asarray(accum.values, dtype=float)

        box_out, params = _spei_1d(box_vals, months, cal_mask)
        # params is (12, 3): beta, loc, scale per calendar month

        spei_box = xr.DataArray(
            box_out, coords={"time": accum["time"]}, dims=["time"],
            name="SPEI")
        spei_box.attrs["units"] = "-"
        spei_box.attrs["scale_months"] = scale
        spei_box.attrs["calibration_start"] = cal_start
        spei_box.attrs["calibration_end"] = cal_end
        spei_box.attrs["box_name"] = box["name"]
        spei_box.attrs["fit"] = "log-logistic PWM, per calendar month"

        box_stem = f"{method}_{scale}m_{y0}-{y1}_{country}"
        name = box_stem_with(box["name"], f"SPEI_{box_stem}")
        spei_box.to_netcdf(os.path.join(out_dir, name))
        written[scale] = name
        if verbose:
            print(f"[box] saved scale {scale}", flush=True)

        # ---- box parameters, one file per scale -----------------------
        # Same naming as the map's fitparams_...nc, with `_box`, so the
        # pair for a given scale sits side by side. `month` is the axis
        # because the observation chain fits one log-logistic per calendar
        # month; there is no lat/lon, since the box is ONE series.
        box_par = xr.Dataset(
            {
                "beta":  (("month",), np.asarray(params[:, 0], dtype=float)),
                "loc":   (("month",), np.asarray(params[:, 1], dtype=float)),
                "scale": (("month",), np.asarray(params[:, 2], dtype=float)),
            },
            coords={"month": np.arange(1, 13, dtype=int)},
        )
        box_par["n_cells"] = xr.DataArray(meta["n_cells"])
        box_par["lon_min"] = xr.DataArray(meta["lon_min"])
        box_par["lon_max"] = xr.DataArray(meta["lon_max"])
        box_par.attrs["fit"] = "log-logistic PWM, per calendar month"
        box_par.attrs["domain"] = "east-coast land box (single series)"
        box_par.attrs["box_name"] = box["name"]
        box_par.attrs["box_lat"] = f"{min(box['lat'])}..{max(box['lat'])}"
        box_par.attrs["box_lon"] = f"{min(box['lon'])}..{max(box['lon'])}"
        box_par.attrs["lon_min"] = meta["lon_min"]
        box_par.attrs["lon_max"] = meta["lon_max"]
        box_par.attrs["n_cells"] = meta["n_cells"]
        box_par.attrs["scale_months"] = scale
        box_par.attrs["calibration_start"] = cal_start
        box_par.attrs["calibration_end"] = cal_end
        box_par_name = box_stem_with(
            box["name"], f"fitparams_{box_stem}")
        box_par.to_netcdf(os.path.join(out_dir, box_par_name))
        written[f"fitparams_box_{scale}"] = box_par_name
        if verbose:
            print(f"[box] saved {box_par_name}", flush=True)

        # one row per calendar month: the parameters the box SPEI was
        # computed with, for this scale
        for mi in range(12):
            rows.append({
                "domain": "box", "method": method, "scale": scale,
                "month": mi + 1,
                "beta": float(params[mi, 0]),
                "loc": float(params[mi, 1]),
                "scale_par": float(params[mi, 2]),
                "n_cells": meta["n_cells"],
                "lon_min": meta["lon_min"], "lon_max": meta["lon_max"],
            })

    if csv_path:
        append_params_csv(csv_path, rows, verbose=verbose)

    return written


def forecast_monthly_file(root, kind, init_month, country, years):
    """Path to the merged monthly forecast file from monthly_mean.py.

    `years` is the span in the filename, so pass the shifted span (see
    `_shift_years`) when the window runs through a year end.
    """
    var, calib = FORECAST_VARS[kind]
    y0, y1 = years
    # A one-year span renders as ONE year, not "2026-2026": the new-year
    # files are named for the single year they hold. A real span keeps its
    # {y0}-{y1} form, so the hindcast names are untouched.
    span = str(y0) if int(y0) == int(y1) else f"{y0}-{y1}"
    name = (f"{var}_monthly_lead0-3_init{init_month:02d}_{span}_"
            f"{country}_res_ERA5-Land_qdm_{calib}.nc")
    return f"{root}/init_{init_month:02d}/{var}/{name}"


def open_monthly_forecast(root, kind, init_month, country, years,
                          months=None):
    """Open the merged monthly forecast file for one init month.

    Returns a DataArray with dims (lead, number, init_year, lat, lon). Raises
    FileNotFoundError naming the init month when the file is absent.
    """
    var = FORECAST_VARS[kind][0]
    array = f"{var}_qdm"

    path = forecast_monthly_file(root, kind, init_month, country, years)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"monthly forecast file missing: {path}\n"
            f"(init_month={init_month}, kind={kind}; run monthly_mean.py "
            f"for variable '{var}' first)"
        )

    with xr.open_dataset(path) as ds:
        ds = standardize_dims(ds)
        if array not in ds:
            raise KeyError(
                f"{os.path.basename(path)} has no '{array}'; "
                f"found {list(ds.data_vars)}"
            )
        da = ds[array].load()
        units = da.attrs.get("units")

    # `init_year` is the integer hindcast year, `number` the ensemble member.
    # `number` is kept as-is: it is the name in the source files, so keeping
    # it means the SPEI output carries the same coordinate as the input.
    if "init_year" not in da.dims and "init_year" in da.coords:
        da = da.swap_dims({da["init_year"].dims[0]: "init_year"})
    if "number" not in da.dims:
        raise ValueError(
            f"{os.path.basename(path)} has no 'number' dimension; "
            f"found {list(da.dims)}"
        )
    da.attrs["units"] = units
    return da.transpose("lead", "number", "init_year", "lat", "lon")


def resolve_target_months(init_month, leads):
    """Calendar month of each lead (lead 0 = init month), wrapped into 1..12."""
    return {int(l): (init_month + int(l) - 1) % 12 + 1 for l in leads}


def _shift_years(years, shifted):
    """The {y0}-{y1} span used for the shifted (season) forecast family.

    With a negative lead the window runs through a year end, so the January
    and February of the season come from the NEXT init year's run and the
    files must be the {y0+1}-{y1+1} family.
    """
    y0, y1 = years
    return (y0 + 1, y1 + 1) if shifted else (y0, y1)

def _crosses_year(init_month, leads):
    """True when a lead's target month falls in the year BEFORE the init.

    Init 01 with lead -1 -> December of the previous year -> True.
    Init 03 with lead -1 -> February of the same year      -> False.
    """
    return any(init_month - 1 + int(l) < 0 for l in (leads or []))


def _lead_year(init_month, lead, init_year, leads=None):
    """Calendar year of a lead's target month, for the run labelled
    `init_year`. With the shifted family and init 01, leads (-1, 0, 1)
    give Dec 1993, Jan 1994, Feb 1994; with init 03 they give Feb, Mar,
    Apr of the same year.
    """
    return int(init_year) + (init_month - 1 + int(lead)) // 12


def load_obs_monthly(paths, country, kind, years_needed, template):
    """Observed monthly series (time, lat, lon) on the forecast grid.

    tmin/tmax: ERA5-Land monthly files in paths['t2m'], monthly mean, degC.
    precip:    the cached multi-year MSWEP file in paths['precip']
               (precip_monthly_<y0>-<y1>_<country>.nc, mm/month), written by
               the observation branch.
    Months not covered by the obs files come back as NaN.
    """
    box = boxes_african_countries(country)

    if kind in ("tmin", "tmax"):
        tag = "minimum" if kind == "tmin" else "maximum"
        parts = []
        for y in sorted(set(years_needed)):
            f = f"{paths['t2m']}t2m_{tag}_monthly_{y}.nc"
            if not os.path.exists(f):
                print(f"[obs] WARNING missing {f}; year {y} -> NaN", flush=True)
                continue
            with xr.open_dataset(f) as ds:
                da = standardize_latlon(subset_box(standardize_dims(ds), box)["t2m"])
                da = to_celsius(da, da).resample(time="1MS").mean().load()
            parts.append(da)
        if not parts:
            raise FileNotFoundError(f"no obs {kind} files for years {years_needed}")
        obs = xr.concat(parts, dim="time")
    elif kind == "precip":
        files = sorted(glob.glob(
            os.path.join(paths["precip"], f"precip_monthly_*_{country}.nc")))
        if not files:
            raise FileNotFoundError(
                f"no cached obs precip in {paths['precip']}; run with "
                f"RUN_OBS=True once to create precip_monthly_<y0>-<y1>_{country}.nc")
        with xr.open_dataarray(files[-1]) as da:
            obs = standardize_latlon(standardize_dims(da.to_dataset())
                                     [da.name]).load()
        obs["time"] = obs["time"].dt.floor("D") - pd.to_timedelta(
            obs["time"].dt.day - 1, unit="D")          # month start
    else:
        raise ValueError(kind)

    # same 0.1° grid: nearest-point cut, then adopt the forecast coords exactly
    obs = obs.sel(lat=template["lat"].values, lon=template["lon"].values,
                  method="nearest", tolerance=1e-3)
    return obs.assign_coords(lat=template["lat"].values,
                             lon=template["lon"].values)


def _obs_leads(obs, leads, lead_month, init_month, fc, all_leads=None):
    """Observed values for negative leads, shaped like the forecast:
    (lead, number, init_year, lat, lon), broadcast over members."""
    all_leads = leads if all_leads is None else all_leads
    out = []
    for l in leads:
        dates = pd.to_datetime([
            f"{_lead_year(init_month, l, y, all_leads)}-{lead_month[l]:02d}-01"
            for y in fc["init_year"].values])
        v = obs.reindex(time=dates)                     # NaN where not covered
        v = (v.rename(time="init_year")
              .assign_coords(init_year=fc["init_year"].values))
        out.append(v.expand_dims(lead=[l]))
    obs_l = xr.concat(out, dim="lead")
    obs_l = obs_l.expand_dims(number=fc["number"].values)
    return obs_l.transpose("lead", "number", "init_year", "lat", "lon")


def forecast_balance_monthly(root, country, init_month, method,
                             years=(1993, 2025), leads=None,
                             drop_first_month=False, lsm=None,
                             verbose=True, paths=None):
    """Forecast water balance P - ET0, per member, from monthly forecasts.

    Returns (lead, number, init_year, lat, lon) in mm/month. The leads are
    read from the file (0..3 for the obs-filled files). Lead 0 is the init
    month, already completed with observations by monthly_mean.py.

    When the window holds a negative lead it is a SEASON window: it runs
    through a year end, so the forecast files are opened from the shifted
    {y0+1}-{y1+1} family, while the months before the init month come from
    the observations. The file's own `init_year` already labels the season
    year and is used as read. Init 01 with leads (-1, 0, 1) and the shifted
    run labelled 1994 reads Dec 1993 (obs), Jan 1994, Feb 1994.
    """
    want_shift = _crosses_year(init_month, leads)
    span = _shift_years(years, want_shift)
    if verbose and want_shift:
        print(f"[fcst] season window: forecast files {span[0]}-{span[1]}",
              flush=True)

    tp = open_monthly_forecast(root, "precip", init_month, country, span)
    mx = open_monthly_forecast(root, "tmax", init_month, country, span)
    mn = open_monthly_forecast(root, "tmin", init_month, country, span)

    # all three variables must carry the same leads
    file_leads = [int(l) for l in tp["lead"].values]
    for name, da in (("tmax", mx), ("tmin", mn)):
        if [int(l) for l in da["lead"].values] != file_leads:
            raise ValueError(f"{name} leads {list(da['lead'].values)} "
                             f"differ from precip leads {file_leads}")

    if leads is None:
        leads = file_leads
    leads = sorted(int(l) for l in leads)
    if drop_first_month:
        leads = [l for l in leads if l != min(file_leads)]
        if verbose:
            print(f"[fcst] dropped lead {min(file_leads)}; kept {leads}")

    obs_leads = [l for l in leads if l < 0]
    fc_leads = [l for l in leads if l >= 0]
    missing = [l for l in fc_leads if l not in file_leads]
    if missing:
        raise ValueError(f"leads {missing} not in file; available {file_leads}")

    tp, mx, mn = (da.sel(lead=fc_leads) for da in (tp, mx, mn))

    # C3S temperatures are Kelvin.
    mx = to_celsius(mx, mx)
    mn = to_celsius(mn, mn)

    lead_month = resolve_target_months(init_month, leads)

    if obs_leads:
        if paths is None:
            raise ValueError("negative leads need `paths` for the obs files")
        yrs = [_lead_year(init_month, l, y, leads)
               for l in obs_leads for y in tp["init_year"].values]
        snap = lambda d: d.assign_coords(lat=np.round(d["lat"].values, 3),
                                         lon=np.round(d["lon"].values, 3))
        tp, mx, mn = snap(tp), snap(mx), snap(mn)
        filled = []
        for kind, fc in (("precip", tp), ("tmax", mx), ("tmin", mn)):
            obs = load_obs_monthly(paths, country, kind, yrs, fc)
            ob = _obs_leads(obs, obs_leads, lead_month, init_month, fc,
                            all_leads=leads)
            ob.attrs = fc.attrs
            filled.append(xr.concat([ob, fc], dim="lead",
                                    join="exact").sortby("lead"))
        tp, mx, mn = filled
        if verbose:
            n_nan = int(tp.sel(lead=obs_leads).isel(number=0)
                          .isnull().all(("lat", "lon")).sum())
            print(f"[fcst] leads {obs_leads} filled from obs "
                  f"({n_nan} lead-year slices with no obs data)", flush=True)

    lead_month = resolve_target_months(init_month, leads)
    if verbose:
        print(f"[fcst] init {init_month:02d}: lead -> month {lead_month}")

    # Days in each lead's target month, in that month's own calendar year
    years_da = tp["init_year"]
    n_days = xr.DataArray(
        [[_days_in_month(lead_month[l], _lead_year(init_month, l, y, leads))
          for y in years_da.values] for l in leads],
        dims=("lead", "init_year"),
        coords={"lead": tp["lead"], "init_year": years_da},
    )
    ds = xr.Dataset({"tmin": mn, "tmax": mx, "precip": tp})

    Ra = _ra_lead_year(ds, lead_month)

    if method == "Hargreaves":
        et0 = hargreaves(ds, Ra=Ra)
    elif method == "Mod-Hargreaves":
        et0 = hargreaves_modified(ds, Ra=Ra)
    else:
        raise ValueError(f"unknown method: {method}")

    pet = (et0 * n_days).rename("pet")
    pet.attrs["units"] = "mm/month"

    precip, pet = xr.align(tp.rename("precip"), pet, join="exact")
    balance = (precip - pet).rename("balance")
    balance.attrs.update(units="mm/month",
                         long_name="forecast climatic water balance (P - ET0)",
                         leads=list(leads))

    if lsm is not None:
        balance = balance.where(lsm > 0.5)
    return balance


def _days_in_month(month, year):
    """Days in a calendar month, leap years included."""
    return calendar.monthrange(year, month)[1]


def _ra_lead_year(ds, lead_month):
    """Ra (MJ m-2 d-1) for every (lead, init_year, lat) in `ds`.

    The monthly file has no datetime axis, so each lead's target month and
    each hindcast year are combined into the day-of-year range over which the
    daily mean Ra is taken.
    """
    lat = ds["lat"].values
    lat_rad = np.radians(lat)
    leads = list(ds["lead"].values)
    years = list(ds["init_year"].values)

    out = np.empty((len(leads), len(years), len(lat)), dtype=float)
    for i, l in enumerate(leads):
        m = lead_month[l]
        for j, y in enumerate(years):
            n_days = _days_in_month(m, int(y))
            first_doy = (sum(_days_in_month(mm, int(y)) for mm in range(1, m))
                         + 1)
            doys = np.arange(first_doy, first_doy + n_days)
            out[i, j] = _ra_daily(lat_rad, doys).mean(axis=0)

    return xr.DataArray(
        out, dims=("lead", "init_year", "lat"),
        coords={"lead": ds["lead"], "init_year": ds["init_year"],
                "lat": ds["lat"]},
    )


def _spei_window_1d(values, min_valid=8):
    """SPEI for one window series (one value per hindcast year).

    A single log-logistic fit over the whole series: the window already
    samples one calendar month per year and carries no seasonal cycle to
    remove.
    """
    vals = np.asarray(values, dtype=float)
    good = np.isfinite(vals)
    out = np.full(vals.shape, np.nan, dtype=float)
    if good.sum() < min_valid:
        return out

    beta, loc, scale = _fit_loglogistic_pwm(vals[good])
    if np.isnan(beta):
        return out

    probs = _loglogistic_cdf(vals[good], beta, loc, scale)
    out[good] = norm.ppf(probs)
    return out


def _spei_window_worker(args):
    """Multiprocessing entry point for `_spei_window_1d`."""
    j, vals, min_valid = args
    if np.isfinite(vals).sum() < min_valid:
        return j, np.full(vals.shape, np.nan, dtype=np.float32)
    return j, _spei_window_1d(vals, min_valid).astype(np.float32)


def _spei_window_pooled(flat_values, n_mem, n_year, min_valid=8):
    """SPEI for one grid point, fitted on the pooled member x year sample.

    `flat_values` is member-major: index mi * n_year + yi. One log-logistic
    is fitted on every finite value at this point, then each member's year
    series is transformed with those shared parameters.

    Returns (spei, params) where params is (beta, loc, scale), all-NaN when
    the fit was skipped.
    """
    vals = np.asarray(flat_values, dtype=float)
    out = np.full(vals.shape, np.nan, dtype=float)
    nan3 = np.array([np.nan, np.nan, np.nan])

    good = np.isfinite(vals)
    if good.sum() < min_valid:
        return out, nan3

    beta, loc, scale = _fit_loglogistic_pwm(vals[good])
    if np.isnan(beta):
        return out, nan3

    probs = _loglogistic_cdf(vals[good], beta, loc, scale)
    out[good] = norm.ppf(probs)
    return out, np.array([beta, loc, scale])


def _spei_pooled_worker(args):
    """Multiprocessing entry point for `_spei_window_pooled`."""
    k, vals, min_valid, n_mem = args
    n_year = vals.size // n_mem
    nan3 = np.array([np.nan, np.nan, np.nan])
    if np.isfinite(vals).sum() < min_valid:
        return k, np.full((n_mem, n_year), np.nan, dtype=np.float32), nan3
    res, par = _spei_window_pooled(vals, n_mem, n_year, min_valid)
    return k, res.reshape(n_mem, n_year).astype(np.float32), par


def compute_spei_forecast(balance, scale=None, lead_index=None,
                          min_valid=8, n_workers=None, chunk_size=200):
    """SPEI for a forecast window, fitted over all members at once.

    `balance` carries dims (lead, number, init_year, lat, lon). The window is
    accumulated over `lead_index` (default: all leads present).

    This is deliberately not `compute_spei`. A forecast window is not a
    continuous monthly series -- with init 10 dropped, here the
    accumulation runs over `lead`, the only contiguous axis.

    Returns (spei, params): a DataArray named 'SPEI' with dims
    (number, init_year, lat, lon), and a Dataset carrying the fitted
    log-logistic parameters (beta, loc, scale) per grid point.
    """
    if "lead" not in balance.dims:
        raise ValueError("balance has no 'lead' dimension")

    leads = list(balance["lead"].values)
    if lead_index is None:
        lead_index = leads
    missing = [l for l in lead_index if l not in leads]
    if missing:
        raise ValueError(
            f"requested leads {missing} not present; available: {leads}"
        )
    if scale is not None and len(lead_index) != scale:
        raise ValueError(
            f"window has {len(lead_index)} leads but scale={scale}; "
            f"drop_first_month leaves fewer leads than the nominal scale"
        )

    # a window is valid only if every lead in it is valid: one missing month
    # (e.g. Dec 1992 for init 01/1993, lead -1) makes the whole window NaN
    accum = balance.sel(lead=lead_index).sum("lead", skipna=False)

    if "number" not in accum.dims:
        raise ValueError(
            "forecast balance has no 'number' dimension; "
            f"found {list(accum.dims)}"
        )
    mdim = "number"

    # (number, init_year, lat, lon) -> (number, init_year, point). The
    # `number` axis is kept in the array so members stay distinguishable in
    # the output, but the FIT is pooled over it: at each grid point one
    # log-logistic is fitted on every member x year value together, and all
    # members are then transformed with those shared parameters.
    stacked = accum.transpose(mdim, "init_year", "lat", "lon").stack(
            point=("lat", "lon"))
    arr = stacked.values

    # Valid where any member has data at that point.
    valid = np.isfinite(arr).any(axis=(0, 1))
    arr_v = arr[:, :, valid]
    out_v = np.full(arr_v.shape, np.nan, dtype=np.float32)

    # one (beta, loc, scale) triple per valid grid point
    par_v = np.full((int(valid.sum()), 3), np.nan, dtype=np.float64)

    if n_workers is None:
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

    n_mem, n_year, n_pt = arr_v.shape

    if n_workers <= 1:
        for k in range(n_pt):
            vals = arr_v[:, :, k].ravel()
            res, par = _spei_window_pooled(vals, n_mem, n_year, min_valid)
            out_v[:, :, k] = res.reshape(n_mem, n_year)
            par_v[k] = par
    else:
        # One task per point; the fit is pooled over members inside the task.
        tasks = [(k, arr_v[:, :, k].ravel(), min_valid, n_mem)
                 for k in range(n_pt)]
        with Pool(processes=n_workers) as pool:
            for k, res, par in pool.imap_unordered(_spei_pooled_worker, tasks,
                                                   chunksize=chunk_size):
                out_v[:, :, k] = res
                par_v[k] = par

    out = np.full(arr.shape, np.nan, dtype=np.float32)
    out[:, :, valid] = out_v

    spei = xr.DataArray(
        out,
        dims=("number", "init_year", "point"),
        coords={"number": accum[mdim], "init_year": accum["init_year"],
                "point": stacked["point"]},
        name="SPEI",
    ).unstack("point")

    spei.attrs["units"] = "-"
    spei.attrs["leads"] = list(lead_index)
    spei.attrs["n_years"] = int(accum["init_year"].size)
    spei.attrs["n_members"] = int(accum[mdim].size)
    spei.attrs["fit"] = "log-logistic PWM pooled over all members"

    # Fitted parameters, one set per grid point. No `number` and no
    # `init_year` axis: the fit is pooled over both.
    n_lat, n_lon = int(accum.sizes["lat"]), int(accum.sizes["lon"])
    par_full = np.full((3, n_lat * n_lon), np.nan, dtype=np.float64)
    par_full[:, valid] = par_v.T

    par_ds = xr.Dataset(
        {
            "beta":  (("lat", "lon"), par_full[0].reshape(n_lat, n_lon)),
            "loc":   (("lat", "lon"), par_full[1].reshape(n_lat, n_lon)),
            "scale": (("lat", "lon"), par_full[2].reshape(n_lat, n_lon)),
        },
        coords={"lat": accum["lat"], "lon": accum["lon"]},
    )
    par_ds.attrs["fit"] = "log-logistic PWM pooled over all members"
    par_ds.attrs["leads"] = list(lead_index)
    par_ds.attrs["n_members"] = int(accum[mdim].size)
    par_ds.attrs["n_years"] = int(accum["init_year"].size)
    par_ds.attrs["sampling"] = "pooled member x init_year, per grid point"

    return spei, par_ds


def box_spei_forecast(balance, out_dir, method, init_month, country, years,
                      lead_index=None, csv_path=None, verbose=True,
                      params_path=None, box_spec=None):
    """Box SPEI for one forecast init month and window.

    The window in `lead_index` IS the accumulation, exactly as for the map:
    `compute_spei_forecast` sums the balance over those leads, so a window
    of (-1, 0, 1) is a 3-month SPEI and yields ONE field, not one per lead.
    The box version differs only in that the balance is first reduced to
    the box's cos(lat)-weighted land mean, giving one series per member.

    The fitted parameters are written as a NetCDF shaped like the map's
    `fitparams_...nc`, with an `init_month` axis so repeated calls for
    different inits append along it. There is one triple per box and init:
    the accumulation spans the leads, so `lead` is not an axis but is
    recorded as an attribute.
    """
    os.makedirs(out_dir, exist_ok=True)
    box = resolve_box_spec(box_spec)
    if box is None:
        print("[box] no box requested; skipping the forecast box", flush=True)
        return []
    leads = list(balance["lead"].values) if lead_index is None else list(lead_index)

    # ---- reduce the balance over the box's LAND cells, keeping `lead` ---
    # The reduction happens BEFORE the window sum so the accumulation is
    # still done on the lead axis, exactly as the map does it. `slc` is the
    # land mask; the mean is cos(lat)-weighted, NaN cells dropped.
    msk, bx_lon, bx_lat, bx_bounds = box_mask_and_coords(
        balance, box, verbose=verbose)
    if not msk.any():
        print(f"[box] '{box['name']}' holds no land cells; nothing to fit",
              flush=True)
        return []

    w = np.cos(np.deg2rad(bx_lat))
    w2d = np.broadcast_to(w[:, None], msk.shape)
    w3d = np.broadcast_to(w2d, balance.shape)

    vals = np.asarray(balance.values, dtype=float)
    good = np.broadcast_to(msk, balance.shape) & np.isfinite(vals)
    num = np.where(good, vals * w3d, 0.0).sum(axis=(-2, -1))
    den = np.where(good, w3d, 0.0).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        reduced = np.where(den > 0, num / den, np.nan)
    # (lead, number, init_year)
    balance_box = xr.DataArray(
        reduced, dims=("lead", "number", "init_year"),
        coords={"lead": balance["lead"], "number": balance["number"],
                "init_year": balance["init_year"]},
        name="balance_box")

    # ---- the window accumulation, on the reduced series ----------------
    window = balance_box.sel(lead=leads).sum("lead", skipna=False)
    series = window  # (number, init_year)

    # ---- ONE pooled fit on the box series ------------------------------
    # _spei_window_pooled takes a flat member-major array and needs no
    # spatial axis, so the box skips compute_spei_forecast entirely.
    n_mem = int(series.sizes["number"])
    n_year = int(series.sizes["init_year"])
    flat = np.asarray(series.values, dtype=float).reshape(-1)
    fitted, par = _spei_window_pooled(flat, n_mem, n_year)

    spei_box = xr.DataArray(
        fitted.reshape(n_mem, n_year),
        dims=("number", "init_year"),
        coords={"number": series["number"], "init_year": series["init_year"]},
        name="SPEI")
    spei_box.attrs["units"] = "-"
    spei_box.attrs["leads"] = leads
    spei_box.attrs["fit"] = "log-logistic PWM pooled over all members"

    meta = {"lat_min": bx_bounds["lat_min"], "lat_max": bx_bounds["lat_max"],
            "lon_min": bx_bounds["lon_min"], "lon_max": bx_bounds["lon_max"],
            "n_cells": int(msk.sum()), "name": box["name"],
            "weights": "cos(latitude)"}

    b, l, sc = float(par[0]), float(par[1]), float(par[2])

    y0, y1 = years
    leads_str = "".join(str(int(x)) for x in leads)
    stem = f"{method}_lead{leads_str}_init{init_month:02d}_{y0}-{y1}_{country}"

    name = box_stem_with(box["name"], f"SPEI_{stem}")
    spei_box.to_netcdf(os.path.join(out_dir, name))
    if verbose:
        print(f"[box-fcst] saved {name}", flush=True)

    series.to_netcdf(os.path.join(
        out_dir, box_stem_with(box["name"], f"water-balance_{stem}")))

    save_box_definition(
        {**meta, "mask": box_mask_and_coords(balance, box, verbose=False)[0],
         "lat": np.asarray(balance[lon_lat_names(balance)[1]].values),
         "lon": np.asarray(balance[lon_lat_names(balance)[0]].values)},
        os.path.join(out_dir, box_stem_with(
            box["name"], f"box_definition_{country}_init{init_month:02d}")),
        extra={"method": method, "init_month": int(init_month),
               "leads": leads})

    # ---- parameters: one triple per box and init ----------------------
    par_ds = xr.Dataset(
        {
            "beta":      (("init_month",), np.asarray([b])),
            "loc":       (("init_month",), np.asarray([l])),
            "scale":     (("init_month",), np.asarray([sc])),
            "n_cells":   (("init_month",), np.asarray([meta["n_cells"]])),
            "lon_min":   (("init_month",), np.asarray([meta["lon_min"]])),
            "lon_max":   (("init_month",), np.asarray([meta["lon_max"]])),
        },
        coords={"init_month": np.asarray([int(init_month)], dtype=int)},
    )
    par_ds.attrs["fit"] = "log-logistic PWM, box land-mean, pooled over members"
    par_ds.attrs["domain"] = f"land box '{box['name']}'"
    par_ds.attrs["box_name"] = box["name"]
    par_ds.attrs["box_lat"] = f"{min(box['lat'])}..{max(box['lat'])}"
    par_ds.attrs["box_lon"] = f"{min(box['lon'])}..{max(box['lon'])}"
    par_ds.attrs["leads"] = leads
    par_ds.attrs["accumulation_months"] = len(leads)
    par_ds.attrs["n_members"] = int(balance.sizes.get("number", 0))
    par_ds.attrs["n_years"] = int(balance.sizes.get("init_year", 0))

    par_name = params_path or os.path.join(
        out_dir, box_stem_with(box["name"], f"fitparams_{stem}"))
    par_ds.to_netcdf(par_name)
    if verbose:
        print(f"[box-fcst] saved {par_name}", flush=True)

    rows = [{
        "domain": "box_forecast", "method": method,
        "init_month": int(init_month), "leads": leads_str,
        "accumulation_months": len(leads),
        "beta": b, "loc": l, "scale_par": sc,
        "n_cells": meta["n_cells"],
        "lon_min": meta["lon_min"], "lon_max": meta["lon_max"],
        "n_members": int(balance.sizes.get("number", 0)),
        "n_years": int(balance.sizes.get("init_year", 0)),
    }]
    if csv_path:
        append_params_csv(csv_path, rows, verbose=verbose)
    return rows


def write_spei_forecast(balance, out_dir, method, init_month, country, years,
                        lead_index=None, verbose=True):
    """Compute the forecast SPEI for one init month and window.

    The SPEI is written alongside the forecast monthly water balance it came
    from, so the two sit in the same folder and share the init month and the
    lead window in their names.
    """
    os.makedirs(out_dir, exist_ok=True)

    spei, par_ds = compute_spei_forecast(balance, lead_index=lead_index)

    y0, y1 = years
    leads = "".join(str(l) for l in spei.attrs["leads"])
    stem = f"{method}_lead{leads}_init{init_month:02d}_{y0}-{y1}_{country}"

    spei_name = (f"SPEI_{stem}"
                 f"_res_ERA5-Land_qdm_ERA5-Land_MSWEP.nc")
    spei.to_netcdf(os.path.join(out_dir, spei_name))
    if verbose:
        print(f"[SPEI-fcst] saved {spei_name}", flush=True)

    # The fitted log-logistic parameters for this window, one set per grid
    # point (no member or year axis: the fit is pooled over both).
    par_name = f"fitparams_{stem}.nc"
    par_ds.to_netcdf(os.path.join(out_dir, par_name))
    if verbose:
        print(f"[SPEI-fcst] saved {par_name}", flush=True)

    return spei_name


def lead_group_years(init_month, leads, years):
    """The init_year list a lead group should be labelled with.

    Per lead group, not per init month. The shift applies only when a lead
    reaches into the year BEFORE the init month's own year -- that is,
    only when the observation-filled part of the window sits in an earlier
    year than lead 0. The test is the same one `_crosses_year` uses:

        interchangeable: (init_month - 1 + lead) < 0

    The init year itself is unchanged whenever the leads stay in the init
    year or later, so for init 12 every group keeps the plain span:

        init 12, (-1, 0, 1) -> Nov, Dec, Jan -> no shift -> 1993-2025
        init 12, (0, 1, 2)  -> Dec, Jan, Feb -> no shift -> 1993-2025
        init 12, (1, 2, 3)  -> Jan, Feb, Mar -> no shift -> 1993-2025
        init  1, (-1, 0, 1) -> Dec, Jan, Feb -> shift    -> 1994-2026

    Returns a numpy array of ints, one per init year in `years`.
    """
    y0, y1 = years
    shifted = any(int(init_month) - 1 + int(l) < 0 for l in leads)
    return (np.arange(y0 + 1, y1 + 2) if shifted
            else np.arange(y0, y1 + 1))


def relabel_lead_group(da, init_month, leads, years, verbose=True):
    """Recompute `init_year` for one lead group and write it back.

    The rows are unchanged and in the same order; only the coordinate is
    rebuilt, so each lead group carries the years its own window covers.
    """
    want = lead_group_years(init_month, leads, years)
    n_have = int(da.sizes["init_year"])
    if n_have != want.size:
        raise ValueError(
            f"leads {list(leads)}: init_year has {n_have} values but the "
            f"recomputed list has {want.size}; refusing to relabel"
        )
    have = (int(da["init_year"].values[0]), int(da["init_year"].values[-1]))
    out = da.assign_coords(init_year=want)
    if verbose:
        print(f"[fcst] leads {list(leads)}: init_year "
              f"{have[0]}-{have[1]} -> {want[0]}-{want[-1]}", flush=True)
    return out


def write_forecast_balance(balance, out_dir, method, init_month, country,
                           years=(1993, 2025), verbose=True, leads_tag=None):
    """Write the full monthly forecast water balance for one init month.

    Dims (lead, number, init_year, lat, lon), mm/month -- the whole lead
    series in one file, as the monthly input forecasts are stored, rather
    than a per-window slice.

    ONE file per init month, covering every lead that any window uses, so
    the windows do not each write their own balance. `leads_tag` overrides
    the `lead{a}-{b}` part of the name when the caller has already merged
    lead sets; otherwise it is taken from the file.
    """
    os.makedirs(out_dir, exist_ok=True)
    y0, y1 = years
    if leads_tag is None:
        lv = [int(l) for l in balance["lead"].values]
        leads_tag = f"{lv[0]}-{lv[-1]}"
    name = (f"water-balance_{method}_monthly_lead{leads_tag}"
            f"_init{init_month:02d}_{y0}-{y1}_{country}.nc")
    balance.to_netcdf(os.path.join(out_dir, name))
    if verbose:
        print(f"[SPEI-fcst] saved {name}", flush=True)
    return name


def run_forecast_spei(paths, country, init_month, method,
                      windows, years,
                      lsm=None, verbose=True, box_specs=None,
                      run_map=True, csv_path=None):
    """Forecast SPEI for one init month, over one or more lead windows.

    `windows` holds lead tuples: (1,) is the lead-1 SPEI, (1, 2, 3) is the
    lead-1-to-3 SPEI. The forecast balance is built ONCE and reused for every
    window, so the file reads and the ET0 are not repeated.

    The `number` axis is preserved throughout: each of the 25 members is fitted
    and transformed independently and keeps its own SPEI series.

    `run_map` writes the whole-grid forecast SPEI; `box_specs` is the list
    of boxes to write, as set in the main script. Between them they are the
    domain option.

    Returns {window_tuple: filename}.
    """
    out_dir = paths["forecast_root"] + f"init_{init_month:02d}/SPEI/"
    os.makedirs(out_dir, exist_ok=True)

    boxes = _resolve_box_specs(box_specs)
    written = {}

    # EVERY WINDOW READS ITS OWN INIT YEARS.
    #
    # Each group is built from its own leads, so the file family, the
    # `init_year` list and the month the window verifies against all come
    # from that group alone. A group whose negative lead reaches into the
    # previous year reads the shifted {y0+1}-{y1+1} family; a group that
    # stays inside the init year reads the plain one. The two then carry
    # different year lists, which is the point.
    #
    # The cost is that the monthly balance is built once per distinct
    # (shift, lead set) rather than once for the init month. Groups that
    # share a shift are the common case and could be cached, but the
    # monthly file reads are the cheap part next to the ET0.
    # Build each window's balance, but only ONCE per distinct
    # (shift, lead set). Two windows asking for the same leads from the
    # same family get the same balance back rather than re-reading the
    # monthly files and redoing the ET0.
    # A box run writes NO map values. `run_map` is False for DOMAIN="box",
    # so the whole-grid SPEI and its balance are not produced; the box
    # branch below is the only writer.
    #
    # ONE BALANCE PER WINDOW, not one merged file: `init_year` differs
    # between windows -- a group that reaches into the previous year
    # carries the shifted years, one that does not carries the plain ones
    # -- and a single axis cannot hold both. Each window's balance is
    # saved beside its own SPEI, named with that window's leads and years,
    # so the file and its axis always agree.
    #
    # The cache key is (shift, LEADS) without the family, so two windows
    # asking for the same leads reuse one computation even when they
    # differ in nothing else.
    built = {}

    def balance_for(key, leads_w, shift):
        """The monthly balance for one window, computed once per key.

        `key` is (shift, leads-asked-for). Windows that share a key share
        the balance, so the monthly file reads and the ET0 happen once
        rather than once per window. The stored balance is the whole
        monthly series for every lead in the file, not a per-window slice,
        so it can serve any window on the same family.
        """
        if key in built:
            if verbose:
                print(f"[fcst] leads {leads_w}: reusing the monthly balance "
                      f"already built for {key[1]}", flush=True)
            return built[key]
        with xr.open_dataset(forecast_monthly_file(
                paths["forecast_root"], "precip", init_month,
                country, _shift_years(years, shift))) as ds:
            file_leads = [int(l) for l in ds["lead"].values]
        neg = [l for l in leads_w if l < 0]
        leads = neg + file_leads if neg else None
        bal = forecast_balance_monthly(
            paths["forecast_root"], country, init_month, method,
            years=years, leads=leads, lsm=lsm, verbose=verbose, paths=paths)
        built[key] = bal
        return bal

    for window in windows:
        leads_w = sorted(int(l) for l in window)
        shift = _crosses_year(init_month, leads_w)
        win_years = _shift_years(years, shift)

        # Keyed on the shift and the leads this window asks for, so a
        # repeat of either reuses the monthly balance built before.
        key = (shift, tuple(leads_w))
        balance = balance_for(key, leads_w, shift)

        if verbose:
            print(f"[fcst] leads {leads_w}: "
                  f"{'shifted' if shift else 'plain'} family "
                  f"{win_years[0]}-{win_years[1]}, "
                  f"init_year {int(balance['init_year'].values[0])}-"
                  f"{int(balance['init_year'].values[-1])}", flush=True)

        # This window's own balance, written with THIS window's years.
        # Written for every window whatever the domain: it is the monthly
        # water balance the SPEI was built from, not a map value, so a box
        # run wants it too. Named with that window's leads and years, so
        # the file and its `init_year` axis always agree.
        written[("balance", window)] = write_forecast_balance(
            balance, out_dir, method, init_month, country,
            years=win_years, verbose=verbose)

        if run_map:
            written[window] = write_spei_forecast(
                balance, out_dir, method, init_month, country,
                years=win_years, lead_index=leads_w, verbose=verbose)

        for box in boxes:
            written[("box", box["name"], window)] = box_spei_forecast(
                balance, out_dir, method, init_month, country,
                years=win_years, lead_index=leads_w,
                csv_path=csv_path, verbose=verbose, box_spec=box)

    return written

