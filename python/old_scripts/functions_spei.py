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

        vals = values[idx]
        good = np.isfinite(vals)
        if not np.any(good):
            continue

        probs = np.full(vals.shape, np.nan, dtype=float)
        probs[good] = _loglogistic_cdf(vals[good], beta, loc, scale)

        out_month = np.full(vals.shape, np.nan, dtype=float)
        out_month[good] = norm.ppf(probs[good])
        out[idx] = out_month

    return out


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
        return j, np.full(vals.shape, np.nan, dtype=np.float32)

    out = _spei_1d(vals, months, cal_mask).astype(np.float32)
    return j, out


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

    min_valid = max(8, scale + 6)

    if n_workers is None:
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

    if n_workers <= 1:
        for k in range(arr_valid.shape[1]):
            vals = arr_valid[:, k]
            if np.isfinite(vals).sum() < min_valid:
                continue
            out_valid[:, k] = _spei_1d(vals, months, cal_mask)
    else:
        tasks = [
            (k, arr_valid[:, k], months, cal_mask, min_valid)
            for k in range(arr_valid.shape[1])
        ]
        with Pool(processes=n_workers) as pool:
            for k, out in pool.imap_unordered(_spei_point_worker, tasks, chunksize=chunk_size):
                out_valid[:, k] = out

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

    return spei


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
               verbose=True):
    """Compute SPEI at each scale and write it, plus the balance, to `out_dir`.

    Returns the dict of {scale: surname} written.
    """
    y0, y1 = years
    cal_start, cal_end = f"{y0}-01-01", f"{y1}-12-31"
    os.makedirs(out_dir, exist_ok=True)
    written = {}

    for scale in scales:
        spei = compute_spei(balance, scale=scale,
                            cal_start=cal_start, cal_end=cal_end)
        name = f"SPEI_{method}_{scale}m_{y0}-{y1}_{country}.nc"
        spei.to_netcdf(os.path.join(out_dir, name))
        written[scale] = name
        if verbose:
            print(f"[SPEI] saved scale {scale}", flush=True)

    balance.to_netcdf(os.path.join(
        out_dir, f"water-balance_{method}_monthly_{y0}-{y1}_{country}.nc"))
    return written


def forecast_monthly_file(root, kind, init_month, country, years):
    """Path to the merged monthly forecast file from monthly_mean.py.

    `years` is the span in the filename, so pass the shifted span (see
    `_shift_years`) when the window runs through a year end.
    """
    var, calib = FORECAST_VARS[kind]
    y0, y1 = years
    name = (f"{var}_monthly_lead0-3_init{init_month:02d}_{y0}-{y1}_"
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


def write_forecast_balance(balance, out_dir, method, init_month, country,
                           years=(1993, 2025), verbose=True):
    """Write the full monthly forecast water balance for one init month.

    Dims (lead, number, init_year, lat, lon), mm/month -- the whole lead
    series in one file, as the monthly input forecasts are stored, rather
    than a per-window slice. Written once per init month and method.
    """
    os.makedirs(out_dir, exist_ok=True)
    y0, y1 = years
    lv = [int(l) for l in balance["lead"].values]
    name = (f"water-balance_{method}_monthly_lead{lv[0]}-{lv[-1]}"
            f"_init{init_month:02d}_{y0}-{y1}_{country}.nc")
    balance.to_netcdf(os.path.join(out_dir, name))
    if verbose:
        print(f"[SPEI-fcst] saved {name}", flush=True)
    return name


def run_forecast_spei(paths, country, init_month, method,
                      windows, years,
                      lsm=None, verbose=True):
    """Forecast SPEI for one init month, over one or more lead windows.

    `windows` holds lead tuples: (1,) is the lead-1 SPEI, (1, 2, 3) is the
    lead-1-to-3 SPEI. The forecast balance is built ONCE and reused for every
    window, so the file reads and the ET0 are not repeated.

    The `number` axis is preserved throughout: each of the 25 members is fitted
    and transformed independently and keeps its own SPEI series.

    Returns {window_tuple: filename}.
    """
    out_dir = paths["forecast_root"] + f"init_{init_month:02d}/SPEI/"
    os.makedirs(out_dir, exist_ok=True)

    neg = sorted({int(l) for w in windows for l in w if int(l) < 0})
    leads = None
    if neg:
        shift = _crosses_year(init_month, neg)
        with xr.open_dataset(forecast_monthly_file(
                paths["forecast_root"], "precip", init_month,
                country, _shift_years(years, shift))) as ds:
            leads = neg + [int(l) for l in ds["lead"].values]

    balance = forecast_balance_monthly(
        paths["forecast_root"], country, init_month, method,
        years=years, leads=leads, lsm=lsm, verbose=verbose, paths=paths)

    # The full monthly balance, written once for the init month rather than
    # once per window.
    written = {"balance": write_forecast_balance(
        balance, out_dir, method, init_month, country,
        years=years, verbose=verbose)}

    for window in windows:
        written[window] = write_spei_forecast(
            balance, out_dir, method, init_month, country,
            years=years, lead_index=list(window), verbose=verbose)
    return written

