#!/usr/bin/env python3
"""
Monthly mean/sum of QDM-adjusted daily forecasts, leads 0..3.

Lead 0 = init month. Forecasts miss the first N_OBS_DAYS days after
initialisation; those days are filled with observations (ERA5-Land for
t2m min/max, MSWEP for precip). Lead 0 is built as
    sum = obs_sum(days 1..N_OBS_DAYS) + fc_sum(remaining days)
    mean = sum / days_in_month
so the obs and fc day axes are never concatenated.
"""

import calendar
import os

import numpy as np
import xarray as xr

# ---------------------------------------------------------------- parameters
INIT_MONTH = int(os.environ.get("INIT_MONTH", 1))  
country    = "Madagascar"
year_range = [1993, 2025]
variables  = ["mn2t24", "mx2t24", "tp"]
N_OBS_DAYS = 10                    # days missing at the start of the forecast
# ---------------------------------------------------------------------------

INIT_TAG = f"init{INIT_MONTH:02d}"

VAR_PAR = {
    "mn2t24": ["ERA5-Land", "mean"],
    "mx2t24": ["ERA5-Land", "mean"],
    "tp":     ["MSWEP", "sum"],
}

SCRATCH = "/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51"

OBS_CFG = {
    "tp": {
        "path": ("/ec/res4/scratch/ecme4047/MSWEP/MSWEP_V316_test/Past/Daily/"
                 "regridded_ERA5-Land/precip_daily_{year}{mon:02d}_{country}"
                 "_res_ERA5-Land.nc"),
        "var": "precipitation", "time": "time",
        "lat": "lat", "lon": "lon",
        "same_grid": True,          # extent already matches the forecast
    },
    "mn2t24": {
        "path": ("/ec/res4/scratch/ecme4047/ERA5-Land/t2m/daily/{year}/"
                 "t2m_daily_minimum_{year}{mon:02d}.nc"),
        "var": "t2m", "time": "valid_time",
        "lat": "latitude", "lon": "longitude",
        "same_grid": False,         # Africa domain -> cut to forecast box
    },
    "mx2t24": {
        "path": ("/ec/res4/scratch/ecme4047/ERA5-Land/t2m/daily/{year}/"
                 "t2m_daily_maximum_{year}{mon:02d}.nc"),
        "var": "t2m", "time": "valid_time",
        "lat": "latitude", "lon": "longitude",
        "same_grid": False,
    },
}
# multiply obs by this to match forecast units
# (MSWEP is mm/day; set tp to 0.001 if the forecast tp is in metres)
OBS_SCALE = {"tp": 1.0, "mn2t24": 1.0, "mx2t24": 1.0}

DAY_DIMS = ("days", "forecast_period")
TIME_DIMS = ("time", "valid_time", "date")


def target_months(month_init, n=3, start=1):
    return [(month_init + k - 1) % 12 + 1 for k in range(start, n + 1)]


def days_in_month(month, year):
    return calendar.monthrange(year, month)[1]


def array_name(variable):
    return variable + "_qdm"


def build_root(variable, month_init):
    return os.path.join(f"{SCRATCH}/24h/init_{month_init:02d}", variable,
                        f"calibrated_{VAR_PAR[variable][0]}")


def build_outdir(variable, month_init):
    p = os.path.join(f"{SCRATCH}/monthly/init_{month_init:02d}", variable)
    os.makedirs(p, exist_ok=True)
    return p


def build_path(variable, month, month_init, country, y0, y1):
    calibr = VAR_PAR[variable][0]
    name = (f"{variable}_24h_mon{month:02d}_{INIT_TAG}_{y0}-{y1}_"
            f"{country}_res_ERA5-Land_qdm_{calibr}.nc")
    return os.path.join(build_root(variable, month_init), name)


def _day_dim(da):
    for d in DAY_DIMS:
        if d in da.dims:
            return d
    raise ValueError(f"no day dimension in {da.dims}")


def _year_dim(da):
    for d in ("init_year", "year"):
        if d in da.dims:
            return d
    raise ValueError(f"no year dimension in {da.dims}")


def _spatial_names(da):
    lat = "lat" if "lat" in da.dims else "latitude"
    lon = "lon" if "lon" in da.dims else "longitude"
    return lat, lon


# ------------------------------------------------------------ leads 
def reduce_one(path, variable, month, month_offset):
    array = array_name(variable)
    with xr.open_dataset(path) as ds:
        da = ds[array]
        dd = _day_dim(da)
        how = VAR_PAR[variable][1]
        if how == "sum":
            out = da.sum(dd, skipna=True)
        elif how == "mean":
            out = da.mean(dd, skipna=True)
        else:
            raise ValueError(f"unknown reduction for {variable}: {how}")
        units = da.attrs.get("units")
        out = out.load()
    out = out.expand_dims(lead=[month_offset])
    out.attrs.update(target_month=month, units=units)
    return out


# ------------------------------------------------------------ lead 0


def load_obs_sum(variable, year, month, fc_template, n_days):
    """Sum of obs over days 1..n_days, on the forecast (lat, lon) grid."""
    cfg = OBS_CFG[variable]
    path = cfg["path"].format(year=year, mon=month, country=country)
    if not os.path.exists(path):
        raise SystemExit(f"obs not found: {path}")

    flat, flon = _spatial_names(fc_template)

    with xr.open_dataset(path) as ds:
        da = ds[cfg["var"]]

        # first n_days, selected by date, not position
        t = da[cfg["time"]].dt
        da = da.where((t.year == year) & (t.month == month), drop=True)
        da = da.isel({cfg["time"]: slice(0, n_days)})
        if da.sizes[cfg["time"]] != n_days:
            raise ValueError(f"{path}: only {da.sizes[cfg['time']]} days "
                             f"in {year}-{month:02d}, need {n_days}")

        da = da.rename({cfg["lat"]: flat, cfg["lon"]: flon})

        if cfg["same_grid"]:
            # same extent: verify, then adopt forecast coords exactly
            da = da.reindex({flat: np.sort(da[flat].values)
                             if fc_template[flat][0] < fc_template[flat][-1]
                             else np.sort(da[flat].values)[::-1]})
            for c in (flat, flon):
                if (da.sizes[c] != fc_template.sizes[c] or
                        not np.allclose(da[c], fc_template[c], atol=1e-3)):
                    raise ValueError(f"{path}: {c} does not match forecast")
            da = da.assign_coords({flat: fc_template[flat],
                                   flon: fc_template[flon]})
        else:
            # ERA5-Land: latitude descends 18 -> -35; nearest-point cut
            da = da.sel({flat: fc_template[flat], flon: fc_template[flon]},
                        method="nearest", tolerance=1e-3)
            da = da.assign_coords({flat: fc_template[flat],
                                   flon: fc_template[flon]})

        out = (da.sum(cfg["time"], skipna=False)
               * OBS_SCALE[variable]).load()

    return out.drop_vars([c for c in out.coords if c not in (flat, flon)],
                         errors="ignore")

def build_lead0(variable, month_init, country, y0, y1):
    array = array_name(variable)
    path = build_path(variable, month_init, month_init, country, y0, y1)
    if not os.path.exists(path):
        raise SystemExit(f"lead-0 forecast not found: {path}")

    with xr.open_dataset(path) as ds:
        fc = ds[array].load()
        units = fc.attrs.get("units")
    dd = _day_dim(fc)
    ydim = _year_dim(fc)
    other = [d for d in fc.dims if d not in (dd, ydim)]

    fc_sum = fc.sum(dd, skipna=True)
    # number of valid forecast days per year (a day counts if any point is valid)
    n_fc = fc.notnull().any(dim=other).sum(dd)

    template = fc.isel({dd: 0, ydim: 0}, drop=True)
    if "number" in template.dims:
        template = template.isel(number=0, drop=True)

    totals = []
    for i, year in enumerate(fc[ydim].values.astype(int)):
        ndays = days_in_month(month_init, year)
        nf = int(n_fc.isel({ydim: i}))
        n_obs = ndays - nf
        if n_obs != N_OBS_DAYS:
            print(f"  WARNING {variable} {year}: fc has {nf} days, "
                  f"filling {n_obs} obs days (expected {N_OBS_DAYS})",
                  flush=True)
        obs_sum = load_obs_sum(variable, year, month_init, template, n_obs)
        total = fc_sum.isel({ydim: i}) + obs_sum      # broadcasts over 'number'
        if VAR_PAR[variable][1] == "mean":
            total = total / ndays
        totals.append(total)

    out = xr.concat(totals, dim=fc[ydim])
    out = out.transpose(ydim, *[d for d in fc_sum.dims if d != ydim])
    out = out.expand_dims(lead=[0])
    out.attrs.update(target_month=month_init, units=units,
                     obs_days_filled=N_OBS_DAYS)
    return out


# ------------------------------------------------------------ driver
def process_variable(variable, month_init, country, year_range):
    array = array_name(variable)
    y0, y1 = year_range
    months = [month_init] + target_months(month_init, 3)
    print(f"[{variable}] init {month_init} -> target months {months}",
          flush=True)

    parts = [build_lead0(variable, month_init, country, y0, y1)]
    print(f"  [{variable}] +0 mon{month_init:02d} (obs+fc): "
          f"dims {dict(parts[0].sizes)}", flush=True)

    for offset, month in enumerate(months[1:], start=1):
        path = build_path(variable, month, month_init, country, y0, y1)
        if not os.path.exists(path):
            raise SystemExit(f"not found: {path}")
        part = reduce_one(path, variable, month, offset)
        print(f"  [{variable}] +{offset} mon{month:02d}: "
              f"dims {dict(part.sizes)}", flush=True)
        parts.append(part)

    merged = xr.concat(parts, dim="lead", join="exact",
                       combine_attrs="override").sortby("lead")

    out = merged.rename(array)
    op = VAR_PAR[variable][1]
    out.attrs.update({
        "long_name": (f"monthly {op} of {array}, init month {month_init}, "
                      f"target months {months}; lead 0 days 1-{N_OBS_DAYS} "
                      f"from {VAR_PAR[variable][0]} obs"),
        "units": merged.attrs.get("units", "K"),
        "variable": variable,
        "month_init": month_init,
        "target_months": ",".join(str(m) for m in months),
        "lead_units": "months since init",
        "year_start": y0,
        "year_end": y1,
    })

    out_path = os.path.join(
        build_outdir(variable, month_init),
        f"{variable}_monthly_lead0-3_init{month_init:02d}_{y0}-{y1}"
        f"_{country}_res_ERA5-Land_qdm_{VAR_PAR[variable][0]}.nc",
    )
    out.to_dataset().to_netcdf(out_path)
    print(f"[{variable}] saved:\n  {out_path}\n", flush=True)
    return out_path


def main():
    for variable in variables:
        process_variable(variable, INIT_MONTH , country, year_range)


if __name__ == "__main__":
    main()

