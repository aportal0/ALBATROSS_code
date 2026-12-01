#!/usr/bin/env python3
"""
Monthly mean of QDM-adjusted daily forecasts, merged over init+1 .. init+3.

Edit the parameters below, then run:  python monthly_mean.py

Each target month (init+1, init+2, init+3) is a separate file, and the three
files have different lengths along the day axis (28/29/30/31). Every file is
reduced over its OWN day axis first, so the ragged length never has to be
concatenated away. 'lead' is the offset in months from the init month and is
the dimension of the output series.

All three variables (mn2t24, mx2t24, tp) are processed in one run.
"""

import calendar
import os

import numpy as np
import xarray as xr

# ---------------------------------------------------------------- parameters
month_init = 4                     # target init month, 1..12
country    = "Madagascar"           # region tag used in the filename
year_range = [1993, 2025]           # [y0, yN] inclusive
variables  = ["mn2t24", "mx2t24", "tp"]   # all three processed in one run
# ---------------------------------------------------------------------------

INIT_TAG = f"init{month_init:02d}"      # init tag as it appears in the filenames

# Per-variable config: [calibration source, day-axis reduction].
VAR_PAR = {
    "mn2t24": ["ERA5-Land", "mean"],
    "mx2t24": ["ERA5-Land", "mean"],
    "tp":     ["MSWEP", "sum"],
}

SCRATCH = "/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51"


def target_months(month_init, n=3):
    """Init month plus 1..n, wrapped into 1..12."""
    return [(month_init + k - 1) % 12 + 1 for k in range(1, n + 1)]


def days_in_month(month, year):
    """Days in a calendar month; leap years handled via calendar."""
    return calendar.monthrange(year, month)[1]


def array_name(variable):
    """Array name inside the file, e.g. 'tp_qdm'."""
    return variable + "_qdm"


def build_root(variable, month_init):
    calibr = VAR_PAR[variable][0]
    return os.path.join(
            f"{SCRATCH}/24h/init_{month_init:02d}",
        variable,
        f"calibrated_{calibr}",
    )


def build_outdir(variable, month_init):
    outpath = os.path.join(
            f"{SCRATCH}/monthly/init_{month_init:02d}",
        variable,
    )
    os.makedirs(outpath, exist_ok=True)
    return outpath


def build_path(variable, month, month_init, country, y0, y1):
    calibr = VAR_PAR[variable][0]
    name = (f"{variable}_24h_mon{month:02d}_{INIT_TAG}_{y0}-{y1}_"
            f"{country}_res_ERA5-Land_qdm_{calibr}.nc")
    return os.path.join(build_root(variable, month_init), name)


def reduce_one(path, variable, month, month_offset):
    """Open one target-month file, reduce over its own day axis, tag with its
    month offset.

    Returns a DataArray whose dims are (lead, year, number, lat, lon) with a
    scalar 'lead' coordinate equal to month_offset.
    """
    array = array_name(variable)

    with xr.open_dataset(path) as ds:
        if "forecast_period" in ds.dims:
            ds = ds.rename({"forecast_period": "days"})

        how = VAR_PAR[variable][1]
        if how == "sum":
            out = ds[array].sum("days", skipna=True)
        elif how == "mean":
            out = ds[array].mean("days", skipna=True)
        else:
            raise ValueError(f"unknown reduction for {variable}: {how}")

        units = ds[array].attrs.get("units")
        out = out.load()

    out = out.expand_dims(lead=[month_offset])
    out.attrs["target_month"] = month
    out.attrs["units"] = units
    return out


def process_variable(variable, month_init, country, year_range):
    """Build the merged monthly file for one variable. Returns its path."""
    array = array_name(variable)
    y0, y1 = year_range
    months = target_months(month_init, 3)
    print(f"[{variable}] init month {month_init} -> target months {months}",
          flush=True)

    parts = []
    for offset, month in enumerate(months, start=1):
        path = build_path(variable, month, month_init, country, y0, y1)
        if not os.path.exists(path):
            raise SystemExit(f"not found: {path}")
        part = reduce_one(path, variable, month, offset)
        ys = part["init_year"].values
        inside = (ys >= y0) & (ys <= y1)
        print(f"  [{variable}] +{offset} mon{month:02d}: "
              f"dims {dict(part.sizes)}, lead={offset}", flush=True)
        if not inside.all():
            print(f"     outside [{y0}, {y1}]: {ys[~inside]}", flush=True)
        parts.append(part)

    merged = xr.concat(parts, dim="lead", combine_attrs="override")
    merged = merged.sortby("lead")

    out = merged.rename(array)
    out.name = array
    stat_operation = VAR_PAR[variable][1]
    out.attrs.update({
        "long_name": (f"monthly {stat_operation} of {array}, init month "
                      f"{month_init}, target months {months}"),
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
        f"{variable}_monthly_lead1-3_init{month_init:02d}_{y0}-{y1}"
        f"_{country}_res_ERA5-Land_qdm_{VAR_PAR[variable][0]}.nc",
    )
    out.to_dataset().to_netcdf(out_path)
    print(f"[{variable}] monthly file saved as:\n  {out_path}\n", flush=True)
    return out_path


def main():
    for variable in variables:
        process_variable(variable, month_init, country, year_range)


if __name__ == "__main__":
    main()

