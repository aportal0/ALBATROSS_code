#!/usr/bin/env python3
"""ERA5-Land t2m min/max -> monthly means, one file per year.

The CDO version ran `cdo -O monmean -mergetime <files>` over every file it
found. Same job here, with the completeness check you asked for.

The files are named per MONTH, not per day -- `t2m_daily_minimum_202604`
holds all thirty days of April 2026 in one `valid_time` axis -- so a month
is counted by the DATES inside the file, never by how many files match.
That is what the first version got wrong: it counted twelve filenames
against 31 days and rejected every month.

Each month is then averaged on its own file, so a mean never spans a month
boundary, and a month enters the output only when every day of it is there.

Dims stay as ERA5-Land writes them: (valid_time, latitude, longitude).
"""

import calendar
import glob
import os
from collections import defaultdict

import numpy as np
import xarray as xr

INDIR = "/ec/res4/scratch/ecme4047/ERA5-Land/t2m/daily"
OUTDIR = "/ec/res4/scratch/ecme4047/ERA5-Land/t2m/monthly"
STATS = ("minimum", "maximum")
YEARS = range(2026, 2026+1)      # `seq 2026 2026`

TIME = "valid_time"            # ERA5-Land's time coordinate

TO_DEGC = True                 # the files carry kelvin; set False to keep K


def days_in_month(year, month):
    return calendar.monthrange(year, month)[1]


def month_files(indir, year, stats):
    """The year's files for one stat, sorted, as the shell matched them."""
    return sorted(glob.glob(os.path.join(indir, str(year), f"*{stats}*.nc")))


def read_dates(path):
    """The distinct dates a file holds, as (year, month, day) tuples."""
    with xr.open_dataset(path) as ds:
        tname = TIME if TIME in ds.variables else "time"
        times = np.atleast_1d(ds[tname].values)
    days = set()
    for t in times:
        d = np.datetime64(t, "D").astype("datetime64[D]").astype(object)
        days.add((d.year, d.month, d.day))
    return days


def scan_months(files, year):
    """Sort the files by month and count the days each month really has.

    A file may hold one month or several, so the dates decide the grouping
    and the count alike. Returns
        complete : {month: [files]}   every day of the month present
        rejected : {month: (got, want)}   the rest, and why
    """
    days = defaultdict(set)
    month_files = defaultdict(set)
    for f in files:
        found = read_dates(f)
        for (yy, mm, dd) in found:
            days[mm].add((yy, mm, dd))
            month_files[mm].add(f)

    complete, rejected = {}, {}
    for month in sorted(month_files):
        want = days_in_month(year, month)
        got = len(days[month])
        if got == want:
            complete[month] = sorted(month_files[month])
        else:
            rejected[month] = (got, want)
    return complete, rejected


def monthly_mean(files, stats, year, month):
    """Mean over one month, from that month's own files."""
    with xr.open_mfdataset(files, combine="by_coords") as ds:
        var = "t2m" if "t2m" in ds.data_vars else next(iter(ds.data_vars))
        da = ds[var].mean(dim=TIME, keep_attrs=True)

    if TO_DEGC:
        vals = np.asarray(da.values, dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size and float(finite[0]) > 100.0:      # kelvin -> degC
            da = da - 273.15
        da.attrs["units"] = "degC"

    da = da.expand_dims({TIME: [np.datetime64(f"{year}-{month:02d}-01")]})
    da.attrs["long_name"] = f"ERA5-Land t2m {stats}, monthly mean"
    da.attrs["month_days_used"] = days_in_month(year, month)
    return da


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    for stats in STATS:
        for year in YEARS:
            print(f"Processing {stats} {year}", flush=True)
            files = month_files(INDIR, year, stats)
            if not files:
                print(f"  no files for {year} matching *{stats}*.nc",
                      flush=True)
                continue
            print(f"  matched {len(files)} file(s), e.g. "
                  f"{os.path.basename(files[0])}", flush=True)

            complete, rejected = scan_months(files, year)
            for month, (got, want) in sorted(rejected.items()):
                print(f"  {year}-{month:02d}: NOT included, "
                      f"{got}/{want} days present", flush=True)
            if not complete:
                print("  no complete month; file not written", flush=True)
                continue

            parts = [monthly_mean(complete[m], stats, year, m)
                     for m in sorted(complete)]
            out = xr.concat(parts, dim=TIME)

            outfile = os.path.join(OUTDIR, f"t2m_{stats}_monthly_{year}.nc")
            out.to_dataset(name=out.name or "t2m").to_netcdf(outfile)
            days = [days_in_month(year, m) for m in sorted(complete)]
            print(f"  wrote {outfile}: {out.sizes[TIME]} months, "
                  f"days used {days}", flush=True)


if __name__ == "__main__":
    main()

