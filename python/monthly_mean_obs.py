#!/usr/bin/env python3
"""
Monthly aggregation for two products, kept separate throughout.

1) Precipitation -- MSWEP daily files, monthly SUM
   daily in : <BASE>/{Past,NRT}/Daily/<year><doy>.nc   (doy NOT zero padded)
   monthly  : <BASE>/Past/Monthly/<year><month>.nc    if at most one day is NRT
              <BASE>/NRT/Monthly/<year><month>.nc     if more than one day is NRT

   The daily archive changes character partway through: early months are
   Past-only, later ones are NRT-only, and there is a transition month whose
   days straddle the two. Past/Daily is preferred while it covers the month;
   the first month it can't, the days are taken from Past where available and
   NRT for the rest, and from then on NRT is the primary source.

2) Temperature -- ERA5-Land t2m daily min/max, monthly MEAN
   daily in : /ec/res4/scratch/ecme4047/ERA5-Land/t2m/daily/<year>/t2m_daily_<stat>_<year><month>.nc
   monthly  : /ec/res4/scratch/ecme4047/ERA5-Land/t2m/monthly/t2m_<stat>_monthly_<year>.nc
              ONE file per stat per year, holding every available month.

A month is aggregated only when it is complete, for both products:
  - precipitation: every day of the month is present across Past and NRT
  - temperature:   the number of time steps equals the number of days in that
                   month, so a file with a short or extended time axis is
                   rejected before any mean is taken

Incomplete months are skipped and reported, never averaged or summed over a
partial period.

Nothing here overwrites an existing file.
"""

import numpy as np
import xarray as xr
import glob
import os
import sys
from datetime import date
import calendar

# ---------------------------------------------------------------- settings ---

# precipitation (MSWEP)
MSWEP_BASE = "/ec/res4/scratch/ecme4047/MSWEP/MSWEP_V316_test"
MSWEP_PAST_DAILY = os.path.join(MSWEP_BASE, "Past", "Daily")
MSWEP_NRT_DAILY = os.path.join(MSWEP_BASE, "NRT", "Daily")
MSWEP_PAST_MONTHLY = os.path.join(MSWEP_BASE, "Past", "Monthly")
MSWEP_NRT_MONTHLY = os.path.join(MSWEP_BASE, "NRT", "Monthly")
MSWEP_VAR = "precipitation"

# more than this many NRT days in a month -> NRT/Monthly, else Past/Monthly
NRT_DAY_THRESHOLD = 1

# temperature (ERA5-Land)
ERA5_DAILY = "/ec/res4/scratch/ecme4047/ERA5-Land/t2m/daily"
ERA5_MONTHLY = "/ec/res4/scratch/ecme4047/ERA5-Land/t2m/monthly"
TEMP_STATS = ["minimum", "maximum"]

YEAR_START = 2026
YEAR_END = 2026


# ------------------------------------------------------------------ shared ---

def month_days(year, month):
    """Number of days in the month, i.e. the required number of time steps."""
    return calendar.monthrange(year, month)[1]


def doy(d):
    """Day of year, 1-based."""
    return (d - date(d.year, 1, 1)).days + 1


def first_of_month(year, month):
    return np.datetime64(f"{year:04d}-{month:02d}-01")


# ----------------------------------------------------------- precipitation ---

def precip_daily_files(directory, year, month):
    """MSWEP daily files covering one month, in chronological order.

    Files are <year><doy>.nc with the day of year NOT zero padded, so match
    the numeric DOY and range-check it rather than globbing a fixed width.

    Returns {doy: path} so a caller can merge two directories by day.
    """
    first = date(year, month, 1)
    last = date(year, month, month_days(year, month))
    lo, hi = doy(first), doy(last)

    found = {}
    for path in glob.glob(os.path.join(directory, f"{year}*.nc")):
        stem = os.path.basename(path)[len(str(year)):-3]   # strip year and .nc
        if not stem.isdigit():
            continue
        n = int(stem)
        if lo <= n <= hi:
            found[n] = path

    return found


def collect_precip_days(year, month, force_nrt):
    """Pick a source for every day of the month.

    Returns (by_source, chosen) where by_source is
    {"Past": {doy: path}, "NRT": {doy: path}} and chosen is the ordered list of
    paths to aggregate. Past/Daily is preferred per day; NRT fills the gaps.
    When force_nrt is set, NRT is preferred per day instead, so a month past
    the transition keeps NRT provenance even where Past still has a copy.
    """
    past = precip_daily_files(MSWEP_PAST_DAILY, year, month)
    nrt = precip_daily_files(MSWEP_NRT_DAILY, year, month)

    primary, fallback = (nrt, past) if force_nrt else (past, nrt)

    chosen = []
    by_source = {"Past": {}, "NRT": {}}
    n = month_days(year, month)
    for d in range(doy(date(year, month, 1)), doy(date(year, month, n)) + 1):
        if d in primary:
            path, src = primary[d], ("NRT" if force_nrt else "Past")
        elif d in fallback:
            path, src = fallback[d], ("Past" if force_nrt else "NRT")
        else:
            continue
        chosen.append(path)
        by_source[src][d] = path

    return by_source, chosen


def precip_complete(by_source, year, month):
    return (len(by_source["Past"]) + len(by_source["NRT"])) == month_days(year, month)


def run_precip_monsum(files, outfile, year, month):
    """Monthly SUM of the MSWEP daily fields -> one monthly file."""
    with xr.open_mfdataset(files, combine="by_coords") as ds:
        if MSWEP_VAR not in ds:
            raise KeyError(
                f"'{MSWEP_VAR}' not in daily files (available: {list(ds.data_vars)})"
            )
        out = xr.Dataset(attrs=ds.attrs)
        out[MSWEP_VAR] = ds[MSWEP_VAR].sum(dim="time", keep_attrs=True)
        out = out.assign_coords(time=[first_of_month(year, month)])
        out.load()
        out.to_netcdf(outfile)
    print(f"  precipitation sum of {len(files)} daily files -> {outfile}")


def process_precip():
    os.makedirs(MSWEP_PAST_MONTHLY, exist_ok=True)
    os.makedirs(MSWEP_NRT_MONTHLY, exist_ok=True)

    nrt_only = False   # flips on the first month Past/Daily can't cover

    for year in range(YEAR_START, YEAR_END + 1):
        for month in range(1, 13):
            label = f"precipitation {year}-{month:02d}"
            print(f"Processing {label}")

            by_source, files = collect_precip_days(year, month, force_nrt=nrt_only)

            # Past/Daily no longer covers the month on its own -> the archive
            # has moved into NRT, and every later month stays there.
            if not nrt_only and len(by_source["Past"]) < month_days(year, month):
                print(f"  Past/Daily incomplete for {year}-{month:02d}"
                      f" ({len(by_source['Past'])}/{month_days(year, month)} days)"
                      f" -> NRT from here on")
                nrt_only = True
                by_source, files = collect_precip_days(year, month, force_nrt=True)

            if not files:
                print(f"  WARNING: no files for {year}-{month:02d}, skipping")
                continue

            n_nrt = len(by_source["NRT"])

            # Routing: more than NRT_DAY_THRESHOLD days from NRT -> NRT/Monthly.
            if n_nrt > NRT_DAY_THRESHOLD:
                outdir = MSWEP_NRT_MONTHLY
            else:
                outdir = MSWEP_PAST_MONTHLY
            outfile = os.path.join(outdir, f"{year}{month:02d}.nc")

            detail = f"{len(by_source['Past'])} Past + {n_nrt} NRT day(s)"
            if os.path.exists(outfile):
                print(f"  exists, skipping: {outfile}  [{detail}]")
                continue

            if not precip_complete(by_source, year, month):
                print(f"  WARNING: monthly sum not computed, missing daily files\n"
                      f"           ({len(files)}/{month_days(year, month)} files"
                      f" for month {month})")
                continue

            try:
                run_precip_monsum(files, outfile, year, month)
                print(f"  source: {detail} -> {os.path.dirname(outfile)}")
            except (KeyError, ValueError, OSError) as e:
                print(f"  ERROR: {label}: {e}", file=sys.stderr)


# ------------------------------------------------------------ temperature ---

def temp_daily_file(stat, year, month):
    """Path of the ERA5-Land daily min/max file for a stat/month, or None."""
    path = os.path.join(ERA5_DAILY, str(year),
                        f"t2m_daily_{stat}_{year}{month:02d}.nc")
    return path if os.path.isfile(path) else None


def find_time_axis(ds):
    """Name of the CF time dimension, whatever the producer called it.

    cfgrib writes 'valid_time'; other tools write 'time'. Match on CF
    attributes rather than the literal name.
    """
    for c in ds.coords:
        if c not in ds.dims:
            continue
        a = ds[c].attrs
        if (a.get("standard_name") == "time"
                or a.get("long_name") == "time"
                or "since" in a.get("units", "")):
            return c
    return None


def temp_month_is_complete(ds, year, month):
    """True only if the file covers every day of the requested month exactly.

    Checks the CF time coordinate's calendar dates rather than counting steps,
    so a month is accepted only when it holds one step per day AND those days
    are the days of that month -- a file shifted into the neighbouring month,
    or one with duplicate timestamps, is rejected even if its length matches.
    Returns (ok, n_steps, expected, reason).
    """
    expected = month_days(year, month)
    tname = find_time_axis(ds)
    if tname is None:
        return False, 0, expected, "no CF time coordinate found"

    times = ds[tname]
    n = times.size
    if n != expected:
        return False, n, expected, f"{n} step(s), expected {expected}"

    # Decode to calendar dates. If the coordinate is already datetime64 this
    # is a no-op; if it is numeric-with-units, decode_cf has usually done it
    # already via xr.open_dataset, which is the normal path here.
    try:
        days = np.asarray(times.values, dtype="datetime64[D]")
    except (TypeError, ValueError):
        return False, n, expected, "time coordinate is not decodable to dates"

    want = np.array(
        [np.datetime64(f"{year:04d}-{month:02d}-{d:02d}") for d in range(1, expected + 1)],
        dtype="datetime64[D]",
    )
    got = np.sort(np.unique(days[~np.isnat(days)]))

    if got.size != want.size or not np.array_equal(got, want):
        return False, n, expected, (
            f"dates {got[0] if got.size else 'none'}..{got[-1] if got.size else 'none'}"
            f" do not match {want[0]}..{want[-1]}"
        )

    return True, n, expected, "ok"


def temp_month_means(path, year, month):
    """Monthly MEAN of the daily min/max values in one daily file.

    Returns (DataArray with a one-step time axis, number of steps).
    Raises ValueError if the file does not hold a full month of daily values.
    """
    with xr.open_dataset(path) as ds:
        ok, n, expected, why = temp_month_is_complete(ds, year, month)
        if not ok:
            raise ValueError(
                f"incomplete month in {os.path.basename(path)}: {why}"
            )

        tname = find_time_axis(ds)
        varname = "t2m" if "t2m" in ds.data_vars else next(iter(ds.data_vars))
        da = ds[varname].mean(dim=tname, keep_attrs=True)

        # Drop stray scalar coords ('number' is present in your files) and
        # stamp a plain 'time' axis at the first of the month.
        da = da.drop_vars([c for c in da.coords if c not in da.dims],
                          errors="ignore")
        da = da.assign_coords(time=[first_of_month(year, month)])
        return da.load(), n


def process_temperature_year(stat, year):
    """Aggregate every complete month of one year into a single file.

    The year file is written whenever at least one month is complete; months
    that fail the completeness check are excluded and named in the report.
    Returns the path written, or None only when no month of the year passed.
    """
    months = []          # (month, DataArray of the monthly mean)
    excluded = []        # (month, reason)

    for month in range(1, 13):
        path = temp_daily_file(stat, year, month)
        if path is None:
            excluded.append((month, "no daily file"))
            continue
        try:
            da, steps = temp_month_means(path, year, month)
        except (ValueError, KeyError, OSError) as e:
            excluded.append((month, str(e)))
            continue
        months.append((month, da))
        print(f"  {stat} {year}-{month:02d}: mean of {steps} daily steps")

    if not months:
        print(f"  no complete month for {stat} {year}; file not written")
        return None

    year_da = xr.concat([da for _, da in months], dim="valid_time").sortby("valid_time")

    outfile = os.path.join(ERA5_MONTHLY, f"t2m_{stat}_monthly_{year}.nc")
    year_da.to_dataset(name=year_da.name or stat).to_netcdf(outfile)

    print(f"  wrote {outfile}: {len(months)} month(s) "
          f"{[m for m, _ in months]}")
    for m, why in excluded:
        print(f"    excluded {year}-{m:02d}: {why}")
    return outfile


def process_temperature():
    os.makedirs(ERA5_MONTHLY, exist_ok=True)

    for year in range(YEAR_START, YEAR_END + 1):
        for stat in TEMP_STATS:
            print(f"Processing t2m {stat} {year}")
            process_temperature_year(stat, year)


# -------------------------------------------------------------------- main ---

def main():
    process_precip()
    process_temperature()


if __name__ == "__main__":
    main()

