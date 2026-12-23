#!/usr/bin/env python3
"""MSWEP daily -> monthly precip, regridded. Two stages in one file.

STAGE 1  daily -> monthly, from the DAILY MSWEP files
    Daily files are named <year><doy>.nc, e.g. 2000001.nc ... 2000365.nc
    (day of year, no zero padding on the year). A month is summed only when
    every day of it is present. Past/Daily is used while it covers the
    month; the first month it cannot cover switches the run to NRT/Daily,
    and it stays there. Written to Past/Monthly or NRT/Monthly.

STAGE 2  monthly -> monthly, regridded to ERA5-Land
    The monthly files from stage 1, regridded with cached conservative
    weights, subset to the country box, in mm/month. ONE FILE PER YEAR,
    holding that year's twelve months:

        Past/Monthly/regridded_ERA5-Land/
            precip_monthly_{YYYY}_{COUNTRY}_res_ERA5-Land.nc

    A year already on disk is skipped.

Both steps always run, in this order, and neither recomputes what is
already on disk: a monthly sum is kept as it is, and a regridded year is
only written when it is not there yet. Delete a file by hand to have it
rebuilt.
"""

from __future__ import annotations

import calendar
import glob
import os
import socket
import sys
from datetime import date

import numpy as np
import xarray as xr


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COUNTRY = "Madagascar"
YEARS = (2026, 2026)
FORCE_REGRID = False        # True to rebuild the cached regridding weights
SCRATCH_ROOT = None         # override, or None to dispatch on the hostname

# The daily files live here. NRT takes over from the month Past cannot
# cover, and from there on.
PAST_DAILY = "Past/Daily"
NRT_DAILY = "NRT/Daily"
PAST_MONTHLY = "Past/Monthly"
NRT_MONTHLY = "NRT/Monthly"


# ----------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------
def get_scratch_path():
    """The scratch root, from the machine hostname."""
    hostname = socket.gethostname()
    if hostname == "ophfe1":
        return "/home/PERSONALE/alice.portal2/scratch/"
    if "ac6" in hostname:
        return "/ec/res4/scratch/ecme4047/"
    return None


def resolve_paths(country, scratch_root=None):
    """Every input and output location this script needs."""
    d = scratch_root if scratch_root is not None else get_scratch_path()
    if d is None:
        raise RuntimeError(
            "get_scratch_path() returned None: this hostname is not "
            "recognised. Set SCRATCH_ROOT explicitly or run on the cluster."
        )
    root = f"{d}MSWEP/MSWEP_V316_test/"
    return {
        "t2m": f"{d}ERA5-Land/t2m/monthly/",
        "root": root,
        "past_daily": f"{root}{PAST_DAILY}/",
        "nrt_daily": f"{root}{NRT_DAILY}/",
        "past_monthly": f"{root}{PAST_MONTHLY}/",
        "nrt_monthly": f"{root}{NRT_MONTHLY}/",
        "mswep": [f"{root}{PAST_MONTHLY}/", f"{root}{NRT_MONTHLY}/"],
        "precip": f"{root}Past/Monthly/regridded_ERA5-Land/",
        "weights": (f"{root}Past/Daily/regridded_ERA5-Land/"
                    f"weights_mswep_to_era5land_{country}.nc"),
    }


# ----------------------------------------------------------------------
# STAGE 1  daily -> monthly
# ----------------------------------------------------------------------
def doy(d):
    """Day of year, 1-based."""
    return (d - date(d.year, 1, 1)).days + 1


def month_days(year, month):
    """(first day, last day) of a month."""
    first = date(year, month, 1)
    return first, date(year, month, calendar.monthrange(year, month)[1])


def daily_files(directory, year, month):
    """Daily files covering one month, in chronological order.

    Files are <year><doy>.nc; the day of year is NOT zero padded, so match
    the numeric DOY and range-check it rather than globbing widths.
    """
    first, last = month_days(year, month)
    lo, hi = doy(first), doy(last)

    found = {}
    for path in glob.glob(os.path.join(directory, f"{year}*.nc")):
        stem = os.path.basename(path)[len(str(year)):-3]    # strip year, .nc
        if not stem.isdigit():
            continue
        n = int(stem)
        if lo <= n <= hi:
            found[n] = path
    return [found[n] for n in sorted(found)]


def month_is_complete(files, year, month):
    """True only if every day of the month is present."""
    first, last = month_days(year, month)
    return len(files) == doy(last) - doy(first) + 1


def run_monsum(files, outfile, year, month):
    """Sum the daily files over the month, then write one monthly file.

    Equivalent to: cdo -O monsum -mergetime <files...> <outfile>
    """
    with xr.open_mfdataset(files, combine="by_coords") as ds:
        summed = ds.sum(dim="time", keep_attrs=True)
        summed = summed.assign_coords(
            time=[np.datetime64(f"{year:04d}-{month:02d}-01")])
        summed.load()
        summed.to_netcdf(outfile)
    print(f"    summed {len(files)} daily files -> {os.path.basename(outfile)}",
          flush=True)


def stage1_daily_to_monthly(paths, years, verbose=True):
    """Sum the daily MSWEP files into monthly files.

    Past/Daily is used until a month it cannot cover; from that month on the
    run stays on NRT/Daily.

    A monthly sum is NEVER recomputed: when the target file exists it is
    left exactly as it is, whatever the daily files now say. Delete one by
    hand to have it rebuilt.

    Returns the set of months written by this run, as {(year, month)}.
    """
    y0, y1 = years
    os.makedirs(paths["past_monthly"], exist_ok=True)
    os.makedirs(paths["nrt_monthly"], exist_ok=True)

    nrt_only = False
    written = set()

    for year in range(y0, y1 + 1):
        for month in range(1, 13):
            source = paths["nrt_daily"] if nrt_only else paths["past_daily"]
            files = daily_files(source, year, month)

            if not nrt_only and not month_is_complete(files, year, month):
                print(f"  {year}-{month:02d}: Past/Daily incomplete "
                      f"({len(files)} files) -> NRT from here on", flush=True)
                nrt_only = True
                source = paths["nrt_daily"]
                files = daily_files(source, year, month)

            if not files:
                print(f"  {year}-{month:02d}: no daily files in {source}; "
                      f"skipped", flush=True)
                continue

            outdir = paths["nrt_monthly"] if source == paths["nrt_daily"] \
                else paths["past_monthly"]
            outfile = os.path.join(outdir, f"{year}{month:02d}.nc")

            if os.path.exists(outfile):
                print(f"  {year}-{month:02d}: {os.path.basename(outfile)} "
                      f"already on disk, kept", flush=True)
                continue

            if not month_is_complete(files, year, month):
                first, last = month_days(year, month)
                print(f"  {year}-{month:02d}: NOT summed, "
                      f"{len(files)}/{doy(last) - doy(first) + 1} days present",
                      flush=True)
                continue

            run_monsum(files, outfile, year, month)
            written.add((year, month))

    return written


# ----------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------
def boxes_african_countries(name_country):
    """Lon/lat bounding box for a supported country."""
    boxes = {
        "ghana":      {"lon_min": -4, "lon_max": 2,  "lat_min": 4,   "lat_max": 12},
        "madagascar": {"lon_min": 42, "lon_max": 51, "lat_min": -27, "lat_max": -11},
    }
    return boxes[name_country.lower()]


def subset_box(da, box):
    """Subset to a geographic box, whichever coord naming the file uses."""
    lon_name = ("longitude" if "longitude" in da.dims
                or "longitude" in da.coords else "lon")
    lat_name = ("latitude" if "latitude" in da.dims
                or "latitude" in da.coords else "lat")
    da = da.sortby(lon_name)
    return da.sel({lat_name: slice(box["lat_max"], box["lat_min"]),
                   lon_name: slice(box["lon_min"], box["lon_max"])})


def standardize_latlon(da):
    """Rename latitude/longitude to lat/lon."""
    rename = {}
    if "latitude" in da.dims or "latitude" in da.coords:
        rename["latitude"] = "lat"
    if "longitude" in da.dims or "longitude" in da.coords:
        rename["longitude"] = "lon"
    return da.rename(rename) if rename else da


def standardize_dims(ds):
    """Rename valid_time/latitude/longitude to time/lat/lon."""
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


# ----------------------------------------------------------------------
# regridding
# ----------------------------------------------------------------------
def get_regridder(src, target, weights_path=None, force=False):
    """Conservative regridder, with the weights cached on disk.

    Rebuilds rather than silently reusing, when the source grid changes.
    """
    try:
        import xesmf as xe
    except ImportError as exc:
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


def year_file(paths, year):
    """Path of one regridded year file, holding its twelve months."""
    return os.path.join(
        paths["precip"],
        f"precip_monthly_{year}_{COUNTRY}.nc")


# ----------------------------------------------------------------------
# the build
# ----------------------------------------------------------------------
def build_precip(paths, country, years, force_regrid=False, verbose=True):
    """Monthly precipitation, mm/month, on the ERA5-Land grid.

    Only the precip half of the observation branch's build: the temperature
    files are opened solely for the target grid, and no ET0 is computed.

    Each month is saved to its own file rather than concatenated, so one
    month can be refreshed on its own. Returns the number of files written;
    months already present are counted as kept, not written.
    """
    box = boxes_african_countries(country)
    y0, y1 = years

    # Target grid: the ERA5-Land grid of the first year. This one file is
    # opened for its coordinates only; no data is taken from it.
    with xr.open_dataset(f"{paths['t2m']}t2m_maximum_monthly_{y0}.nc",
                         chunks={"valid_time": 12}) as ds_t:
        target = standardize_dims(
            subset_box(ds_t.rename({"valid_time": "time"}), box))["t2m"]
    target = target.load()

    regridder = None
    regridder_shape = None
    n_written = 0

    for year in range(y0, y1 + 1):
        # the monthly files stage 1 wrote, Past first then NRT
        precip_paths = sorted([
            f for i in range(2)
            for f in glob.glob(f"{paths['mswep'][i]}{year}*.nc")
        ])
        if not precip_paths:
            print(f"  [MISSING] no MSWEP files for {year} under "
                  f"{paths['mswep']}; year skipped", flush=True)
            continue
        print(f"  [found  ] {year}: {len(precip_paths)} monthly MSWEP files",
              flush=True)

        with xr.open_mfdataset(precip_paths, combine="by_coords",
                               chunks={"time": len(precip_paths)}) as ds_p:
            precip = ds_p["precipitation"]

            src_shape = grid_shape(precip)
            if regridder is None or src_shape != regridder_shape:
                regridder = get_regridder(precip, target,
                                          paths.get("weights"), force_regrid)
                regridder_shape = src_shape

            monthly = (regridder(precip)
                       .resample(time="1MS").sum()
                       .rename("precipitation"))
            monthly = standardize_latlon(monthly)
            monthly.attrs["units"] = "mm/month"

            # ONE file for the whole year: its twelve months together
            out = year_file(paths, year)
            if os.path.exists(out):
                print(f"    {year}: {os.path.basename(out)} already on "
                      f"disk, kept", flush=True)
            else:
                os.makedirs(paths["precip"], exist_ok=True)
                monthly.to_dataset().to_netcdf(out)
                n_written += 1
                print(f"    {year}: wrote {os.path.basename(out)} "
                      f"({monthly.time.size} months)", flush=True)

        if verbose:
            print(f"  [precip] {year} done", flush=True)

    del regridder
    return n_written


def main():
    paths = resolve_paths(COUNTRY, SCRATCH_ROOT)
    y0, y1 = YEARS

    print(f"precip {COUNTRY}, {y0}-{y1}", flush=True)
    print(f"  past daily   : {paths['past_daily']}", flush=True)
    print(f"  nrt daily    : {paths['nrt_daily']}", flush=True)
    print(f"  weights      : {paths['weights']}"
          f"  [{'found' if os.path.exists(paths['weights']) else 'MISSING'}]",
          flush=True)

    print("\n=== stage 1: daily -> monthly ===", flush=True)
    wrote = stage1_daily_to_monthly(paths, YEARS)
    print(f"stage 1: {len(wrote)} monthly file(s) written", flush=True)

    print("\n=== stage 2: monthly -> regridded monthly ===", flush=True)
    n = build_precip(paths, COUNTRY, YEARS, force_regrid=FORCE_REGRID)

    files = sorted(glob.glob(os.path.join(
        paths["precip"], f"precip_monthly_*_{COUNTRY}_res_ERA5-Land.nc")))
    print(f"\n{n} year file(s) written this run")
    print(f"{len(files)} on disk in {paths['precip']}")
    if files:
        print(f"  first: {os.path.basename(files[0])}")
        print(f"  last : {os.path.basename(files[-1])}")
        missing = [y for y in range(y0, y1 + 1)
                   if not os.path.exists(year_file(paths, y))]
        print(f"  years still missing: {len(missing)}"
              + (f" ({', '.join(str(y) for y in missing[:6])}"
                 f"{' ...' if len(missing) > 6 else ''})" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

