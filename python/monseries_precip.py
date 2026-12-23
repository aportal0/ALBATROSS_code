#!/usr/bin/env python3
"""Build the monthly precipitation series and save it. Standalone.

Everything the job needs is in this file: no project module is imported.
The procedure is the one the observation branch uses -- each year's twelve
monthly MSWEP files opened together with `open_mfdataset`, regridded to the
ERA5-Land grid of the first year with cached weights, subset to the country
box, summed to a monthly total in mm/month -- with the ET0 work left out,
so the temperature files and the ET0 formulas are never touched.

Writes:  <scratch>/MSWEP/MSWEP_V316_test/Past/Monthly/regridded_ERA5-Land/
             precip_monthly_<y0>-<y1>_<COUNTRY>.nc
"""

from __future__ import annotations

import glob
import os
import socket
import sys

import xarray as xr


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COUNTRY = "Madagascar"
YEARS = (1993, 2026)
FORCE_REGRID = False        # True to rebuild the cached regridding weights
SCRATCH_ROOT = None         # override, or None to dispatch on the hostname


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
        "mswep": [f"{root}Past/Monthly/", f"{root}NRT/Monthly/"],
        "precip": f"{root}Past/Monthly/regridded_ERA5-Land/",
        "weights": (f"{root}Past/Daily/regridded_ERA5-Land/"
                    f"weights_mswep_to_era5land_{country}.nc"),
    }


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


# ----------------------------------------------------------------------
# the build
# ----------------------------------------------------------------------
def build_precip(paths, country, years, force_regrid=False, verbose=True):
    """Monthly precipitation, mm/month, on the ERA5-Land grid.

    Only the precip half of the observation branch's build: the temperature
    files are opened solely for the target grid, and no ET0 is computed.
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
    parts = []

    for year in range(y0, y1 + 1):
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

            precip_c = (regridder(precip)
                        .resample(time="1MS").sum()
                        .rename("precipitation"))
            precip_c = standardize_latlon(precip_c)
            precip_c.attrs["units"] = "mm/month"
            parts.append(precip_c.load())

        if verbose:
            print(f"  [precip] {year} done", flush=True)

    del regridder

    if not parts:
        raise SystemExit(f"no MSWEP data found for {y0}-{y1}")

    precip_ds = xr.Dataset(
        {"precipitation": xr.concat(parts, dim="time")})
    precip_ds["precipitation"].attrs["units"] = "mm/month"
    return precip_ds


def main():
    paths = resolve_paths(COUNTRY, SCRATCH_ROOT)
    y0, y1 = YEARS

    print(f"precip {COUNTRY}, {y0}-{y1}", flush=True)
    print(f"  mswep   : {paths['mswep']}", flush=True)
    print(f"  weights : {paths['weights']}"
          f"  [{'found' if os.path.exists(paths['weights']) else 'MISSING'}]",
          flush=True)

    precip = build_precip(paths, COUNTRY, YEARS, force_regrid=FORCE_REGRID)

    os.makedirs(paths["precip"], exist_ok=True)
    out = os.path.join(paths["precip"],
                       f"precip_monthly_{y0}-{y1}_{COUNTRY}.nc")
    precip["precipitation"].to_netcdf(out)

    da = precip["precipitation"]
    print(f"\nwrote {out}")
    print(f"  dims   : {dict(da.sizes)}")
    print(f"  months : {da.time.size}, "
          f"{str(da.time.values[0])[:7]} to {str(da.time.values[-1])[:7]}")
    print(f"  units  : {da.attrs.get('units')}")
    print(f"  finite : {int(da.notnull().sum())} of {da.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

