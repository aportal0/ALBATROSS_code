#!/usr/bin/env python3
"""
SPEI for ONE init year and init month, for every lead window, from the fit
parameters already saved. No refit.

The new year is PURE FORECAST INPUT: its monthly files are named for the
single year (`INIT_YEAR`), with no span and no hindcast family shift. Only the
hindcast fit parameters carry a span, and only in their file names. The shift (and the
{y0+1}-{y1+1} family) belongs to the hindcast, whose balance stacks 33 init
years and must keep the season aligned across them. A single new year has no
such stack, so each lead is read from wherever its month lives:

    init 06/2026, leads (0, 1, 2)   -> Jun, Jul, Aug 2026   all forecast
    init 06/2026, leads (1, 2, 3)   -> Jul, Aug, Sep 2026   all forecast
    init 06/2026, leads (-1, 0, 1)  -> May 2026 obs, Jun-Jul 2026 forecast
    init 01/2026, leads (-1, 0, 1)  -> Dec 2025 obs, Jan-Feb 2026 forecast
    init 12/2026, leads (0, 1, 2)   -> Dec 2026, Jan-Feb 2027, all read from
                                       the init-12/2026 forecast file

The parameters are NOT refitted. Each window reads the fitparams file named
for ITS OWN family in PATH_PARAMS, so a window that crosses the year boundary
uses the shifted fit and one that does not uses the plain fit.

Every input path is printed with found / MISSING before it is opened.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import xarray as xr
from scipy.stats import norm

import functions_spei as fSPEI


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COUNTRY = "Madagascar"
METHOD = "Mod-Hargreaves"
BOX_NAME = "Tamatave"

# A single year, not a span. The new-year forecast files are named for
# this one year, and the module renders a one-year pair as "2026" rather
# than "2026-2026".
INIT_YEAR = int(os.environ.get("INIT_YEAR", 2026))
INIT_MONTH = int(os.environ.get("INIT_MONTH", 12))

# Every window to compute. The hindcast fit family of each is decided by
#     init_month - 1 + min(leads) < 0   ->  the shifted (+1) fit years
WINDOWS = [(-2, -1, 0), (-1, 0, 1), (0, 1, 2), (1, 2, 3)]

# "map", "box", or "both"
DOMAIN = "both"

# The span the HINDCAST parameters were fitted over. Used only to say which
# family a window needs, and to report it; never used to build a path for
# the new year.
FIT_YEARS = (1993, 2025)

# ---- the saved fit parameters, one path per window --------------------
# Keyed by the window, because each window's fit may come from a different
# family. `{fit}` is filled with the family that window needs, so the two
# entries below are templates rather than fixed names.
PARAMS_DIR = ("/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51/monthly/"
        f"init_{INIT_MONTH:02d}/SPEI/")
PARAMS_TPL_MAP = "fitparams_{method}_lead{leads}_init{mm:02d}_{fit}_{country}.nc"
PARAMS_TPL_BOX = ("fitparams_{method}_lead{leads}_init{mm:02d}_{fit}_"
                  "{country}_{box}.nc")
# Set to a dict when you want to name a file by hand instead:
#   PATH_PARAMS = {(-1, 0, 1): {"map": "...", "box": "..."}, ...}
PATH_PARAMS_OVERRIDE = {}

PATH_NEW_FCST_ROOT = "/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51/monthly/"
OUT_DIR = ("/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51/monthly/"
        f"init_{INIT_MONTH:02d}/SPEI/")

BOX_SPEC = {"name": BOX_NAME, "lat": (-18.5, -17.5), "lon": (49.0, 50.0)}


# ----------------------------------------------------------------------
# calendar
# ----------------------------------------------------------------------
def lead_year_month(lead):
    """(year, month) a lead's target month falls in, for this init."""
    off = INIT_MONTH - 1 + int(lead)
    return INIT_YEAR + off // 12, off % 12 + 1


def window_needs_obs(leads):
    """True when any lead is negative, i.e. the window needs observations."""
    return any(int(l) < 0 for l in leads)


def year_pair(year=INIT_YEAR):
    """A single year as the (y0, y1) pair the module's helpers expect.

    The module takes a span in `years`, while a new-year run is one year.
    This keeps the single value at the top of this script and builds the
    pair only where a module signature needs one -- the file name still
    renders as ONE year, because `forecast_monthly_file` collapses a
    one-year pair.
    """
    y = int(year)
    return (y, y)


def year_span(year=INIT_YEAR):
    """The span string used in a file name: '2026', not '2026-2026'."""
    y = int(year)
    return str(y)


# ----------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------
def leads_tag(leads):
    return "".join(str(int(l)) for l in leads)


def fit_span(leads):
    """The fit years a window's parameters come from, per the hindcast rule."""
    return fSPEI._shift_years(FIT_YEARS,
                              fSPEI._crosses_year(INIT_MONTH, sorted(leads)))


def params_path(leads, domain):
    """The saved fitparams file for one window and one domain."""
    leads = tuple(sorted(int(l) for l in leads))
    if leads in PATH_PARAMS_OVERRIDE:
        return PATH_PARAMS_OVERRIDE[leads][domain]
    y0, y1 = fit_span(leads)
    tpl = PARAMS_TPL_MAP if domain == "map" else PARAMS_TPL_BOX
    name = tpl.format(method=METHOD, leads=leads_tag(leads), mm=INIT_MONTH,
                      fit=f"{y0}-{y1}", country=COUNTRY, box=BOX_NAME)
    return os.path.join(PARAMS_DIR, name)


def new_forecast_file(kind, year=None):
    """Path to one new-year monthly forecast file.

    Single year, no span: `{var}_monthly_lead0-3_init06_2026_<country>_
    res_ERA5-Land_qdm_<calib>.nc`.
    """
    year = INIT_YEAR if year is None else year
    var, calib = fSPEI.FORECAST_VARS[kind]
    name = (f"{var}_monthly_lead0-3_init{INIT_MONTH:02d}_{year_span(year)}_"
            f"{COUNTRY}_res_ERA5-Land_qdm_{calib}.nc")
    return os.path.join(PATH_NEW_FCST_ROOT, f"init_{INIT_MONTH:02d}",
                        var, name)


def report(path, what):
    """Print a path with found / MISSING. Returns True when it exists."""
    ok = os.path.exists(path)
    print(f"  [{'found  ' if ok else 'MISSING'}] {what}\n            {path}",
          flush=True)
    return ok


def report_month(path, what, year, month):
    """Say whether an obs file really holds data for one month."""
    if not os.path.exists(path):
        return False
    with xr.open_dataset(path) as ds:
        tname = "time" if "time" in ds.variables else "valid_time"
        t = ds[tname].values.astype("datetime64[M]")
        idx = np.flatnonzero(t == np.datetime64(f"{year}-{month:02d}"))
        name = next(v for v in ds.data_vars if tname in ds[v].dims)
        ok = idx.size > 0 and bool(
            np.isfinite(ds[name].isel({tname: idx}).values).any())
        last = str(t.max())
    print(f"  [{'data ok' if ok else 'NO DATA'}] obs {what} "
          f"{year}-{month:02d} (file ends {last}) "
          f"{os.path.basename(path)}", flush=True)
    return ok


def check_inputs(leads):
    """Print every input a window will touch, before anything is opened.

    Returns the observed months that are missing, as a list of strings;
    an empty list means the window can be computed.
    """
    no_obs = []
    print(f"\n--- window {list(leads)} ---", flush=True)
    y0, y1 = fit_span(leads)
    print(f"  fit family: {y0}-{y1}", flush=True)

    for l in sorted(leads):
        y, m = lead_year_month(l)
        print(f"  lead {l:>2} -> {y}-{m:02d}  "
              f"({'obs' if l < 0 else 'forecast'})", flush=True)

    if DOMAIN in ("map", "both"):
        report(params_path(leads, "map"), "fit parameters (map)")
    if DOMAIN in ("box", "both"):
        report(params_path(leads, "box"), "fit parameters (box)")

    # One file per variable, named for the INIT year. Its leads may run into
    # the next calendar year (init 12/2026, lead 1 = Jan 2027).
    for kind in ("precip", "tmax", "tmin"):
        report(new_forecast_file(kind), f"forecast {kind}, init {INIT_YEAR}")

    neg = [l for l in leads if l < 0]
    if neg:
        paths = fSPEI.resolve_paths(COUNTRY)
        obs_years = sorted({lead_year_month(l)[0] for l in neg})
        for y in obs_years:
            report(f"{paths['t2m']}t2m_minimum_monthly_{y}.nc",
                   f"obs tmin {y}")
            report(f"{paths['t2m']}t2m_maximum_monthly_{y}.nc",
                   f"obs tmax {y}")
        precip = sorted(glob.glob(os.path.join(
            paths["precip"], f"precip_monthly_*_{COUNTRY}.nc")))
        if precip:
            for p in precip:
                report(p, "obs precipitation (cached multi-year)")
        else:
            print(f"  [MISSING] obs precipitation in {paths['precip']}\n"
                  f"            no precip_monthly_*_{COUNTRY}.nc; run with "
                  f"RUN_OBS=True once to create it", flush=True)

        # A file can exist and still lack the month, so check the content.
        for l in neg:
            y, m = lead_year_month(l)
            for kind, tag in (("tmin", "minimum"), ("tmax", "maximum")):
                if not report_month(
                        f"{paths['t2m']}t2m_{tag}_monthly_{y}.nc",
                        kind, y, m):
                    no_obs.append(f"{kind} {y}-{m:02d}")
            # load_obs_monthly reads the LAST file of the sorted list
            if not precip or not report_month(precip[-1], "precip", y, m):
                no_obs.append(f"precip {y}-{m:02d}")
    print(flush=True)
    return no_obs


# ----------------------------------------------------------------------
# the balance for one window
# ----------------------------------------------------------------------
def build_balance(leads):
    """Monthly balance for this init year and window, obs-filled where lead<0.

    The forecast files are named for the single year and their own `lead`
    axis is used, so a lead the file does not hold is simply not asked for.
    A negative lead is added from the monthly observations by the module's
    own `_obs_leads`, which is the same code the hindcast uses.
    """
    paths = fSPEI.resolve_paths(COUNTRY)
    leads = [int(l) for l in leads]

    # The file is named for the INIT year, whatever year its leads fall in.
    with xr.open_dataset(new_forecast_file("precip")) as ds:
        file_leads = [int(l) for l in ds["lead"].values]

    # what the balance needs: the file's leads, plus the negative ones
    neg = [l for l in leads if l < 0]
    want = neg + file_leads

    return fSPEI.forecast_balance_monthly(
        PATH_NEW_FCST_ROOT, COUNTRY, INIT_MONTH, METHOD,
        years=year_pair(INIT_YEAR),
        leads=want, lsm=None, verbose=True, paths=paths)


def window_accum(balance, leads):
    """The window's accumulated balance, and the series beside it."""
    leads = [int(l) for l in leads]
    have = [int(l) for l in balance["lead"].values]
    missing = [l for l in leads if l not in have]
    if missing:
        print(f"  ! window {leads}: leads {missing} are not in the balance "
              f"({have}); they will be NaN", flush=True)
    return balance.sel(lead=leads).sum("lead", skipna=False)


# ----------------------------------------------------------------------
# apply the saved parameters
# ----------------------------------------------------------------------
def _cdf_grid(x, beta, loc, scale):
    """Apply per-grid-point parameters, masking x and the parameters alike.

    `_loglogistic_cdf` boolean-masks x but powers it by the UNMASKED
    `beta`, so a parameter grid cannot be passed to it directly: the mask
    shortens one side only. Here the same mask is applied to both.
    """
    base = scale / (x - loc)
    valid = np.isfinite(x) & (base >= 0)
    out = np.full(np.shape(x), np.nan, dtype=float)
    if np.any(valid):
        b = np.broadcast_to(beta, np.shape(x))
        z = base[valid] ** (-b[valid])
        out[valid] = 1.0 / (1.0 + z)
    return out


def apply_map(accum, leads):
    """Apply the saved per-grid-point parameters to one window's balance.

    The `init_year` axis is KEPT, even though a new year holds only one:
    the plotting and metrics scripts select the year along it, so dropping
    it leaves them with nothing to select.
    """
    path = params_path(leads, "map")
    with xr.open_dataset(path) as par:
        beta = np.asarray(par["beta"].values, dtype=float)
        loc = np.asarray(par["loc"].values, dtype=float)
        scale = np.asarray(par["scale"].values, dtype=float)
        lat = np.asarray(par["lat"].values)
        lon = np.asarray(par["lon"].values)

    # (number, init_year, lat, lon); the parameters are per grid point and
    # do not vary by member or year, so one pass per (member, year) slice
    v = np.asarray(accum.values, dtype=float)
    probs = np.empty_like(v)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            probs[i, j] = _cdf_grid(v[i, j], beta, loc, scale)
    spei = xr.apply_ufunc(norm.ppf, probs)

    out = xr.DataArray(
        spei, dims=accum.dims,
        coords={d: accum[d] for d in accum.dims}, name="SPEI")
    out.attrs["params_file"] = path
    # keep the grid coords the parameter file carries, in case `accum`
    # does not supply them
    out = out.assign_coords(lat=lat, lon=lon)
    return out


def apply_box(accum, leads):
    """Reduce to the box land mean, then apply the saved BOX parameters."""
    path = params_path(leads, "box")
    msk, lon, lat, bounds = fSPEI.box_mask_and_coords(
        accum, BOX_SPEC, verbose=True)

    w = np.cos(np.deg2rad(lat))
    w3d = np.broadcast_to(np.broadcast_to(w[:, None], msk.shape),
                          accum.shape)
    vals = np.asarray(accum.values, dtype=float)
    good = np.broadcast_to(msk, accum.shape) & np.isfinite(vals)
    num = np.where(good, vals * w3d, 0.0).sum(axis=(-2, -1))
    den = np.where(good, w3d, 0.0).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        series = np.where(den > 0, num / den, np.nan)

    with xr.open_dataset(path) as par:
        sel = {"init_month": INIT_MONTH} if "init_month" in par.coords else {}
        if not sel:
            print("  ! no init_month axis in the box parameter file; "
                  "using its only value", flush=True)
        beta = float(np.asarray(par["beta"].sel(sel).values).ravel()[0])
        loc = float(np.asarray(par["loc"].sel(sel).values).ravel()[0])
        scale = float(np.asarray(par["scale"].sel(sel).values).ravel()[0])

    print(f"  box parameters: beta={beta:.4f} loc={loc:.4f} "
          f"scale={scale:.4f}", flush=True)
    probs = fSPEI._loglogistic_cdf(series, beta, loc, scale)
    spei = xr.apply_ufunc(norm.ppf, probs)

    # (number, init_year): the year axis is KEPT, not squeezed, so the
    # plotting and metrics scripts can select the year along it
    out = xr.DataArray(spei, dims=("number", "init_year"),
                       coords={"number": accum["number"],
                               "init_year": accum["init_year"]}, name="SPEI")
    out.attrs.update(bounds)
    out.attrs["box_name"] = BOX_NAME
    out.attrs["n_cells"] = int(msk.sum())
    out.attrs["params_file"] = path
    return out


# ----------------------------------------------------------------------
# run
# ----------------------------------------------------------------------
def tag_attrs(da, leads):
    da.attrs["units"] = "-"
    da.attrs["init_year"] = INIT_YEAR
    da.attrs["init_month"] = INIT_MONTH
    da.attrs["leads"] = [int(l) for l in leads]
    da.attrs["n_members"] = int(da.sizes.get("number", 0))
    da.attrs["source"] = ("new year SPEI from saved fit parameters; "
                          "no refit")
    return da


def main() -> int:
    print(f"init {INIT_MONTH:02d}/{INIT_YEAR}, domain '{DOMAIN}'", flush=True)
    print("the new year is read as a single year, unshifted; each window's "
          "PARAMETERS follow the hindcast rule", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    written = []
    skipped = []

    for window in WINDOWS:
        leads = sorted(int(l) for l in window)
        no_obs = check_inputs(leads)
        if no_obs:
            print(f"  SKIPPED window {leads}: no observations for "
                  f"{', '.join(no_obs)}; nothing written", flush=True)
            skipped.append(leads)
            continue

        balance = build_balance(leads)
        accum = window_accum(balance, leads)
        n_mem = int(accum.sizes["number"])
        finite = int(np.isfinite(accum.values).sum())
        print(f"\n  window {leads}: accumulated balance, {n_mem} members, "
              f"{finite} finite values", flush=True)

        for dom, apply in (("map", apply_map), ("box", apply_box)):
            if DOMAIN not in (dom, "both"):
                continue
            spei = tag_attrs(apply(accum, leads), leads)
            spei.attrs["domain"] = dom

            suffix = f"_{BOX_NAME}" if dom == "box" else "_res_ERA5-Land_qdm_ERA5-Land_MSWEP"
            name = (f"SPEI_{METHOD}_lead{leads_tag(leads)}"
                    f"_init{INIT_MONTH:02d}_{INIT_YEAR}_{COUNTRY}"
                    f"{suffix}.nc")
            path = os.path.join(OUT_DIR, name)
            spei.to_netcdf(path)
            written.append(path)
            print(f"  wrote {path}\n"
                  f"    dims {dict(spei.sizes)}, "
                  f"{int(np.isfinite(spei.values).sum())} of {spei.size} "
                  f"finite", flush=True)

    print(f"\n{len(written)} file(s) written", flush=True)
    if skipped:
        print(f"skipped for missing observations: {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

