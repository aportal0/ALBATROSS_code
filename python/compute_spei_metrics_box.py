"""
Skill metrics for a seasonal SPEI forecast: deterministic and probabilistic.

Design (as described by the user, not inferred from the headers):
  forecast : SPEI_Mod-Hargreaves_lead123_init10_1993-2025_Madagascar_res_...
             dims (number=25, init_year=33, lat=159, lon=90)
             init month = October
             SPEI evaluated over months 1-3 after init
             one AGGREGATED value per member/init_year -> verification is
             against the END month of the window (January for Oct init).
  obs      : SPEI_Mod-Hargreaves_3m_1993-2026_Madagascar
             dims (time, lat, lon), monthly, 3-month SPEI.

Usable init years: the Nov-Jan window crosses into init_year+1, so the last
init whose window is fully inside the observation record is dropped
automatically (see `window_fully_observed`).

Calendar: lead n = init month + n months, so LEADS = (0, 1, 2) with
LEAD_OFFSET = 1 gives leads 1, 2, 3 = November, December, January. The
window crosses a year boundary and is checked month by month against the
observation record.

Deterministic metrics (written to the *_deterministic_scores_* file):
  - ensemble-mean error
  - RMSE, reported against the 1.0 no-skill reference for a standardised index
  - MAE
  - Pearson correlation and Spearman rank correlation, per grid point
  - ensemble spread
  - spread/RMSE ratio (calibration summary)

Probabilistic metrics (written to the *_probabilistic_scores_* file):
  - CRPS  continuous ranked probability score, energy form
  - CRPSS CRPS skill score vs the pooled hindcast ensemble
  - RPS   ranked probability score over the three SPEI terciles
  - RPSS  RPS skill score vs the pooled hindcast ensemble
  - BS    multi-category Brier score over the three terciles (unordered)
  - BSS   Brier skill score vs the pooled hindcast ensemble
  - rank histogram flatness (calibration summary)
  - mean tercile probabilities

Terciles: SPEI is standardised, so the below / normal / above-normal
categories are the fixed breakpoints -0.4307 and +0.4307 (the 1/3 and 2/3
quantiles of a standard normal), NOT quantiles estimated from the sample.

Reference: the pooled hindcast ensemble leaving out the evaluated year
(all members, all init years - year).

Plots live in a separate file, plot_spei_metrics.py.

Output: two gridded NetCDF files (lat, lon), one per family.
"""

import numpy as np
import xarray as xr
from scipy import stats
import os


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COUNTRY = "Madagascar"
METHOD = "Mod-Hargreaves"
INIT_MONTH = int(os.environ.get("INIT_MONTH", 1))
INIT_YEAR    = 1993        # first init year in the file
INIT_END_YEAR = 2025       # last init year in the file
LEADS        = (0, 1, 2)   # zero-based lead positions -> Nov, Dec, Jan
LEAD_OFFSET  = 0           # lead n = init + n months  -> lead 1 = November
LEAD_STR = "".join(str(L + LEAD_OFFSET) for L in LEADS)

DIR_FCST = f"/ec/res4/scratch/ecme4047/C3S_seasonal/ecmwf51/monthly/init_{INIT_MONTH:02d}/SPEI/"
PATH_FCST = DIR_FCST +\
        (f"SPEI_{METHOD}_lead{LEAD_STR}_init{INIT_MONTH:02d}_1993-2025_{COUNTRY}_"
         "res_ERA5-Land_qdm_ERA5-Land_MSWEP.nc")
DIR_OBS = "/ec/res4/scratch/ecme4047/ERA5-Land/SPEI/monthly/"

# Aggregated field verifies against the last month of the window (January
# for an Oct init), which is init month + 3.
VERIFY_MONTH_OFFSET = LEAD_OFFSET + LEADS[-1]
FIRST_MONTH_OFFSET = LEAD_OFFSET + LEADS[0]
if INIT_MONTH+VERIFY_MONTH_OFFSET>12 or INIT_MONTH+FIRST_MONTH_OFFSET<1:
    PATH_OBS  = DIR_OBS + f"SPEI_{METHOD}_{len(LEADS)}m_1993-2026_{COUNTRY}.nc"
else:
    PATH_OBS  = DIR_OBS + f"SPEI_{METHOD}_{len(LEADS)}m_1993-2025_{COUNTRY}.nc"

# one output file per family
PATH_OUT_DET = DIR_FCST + \
        (f"SPEI_{METHOD}_deterministic_scores_lead{LEAD_STR}_init{INIT_MONTH:02d}"
         f"_1993-2025_{COUNTRY}.nc")
PATH_OUT_PROB = DIR_FCST + \
        (f"SPEI_{METHOD}_probabilistic_scores_lead{LEAD_STR}_init{INIT_MONTH:02d}"
         f"_1993-2025_{COUNTRY}.nc")

# which families to compute
RUN_DETERMINISTIC = True
RUN_PROBABILISTIC = True

WRITE_CSV = False          # also write the flattened grid as CSV
WRITE_NC  = True           # gridded scores -> NetCDF

# tercile breakpoints: the 1/3 and 2/3 quantiles of a standard normal.
# SPEI is standardised, so these are fixed, not estimated from the sample.
TERCILE_EDGES = (-0.4307272992954575, 0.4307272992954575)

# --- domain: "map" (whole grid) or "box" (land-box series) -------------
DOMAIN = "box"
BOX_NAME = "Tamatave"            # label the SPEI driver wrote the box files under
BOX_LAT = (-18.5, -17.5)         # only used to place the 1x1 grid point
BOX_LON = (49.0, 50.0)

if DOMAIN == "box":
    # box files are the map names with _{BOX_NAME} appended, no _res_ suffix
    PATH_FCST = DIR_FCST + (f"SPEI_{METHOD}_lead{LEAD_STR}_init{INIT_MONTH:02d}"
                            f"_1993-2025_{COUNTRY}_{BOX_NAME}.nc")
    PATH_OBS = PATH_OBS.replace(".nc", f"_{BOX_NAME}.nc")
    PATH_OUT_DET = PATH_OUT_DET.replace(".nc", f"_{BOX_NAME}.nc")
    PATH_OUT_PROB = PATH_OUT_PROB.replace(".nc", f"_{BOX_NAME}.nc")
elif DOMAIN != "map":
    raise ValueError('DOMAIN must be "map" or "box"')


# ----------------------------------------------------------------------
# LEAD / MONTH BOOKKEEPING
# ----------------------------------------------------------------------
def window_months(init_year):
    """[(year, month), ...] for each lead of the Oct-init window."""
    return [((init_year + (INIT_MONTH - 1 + L + LEAD_OFFSET) // 12),
             (INIT_MONTH - 1 + L + LEAD_OFFSET) % 12 + 1) for L in LEADS]


def as_grid(da):
    """Give a box series a 1x1 (lat, lon) grid so the gridded scores run unchanged."""
    if "lat" in da.dims and "lon" in da.dims:
        return da
    lat0 = 0.5 * (BOX_LAT[0] + BOX_LAT[1])
    lon0 = 0.5 * (BOX_LON[0] + BOX_LON[1])
    return da.expand_dims(lat=[lat0], lon=[lon0]).transpose(..., "lat", "lon")


def verify_month(init_year):
    """Observation month the aggregated window is verified against."""
    m = INIT_MONTH - 1 + VERIFY_MONTH_OFFSET
    return np.datetime64(f"{init_year + m // 12}-{m % 12 + 1:02d}-01")


def month_index(dates):
    """Map a datetime64 array to YYYY-MM integers for fast lookup."""
    d = np.asarray(dates, dtype="datetime64[M]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    m = d.astype(int) % 12 + 1
    return y * 100 + m


def window_fully_observed(init_year, obs_months):
    """True when EVERY month of the window exists in the observation record."""
    return all(y * 100 + m in obs_months for y, m in window_months(init_year))



def deterministic_scores(f, o, dim="time"):
    """Scores for ensemble f vs obs o, reduced over `dim`, per grid point.

    f : (number, time, lat, lon)
    o : (time, lat, lon)
    """
    o = (o.drop_vars(("step", "surface", "valid_time"), errors="ignore")
        .reset_coords(drop=True)
        .reindex(time=f.time, lat=f.lat, lon=f.lon, method="nearest"))
    f = f.reset_coords(drop=True)
    fm = f.mean("number")
    err = fm - o                       # ensemble-mean error, per case

    # ---- correlation: Pearson and Spearman, NaN-safe ------------------
    m_corr = xr.corr(fm, o, dim=dim)

    def _spearman(a, b):
        a, b = np.asarray(a), np.asarray(b)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            return np.nan
        return stats.spearmanr(a[m], b[m]).statistic

    rho = xr.apply_ufunc(
        _spearman, fm, o,
        input_core_dims=[[dim], [dim]], output_core_dims=[[]],
        vectorize=True, dask="allowed",
    )

    # the significance threshold is computed by the caller from the actual
    # case count, which is why no critical r is derived here.

    return xr.Dataset({
        "eme":    err.mean(dim),
        "rmse":   np.sqrt((err ** 2).mean(dim)),
        "mae":    np.abs(err).mean(dim),
        "corr":   m_corr,
        "rho":    rho,
        "spread": f.std("number").mean(dim),
        "n_cases": np.isfinite(err).sum(dim),
    })


# ----------------------------------------------------------------------
# PROBABILISTIC SCORES
# ----------------------------------------------------------------------
def crps_ensemble(ens, y):
    """CRPS of an ensemble against observations, energy form.

        CRPS = E|X - y| - 0.5 * E|X - X'|

    ens : (member, case, lat, lon)
    y   : (case, lat, lon), or broadcastable to that shape
    """
    ens = np.asarray(ens)
    n = ens.shape[0]

    term1 = np.abs(ens - y).mean(axis=0)

    tot = np.zeros_like(term1, dtype=float)
    for i in range(n):
        tot += np.abs(ens - ens[i:i + 1, ...]).sum(axis=0)
    term2 = 0.5 * tot / (n * n)

    return term1 - term2


def crps_fair(ens, y):
    """Fair CRPS of an ensemble, insensitive to ensemble size.

        CRPS_fair = E|X - y| - sum_{i,j} |x_i - x_j| / (2 M (M - 1))

    Uses the sorted-member identity for the spread term, so the cost
    is O(M log M) rather than O(M^2): needed for a 750-member reference.

    ens : (member, lat, lon)   y : (lat, lon)
    """
    ens = np.asarray(ens, dtype=float)
    m = ens.shape[0]
    term1 = np.abs(ens - y).mean(axis=0)

    xs = np.sort(ens, axis=0)                          # NaN sorts last
    w = (2.0 * np.arange(1, m + 1) - m - 1).reshape(-1, 1, 1)
    term2 = (w * xs).sum(axis=0) / (m * (m - 1))       # = sum|xi-xj| / (2M(M-1))
    return term1 - term2


def rps_categories(probs, obs_cat):
    """Ranked probability score for ordered categories.

        RPS = sum_k (CDF_fcst_k - CDF_obs_k)^2

    probs   : (category, case, lat, lon), probabilities summing to 1
    obs_cat : (case, lat, lon), observed category index
    """
    probs = np.asarray(probs)
    K = probs.shape[0]

    cdf_f = np.cumsum(probs, axis=0)

    cdf_o = np.zeros_like(cdf_f)
    
    for k in range(K):
        cdf_o[k] = (obs_cat <= k).astype(float)

    return ((cdf_f - cdf_o) ** 2).sum(axis=0)


def brier_categories(probs, obs_cat):
    """Multi-category Brier score over ordered or unordered categories.

        BS = sum_k (p_k - o_k)^2

    probs   : (category, case, lat, lon), probabilities summing to 1
    obs_cat : (case, lat, lon), observed category index

    Unlike RPS this treats the categories as labels: it does not charge
    more for a miss that is further away, only for the mass assigned to
    the wrong category. Reported for comparison with RPS, not instead of
    it.
    """
    probs = np.asarray(probs)
    K = probs.shape[0]

    obs_onehot = np.zeros_like(probs)
    for k in range(K):
        obs_onehot[k] = (obs_cat == k).astype(float)

    return ((probs - obs_onehot) ** 2).sum(axis=0)


def tercile_probs(f):
    """Forecast probabilities of the three SPEI terciles.

    f : (number, time, lat, lon)  ->  (3, time, lat, lon)
    """
    lo, hi = TERCILE_EDGES
    v = np.asarray(f.transpose("time", "number", "lat", "lon").values)

    p_below = (v < lo).mean(axis=1)
    p_above = (v > hi).mean(axis=1)
    p_normal = 1.0 - p_below - p_above

    return np.stack([p_below, p_normal, p_above], axis=0)


def tercile_index(o):
    """Observed tercile category: 0 below, 1 normal, 2 above."""
    lo, hi = TERCILE_EDGES
    v = np.asarray(o.transpose("time", "lat", "lon").values)
    return np.digitize(v, [lo, hi]).astype(float)


def rank_flatness(fv, ov):
    """L1 departure of the member-rank histogram from flat, per grid point.

    fv : (time, member, lat, lon)   ov : (time, lat, lon)

    Each observation is ranked among the members. A well-calibrated
    ensemble gives each rank equally often, so the score is the L1
    distance from a uniform histogram divided by the maximum possible:
    0 is perfectly flat, 1 is the worst possible shape.
    """
    T, M, Y, X = fv.shape
    counts = np.zeros((M + 1, Y, X), dtype=float)

    for t in range(T):
        ens = fv[t]                                   # (M, Y, X)
        obs = ov[t]                                   # (Y, X)
        valid = np.isfinite(obs)
        # rank of the observation among the members: 0 .. M
        rank = np.full((Y, X), -1, dtype=int)
        rank[valid] = (ens[:, valid] < obs[valid]).sum(axis=0)
        for r in range(M + 1):
            counts[r] += (rank == r)

    total = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = counts / total
    ideal = 1.0 / (M + 1)
    # maximum L1 distance from uniform is 2*(1 - ideal)
    l1 = np.abs(frac - ideal).sum(axis=0)
    flat = l1 / (2.0 * (1.0 - ideal))
    return np.where(total > 0, flat, np.nan)


def _colmean(a):
    """Mean over axis 0, quiet on all-NaN slices.

    np.nanmean warns ("Mean of empty slice") once for every masked grid
    point and returns NaN. The result is the same either way; this just
    keeps the console readable when the field is land-masked.
    """
    a = np.asarray(a, dtype=float)
    m = np.isfinite(a)
    counts = m.sum(axis=0)
    total = np.where(m, a, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, total / counts, np.nan)


def probabilistic_scores(f, o):
    """CRPS, CRPSS and the tercile RPS / RPSS, per grid point.

    f : (number, time, lat, lon)   o : (time, lat, lon)

    The reference for both skill scores is the POOLED HINDCAST ENSEMBLE
    (all members, all init years).
    """
    fv = np.asarray(f.transpose("time", "number", "lat", "lon").values)
    ov = np.asarray(o.transpose("time", "lat", "lon").values)
    # fv : (time, member, lat, lon)   ov : (time, lat, lon)

    T, M, Y, X = fv.shape
    lo, hi = TERCILE_EDGES

    # ---- CRPS of the forecast (fair, 25 members) ------------------------
    crps_fc = np.stack([crps_fair(fv[t], ov[t]) for t in range(T)])

    # ---- leave-one-year-out reference -----------------------------------
    # For year t the reference is the forecast climatology built from the
    # same members in every OTHER year, so year t is never part of its
    # own reference. Used by CRPSS, RPSS and BSS alike.
    crps_ref = np.full((T, Y, X), np.nan)
    ref_probs = np.full((3, T, Y, X), np.nan)
    for t in range(T):
        keep = np.arange(T) != t
        ref_t = fv[keep].reshape(-1, Y, X)            # ((T-1)*M, lat, lon)
        crps_ref[t] = crps_fair(ref_t, ov[t])
        valid = np.isfinite(ref_t)
        n_ok = valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_lo = (ref_t < lo).sum(axis=0) / n_ok
            p_hi = (ref_t > hi).sum(axis=0) / n_ok
        ref_probs[0, t] = p_lo
        ref_probs[1, t] = 1.0 - p_lo - p_hi
        ref_probs[2, t] = p_hi

    crpss = 1.0 - _colmean(crps_fc) / _colmean(crps_ref)

    # ---- tercile RPS ----------------------------------------------------
    probs = tercile_probs(f)                             # (3, T, lat, lon)
    cat = tercile_index(o)                               # (T, lat, lon)
    cat[~np.isfinite(ov)] = np.nan       # missing obs is not "below normal"
    rps_fc = rps_categories(probs, cat)
    rps_ref = rps_categories(ref_probs, cat)

    rpss = 1.0 - np.nanmean(rps_fc, axis=0) / np.nanmean(rps_ref, axis=0)

    # ---- tercile Brier score --------------------------------------------
    bs_fc = brier_categories(probs, cat)
    bs_ref = brier_categories(ref_probs, cat)

    bss = 1.0 - _colmean(bs_fc) / _colmean(bs_ref)

    coords = {"lat": f.lat.values, "lon": f.lon.values}
    d2 = ("lat", "lon")

    return xr.Dataset({
        "crps":  xr.DataArray(_colmean(crps_fc), coords=coords, dims=d2),
        "crpss": xr.DataArray(crpss, coords=coords, dims=d2),
        "rps":   xr.DataArray(np.nanmean(rps_fc, axis=0),
                              coords=coords, dims=d2),
        "rpss":  xr.DataArray(rpss, coords=coords, dims=d2),
        "bs":    xr.DataArray(_colmean(bs_fc), coords=coords, dims=d2),
        "bss":   xr.DataArray(bss, coords=coords, dims=d2),
        "rank_hist_flatness": xr.DataArray(rank_flatness(fv, ov),
                                           coords=coords, dims=d2),
        "p_below":  xr.DataArray(np.nanmean(probs[0], axis=0),
                                 coords=coords, dims=d2),
        "p_normal": xr.DataArray(np.nanmean(probs[1], axis=0),
                                 coords=coords, dims=d2),
        "p_above":  xr.DataArray(np.nanmean(probs[2], axis=0),
                                 coords=coords, dims=d2),
    })


# ----------------------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------------------
def to_scalar(da):
    """One value for the box: the score taken at the single point."""
    v = np.asarray(da.values, dtype=float)
    while v.ndim > 0:
        v = v[0] if v.size else np.nan
    return float(v)


def _spatial_dims(da):
    """The spatial dims to average over: both on a map, none for a box."""
    return [d for d in ("lat", "lon") if d in da.dims]


def build_output_det(sc, usable, n_eff, r_crit, ratio):
    """Assemble the score file with CF-style metadata.

    Works for either domain. A map run's fields carry (lat, lon); a box
    run's are already one point each, and its 1x1 grid is present too, so
    the same lines handle both. `ratio` may be a field or a scalar.
    """
    out = sc.copy()

    # spread/RMSE ratio only makes sense where RMSE is non-zero
    if not isinstance(ratio, xr.DataArray):
        ratio = xr.DataArray(ratio)
    out["spread_rmse_ratio"] = ratio

    # The critical r is a threshold, not a measurement: give it the shape
    # of the field it applies to, so it works on a grid and on one point.
    out["corr_r_crit_p05"] = xr.full_like(sc["corr"], r_crit, dtype="float64")

    out = out.assign_coords(
        n_cases=n_eff,
        r_crit_p05=r_crit,
        n_members=int(sc.sizes.get("number", 0)) or 25,
        init_month=INIT_MONTH,
        first_init_year=usable[0],
        last_init_year=usable[-1],
        verify_month_offset=VERIFY_MONTH_OFFSET,
    )

    meta = {
        "eme":   ("Ensemble-mean error (forecast mean minus observed)", "-"),
        "rmse":  ("Root mean square error of the ensemble mean", "-"),
        "mae":   ("Mean absolute error of the ensemble mean", "-"),
        "corr":  ("Pearson correlation, ensemble mean vs observed, over time", "1"),
        "rho":   ("Spearman rank correlation, ensemble mean vs observed", "1"),
        "spread": ("Mean ensemble standard deviation across members", "-"),
        "spread_rmse_ratio": ("Ensemble spread divided by RMSE (1 = calibrated)", "1"),
        "corr_r_crit_p05": ("Critical Pearson r at p=0.05, two-sided", "1"),
        "n_cases": ("Number of init years with both forecast and obs present", "1"),
    }

    for name, (long_name, units) in meta.items():
        if name in out:
            out[name].attrs.update(long_name=long_name, units=units)
            out[name].attrs["_FillValue"] = np.float32(np.nan)

    for dim, units, std in (("lat", "degrees_north", "latitude"),
                            ("lon", "degrees_east", "longitude")):
        if dim in out.coords:
            out[dim].attrs.update(units=units, standard_name=std,
                                  axis="Y" if dim == "lat" else "X")

    out.attrs.update(
        title="Deterministic SPEI forecast skill scores",
        forecast=PATH_FCST,
        observation=PATH_OBS,
        init_month=f"{INIT_MONTH:02d}",
        forecast_window="leads 1-3",
        verification_month=" init + 3 months",
        scoring_period=f"{usable[0]}-{usable[-1]} ({n_eff} init years)",
        ensemble_members=str(int(sc.sizes.get("number", 25))),
        reference_note=("SPEI is standardised, so RMSE ~1.0 is the no-skill "
                        "reference for a 3-month index"),
        conventions="CF-1.8",
    )
    return out


def build_output_prob(ps, usable, n_eff):
    """Attach CF-style metadata and provenance.

    Works for either domain. A map run's fields carry (lat, lon); a box
    run's are one point each and its 1x1 grid is present too, so the same
    lines handle both.
    """
    out = ps.copy()

    out = out.assign_coords(
        n_cases=n_eff,
        n_members=int(ps.sizes.get("number", 0)) or 25,
        init_month=INIT_MONTH,
        first_init_year=usable[0],
        last_init_year=usable[-1],
        verify_month_offset=VERIFY_MONTH_OFFSET,
        tercile_edge_low=TERCILE_EDGES[0],
        tercile_edge_high=TERCILE_EDGES[1],
    )

    meta = {
        "crps":  ("Continuous ranked probability score", "-"),
        "crpss": ("CRPS skill score vs the pooled ensemble", "1"),
        "rps":   ("Ranked probability score over SPEI terciles", "-"),
        "rpss":  ("RPS skill score vs the pooled ensemble", "1"),
        "bs":    ("Multi-category Brier score over SPEI terciles", "-"),
        "bss":   ("Brier skill score vs the pooled ensemble", "1"),
        "rank_hist_flatness": (
            "L1 departure of the rank histogram from flat (0 = flat)", "1"),
        "p_below":  ("Mean forecast probability of the below-normal tercile", "1"),
        "p_normal": ("Mean forecast probability of the normal tercile", "1"),
        "p_above":  ("Mean forecast probability of the above-normal tercile", "1"),
    }
    for name, (long_name, units) in meta.items():
        if name in out:
            out[name].attrs.update(long_name=long_name, units=units)
            out[name].attrs["_FillValue"] = np.float32(np.nan)

    for dim, units, std, axis in (("lat", "degrees_north", "latitude", "Y"),
                                  ("lon", "degrees_east", "longitude", "X")):
        if dim in out.coords:
            out[dim].attrs.update(units=units, standard_name=std, axis=axis)

    out.attrs.update(
        title="Probabilistic SPEI forecast skill scores",
        forecast=PATH_FCST,
        observation=PATH_OBS,
        init_month=f"{INIT_MONTH:02d}",
        forecast_window=f"leads {LEAD_OFFSET+LEADS[0]}-{LEAD_OFFSET+LEADS[-1]}",
        verification_month=f"init + {LEAD_OFFSET+LEADS[-1]} months (January)",
        scoring_period=f"{usable[0]}-{usable[-1]} ({n_eff} init years)",
        ensemble_members=str(int(ps.sizes.get("number", 25))),
        tercile_edges=f"{TERCILE_EDGES[0]:.4f}, {TERCILE_EDGES[1]:.4f}",
        reference_note=("Skill scores use the pooled hindcast ensemble as "
                        "reference, which keeps the comparison inside one "
                        "standardisation"),
        conventions="CF-1.8",
    )
    return out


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
    msk, lon, lat, x0 = box_mask_and_coords(ref, spec, verbose=verbose)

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
        "lon_min": float(x0), "lon_max": float(x0 + spec["lon_width"]),
        "coast_lon": float(x0), "n_cells": int(msk.sum()),
        "lon_width": float(spec["lon_width"]),
        "name": spec["name"],
        "weights": "cos(latitude)",
    }
    return out, meta


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def prepare_inputs():
    """Load the forecast and observation, align them, return the pair.

    Both families need exactly the same alignment, so it is done once
    here rather than repeated in each scoring path.
    """
    obs = as_grid(xr.open_dataset(PATH_OBS)["SPEI"])
    fcst = as_grid(xr.open_dataset(PATH_FCST)["SPEI"])

    print("obs  sizes :", dict(obs.sizes))
    print("fcst sizes :", dict(fcst.sizes))

    if "lead" in fcst.dims:
        raise SystemExit(
            "Forecast carries a 'lead' dimension - it holds separate leads, "
            "not one aggregated window. Average over 'lead' first."
        )

    # ---- calendar ------------------------------------------------------
    obs_months = set(month_index(obs.time.values).tolist())
    print(f"obs covers {min(obs_months)//100}-{max(obs_months)//100}, "
          f"{len(obs_months)} distinct months")

    yrs = [int(y) for y in fcst.init_year.values]
    print(f"forecast init years: {yrs[0]}-{yrs[-1]} ({len(yrs)})")
    print("window for init {}: {}".format(
        yrs[0], " ".join(f"{y}-{m:02d}" for y, m in window_months(yrs[0]))))
    print(f"verifies against {verify_month(yrs[0])} (end of window)")

    usable = [y for y in yrs if window_fully_observed(y, obs_months)]
    dropped = [y for y in yrs if y not in usable]
    print(f"init years with the FULL window observed: {len(usable)}/{len(yrs)}")
    if dropped:
        print(f"  dropped (window runs past the obs record): {dropped}")

    # ---- build aligned arrays ------------------------------------------
    idx = [yrs.index(y) for y in usable]
    tgt = np.array([verify_month(y) for y in usable])

    f = fcst.isel(init_year=idx).assign_coords(time=("init_year", tgt))
    f = f.swap_dims({"init_year": "time"}).transpose(
        "number", "time", "lat", "lon")

    o = obs.sel(time=tgt).transpose("time", "lat", "lon")

    # the observation month actually pulled, as a guard against a silent
    # calendar misalignment
    got = month_index(o.time.values)
    want = np.array([int(str(t)[:4]) * 100 + int(str(t)[5:7]) for t in tgt])
    print(f"obs months pulled, first/last: {got[0]} / {got[-1]}"
          f"  {'OK' if np.array_equal(got, want) else 'MISMATCH'}")

    print(f"\nscoring {f.sizes['time']} init years x {f.sizes['number']} members"
          f" on {f.sizes['lat']}x{f.sizes['lon']} grid")
    print(f"forecast NaN fraction: {float(np.isnan(f.values).mean()):.4f}")

    return f, o, usable


def report_deterministic(sc, ratio, n_eff, r_crit):
    """Print the deterministic summary tables."""
    keys = ["eme", "rmse", "mae", "corr", "rho", "spread"]
    print("\n=== Domain-mean deterministic scores ===")
    dims = _spatial_dims(sc)
    summary = (sc[keys].mean(dims) if dims else sc[keys]).to_pandas()
    summary["spread/rmse"] = float(ratio.mean(dims) if dims else ratio)
    summary["rmse/1.0 (no-skill ref)"] = float(
        sc["rmse"].mean(dims) if dims else ratio)
    print(summary.round(3).to_string())

    print(f"\n=== Spatial distribution (n_points = {sc['corr'].size}) ===")
    for name in ("corr", "rho"):
        v = sc[name].values.ravel()
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        p = {q: np.percentile(v, q) for q in (5, 25, 50, 75, 95)}
        print(f"{name:>5}: p5={p[5]:+.2f} p25={p[25]:+.2f} "
              f"median={p[50]:+.2f} p75={p[75]:+.2f} p95={p[95]:+.2f}")
        print(f"       fraction > 0    : {(v > 0).mean():.3f}")

    frac_sig = float((sc["corr"].values > r_crit).mean())
    print(f"\nn_cases = {n_eff}; critical r at p=0.05 (two-sided) = {r_crit:.3f}")
    print(f"fraction of points with corr > r_crit : {frac_sig:.3f}")

    rmse_mean = float(sc["rmse"].mean(dims) if dims else ratio)
    print(f"\nmean RMSE = {rmse_mean:.3f} -> "
          f"{'better' if rmse_mean < 1 else 'worse'} than the no-skill "
          f"reference of 1.0 for a standardised index")

def report_probabilistic(ps):
    """Print the probabilistic summary table."""
    pkeys = [k for k in ("crps", "crpss", "rps", "rpss", "bs", "bss",
                         "rank_hist_flatness") if k in ps.data_vars]
    dims = _spatial_dims(ps)

    print("\n=== Domain-mean probabilistic scores ===")
    summary = ps[pkeys].mean(dims) if dims else ps[pkeys]
    print(summary.to_pandas().round(3).to_string())

    if not dims:
        # one point: a per-cell fraction would be 0 or 1, so report the
        # verdict for that point instead
        print("\nskill > 0 at the box point:")
        for k in ("crpss", "rpss", "bss"):
            if k in ps:
                print(f"  {k:<5} : {'yes' if float(ps[k]) > 0 else 'no'}")
        return

    print("\nskill > 0 at this fraction of grid points:")
    for k in ("crpss", "rpss", "bss"):
        print(f"  {k:<5} : {(ps[k].values > 0).mean():.3f}")


def main():
    f, o, usable = prepare_inputs()

    # ---- deterministic --------------------------------------------------
    if RUN_DETERMINISTIC:
        sc = deterministic_scores(f, o)
        ratio = (sc["spread"] / sc["rmse"]).where(sc["rmse"] > 1e-6)

        n_eff = int(np.nanmax(sc["n_cases"].values))
        tcrit = stats.t.ppf(0.975, n_eff - 2)
        r_crit = tcrit / np.sqrt(tcrit ** 2 + n_eff - 2)

        if DOMAIN == "box":
            # collapse BEFORE anything is summarised, so the report and the
            # file describe the same numbers
            sc = xr.Dataset({n: xr.DataArray(to_scalar(sc[n]))
                             for n in sc.data_vars})
            ratio = xr.DataArray(to_scalar(ratio))

        out_det = build_output_det(sc, usable, n_eff, r_crit, ratio)
        report_deterministic(out_det, ratio, n_eff, r_crit)

        if WRITE_NC:
            out_det.to_netcdf(PATH_OUT_DET)
            print(f"\nwrote {PATH_OUT_DET}")
            print("  variables:", ", ".join(out_det.data_vars))

        if WRITE_CSV:
            df = out_det.to_dataframe().reset_index().dropna(subset=["rmse"])
            csv_name = (f"SPEI_{METHOD}_deterministic_scores_lead{LEAD_STR}_"
                        f"init{INIT_MONTH:02d}_1993-2025_{COUNTRY}.csv")
            df.to_csv(csv_name, index=False)
            print(f"wrote {csv_name} ({len(df)} rows)")
    else:
        out_det = None

    # ---- probabilistic --------------------------------------------------
    if RUN_PROBABILISTIC:
        ps = probabilistic_scores(f, o)

        if DOMAIN == "box":
            # keep it a Dataset: the builder calls ps.sizes and ps[name].
            # rank_hist_flatness needs a distribution across cells, so it
            # is dropped rather than reported as a single meaningless value.
            ps = xr.Dataset({n: xr.DataArray(to_scalar(ps[n]))
                             for n in ps.data_vars
                             if n != "rank_hist_flatness"})

        out_prob = build_output_prob(ps, usable, len(usable))
        report_probabilistic(out_prob)

        if WRITE_NC:
            out_prob.to_netcdf(PATH_OUT_PROB)
            print(f"\nwrote {PATH_OUT_PROB}")
            print("  variables:", ", ".join(out_prob.data_vars))

        if WRITE_CSV:
            df = out_prob.to_dataframe().reset_index().dropna(subset=["crpss"])
            csv_name = (f"SPEI_{METHOD}_probabilistic_scores_lead{LEAD_STR}_"
                    f"init{INIT_MONTH:02d}_1993-2025_{COUNTRY}.csv")
            df.to_csv(csv_name, index=False)
            print(f"wrote {csv_name} ({len(df)} rows)")
    else:
        out_prob = None

    return out_det, out_prob


if __name__ == "__main__":
    main()

