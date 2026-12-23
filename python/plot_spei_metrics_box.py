#!/usr/bin/env python3
"""
Monthly box skill scores at a fixed lead window.

Reads the deterministic and probabilistic BOX score files written by the
metrics script (DOMAIN = "box"), one per init month, for the same lead
window, and plots each score against the month (init or target month).

    SPEI_{METHOD}_deterministic_scores_lead{LEADS}_init{mm}_{Y0}-{Y1}_{COUNTRY}_{BOX}.nc
    SPEI_{METHOD}_probabilistic_scores_lead{LEADS}_init{mm}_{Y0}-{Y1}_{COUNTRY}_{BOX}.nc
"""

import calendar
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COUNTRY = "Madagascar"
METHOD = "Mod-Hargreaves"        # long tag, as in the score file names
METHOD_SHORT = "MH"              # short tag for the figure name / title
MODEL = "ecmwf51"
BOX_NAME = "Tamatave"
WINDOW = 3                       # SPEI accumulation, for the labels

LEADS = (1, 2, 3)                # the fixed lead window; (-1, 0, 1) -> "-101"
LEAD_STR = "".join(str(l) for l in LEADS)
INIT_MONTHS = range(1, 13)
YEARS = (1993, 2025)             # span in the score file names

# x-axis: "init" (month the forecast starts) or "target" (end of window)
X_AXIS = "init"

ROOT = "/home/alice/Desktop/UniBo/data/C3S_seasonal/ecmwf51/monthly"
FIG_DIR = Path("/home/alice/Desktop/UniBo/figures/SPEI")

DET_SCORES = [("corr", "Pearson r"), ("rmse", "RMSE"),
              ("spread_rmse_ratio", "spread / RMSE")]
PROB_SCORES = [("crpss", "CRPSS"), ("rpss", "RPSS"), ("bss", "BSS")]

MONTHS = list(calendar.month_abbr)[1:]


# ----------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------
def score_file(kind, init_month):
    """Path to one box score file; kind is 'deterministic' or 'probabilistic'."""
    y0, y1 = YEARS
    return (Path(ROOT) / f"init_{init_month:02d}" / "SPEI" /
            f"SPEI_{METHOD}_{kind}_scores_lead{LEAD_STR}_init{init_month:02d}"
            f"_{y0}-{y1}_{COUNTRY}_{BOX_NAME}.nc")


def scalar(ds, name):
    """The single box value of a score, NaN if absent."""
    if ds is None or name not in ds.variables:
        return np.nan
    v = np.asarray(ds[name].values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    return float(v[0]) if v.size else np.nan


def load_month(init_month):
    """Return (det, prob) datasets for one init month; None where missing."""
    out = []
    for kind in ("deterministic", "probabilistic"):
        path = score_file(kind, init_month)
        if path.exists():
            out.append(xr.open_dataset(path))
        else:
            print(f"  missing: {path}")
            out.append(None)
    return out


def target_month(init_month):
    """Month the window ends in (the verification month)."""
    return (init_month - 1 + max(LEADS)) % 12 + 1


# ----------------------------------------------------------------------
# COLLECT
# ----------------------------------------------------------------------
def collect():
    rows = {name: [] for name, _ in DET_SCORES + PROB_SCORES}
    r_crit, n_cases, xs = [], [], []

    for m in INIT_MONTHS:
        det, prob = load_month(m)
        for name, _ in DET_SCORES:
            rows[name].append(scalar(det, name))
        for name, _ in PROB_SCORES:
            rows[name].append(scalar(prob, name))
        r_crit.append(scalar(det, "r_crit_p05"))
        n_cases.append(scalar(det, "n_cases"))
        xs.append(m if X_AXIS == "init" else target_month(m))
        for ds in (det, prob):
            if ds is not None:
                ds.close()

    order = np.argsort(xs)          # target months are sorted Jan..Dec
    xs = np.asarray(xs)[order]
    rows = {k: np.asarray(v)[order] for k, v in rows.items()}
    return xs, rows, np.asarray(r_crit)[order], np.asarray(n_cases)[order]


# ----------------------------------------------------------------------
# PLOT
# ----------------------------------------------------------------------
def plot(xs, rows, r_crit, n_cases):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)

    for ax, (name, label) in zip(axes[0], DET_SCORES):
        ax.plot(xs, rows[name], "o-", color="#2F5D9E")
        if name == "corr":
            rc = np.nanmedian(r_crit)
            if np.isfinite(rc):
                ax.axhline(rc, color="#B33", ls=":", lw=1.2,
                           label=f"p=0.05, r = {rc:.2f}")
                sig = rows[name] > r_crit
                ax.plot(xs[sig], rows[name][sig], "o", color="#B33",
                        label="significant")
                ax.legend(fontsize=8, frameon=False)
            ax.axhline(0, color="0.5", lw=0.6)
        elif name == "rmse":
            ax.axhline(1.0, color="#B33", ls=":", lw=1.2, label="no skill 1.0")
            ax.legend(fontsize=8, frameon=False)
        else:
            ax.axhline(1.0, color="#B33", ls=":", lw=1.2, label="calibrated 1.0")
            ax.legend(fontsize=8, frameon=False)
        ax.set_title(label)

    for ax, (name, label) in zip(axes[1], PROB_SCORES):
        v = rows[name]
        ax.bar(xs, v, color=np.where(v > 0, "#3A9D5D", "#C0504D"), width=0.7)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_title(f"{label} (> 0 = skill)")

    for ax in axes.ravel():
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(MONTHS, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    for ax in axes[1]:
        ax.set_xlabel("init month" if X_AXIS == "init" else "target month")

    n = int(np.nanmax(n_cases)) if np.isfinite(n_cases).any() else "?"
    fig.suptitle(f"SPEI-{WINDOW} box scores - {MODEL}, {METHOD_SHORT}\n"
                 f"lead {LEAD_STR}, box '{BOX_NAME}', {n} init years")
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / (f"boxscores_SPEI_{WINDOW}m_{METHOD_SHORT}_lead{LEAD_STR}_"
                     f"{MODEL}_{X_AXIS}_{COUNTRY}_{BOX_NAME}.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    xs, rows, r_crit, n_cases = collect()
    for i, x in enumerate(xs):
        print(f"  {MONTHS[x - 1]}: " + ", ".join(
            f"{k}={rows[k][i]:+.2f}" for k in rows))
    plot(xs, rows, r_crit, n_cases)


if __name__ == "__main__":
    main()

