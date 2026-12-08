"""
Figure 5 right panel: vertical phase lag of the density perturbation against altitude, S0 (P26) and S1-S6,
and the vertical wavelengths lambda_z quoted in Section 3.3.

    python figures/Figure_5_right_panel.py [--background mad_column0|azimean_preforcing] [--recompute]

Per run (P26: its only column; S1-S6: the centre of the forced columns, plus a scan of columns across the
central half of the source for the quoted lambda_z): three-pass phase lags of each altitude behind 150 km and
lambda_z = 1 / slope of an orthogonal-distance fit of lag against altitude, over the full range and below and
above 280 km (helper_funcs.run_phase_lags). The default background is azimuthal column 0 over the minimum-MAD
window, as in the published panel; with azimean_preforcing the lags move by <= 0.008 periods and lambda_z by
<= 1.8 km. Writes
    outputs/analysis/vertical_phase_lag_<run>_<background>.nc
    outputs/tables/table_vertical_phase_lag_lambda_z_{columns,summary}_<background>.csv
    outputs/figures/figure5c_vertical_phase_lag_<background>.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr

from helper_funcs import (ALT_MAX_KM, ALT_MIN_KM, COLUMN_FRACTIONS, N_PHI, PERIOD_ALT_KM, SEGMENTS, SPLIT_ALT_KM,
                          column_summary, load_run, output_dir, run_phase_lags)

RUNS = ("P26", "S1", "S2", "S3", "S4", "S5", "S6")
LABELS = {"P26": "S0 (P26)"}
EXOBASE_ALT_KM = 230.0
COLOR_EXOBASE = "#555555"


def to_dataset(name, res):
    c, cols = res["centre"], res["columns"]
    ds = xr.Dataset(coords={"altitude": ("altitude", c["altitudes"], {"units": "km", "long_name": "Cell-centre altitude"}),
                            "column": ("column", np.array([r["column"] for r in cols]),
                                       {"long_name": "Azimuth column index (0-based)"})})
    ds["cell_width_km"] = ("altitude", c["cell_width_km"], {"units": "km", "long_name": "Radial cell width (altitude error in the ODR fit)"})
    ds["phase_lag"] = ("altitude", c["phase_lag"], {"units": "wave periods", "long_name": "RMS-aligned phase lag behind the lowest altitude, centre column"})
    ds["phase_lag_unc"] = ("altitude", c["phase_lag_unc"], {"units": "wave periods", "long_name": "Lag error: output cadence / period (0 at the reference)"})
    ds["phase_lag_xcorr"] = ("altitude", c["phase_lag_xcorr"], {"units": "wave periods", "long_name": "First-pass cross-correlation lag (made non-decreasing), centre column"})
    ds["rms_residual"] = ("altitude", c["rms_residual"], {"units": "1", "long_name": "RMS difference of the standardised waveforms at the optimal lag"})
    ds["phase_lag_columns"] = (("column", "altitude"), np.array([r["phase_lag"] for r in cols]),
                               {"units": "wave periods", "long_name": "RMS-aligned phase lag, every scanned column"})
    ds["offset_cells"] = ("column", np.array(res["offsets_cells"]), {"long_name": "Column offset from the wedge centre"})
    ds["offset_km_230"] = ("column", np.array(res["offsets_km"]), {"units": "km", "long_name": "Column offset as arc length at 230 km"})
    ds["period_s"] = ("column", np.array([r["period"] for r in cols]), {"units": "s", "long_name": "Analysis period (imposed or FFT; see output period mode)"})
    for seg in SEGMENTS:
        lam = np.array([r["wavelengths"][seg] for r in cols], dtype=float)
        ds[f"lambda_{seg}_km"] = ("column", lam[:, 0], {"units": "km", "long_name": f"Vertical wavelength, {seg} segment (1 / ODR slope)"})
        ds[f"lambda_{seg}_err_km"] = ("column", lam[:, 1], {"units": "km", "long_name": "ODR standard error"})
        ds[f"n_{seg}"] = ("column", lam[:, 2].astype(int), {"long_name": "Points in the fit (lags > 0.001)"})
        ds[f"chi2_red_{seg}"] = ("column", lam[:, 3], {"long_name": "Reduced chi^2 of the ODR fit"})
    ds.attrs.update({
        "title": f"{name}: vertical phase lag vs altitude and lambda_z (Figure 5c)",
        "run_alias": name, "label": LABELS.get(name, name), "n_azi": N_PHI[name], "background": res["background"],
        "background_window": f"outputs {res['background_window']['start']}-{res['background_window']['end']}",
        "centre_column": int(res["centre_column"]),
        "forced_columns": f"{int(res['forced_columns'][0])}-{int(res['forced_columns'][-1])}",
        "wave_start_s": c["wave_start"], "period_s_centre": c["period"],
        "window_start_s": c["window_start_s"], "window_end_s": c["window_end_s"],
        "alt_min_km": ALT_MIN_KM, "alt_max_km": ALT_MAX_KM, "period_alt_km": PERIOD_ALT_KM, "split_alt_km": SPLIT_ALT_KM,
        "column_fractions": " ".join(f"{f:g}" for f in COLUMN_FRACTIONS),
    })
    return ds


def lambda_z_tables(datasets, background):
    rows = []
    for ds in datasets:
        for j in range(ds.sizes["column"]):
            row = dict(run=ds.attrs["run_alias"], label=ds.attrs["label"], n_azi=ds.attrs["n_azi"],
                       column=int(ds.column[j]), offset_cells=int(ds.offset_cells[j]),
                       offset_km_230=float(ds.offset_km_230[j]), is_centre_column=bool(ds.offset_cells[j] == 0))
            for seg in SEGMENTS:
                row[f"lambda_{seg}_km"] = float(ds[f"lambda_{seg}_km"][j])
                row[f"lambda_{seg}_err_km"] = float(ds[f"lambda_{seg}_err_km"][j])
                row[f"n_{seg}"] = int(ds[f"n_{seg}"][j])
            rows.append(row)
    cols = pd.DataFrame(rows)
    summary = []
    for run, sub in cols.groupby("run", sort=False):
        lam = {k: sub[k].to_numpy() for k in sub.columns if k.startswith("lambda_")}
        for seg, s in column_summary(lam, sub["is_centre_column"].to_numpy()).items():
            summary.append(dict(run=run, label=sub["label"].iloc[0], segment=seg, **s))
    for kind, df in (("columns", cols), ("summary", pd.DataFrame(summary))):
        path = output_dir("tables") / f"table_vertical_phase_lag_lambda_z_{kind}_{background}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {path}")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--background", default="mad_column0", choices=("mad_column0", "azimean_preforcing"))
ap.add_argument("--recompute", action="store_true", help="recompute the phase lags even if cached")
args = ap.parse_args()

datasets = {}
for name in RUNS:
    path = output_dir("analysis") / f"vertical_phase_lag_{name}_{args.background}.nc"
    if args.recompute or not path.exists():
        ds = to_dataset(name, run_phase_lags(load_run(name), N_PHI[name], args.background))
        ds.to_netcdf(path, engine="netcdf4")
        print(f"{name}: centre column {ds.attrs['centre_column']}, lambda_full {float(ds['lambda_full_km'].mean()):.1f} km -> {path}")
    with xr.open_dataset(path) as ds:
        datasets[name] = ds.load()
lambda_z_tables(datasets.values(), args.background)

sns.set_theme(context="paper", font_scale=2.0, style="whitegrid")
fig, ax = plt.subplots(1, 1, figsize=(5, 10))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(RUNS)))
ds = datasets["P26"]
ax.errorbar(ds["phase_lag"], ds["altitude"], xerr=ds["phase_lag_unc"], fmt="o-", color="black", label="S0",
            markersize=8, linewidth=3, capsize=3, elinewidth=1.5, zorder=20)
for i, name in enumerate(RUNS[1:], 1):
    ds = datasets[name]
    ax.errorbar(ds["phase_lag"], ds["altitude"], xerr=ds["phase_lag_unc"], fmt="s-", color=colors[i],
                label=name, markersize=6, linewidth=2, capsize=2, elinewidth=1, alpha=0.8, zorder=10 - i)
ax.axvline(0, color="gray", linestyle="-", linewidth=0.5)
ax.axhline(EXOBASE_ALT_KM, color=COLOR_EXOBASE, linestyle=":", linewidth=2.2, alpha=0.9, zorder=2)
ax.text(0.97, EXOBASE_ALT_KM + 4.0, f" Exobase (~{int(EXOBASE_ALT_KM)} km)", transform=ax.get_yaxis_transform(),
        fontsize=15, color=COLOR_EXOBASE, va="bottom", ha="right")
ax.set_xlabel("Phase Lag (wave periods)", fontsize=24)
ax.set_ylabel("Altitude (km)", fontsize=24)
ax.tick_params(axis="both", labelsize=20)
ax.legend(fontsize=18, loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
path = output_dir("figures") / f"figure5c_vertical_phase_lag_{args.background}.png"
fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print(f"Saved {path}")
