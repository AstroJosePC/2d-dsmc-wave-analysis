"""
Figure 6 right panel: distance from the source edge against horizontal phase lag for S2-S6, and the per-run
horizontal wavelengths behind the Table 4 "lambda_h excess" column.

    python figures/Figure_6_right_panel.py [--recompute]

Per run, at the cell nearest 230 km, with the left and right edge columns averaged: three-pass phase lags against
distance and lambda_h = 1 / slope of an orthogonal-distance fit for distance <= 300 km
(helper_funcs.horizontal_phase_lags, fit_wavelength). Background: azimuthal column 0, minimum-MAD window. S1 is
skipped. The S6 lambda_h of this averaged-edge fit is not the quoted 450 +- 14 km, which comes from the S6
per-column analysis of Figures_S4_S5_S6.py. Writes
    outputs/analysis/figure6b_horizontal_phase_lag.npz       per-run distances and lags (cache)
    outputs/tables/table_lambda_h_averaged.csv                 lambda_h per run, excess over S6
    outputs/figures/figure6b_horizontal_phase_lag_runs.{png,pdf}
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from helper_funcs import MAX_DISTANCE_KM, N_PHI, fit_wavelength, horizontal_phase_lags, load_run, output_dir

RUNS = ("S2", "S3", "S4", "S5", "S6")
RUN_LABEL = {N_PHI[name]: name for name in RUNS}
FIELDS = ("n_azi", "distances", "phase_lags", "dt_periods", "d_phi_km")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--recompute", action="store_true", help="rerun the analysis even if the cache exists")
args = ap.parse_args()

cache = output_dir("analysis") / "figure6b_horizontal_phase_lag.npz"
if cache.exists() and not args.recompute:
    d = np.load(cache, allow_pickle=False)
    runs = [{f: (d[f"{k}_{f}"] if d[f"{k}_{f}"].ndim else d[f"{k}_{f}"].item()) for f in FIELDS} for k in d["keys"]]
else:
    runs, arrays = [], {}
    for name in RUNS:
        res = horizontal_phase_lags(load_run(name), f"{N_PHI[name]} azi", N_PHI[name])
        r = dict(n_azi=int(res["n_azi"]), distances=np.asarray(res["distances"]), phase_lags=np.asarray(res["phase_lags"]),
                 dt_periods=float(res["dt_periods"]), d_phi_km=float(res["d_phi_km"]))
        print(f"{name}: phase lag range 0 - {r['phase_lags'][-1]:.3f} periods", flush=True)
        runs.append(r)
        arrays.update({f"n{r['n_azi']}_{f}": r[f] for f in FIELDS})
    np.savez(cache, keys=np.array([f"n{r['n_azi']}" for r in runs]), max_distance_km=MAX_DISTANCE_KM, **arrays)
    print(f"Cached {cache}")

rows = []
for r in runs:
    w = fit_wavelength({"label": RUN_LABEL[r["n_azi"]], **r})
    rows.append({"run": RUN_LABEL[r["n_azi"]], "n_phi": r["n_azi"], "d_phi_230_km": r["d_phi_km"],
                 "n_points": w["n_points"], "lambda_h_km": w["wavelength_km"], "lambda_h_err_km": w["wavelength_err_km"]})
df = pd.DataFrame(rows)
df["excess_vs_S6_percent"] = 100.0 * (df["lambda_h_km"] / float(df.loc[df["run"] == "S6", "lambda_h_km"].iloc[0]) - 1.0)
table = output_dir("tables") / "table_lambda_h_averaged.csv"
df.to_csv(table, index=False, float_format="%.4f")
print(df.to_string(index=False, float_format="%.2f"))
print(f"Saved {table}")

sns.set_theme(context="paper", font_scale=2.0, style="whitegrid")
fig, ax = plt.subplots(figsize=(7, 7))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(runs)))
for i, res in enumerate(runs):
    mask = res["distances"] <= MAX_DISTANCE_KM
    ax.errorbar(res["phase_lags"][mask], res["distances"][mask], xerr=res["dt_periods"], yerr=res["d_phi_km"] / 2,
                fmt="o-", lw=2, markersize=5, capsize=3, capthick=1.2, color=colors[i], ecolor=colors[i], alpha=0.8,
                label=RUN_LABEL[res["n_azi"]])
ax.set_xlabel("Phase Lag (periods)", fontsize=20)
ax.set_ylabel("Distance from wedge edge (km)", fontsize=20)
ax.grid(alpha=0.5)
ax.set_xlim(0, None)
ax.set_ylim(0, 330)
ax.legend(fontsize=11, loc="lower right")
ax.tick_params(axis="both", labelsize=18)
plt.tight_layout()
stem = output_dir("figures") / "figure6b_horizontal_phase_lag_runs"
fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
plt.close(fig)
print(f"Saved {stem.with_suffix('.png')} and .pdf")
