"""
Figure 7 and SI Figure S2
Figure 7: maximum normalized growth G_max at ~320 km against N_phi for S1-S6, with the Eq. 10 fit
G_max = G_inf - B/N_phi, its conditional 95% band (Student-t, n - 2 dof) and the 1D references (T23, P26).
Growth per forced column with the azimuthal-mean pre-forcing background and the nearest radial cell
(helper_funcs.GROWTH_RECIPE); the per-run growth is cached in outputs/analysis/.
SI Figure S2: per-column growth profiles for S1-S6 (2 x 3 grid, colour = |distance from centre|) from the 2024
per-column peak table data/2d_growth_peak_data.parquet, which is what the published figure shows, with the P26
profile data/2d_spherical_growth_profiles.pkl.
Writes outputs/figures/figure7_growth_resolution.{png,pdf}, outputs/tables/table_figure7_fit.csv and
outputs/figures/figureS2_growth_profiles_runs_frozen2024.{png,pdf}.
"""

import pickle
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize
from scipy.signal import savgol_filter

from helper_funcs import (DATA_DIR, T23_GROWTH_MAX, TIAN_ALTITUDES, TIAN_GROW, fit_band, fit_inverse_n, fit_summary,
                          gmax_table, last_cycle_profiles, output_dir, p26_reference)

# --- Figure 7 ---------------------------------------------------------------------------------------------------------
LEVEL = 0.95
DIST = "t"
COLORS = dict(points="#1f77b4", fit="red", t23="black", p26="green")
LS = dict(fit="-", t23=(0, (6, 3)), p26=(0, (8, 3, 1.5, 3)))
RC = {"font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": "black", "axes.linewidth": 1.3,
      "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
      "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 5, "ytick.major.size": 5,
      "xtick.color": "black", "ytick.color": "black", "axes.labelcolor": "black", "text.color": "black",
      "pdf.fonttype": 42}

gmax = gmax_table(last_cycle_profiles())
popt, pcov = fit_inverse_n(gmax["N_phi"], gmax["G_max"])
fit = fit_summary(gmax, popt, pcov, level=LEVEL, dist=DIST)
p26 = p26_reference()
t23 = float(T23_GROWTH_MAX)
pd.DataFrame([{**fit, "T23": t23, "P26": p26}]).to_csv(output_dir("tables") / "table_figure7_fit.csv", index=False,
                                                       float_format="%.6g")
print(gmax[["Simulation", "N_phi", "G_max", "alt_at_max_km", "n_columns"]].to_string(index=False, float_format="%.4f"))
print(f"G_inf = {fit['A']:.4f} +- {fit['A_err']:.4f} (95% t: {fit['A_lo']:.3f}-{fit['A_hi']:.3f}); "
      f"B = {fit['B']:.1f} +- {fit['B_err']:.1f}; R^2 {fit['r2']:.3f}; T23 {t23:.4f}, P26 {p26:.4f}")

with plt.style.context("default"), plt.rc_context(RC):
    fig, ax = plt.subplots(figsize=(10, 6.92))
    x_fit = np.linspace(gmax["N_phi"].min(), gmax["N_phi"].max(), 200)
    y_fit, y_lo, y_hi = fit_band(x_fit, popt, pcov, LEVEL, DIST, n_points=len(gmax))
    ax.scatter(gmax["N_phi"], gmax["G_max"], s=200, color=COLORS["points"], label="2D growth maxima", zorder=5)
    ax.plot(x_fit, y_fit, color=COLORS["fit"], ls=LS["fit"], lw=2.5, label=r"Empirical fit: $G_\infty - B/N_\phi$",
            zorder=4)
    ax.fill_between(x_fit, y_lo, y_hi, color=COLORS["fit"], alpha=0.17, lw=0,
                    label=f"Conditional {int(LEVEL * 100)}% fit band")
    ax.axhline(t23, color=COLORS["t23"], ls=LS["t23"], lw=2.5, label="1D Cartesian (T23)")
    ax.axhline(p26, color=COLORS["p26"], ls=LS["p26"], lw=2.5, label="P26: historical fifth-cycle maximum")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(r"Number of azimuthal cells $N_\phi$")
    ax.set_ylabel(r"$G_{\max}$")
    ax.legend(loc="lower right", fontsize=15, framealpha=1, edgecolor="0.7", handlelength=2.8)
    fig.tight_layout()
stem = output_dir("figures") / "figure7_growth_resolution"
fig.savefig(stem.with_suffix(".pdf"))
fig.savefig(stem.with_suffix(".png"), dpi=260)
plt.close(fig)
print(f"Saved {stem.with_suffix('.png')} and .pdf")

# SI Figure S2: run Figure_S2_verified.py (same verified inputs).
