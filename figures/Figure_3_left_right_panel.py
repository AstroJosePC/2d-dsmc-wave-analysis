"""
Figure 3 left and right panel (S6)
(a) density-amplitude growth with altitude at the source centre and edges, with the 1D Cartesian (T23) and
    1D spherical references;
(b) cycle-averaged temperature perturbation <dT> and its least-squares slopes, with the 9.4 K/H0 T23 line.
Growth: azimuthal-mean pre-forcing background, base/top at the cells nearest 150 / 320 km, median over the last
2 forcing cycles. The Table 2 numbers are written by Tables.py.
Writes outputs/figures/Figure_3_combined.png.
"""

import matplotlib.pyplot as plt

from helper_funcs import (GROWTH_RECIPE, cached_growth, cached_temperature_last_cycle, centre_and_edge_growth,
                          output_dir, plot_figure3_manuscript)

growth_summary = centre_and_edge_growth(cached_growth("S6", **GROWTH_RECIPE), n_last_peaks=2)
temp_s6 = cached_temperature_last_cycle("S6")
temp_1d = cached_temperature_last_cycle("P26")

fig = plot_figure3_manuscript(growth_summary, temp_s6, temp_1d, figsize=(12, 6))
for ax in fig.axes:
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    ax.legend(loc="lower right", fontsize=10, framealpha=.95)
fig.axes[0].set_xlabel("G(z): normalized relative-density peak", fontsize=14)
fig.tight_layout()
path = output_dir("figures") / "Figure_3_combined.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
plt.close(fig)
print(f"Saved {path}")
