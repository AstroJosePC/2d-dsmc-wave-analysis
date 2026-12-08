"""
Figure 4 right panel
Coherent density amplitude A_c = |Z| (lock-in at the forcing frequency, symmetric pairs of columns averaged over
forcing cycles 4-5) against signed distance from the source edge at r - R_M ~ 320, 230, 150 km, for S4-S6.
Background: azimuthal mean over the 17 pre-forcing outputs. The reductions are cached in outputs/analysis/.
Writes outputs/figures/figure4c_symmetric_lockin_attenuation_runs.{png,pdf}.
"""

import matplotlib.pyplot as plt

from helper_funcs import cached_lockin_reduction, output_dir, plot_attenuation_panels

reductions = {}
for name in ("S4", "S5", "S6"):
    red = cached_lockin_reduction(name)
    reductions[int(red["n_azi"])] = red

fig = plot_attenuation_panels(reductions)
stem = output_dir("figures") / "figure4c_symmetric_lockin_attenuation_runs"
fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
plt.close(fig)
print(f"Saved {stem.with_suffix('.png')} and .pdf")
