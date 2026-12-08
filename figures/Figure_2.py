"""
Figure 2 (S6)
Relative density perturbation near 230 km at the source centre (middle forced column) and just outside the source
edges (mean of the first unforced columns on either side), against time since forcing onset.
Background: azimuthal column 0 over the minimum-MAD pre-forcing window (get_background_profiles).
Writes outputs/figures/figure2_centre_edge_timeseries_S6.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from helper_funcs import load_run, output_dir

TARGET_ALT_KM = 230.0  # nominal exobase
PAD_SECONDS = 660.0  # extra time shown before onset and after forcing end
C_CENTER = "#1b3a6b"  # dark blue: centreline
C_OUTER = "#e08214"  # orange: outer edge (first unforced cell)

sns.set_theme(context="paper", font_scale=1.3, style="ticks")
processor = load_run("S6")

start_idx, end_idx = processor.get_wave_time_indices()
bg_density = processor.get_background_profiles()["density"]
osc_cols = processor.compute_osc_cols()
jL, jR = osc_cols[0], osc_cols[-1]
center_col = (jL + jR) // 2
print(f"forced columns {jL}-{jR} ({jR - jL + 1}), centre {center_col}, outer edge ({jL - 1}, {jR + 1})")

altitudes = processor.params.radial_cells
time = processor.params.time
alt_idx = int(np.argmin(np.abs(altitudes - TARGET_ALT_KM)))
bg0 = bg_density[alt_idx]
amp = (processor.density_data[:, alt_idx, :] - bg0) / bg0  # (time, n_phi)
center_series = amp[:, center_col]
outer_series = 0.5 * (amp[:, jL - 1] + amp[:, jR + 1])

t_rel = time - time[start_idx]
t_force = time[end_idx] - time[start_idx]

fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axvspan(0, t_force, color="0.85", alpha=0.5, zorder=0, label="Forcing on")
ax.axvline(0, color="0.4", linestyle=":", linewidth=1.0, zorder=1)
ax.axvline(t_force, color="0.4", linestyle=":", linewidth=1.0, zorder=1)
ax.axhline(0, color="0.6", linewidth=0.8, zorder=0)
ax.plot(t_rel, center_series, color=C_CENTER, linestyle="-", linewidth=1.3, label="Centerline")
ax.plot(t_rel, outer_series, color=C_OUTER, linestyle="--", linewidth=1.3, label="Outer edge")
ax.set_xlim(-PAD_SECONDS, t_force + PAD_SECONDS)
ax.set_xlabel("Time since forcing onset (s)")
ax.set_ylabel(r"$(n - n_0)/n_0$")
ax.set_title(f"Altitude = {altitudes[alt_idx]:.0f} km  |  outer edge (just outside forcing)", loc="left",
             fontsize="small")
ax.legend(loc="upper left", frameon=True, fontsize="small")
sns.despine()
fig.tight_layout()
path = output_dir("figures") / "figure2_centre_edge_timeseries_S6.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"centre min/max {center_series.min():.4f}/{center_series.max():.4f}, "
      f"edge min/max {outer_series.min():.4f}/{outer_series.max():.4f}\nSaved {path}")
