"""
Figure 4 left and center panel (S6): lateral propagation of the density perturbation outside the source.

    python figures/Figure_4_left_center_panel.py [--max-dist 420] [--snapshot-x-max 400]

The space-time figure and the averaged altitude-distance snapshot with the mean free path overlay of the
previous version of this script (--snapshot-averaged --overlay-mfp):
  * background = azimuthal column 0 over the minimum-MAD pre-forcing window (get_background_profiles);
  * distance from the forcing edge = cell offset x mean cell width at 100 km altitude (r = 3390 + 100 km),
    the two sides averaged symmetrically (left column jL - k with right column jR + 1 + k);
  * (a) relative density perturbation at the cell nearest 230 km, from 5 outputs before forcing starts to
    1000 s after the snapshot time; dashed lines at forcing start and at the snapshot;
  * (b) the snapshot at the last forcing output minus 60 outputs (t ~ 7,900 s), 150-320 km, both sides
    interpolated onto one distance grid (one cell inside the source included) and averaged, with the
    pre-forcing mean free path overlaid and the nominal exobase marked.
The mean free path is the pre-forcing S6 profile of helper_funcs.cached_transport_profiles (the solver's own
field averaged over the 17 pre-forcing outputs and all azimuthal cells).
The panel letters, the shared colour bar and the "lambda_mfp(r)" label of the published figure were added
during layout. Writes outputs/figures/figure4a_space_time_S6.png and figure4b_snapshot_S6.png.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.interpolate import interp1d

from optimized_loader import OptimizedDSMCDataProcessor
from helper_funcs import cached_transport_profiles, output_dir, run_path

RUN = "S6"
MARS_RADIUS_M = 3390e3  # as the original script
EXOBASE_ALTITUDE_KM = 230.0
VMIN, VMAX = -0.15, 0.15


def configure_perturbation_colorbar(colorbar, vmin, vmax):
    ticks = np.linspace(vmin, vmax, 7)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{tick:.2f}" for tick in ticks])
    colorbar.set_label(r"$(n - n_0)/n_0$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--altitude", type=float, default=230.0)
    ap.add_argument("--max-dist", type=float, default=420.0, help="largest distance shown in (a) [km]")
    ap.add_argument("--plot-padding", type=float, default=1000.0, help="time shown after the snapshot [s]")
    ap.add_argument("--snapshot-alt-min", type=float, default=150.0)
    ap.add_argument("--snapshot-alt-max", type=float, default=320.0)
    ap.add_argument("--snapshot-x-max", type=float, default=400.0, help="largest distance shown in (b) [km]")
    args = ap.parse_args()
    sns.set_theme(context="paper", font_scale=2.0, style="ticks")

    processor = OptimizedDSMCDataProcessor(str(run_path(RUN)))
    processor.load_parameters()
    processor.load_data()
    start_idx, end_idx = processor.get_wave_time_indices()
    end_idx -= 60  # as the original: the snapshot sits 60 outputs before the forcing ends
    background_density = processor.get_background_profiles()["density"]
    osc_cols = processor.compute_osc_cols()
    jL, jR = osc_cols[0], osc_cols[-1]

    density_cube = processor.density_data
    altitudes = processor.params.radial_cells
    time = processor.params.time
    n_time, n_r, n_phi = density_cube.shape

    dphi = np.diff(np.deg2rad(processor.params.azi_edges))
    azi_edges_km = np.cumsum(np.insert((MARS_RADIUS_M + 100e3) * dphi, 0, 0)) / 1e3
    mean_cell_width = np.mean(np.diff(azi_edges_km))

    max_cells_outward = min(jL, n_phi - 1 - jR)
    cell_offsets = np.arange(0, max_cells_outward + 1, 1)  # cells are > 2 km: every cell
    distances_km = cell_offsets * mean_cell_width
    keep = distances_km <= args.max_dist
    cell_offsets, distances_km = cell_offsets[keep], distances_km[keep]

    rho0 = background_density[:, None]
    amp_cube = (density_cube - rho0) / rho0  # (time, n_r, n_phi)
    amp_out = np.full((n_time, n_r, len(distances_km)), np.nan)
    for d, k in enumerate(cell_offsets):
        amp_out[:, :, d] = 0.5 * (amp_cube[:, :, jL - k] + amp_cube[:, :, jR + 1 + k])

    # (a) space-time at the target altitude
    r_idx = int(np.argmin(np.abs(altitudes - args.altitude)))
    end_plot = min(end_idx + int(np.ceil(args.plot_padding / (time[2] - time[1]))), len(time))
    fig, ax = plt.subplots(figsize=(12, 10))
    pcm = ax.pcolormesh(time[start_idx - 5: end_plot], distances_km, amp_out[start_idx - 5: end_plot, r_idx, :].T,
                        cmap="RdBu_r", shading="auto", vmin=VMIN, vmax=VMAX)
    ax.axvline(x=time[start_idx], color="k", linestyle="--", linewidth=2.0)
    ax.axvline(x=time[end_idx], color="k", linestyle="--", linewidth=2.0)
    ax.set_xlabel("Time (s)", fontsize=24)
    ax.set_ylabel("Distance from forcing edge (km)", fontsize=24)
    ax.tick_params(axis="both", labelsize=20)
    configure_perturbation_colorbar(fig.colorbar(pcm, ax=ax), VMIN, VMAX)
    plt.tight_layout()
    path_a = output_dir("figures") / f"figure4a_space_time_{RUN}.png"
    fig.savefig(path_a, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"(a) {altitudes[r_idx]:.1f} km, t = {time[start_idx - 5]:.0f}-{time[end_plot - 1]:.0f} s, "
          f"distances 0-{distances_km[-1]:.0f} km in {mean_cell_width:.2f} km steps\nSaved {path_a}")

    # (b) altitude-distance snapshot, both sides averaged
    snapshot = amp_cube[end_idx]
    alt_mask = (altitudes >= args.snapshot_alt_min) & (altitudes <= args.snapshot_alt_max)
    alt_plot, snapshot = altitudes[alt_mask], snapshot[alt_mask]
    azi_centers_km = 0.5 * (azi_edges_km[:-1] + azi_edges_km[1:])
    left_edge_km, right_edge_km = azi_edges_km[jL], azi_edges_km[jR + 1]
    azi_mask = (azi_centers_km >= left_edge_km - args.snapshot_x_max) & \
               (azi_centers_km <= right_edge_km + args.snapshot_x_max)
    azi_centers_km, snapshot = azi_centers_km[azi_mask], snapshot[:, azi_mask]

    cell = mean_cell_width
    mask_left = azi_centers_km < left_edge_km + cell
    mask_right = azi_centers_km > right_edge_km - cell
    dist_left = left_edge_km - azi_centers_km[mask_left]
    dist_right = azi_centers_km[mask_right] - right_edge_km
    data_left, data_right = snapshot[:, mask_left], snapshot[:, mask_right]
    dist_max = min(dist_left.max(), dist_right.max())
    dist_edges = np.arange(-cell, dist_max + cell, cell)
    dist_common = 0.5 * (dist_edges[:-1] + dist_edges[1:])
    sl, sr = np.argsort(dist_left), np.argsort(dist_right)
    data_avg = np.zeros((alt_plot.size, dist_common.size))
    for i in range(alt_plot.size):
        left = interp1d(dist_left[sl], data_left[i, sl], bounds_error=False, fill_value=np.nan)(dist_common)
        right = interp1d(dist_right[sr], data_right[i, sr], bounds_error=False, fill_value=np.nan)(dist_common)
        data_avg[i] = np.nanmean([left, right], axis=0)

    tr = cached_transport_profiles(RUN)
    mfp = interp1d(tr["altitude_km"], tr["mean_free_path_m"] / 1e3, bounds_error=False,
                   fill_value="extrapolate")(alt_plot)

    fig, ax = plt.subplots(figsize=(7, 10))
    pcm = ax.pcolormesh(dist_common, alt_plot, data_avg, cmap="RdBu_r", shading="nearest", vmin=VMIN, vmax=VMAX)
    ax.plot(mfp, alt_plot, "w-", linewidth=4.0, zorder=10)
    ax.plot(mfp, alt_plot, "k--", linewidth=2.0, label=r"$\lambda_{\mathrm{mfp}}(z)$", zorder=11)
    ax.axhline(EXOBASE_ALTITUDE_KM, color="#555555", linestyle=":", linewidth=1.8, alpha=0.9, label="Nominal exobase")
    ax.set_xlabel("Distance from forcing edge (km)", fontsize=22)
    ax.set_ylabel("Altitude (km)", fontsize=22)
    ax.set_xlim(-cell, None)
    ax.tick_params(axis="both", labelsize=20)
    ax.legend(loc="lower right", fontsize=12, framealpha=0.9)
    cbar = fig.colorbar(pcm, ax=ax)
    configure_perturbation_colorbar(cbar, VMIN, VMAX)
    cbar.ax.tick_params(labelsize=18)
    plt.tight_layout()
    path_b = output_dir("figures") / f"figure4b_snapshot_{RUN}.png"
    fig.savefig(path_b, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"(b) snapshot at t = {time[end_idx]:.1f} s (output {end_idx})\nSaved {path_b}")


if __name__ == "__main__":
    main()
