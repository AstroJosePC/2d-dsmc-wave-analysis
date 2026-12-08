"""
S6 coupled MAX_DISTANCE_KM sweep for the horizontal wavelength.

Companion to s6_baseline_crosscheck.py. That script FROZE the measurement (one
300 km retrieval) and only swept the *fit window* (BASELINES) over the fixed
per-column lags. This script asks the complementary question the user posed:
what happens if we set MAX_DISTANCE_KM = B and actually RE-RUN the retrieval for
each B, so the number of measured/sampled columns AND the shared internal time
window grow with the baseline?

Why this is a genuinely different test:
  - process_horizontal_at_altitude() measures columns going OUTWARD from each
    wedge edge into the surrounding domain. num_steps = ceil(MAX_DISTANCE_KM /
    d_phi). So raising MAX adds farther columns (more points), it does NOT run
    into the wedge width -- it runs into the domain boundary.
  - The retrieval builds a SHARED global time window:
        global_end = min(window_ends.max(), time[-1])
    window_ends grows with each column's phase delay, so the farthest column
    sets global_end. Adding far columns pushes global_end later (until it clamps
    at the end of the simulation) and thus shifts the masked waveforms and the
    time_in_periods normalization used by the RMS optimizer for EVERY column.
    => coupling MAX to B can move the near-column lags, not just add points.

So we run two sweeps and overlay them:
  (A) COUPLED:          MAX_DISTANCE_KM = B, re-run retrieval, fit ALL points.
  (B) FIT-WINDOW-ONLY:  one retrieval at the largest MAX, fit over cutoff <= B
                        (this is the s6_baseline_crosscheck.py logic, extended
                        past 300 km for a like-for-like comparison).

If (A) and (B) coincide, then measuring more points adds nothing beyond changing
the fit window. If they diverge -- especially past 300 km where the phase lag
approaches the ~0.68 P ceiling and saturates -- then extending the measurement
genuinely changes lambda_h, which is the ceiling-inflation mechanism.

No production code is modified. Run headless:
    /Users/josepc/miniforge/bin/python3 s6_max_distance_sweep.py           # full sweep (caches npz)
    /Users/josepc/miniforge/bin/python3 s6_max_distance_sweep.py --replot  # redraw figure from cache
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

import compare_horizontal_phase_lag_profiles as chp
from optimized_loader import OptimizedDSMCDataProcessor
from helper_funcs import detect_wave_period

S6_PATH = r"Z:\ArchiveSims\Results_20240722_041906.318"

# Retrievable phase-lag ceiling from the synthetic validation (wave periods).
CEILING_PERIODS = 0.68

# Below 300 km sweep finely; above 300 km step coarser. Actual list is trimmed
# to what the domain allows after we know the wedge edges and d_phi.
CANDIDATE_BASELINES = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800]

FIG_PATH = chp.FIG_OUTPUT_DIR / "s6_max_distance_sweep.png"
FIG_PDF = FIG_PATH.with_suffix(".pdf")
FIG_MIN_PATH = chp.FIG_OUTPUT_DIR / "s6_max_distance_sweep_minimal.png"
FIG_MIN_PDF = FIG_MIN_PATH.with_suffix(".pdf")
RESULTS_NPZ = chp.FIG_OUTPUT_DIR / "s6_max_distance_sweep_results.npz"

# Restrict the figure to the interpretable window (<= 800 km). The domain-edge
# probe (B ~ 9400 km) is a deliberately-broken sanity anchor -- it stays in the
# printed table but would blow the y-axis out to ~25000 km if plotted.
PLOT_CAP = 800

# Paul Tol high-contrast palette (colorblind-safe).
TOL_BLUE = "#004488"
TOL_YELLOW = "#DDAA33"
TOL_RED = "#BB5566"

# Journal-style rcParams (white background, small sans-serif, outward ticks);
# applied via rc_context so the seaborn theme set on chp import never leaks in.
JOURNAL_RC = {
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "0.15",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.top": False,
    "ytick.right": False,
}


def run_retrieval_at_max(processor, period, bg, time, wave_start, wave_end, d_phi_km, max_km):
    """Set chp.MAX_DISTANCE_KM = max_km, run both edges, return combined arrays.

    Restores the production global on exit. Returns
    (distances, lags, temporal_unc, spatial_unc).
    """
    saved = chp.MAX_DISTANCE_KM
    try:
        chp.MAX_DISTANCE_KM = max_km
        rl = chp.process_horizontal_at_altitude(
            processor, chp.REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end, direction="left"
        )
        rr = chp.process_horizontal_at_altitude(
            processor, chp.REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end, direction="right"
        )
    finally:
        chp.MAX_DISTANCE_KM = saved

    # Combine left + right exactly as production main() does.
    d = np.concatenate([rl["distances_km"], rr["distances_km"][1:]])
    l = np.concatenate([rl["phase_lags"], rr["phase_lags"][1:]])
    u = np.concatenate([rl["uncertainties"], rr["uncertainties"][1:]])
    s = np.full(len(d), d_phi_km)
    s[0] = 0.0
    return d, l, u, s


def fit_all(d, l, u, s):
    """Fit lambda_h over ALL supplied points; also return slope/intercept/max_lag."""
    lam, lam_err, n_pts, chi2 = chp.compute_wavelength_with_uncertainty(d, l, u, s)
    valid = (l > 0.001) & (u > 0) & (s > 0)
    slope = intercept = max_lag = max_dist = np.nan
    if np.sum(valid) >= 3:
        slope, intercept, _, _ = chp.odr_linregress(d[valid], l[valid], s[valid], u[valid])
        max_lag = l[valid].max()
        max_dist = d[valid].max()
    return lam, lam_err, int(n_pts), chi2, slope, intercept, max_lag, max_dist


def fit_over_cutoff(d, l, u, s, cutoff_km):
    """Fit lambda_h over points with distance <= cutoff_km (fit-window-only)."""
    mask = d <= cutoff_km
    return fit_all(d[mask], l[mask], u[mask], s[mask])


def split_left_right(d, l):
    """Split the combined production arrays back into (left, right) series.

    run_retrieval_at_max() concatenates [left, right[1:]], so the single index
    where distance decreases marks the left/right boundary.
    """
    step = np.where(np.diff(d) < 0)[0]
    k = int(step[0]) + 1 if step.size else len(d)
    return (d[:k], l[:k]), (d[k:], l[k:])


def plot_lag_points(ax, big_d, big_l, cutoff_km=300.0):
    """Panel (a) data points: marker shape = wedge side, fill = used/excluded."""
    (dL, lL), (dR, lR) = split_left_right(big_d, big_l)
    for dd, ll, mk, ms, side in ((dL, lL, "o", 3.5, "left"), (dR, lR, "^", 4.0, "right")):
        u = dd <= cutoff_km
        ax.plot(dd[u], ll[u], mk, ms=ms, color="0.15", ls="none", zorder=5,
                label=f"{side} of wedge")
        ax.plot(dd[~u], ll[~u], mk, ms=ms, mfc="white", mec="0.6", ls="none",
                zorder=4)
    # Proxy entry so the open (excluded) style is explained once for both shapes.
    ax.plot([], [], "o", ms=3.5, mfc="white", mec="0.6", ls="none",
            label=rf"open: excluded ($x > {cutoff_km:.0f}$ km)")


def make_figure(res):
    """Two-panel journal-style figure from the cached sweep results.

    (a) Phase lags from the deepest plotted re-retrieval, with three
        representative ODR fits: shortest baseline, adopted 300 km, deepest.
        Points beyond the adopted 300 km reach are drawn open/gray.
    (b) Retrieved lambda_h vs baseline B for both sweep modes, with the
        adopted value drawn as a +/-1-sigma band and the regime where the
        maximum lag exceeds the ~0.68 P retrieval ceiling shaded.
    """
    B = np.asarray(res["baselines"], dtype=float)
    keep = B <= PLOT_CAP
    B = B[keep]
    lam_c = np.asarray(res["coupled_lam"], dtype=float)[keep]
    err_c = np.asarray(res["coupled_err"], dtype=float)[keep]
    maxlag_c = np.asarray(res["coupled_maxlag"], dtype=float)[keep]
    slope_c = np.asarray(res["coupled_slope"], dtype=float)[keep]
    icpt_c = np.asarray(res["coupled_intercept"], dtype=float)[keep]
    lam_f = np.asarray(res["fitwin_lam"], dtype=float)[keep]
    big_d = np.asarray(res["big_d"], dtype=float)
    big_l = np.asarray(res["big_l"], dtype=float)

    i300 = int(np.argmin(np.abs(B - 300.0)))
    lam300, err300 = lam_c[i300], err_c[i300]
    crossed = B[np.isfinite(maxlag_c) & (maxlag_c >= CEILING_PERIODS)]
    ceil_cross = float(crossed.min()) if crossed.size else None

    mm = 1.0 / 25.4  # AGU two-column width is ~180 mm
    with plt.rc_context(JOURNAL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180 * mm, 82 * mm))
        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # ----- (a) phase lags + representative fits -----
        plot_lag_points(ax1, big_d, big_l)

        # The shortest-baseline fit is omitted here: over 0-100 km it is visually
        # indistinguishable from the adopted line; panel (b) carries that story.
        rep = [
            (300.0, TOL_BLUE, "-", 1.5, ", adopted"),
            (float(B.max()), TOL_RED, (0, (2, 2)), 1.0, ""),
        ]
        for b_sel, color, ls, lw, tag in rep:
            j = int(np.argmin(np.abs(B - b_sel)))
            if not np.isfinite(slope_c[j]):
                continue
            xl = np.linspace(0.0, B[j], 50)
            ax1.plot(xl, slope_c[j] * xl + icpt_c[j], color=color, ls=ls, lw=lw,
                     zorder=6,
                     label=rf"fit $B={B[j]:.0f}$ km{tag}: $\lambda_h={lam_c[j]:.0f}$ km")

        ax1.axhline(CEILING_PERIODS, color="0.4", lw=0.9, ls=":", zorder=3)
        ax1.text(0.985, CEILING_PERIODS + 0.02,
                 rf"retrieval ceiling ($\tau = {CEILING_PERIODS}\,P$)",
                 transform=ax1.get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=7, color="0.4")

        ax1.set_xlabel("Distance from wedge edge, $x$ (km)")
        ax1.set_ylabel(r"Phase lag, $\tau$ (wave periods)")
        ax1.legend(loc="upper left", handlelength=1.9, borderaxespad=0.4)
        ax1.text(-0.16, 1.0, "(a)", transform=ax1.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        # ----- (b) retrieved lambda_h vs baseline -----
        if ceil_cross is not None:
            span_hi = B.max() * 1.04
            ax2.axvspan(ceil_cross, span_hi, color="0.93", zorder=0)
            ax2.text((ceil_cross + span_hi) / 2.0, 0.97,
                     "beyond lag ceiling\n" + r"($\tau_\mathrm{max} > %.2f\,P$)" % CEILING_PERIODS,
                     transform=ax2.get_xaxis_transform(), ha="center", va="top",
                     fontsize=7, color="0.35")

        ax2.axhspan(lam300 - err300, lam300 + err300, color=TOL_BLUE, alpha=0.12,
                    zorder=1,
                    label=rf"adopted: $\lambda_h = {lam300:.0f} \pm {err300:.0f}$ km")
        ax2.axhline(lam300, color=TOL_BLUE, lw=0.8, alpha=0.7, zorder=1)

        ax2.plot(B, lam_f, marker="s", ms=3, color="0.55", lw=0.9, ls=(0, (4, 2)),
                 zorder=3, label=r"re-fit only (fixed retrieval, $x \leq B$)")
        ax2.errorbar(B, lam_c, yerr=err_c, fmt="o-", color="0.1", ms=4, lw=1.1,
                     elinewidth=0.9, capsize=2, zorder=4,
                     label="re-measured (retrieval reach $= B$)")
        ax2.plot([300.0], [lam300], "o", ms=9, mfc="none", mec=TOL_BLUE, mew=1.2,
                 zorder=5)

        ax2.set_xlabel("Baseline, $B$ (km)")
        ax2.set_ylabel(r"Retrieved $\lambda_h$ (km)")
        y0, y1 = ax2.get_ylim()
        ax2.set_ylim(y0 - 0.14 * (y1 - y0), y1)  # headroom for the legend
        handles, labels = ax2.get_legend_handles_labels()
        order = [2, 1, 0]  # re-measured, re-fit only, adopted band
        ax2.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="lower left", handlelength=1.9, borderaxespad=0.4)
        ax2.text(-0.16, 1.0, "(b)", transform=ax2.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        fig.tight_layout(w_pad=2.0)
        fig.savefig(FIG_PATH, dpi=400, bbox_inches="tight")
        fig.savefig(FIG_PDF, bbox_inches="tight")
        plt.close(fig)

    print(f"\nSaved figure: {FIG_PATH}")
    print(f"Saved vector: {FIG_PDF}")


def make_figure_minimal(res):
    """Second, reduced version: only the essential content, direct labels.

    (a) Phase lags + the single adopted ODR fit (no deep-fit overlay).
    (b) Retrieved lambda_h vs baseline B, coupled sweep only (the re-fit-only
        sweep is indistinguishable -- stated in the caption, not plotted).
    Legends are limited to the two point styles in (a); everything else is
    labeled in place.
    """
    B = np.asarray(res["baselines"], dtype=float)
    keep = B <= PLOT_CAP
    B = B[keep]
    lam_c = np.asarray(res["coupled_lam"], dtype=float)[keep]
    err_c = np.asarray(res["coupled_err"], dtype=float)[keep]
    maxlag_c = np.asarray(res["coupled_maxlag"], dtype=float)[keep]
    slope_c = np.asarray(res["coupled_slope"], dtype=float)[keep]
    icpt_c = np.asarray(res["coupled_intercept"], dtype=float)[keep]
    big_d = np.asarray(res["big_d"], dtype=float)
    big_l = np.asarray(res["big_l"], dtype=float)

    i300 = int(np.argmin(np.abs(B - 300.0)))
    lam300, err300 = lam_c[i300], err_c[i300]
    crossed = B[np.isfinite(maxlag_c) & (maxlag_c >= CEILING_PERIODS)]
    ceil_cross = float(crossed.min()) if crossed.size else None

    mm = 1.0 / 25.4
    with plt.rc_context(JOURNAL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180 * mm, 80 * mm))
        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # ----- (a) phase lags + adopted fit only -----
        plot_lag_points(ax1, big_d, big_l)

        xl = np.linspace(0.0, 300.0, 50)
        yfit = slope_c[i300] * xl + icpt_c[i300]
        ax1.plot(xl, yfit, color=TOL_BLUE, lw=1.5, zorder=6)
        ax1.text(315.0, yfit[-1] - 0.06,
                 rf"$\lambda_h = {lam300:.0f} \pm {err300:.0f}$ km",
                 color=TOL_BLUE, fontsize=8, ha="left", va="center")

        ax1.axhline(CEILING_PERIODS, color="0.4", lw=0.9, ls=":", zorder=3)
        ax1.text(0.985, CEILING_PERIODS + 0.02,
                 rf"retrieval ceiling ($\tau = {CEILING_PERIODS}\,P$)",
                 transform=ax1.get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=7, color="0.4")

        ax1.set_xlabel("Distance from wedge edge, $x$ (km)")
        ax1.set_ylabel(r"Phase lag, $\tau$ (wave periods)")
        ax1.legend(loc="upper left", handlelength=1.2, borderaxespad=0.4)
        ax1.text(-0.16, 1.0, "(a)", transform=ax1.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        # ----- (b) coupled sweep only, direct annotations -----
        if ceil_cross is not None:
            span_hi = B.max() * 1.04
            ax2.axvspan(ceil_cross, span_hi, color="0.93", zorder=0)
            ax2.text((ceil_cross + span_hi) / 2.0, 0.97,
                     "beyond lag ceiling\n" + r"($\tau_\mathrm{max} > %.2f\,P$)" % CEILING_PERIODS,
                     transform=ax2.get_xaxis_transform(), ha="center", va="top",
                     fontsize=7, color="0.35")

        ax2.axhspan(lam300 - err300, lam300 + err300, color=TOL_BLUE, alpha=0.12,
                    zorder=1)
        ax2.axhline(lam300, color=TOL_BLUE, lw=0.8, alpha=0.7, zorder=1)

        ax2.errorbar(B, lam_c, yerr=err_c, fmt="o-", color="0.1", ms=4, lw=1.1,
                     elinewidth=0.9, capsize=2, zorder=4)
        ax2.plot([300.0], [lam300], "o", ms=9, mfc="none", mec=TOL_BLUE, mew=1.2,
                 zorder=5)
        ax2.annotate(rf"adopted: $\lambda_h = {lam300:.0f} \pm {err300:.0f}$ km",
                     xy=(300.0, lam300 + err300), xytext=(330.0, lam300 + 55.0),
                     fontsize=8, color=TOL_BLUE, ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=TOL_BLUE, lw=0.7,
                                     shrinkA=2, shrinkB=2))

        ax2.set_xlabel("Baseline, $B$ (km)")
        ax2.set_ylabel(r"Retrieved $\lambda_h$ (km)")
        ax2.text(-0.16, 1.0, "(b)", transform=ax2.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        fig.tight_layout(w_pad=2.0)
        fig.savefig(FIG_MIN_PATH, dpi=400, bbox_inches="tight")
        fig.savefig(FIG_MIN_PDF, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved minimal figure: {FIG_MIN_PATH}")
    print(f"Saved minimal vector: {FIG_MIN_PDF}")


def replot():
    """Redraw both figures from the cached npz -- no data recompute."""
    if not RESULTS_NPZ.exists():
        raise SystemExit(f"No cached results at {RESULTS_NPZ}; run the full sweep first.")
    res = np.load(RESULTS_NPZ)
    make_figure(res)
    make_figure_minimal(res)


def main():
    print("=" * 72)
    print("S6 COUPLED MAX_DISTANCE_KM SWEEP (re-measure vs re-fit)")
    print("=" * 72)

    resolved = chp.resolve_simulation_path(S6_PATH)
    print(f"\nS6 path: {resolved}")

    processor = OptimizedDSMCDataProcessor(resolved)
    processor.load_parameters()
    processor.load_data()
    print(f"Density data shape (time, alt, azi): {processor.density_data.shape}")

    osc_cols = processor.compute_osc_cols()
    jL, jR = int(osc_cols[0]), int(osc_cols[-1])
    n_azi = processor.density_data.shape[2]
    print(f"Wedge edges: Left={jL}, Right={jR}, n_azi={n_azi}")

    time = processor.params.time
    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    bg = processor.get_background_profiles()

    radial_cells = processor.params.radial_cells
    target_alt_idx = np.argmin(np.abs(radial_cells - chp.REFERENCE_ALTITUDE_KM))
    center_col = int((jL + jR) / 2)

    wave_mask = (time >= wave_start) & (time <= wave_end)
    wave_times = time[wave_mask]
    wave_indices = np.where(wave_mask)[0]
    density_ts = processor.density_data[wave_indices, target_alt_idx, center_col]
    perturbation = (density_ts - bg["density"][target_alt_idx]) / bg["density"][target_alt_idx] * 100
    period, freq, _, _ = detect_wave_period(wave_times, perturbation)

    d_phi_km = chp.compute_horizontal_resolution(processor.params, chp.REFERENCE_ALTITUDE_KM)

    # Domain-limited max usable baseline (columns run OUTWARD to the domain edge).
    max_steps_left = jL                 # cols jL-1 .. 0
    max_steps_right = n_azi - 1 - jR    # cols jR+1 .. n_azi-1
    domain_max = min(max_steps_left, max_steps_right) * d_phi_km

    print("\n--- Gate 1 sanity checks ---")
    print(f"Detected period:        {period:.1f} s   (expect ~660 s)")
    print(f"Horizontal resolution:  {d_phi_km:.2f} km/cell   (expect ~22)")
    print(f"Steps available:        left={max_steps_left}, right={max_steps_right} cols")
    print(f"Domain-limited baseline:{domain_max:.0f} km (symmetric usable outward reach)")

    baselines = [b for b in CANDIDATE_BASELINES if b <= domain_max]
    if not baselines or max(baselines) < domain_max - 100:
        baselines.append(int(np.floor(domain_max)))  # always probe the domain edge
    print(f"Sweep baselines (km):   {baselines}")

    # ------------------------------------------------------------------
    # (A) COUPLED sweep: MAX = B, re-run retrieval, fit all measured points.
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("(A) COUPLED  -- MAX_DISTANCE_KM = B, retrieval re-run each B")
    print("=" * 72)
    header = f"{'MAX=B (km)':<12}{'lambda_h (km)':<20}{'n_pts':<8}{'max_dist':<11}{'max_lag (P)':<13}{'red_chi2':<10}"
    print(header)
    print("-" * len(header))

    coupled = []
    for B in baselines:
        d, l, u, s = run_retrieval_at_max(processor, period, bg, time, wave_start, wave_end, d_phi_km, B)
        lam, lam_err, n_pts, chi2, slope, intercept, max_lag, max_dist = fit_all(d, l, u, s)
        coupled.append({
            "B": B, "lam": lam, "lam_err": lam_err, "n_pts": n_pts,
            "max_lag": max_lag, "max_dist": max_dist, "chi2": chi2,
            "slope": slope, "intercept": intercept, "d": d, "l": l,
        })
        print(f"{B:<12}{lam:6.1f} +/- {lam_err:<9.1f}{n_pts:<8}{max_dist:<11.0f}{max_lag:<13.3f}{chi2:<10.2f}")

    # ------------------------------------------------------------------
    # (B) FIT-WINDOW-ONLY sweep: one retrieval at the largest MAX, cut at B.
    # ------------------------------------------------------------------
    B_max = max(baselines)
    print("\n" + "=" * 72)
    print(f"(B) FIT-WINDOW-ONLY -- single retrieval at MAX={B_max} km, fit over cutoff <= B")
    print("=" * 72)
    d_big, l_big, u_big, s_big = run_retrieval_at_max(
        processor, period, bg, time, wave_start, wave_end, d_phi_km, B_max
    )
    print(header)
    print("-" * len(header))
    fitwin = []
    for B in baselines:
        lam, lam_err, n_pts, chi2, slope, intercept, max_lag, max_dist = fit_over_cutoff(d_big, l_big, u_big, s_big, B)
        fitwin.append({
            "B": B, "lam": lam, "lam_err": lam_err, "n_pts": n_pts,
            "max_lag": max_lag, "max_dist": max_dist, "chi2": chi2,
        })
        print(f"{B:<12}{lam:6.1f} +/- {lam_err:<9.1f}{n_pts:<8}{max_dist:<11.0f}{max_lag:<13.3f}{chi2:<10.2f}")

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("INTERPRETATION")
    print("=" * 72)

    # Anchor: the production value at MAX=300.
    c300 = next((x for x in coupled if x["B"] == 300), None)
    if c300 is not None:
        print(f"Production anchor  MAX=300: lambda_h = {c300['lam']:.1f} +/- {c300['lam_err']:.1f} km "
              f"(max lag {c300['max_lag']:.3f} P)")

    c_lo, c_hi = coupled[0], coupled[-1]
    print(f"Coupled  B={c_lo['B']:<4}->{c_hi['B']:<4}: "
          f"lambda_h {c_lo['lam']:.0f} -> {c_hi['lam']:.0f} km, "
          f"max lag {c_lo['max_lag']:.3f} -> {c_hi['max_lag']:.3f} P")
    f_lo, f_hi = fitwin[0], fitwin[-1]
    print(f"Fit-only B={f_lo['B']:<4}->{f_hi['B']:<4}: "
          f"lambda_h {f_lo['lam']:.0f} -> {f_hi['lam']:.0f} km")

    # Does the phase lag cross the ceiling as we extend the measurement?
    crossed = [x["B"] for x in coupled if np.isfinite(x["max_lag"]) and x["max_lag"] >= CEILING_PERIODS]
    print(f"\n[Ceiling] Coupled max lag first reaches ~{CEILING_PERIODS} P at "
          f"{('B=' + str(crossed[0]) + ' km') if crossed else 'no baseline (never saturates)'}.")

    # Do coupled and fit-only diverge? Compare at each B in sigma units.
    print("\n[Coupled vs fit-window-only] lambda_h difference at each B "
          "(coupled - fit-only, in combined sigma):")
    for c, f in zip(coupled, fitwin):
        if np.isfinite(c["lam"]) and np.isfinite(f["lam"]):
            dsig = (c["lam"] - f["lam"]) / np.hypot(c["lam_err"], f["lam_err"])
            print(f"  B={c['B']:<4}: coupled {c['lam']:6.1f}  fit-only {f['lam']:6.1f}  "
                  f"delta {c['lam'] - f['lam']:+6.1f} km ({dsig:+.2f} sigma)")

    print("\nReading: if coupled tracks fit-only, re-measuring adds nothing beyond the")
    print("fit window. If lambda_h climbs once max lag passes ~0.68 P, the far saturated")
    print("cells are flattening the slope -> inflating lambda_h -> DO NOT extend the")
    print("baseline past ~300 km. The tightest, un-inflated value is the MAX=300 fit.")

    # ------------------------------------------------------------------
    # Cache results + journal-style figure
    # ------------------------------------------------------------------
    res = {
        "baselines": np.array([x["B"] for x in coupled], dtype=float),
        "coupled_lam": np.array([x["lam"] for x in coupled], dtype=float),
        "coupled_err": np.array([x["lam_err"] for x in coupled], dtype=float),
        "coupled_chi2": np.array([x["chi2"] for x in coupled], dtype=float),
        "coupled_maxlag": np.array([x["max_lag"] for x in coupled], dtype=float),
        "coupled_slope": np.array([x["slope"] for x in coupled], dtype=float),
        "coupled_intercept": np.array([x["intercept"] for x in coupled], dtype=float),
        "fitwin_lam": np.array([x["lam"] for x in fitwin], dtype=float),
        "fitwin_err": np.array([x["lam_err"] for x in fitwin], dtype=float),
        "fitwin_chi2": np.array([x["chi2"] for x in fitwin], dtype=float),
    }
    big = [x for x in coupled if x["B"] <= PLOT_CAP][-1]
    res["big_d"] = big["d"]
    res["big_l"] = big["l"]
    np.savez(RESULTS_NPZ, **res)
    print(f"\nCached sweep results: {RESULTS_NPZ}")
    print("(Redraw the figure without recomputing via: --replot)")

    make_figure(res)
    make_figure_minimal(res)

    print("\n" + "=" * 72)
    print("SWEEP COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replot", action="store_true",
                        help="redraw the figure from the cached npz (no data recompute)")
    if parser.parse_args().replot:
        replot()
    else:
        main()
