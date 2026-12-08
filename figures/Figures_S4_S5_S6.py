"""
SI Figures S4, S5 and S6 (S6 run)
    S4: horizontal wavelength against the fitted distance at ~230 km. (a) phase lag against distance from the
        source edge, both edges, with the adopted ODR fit and the 0.68 P retrieval ceiling; (b) lambda_h
        re-measured with the retrieval re-run out to each maximum fitted distance x_max. The x_max = 300 km
        value is the quoted S6 lambda_h (raw ODR error). Background: azimuthal column 0, minimum-MAD window.
    S5: lock-in coherent amplitude A_c against distance from the source edge, interior and exterior branches,
        with the exponential fit of Table S3 at ~150, ~230 and ~320 km.
    S6: the lock-in time windows behind A_c at ~230 km.
Writes outputs/analysis/s6_max_distance_sweep_results.npz (cache) and outputs/figures/
figureS4_wavelength_fit_window_relabel.{png,pdf}, figure_s5_two_branch_azimean_preforcing.png,
figure_s6_time_windows_azimean_preforcing.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from helper_funcs import (CANDIDATE_BASELINES, DEFAULT_N_BOOT, DEFAULT_SEED, DEFAULT_SNR_CUT, PLOT_CAP,
                          REFERENCE_ALTITUDE_KM, attenuation_table, cached_lockin_reduction,
                          analysis_period, compute_horizontal_resolution, detect_wave_period, fit_all, fit_over_cutoff, load_run,
                          lockin_time_windows, make_figure_minimal, output_dir, plot_lockin_time_windows,
                          plot_two_branch, run_retrieval_at_max)

FIGURES = output_dir("figures")

# --- SI Figure S4 -----------------------------------------------------------------------------------------------------
cache = output_dir("analysis") / "s6_max_distance_sweep_results.npz"
if cache.exists():
    res = dict(np.load(cache))
else:
    processor = load_run("S6")
    params = processor.params
    osc_cols = processor.compute_osc_cols()
    jL, jR = int(osc_cols[0]), int(osc_cols[-1])
    n_azi = processor.density_data.shape[2]
    time = params.time
    wave_start, wave_end = params.start_step_wave * params.timestep, params.final_step_wave * params.timestep
    bg = processor.get_background_profiles()
    alt_idx = int(np.argmin(np.abs(params.radial_cells - REFERENCE_ALTITUDE_KM)))
    wave_indices = np.where((time >= wave_start) & (time <= wave_end))[0]
    density_ts = processor.density_data[wave_indices, alt_idx, int((jL + jR) / 2)]
    perturbation = (density_ts - bg["density"][alt_idx]) / bg["density"][alt_idx] * 100
    period = analysis_period(detect_wave_period(time[wave_indices], perturbation)[0], params)
    d_phi_km = compute_horizontal_resolution(params, REFERENCE_ALTITUDE_KM)
    domain_max = min(jL, n_azi - 1 - jR) * d_phi_km  # columns run outward to the domain edge
    baselines = [b for b in CANDIDATE_BASELINES if b <= domain_max]
    if not baselines or max(baselines) < domain_max - 100:
        baselines.append(int(np.floor(domain_max)))
    print(f"S6: period {period:.1f} s, {d_phi_km:.2f} km per column at 230 km, x_max = {baselines} km")

    coupled = []  # retrieval re-run out to each x_max
    for B in baselines:
        d, l, u, s = run_retrieval_at_max(processor, period, bg, time, wave_start, wave_end, d_phi_km, B)
        lam, lam_err, n_pts, chi2, slope, intercept, max_lag, max_dist = fit_all(d, l, u, s)
        coupled.append(dict(B=B, lam=lam, lam_err=lam_err, chi2=chi2, max_lag=max_lag, slope=slope,
                            intercept=intercept, d=d, l=l))
        print(f"  x_max {B:4d} km: lambda_h {lam:6.1f} +- {lam_err:5.1f} km, {n_pts} points, max lag {max_lag:.3f} P")
    d_big, l_big, u_big, s_big = run_retrieval_at_max(processor, period, bg, time, wave_start, wave_end, d_phi_km,
                                                      max(baselines))
    fitwin = [fit_over_cutoff(d_big, l_big, u_big, s_big, B) for B in baselines]  # one retrieval, fit cut at x_max
    res = {
        "baselines": np.array([x["B"] for x in coupled], dtype=float),
        **{f"coupled_{k}": np.array([x[key] for x in coupled], dtype=float)
           for k, key in (("lam", "lam"), ("err", "lam_err"), ("chi2", "chi2"), ("maxlag", "max_lag"),
                          ("slope", "slope"), ("intercept", "intercept"))},
        "fitwin_lam": np.array([f[0] for f in fitwin], dtype=float),
        "fitwin_err": np.array([f[1] for f in fitwin], dtype=float),
        "fitwin_chi2": np.array([f[3] for f in fitwin], dtype=float),
    }
    big = [x for x in coupled if x["B"] <= PLOT_CAP][-1]
    res["big_d"], res["big_l"] = big["d"], big["l"]
    np.savez(cache, **res)
    print(f"Cached {cache}")
    del processor
i300 = int(np.where(res["baselines"] == 300)[0][0])
print(f"S6 lambda_h (x_max = 300 km): {res['coupled_lam'][i300]:.1f} +- {res['coupled_err'][i300]:.1f} km (raw ODR)")
stem = FIGURES / "figureS4_wavelength_fit_window_relabel"
sns.set_theme(context="paper", font_scale=2.3, style="whitegrid")  # the theme the published panel was drawn under
make_figure_minimal(res, stem.with_suffix(".png"), stem.with_suffix(".pdf"))

# --- SI Figures S5 and S6 ---------------------------------------------------------------------------------------------
altitudes = (150.0, 230.0, 320.0)
red = cached_lockin_reduction("S6")
rows = attenuation_table(red, altitudes, snr_cut=DEFAULT_SNR_CUT, max_distance_km=400.0, n_boot=DEFAULT_N_BOOT,
                         seed=DEFAULT_SEED)
fig = plot_two_branch(red, altitudes, rows=rows, snr_cut=DEFAULT_SNR_CUT, max_distance_km=400.0)
path = FIGURES / "figure_s5_two_branch_azimean_preforcing.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {path}")

windows = lockin_time_windows(load_run("S6"), red, background_method="azimean_preforcing")
for w in windows:
    print(f"S6 {w['altitude_km']:.1f} km, s = {w['s_km']:.1f} km: |Z| = {abs(w['Z']):.5f} = "
          f"{abs(w['Z']) / w['sigma_c']:.2f} sigma_c")
fig = plot_lockin_time_windows(windows)
path = FIGURES / "figure_s6_time_windows_azimean_preforcing.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {path}")
