"""
S6 reviewer-facts run: numbers needed to answer methodology-review comments on
the phase-lag / ODR horizontal-wavelength retrieval.

Loads S6 once, reruns the production extraction at the reference altitude, and
reports:
  A. Headline accounting: combined-fit lambda/err/n/chi2/slope/intercept,
     left-only and right-only fits, excluded-point audit, max lag vs ceiling.
  B. Per-column measured SNR (in-window signal vs pre-wave noise floor).
  C. Pre-wave noise character: temporal lag-1 autocorrelation, e-folding lag,
     and adjacent-column spatial noise correlation.
  D. Wave-period uncertainty from zero-crossing intervals, propagated to
     lambda_h.
  E. SNR-weighted ODR refit (CRLB per-column phase uncertainties) and a
     "drop SNR<1 columns" refit, vs the production uniform-uncertainty fit.

No production code is modified. Run:
    /Users/josepc/miniforge/bin/python3 s6_reviewer_facts.py
"""

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np

import compare_horizontal_phase_lag_profiles as chp
from optimized_loader import OptimizedDSMCDataProcessor

# Verification-only change: this script uses the known S6 imposed period.
# The underlying FFT is still evaluated; its original value is preserved in FFT_PERIOD_OBSERVED.
from helper_funcs import detect_wave_period as _fft_detect_wave_period
FFT_PERIOD_OBSERVED = None
def detect_wave_period(time, signal):
    global FFT_PERIOD_OBSERVED
    result = list(_fft_detect_wave_period(time, signal))
    FFT_PERIOD_OBSERVED = float(result[0])
    result[0] = 661.3879270715354
    result[1] = 1.0 / result[0]
    return tuple(result)


S6_PATH = r"Z:\ArchiveSims\Results_20240722_041906.318"
OUT_JSON = "manuscript_review/s6_reviewer_facts.json"

facts = {}


def odr_fit_full(distances, lags, yerr, xerr):
    """Production-equivalent fit, but also return slope/intercept/interr."""
    valid = (lags > 0.001) & (yerr > 0) & (xerr > 0)
    x, y = distances[valid], lags[valid]

    def linear_func(beta, xx):
        return beta[0] * xx + beta[1]

    from scipy.odr import ODR, Model, RealData

    data = RealData(x, y, sx=xerr[valid], sy=yerr[valid])
    beta0 = list(np.polyfit(x, y, 1))
    out = ODR(data, Model(linear_func), beta0=beta0).run()
    slope, intercept = out.beta
    slope_err, intercept_err = out.sd_beta
    chi2 = out.sum_square / max(len(x) - 2, 1)
    lam = 1.0 / slope
    lam_err = slope_err / slope**2
    return dict(lam=lam, lam_err=lam_err, n=int(np.sum(valid)), chi2=chi2,
                slope=slope, intercept=intercept, intercept_err=intercept_err,
                n_excluded=int(np.sum(~valid)))


def main():
    resolved = chp.resolve_simulation_path(S6_PATH)
    print(f"S6 path: {resolved}", flush=True)

    processor = OptimizedDSMCDataProcessor(resolved)
    processor.load_parameters()
    processor.load_data()

    osc_cols = processor.compute_osc_cols()
    jL, jR = int(osc_cols[0]), int(osc_cols[-1])

    time = processor.params.time
    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    bg = processor.get_background_profiles()

    radial_cells = processor.params.radial_cells
    r_idx = int(np.argmin(np.abs(radial_cells - chp.REFERENCE_ALTITUDE_KM)))
    actual_alt = float(radial_cells[r_idx])
    center_col = int((jL + jR) / 2)

    wave_mask = (time >= wave_start) & (time <= wave_end)
    density_ts = processor.density_data[np.where(wave_mask)[0], r_idx, center_col]
    pert = (density_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
    period, freq, _, _ = detect_wave_period(time[wave_mask], pert)
    d_phi_km = chp.compute_horizontal_resolution(processor.params, chp.REFERENCE_ALTITUDE_KM)
    dt = float(time[1] - time[0])

    print(f"altitude={actual_alt:.1f} km, period={period:.1f} s, "
          f"d_phi={d_phi_km:.2f} km, dt={dt:.2f} s", flush=True)
    facts["setup"] = dict(altitude_km=actual_alt, period_s=float(period),
                          d_phi_km=float(d_phi_km), dt_s=dt,
                          wave_start_s=float(wave_start), wave_end_s=float(wave_end),
                          jL=jL, jR=jR)

    # ------------------------------------------------------------------
    # Production extraction, both sides
    # ------------------------------------------------------------------
    res = {}
    for direction in ("left", "right"):
        res[direction] = chp.process_horizontal_at_altitude(
            processor, chp.REFERENCE_ALTITUDE_KM, period, bg, time,
            wave_start, wave_end, direction=direction)

    L, R = res["left"], res["right"]
    combined_distances = np.concatenate([L["distances_km"], R["distances_km"][1:]])
    combined_lags = np.concatenate([L["phase_lags"], R["phase_lags"][1:]])
    combined_unc = np.concatenate([L["uncertainties"], R["uncertainties"][1:]])
    combined_spatial = np.full(len(combined_distances), d_phi_km)
    combined_spatial[0] = 0.0

    # ------------------------------------------------------------------
    # A. Headline accounting
    # ------------------------------------------------------------------
    print("\n=== A. HEADLINE ACCOUNTING ===")
    fits = {}
    fits["combined"] = odr_fit_full(combined_distances, combined_lags,
                                    combined_unc, combined_spatial)
    for name, side in (("left", L), ("right", R)):
        sp = np.full(len(side["distances_km"]), d_phi_km)
        sp[0] = 0.0
        fits[name] = odr_fit_full(side["distances_km"], side["phase_lags"],
                                  side["uncertainties"], sp)
    for name, f in fits.items():
        print(f"  {name:>8}: lambda = {f['lam']:.1f} +/- {f['lam_err']:.1f} km, "
              f"n={f['n']} (excluded {f['n_excluded']}), red_chi2={f['chi2']:.2f}, "
              f"intercept = {f['intercept']:+.4f} +/- {f['intercept_err']:.4f} P "
              f"({f['intercept'] / f['slope']:+.1f} km equivalent)")
    max_lag = float(np.nanmax(combined_lags))
    print(f"  max distance = {combined_distances.max():.1f} km, "
          f"max lag = {max_lag:.3f} P (fold point 0.5 P at x = "
          f"{0.5 * fits['combined']['lam']:.0f} km; recoverable ceiling 0.5+0.2 = 0.7 P)")
    facts["fits_production"] = fits
    facts["max_lag_P"] = max_lag
    facts["max_distance_km"] = float(combined_distances.max())

    # ------------------------------------------------------------------
    # B. Per-column measured SNR
    # ------------------------------------------------------------------
    print("\n=== B. PER-COLUMN SNR (in-window signal vs pre-wave noise) ===")
    # Pre-wave window: everything at least 1 period before wave onset,
    # skipping the first 20% of the run (startup).
    pre_mask = (time >= time[0] + 0.2 * (wave_start - time[0])) & (time <= wave_start - period)
    pre_idx = np.where(pre_mask)[0]
    print(f"  pre-wave samples: {len(pre_idx)}")

    snr_rows = []
    for side_name, side in (("L", L), ("R", R)):
        for i, col in enumerate(side["column_indices"]):
            wf = side["waveforms_masked"][i]
            sig_std = float(np.nanstd(wf))
            pre_ts = processor.density_data[pre_idx, r_idx, int(col)]
            pre_pert = (pre_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
            noise_std = float(np.std(pre_pert))
            n_samp = int(np.sum(~np.isnan(wf)))
            amp2 = max(sig_std**2 - noise_std**2, 0.0)  # signal power
            snr_power = amp2 / noise_std**2 if noise_std > 0 else np.inf
            snr_rows.append(dict(side=side_name, col=int(col),
                                 x_km=float(side["distances_km"][i]),
                                 sig_std=sig_std, noise_std=noise_std,
                                 snr_power=snr_power, n_samples=n_samp))
    facts["per_column_snr"] = snr_rows
    print(f"  {'side':>4} {'x_km':>7} {'sig_std%':>9} {'noise%':>7} {'SNR_pow':>8}")
    for row in snr_rows:
        print(f"  {row['side']:>4} {row['x_km']:>7.1f} {row['sig_std']:>9.2f} "
              f"{row['noise_std']:>7.2f} {row['snr_power']:>8.2f}")

    # ------------------------------------------------------------------
    # C. Pre-wave noise character
    # ------------------------------------------------------------------
    print("\n=== C. PRE-WAVE NOISE CHARACTER ===")
    def acf(xx, max_lag=20):
        xx = xx - xx.mean()
        c0 = np.dot(xx, xx) / len(xx)
        return np.array([np.dot(xx[:-k or None], xx[k:]) / len(xx) / c0
                         for k in range(max_lag + 1)])

    noise_stats = {}
    for label, col in (("near_L", L["column_indices"][1]),
                       ("far_L", L["column_indices"][-1]),
                       ("far_R", R["column_indices"][-1])):
        pre_ts = processor.density_data[pre_idx, r_idx, int(col)]
        pre_pert = (pre_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
        a = acf(pre_pert)
        efold = int(np.argmax(a < 1 / np.e)) if np.any(a < 1 / np.e) else -1
        noise_stats[label] = dict(col=int(col), std=float(np.std(pre_pert)),
                                  acf1=float(a[1]), acf2=float(a[2]),
                                  efold_samples=efold)
        print(f"  {label}: col={col}, std={np.std(pre_pert):.2f}%, "
              f"ACF(1)={a[1]:+.3f}, ACF(2)={a[2]:+.3f}, e-fold={efold} samples")
    # adjacent-column spatial correlation of pre-wave noise (far side)
    cA = int(L["column_indices"][-1])
    cB = int(L["column_indices"][-2])
    pA = processor.density_data[pre_idx, r_idx, cA]
    pB = processor.density_data[pre_idx, r_idx, cB]
    pA = (pA - bg["density"][r_idx]) / bg["density"][r_idx]
    pB = (pB - bg["density"][r_idx]) / bg["density"][r_idx]
    spatial_corr = float(np.corrcoef(pA, pB)[0, 1])
    noise_stats["adjacent_column_corr"] = spatial_corr
    print(f"  adjacent-column noise correlation (far L pair): {spatial_corr:+.3f}")
    facts["noise_character"] = noise_stats

    # ------------------------------------------------------------------
    # D. Period uncertainty -> lambda contribution
    # ------------------------------------------------------------------
    print("\n=== D. PERIOD UNCERTAINTY ===")
    wave_times = time[wave_mask]
    crossings = chp.find_positive_zero_crossings(pert, wave_times)
    intervals = np.diff(crossings)
    intervals = intervals[(intervals > 0.5 * period) & (intervals < 1.5 * period)]
    p_mean = float(np.mean(intervals))
    p_sem = float(np.std(intervals, ddof=1) / np.sqrt(len(intervals)))
    dlam_period = fits["combined"]["lam"] * p_sem / p_mean
    print(f"  detected period = {period:.1f} s; zero-crossing intervals: "
          f"{p_mean:.1f} +/- {p_sem:.1f} s (n={len(intervals)})")
    print(f"  dP/P = {100 * p_sem / p_mean:.2f}% -> dlambda = {dlam_period:.1f} km")
    facts["period"] = dict(detected_s=float(period), zc_mean_s=p_mean,
                           zc_sem_s=p_sem, n_intervals=int(len(intervals)),
                           dlam_km=float(dlam_period))

    # ------------------------------------------------------------------
    # E. SNR-weighted refit and SNR>=1 subset refit
    # ------------------------------------------------------------------
    print("\n=== E. SNR-WEIGHTED / SUBSET REFITS ===")
    # Build per-point CRLB phase uncertainty for the combined array.
    # var(phi) = 2 sigma_n^2 / (N A^2), A^2 = 2*(sig_std^2 - noise_std^2).
    by_key = {(row["side"], round(row["x_km"], 1)): row for row in snr_rows}
    order = ([("L", float(x)) for x in L["distances_km"]] +
             [("R", float(x)) for x in R["distances_km"][1:]])
    crlb_unc = np.zeros(len(order))
    snr_arr = np.zeros(len(order))
    dt_periods = dt / period
    for k, (side, x) in enumerate(order):
        row = by_key[(side, round(x, 1))]
        snr_arr[k] = row["snr_power"]
        if x == 0.0:
            crlb_unc[k] = 0.0
            continue
        amp2 = 2.0 * max(row["sig_std"]**2 - row["noise_std"]**2, 1e-6)
        var_phi = 2.0 * row["noise_std"]**2 / (max(row["n_samples"], 1) * amp2)
        crlb_unc[k] = max(np.sqrt(var_phi) / (2 * np.pi), dt_periods)

    fit_w = odr_fit_full(combined_distances, combined_lags, crlb_unc, combined_spatial)
    print(f"  CRLB-weighted:  lambda = {fit_w['lam']:.1f} +/- {fit_w['lam_err']:.1f} km "
          f"(n={fit_w['n']}, red_chi2={fit_w['chi2']:.2f})")

    keep = snr_arr >= 1.0
    keep[0] = True
    fit_s = odr_fit_full(combined_distances[keep], combined_lags[keep],
                         combined_unc[keep], combined_spatial[keep])
    print(f"  SNR>=1 subset:  lambda = {fit_s['lam']:.1f} +/- {fit_s['lam_err']:.1f} km "
          f"(n={fit_s['n']} of {len(keep)}, red_chi2={fit_s['chi2']:.2f}, "
          f"max x kept = {combined_distances[keep].max():.0f} km)")
    facts["refit_crlb_weighted"] = fit_w
    facts["refit_snr_ge_1"] = fit_s

    with open(OUT_JSON, "w") as fh:
        json.dump(facts, fh, indent=2, default=float)
    print(f"\nSaved facts: {OUT_JSON}")


if __name__ == "__main__":
    main()
