"""
S6 variant checks for methodology review:

1. Signed-xcorr audit: recompute Pass-1 cross-correlation lags WITHOUT the
   abs() fold, per column per side, and report where (if anywhere) the raw
   signed lag goes negative (the folding signature seen in synthetics) and
   how often the monotonicity clamp actually engages on S6 data.
2. Wider-RMS-window rerun: rerun the full production retrieval with the
   Pass-3 constrained-RMS search width set to +/-0.5 P instead of +/-0.2 P
   (monkeypatched; production module untouched on disk), and compare the
   headline combined lambda_h.

Run:  /Users/josepc/miniforge/bin/python3 s6_variant_checks.py
"""

import functools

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


def combined_fit(res_left, res_right, d_phi_km):
    dist = np.concatenate([res_left["distances_km"], res_right["distances_km"][1:]])
    lags = np.concatenate([res_left["phase_lags"], res_right["phase_lags"][1:]])
    unc = np.concatenate([res_left["uncertainties"], res_right["uncertainties"][1:]])
    sp = np.full(len(dist), d_phi_km)
    sp[0] = 0.0
    lam, lam_err, n, chi2 = chp.compute_wavelength_with_uncertainty(dist, lags, unc, sp)
    return lam, lam_err, n, chi2, lags


def main():
    resolved = chp.resolve_simulation_path(S6_PATH)
    processor = OptimizedDSMCDataProcessor(resolved)
    processor.load_parameters()
    processor.load_data()

    osc_cols = processor.compute_osc_cols()
    jL, jR = int(osc_cols[0]), int(osc_cols[-1])
    n_azi = processor.density_data.shape[2]

    time = processor.params.time
    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    bg = processor.get_background_profiles()

    radial_cells = processor.params.radial_cells
    r_idx = int(np.argmin(np.abs(radial_cells - chp.REFERENCE_ALTITUDE_KM)))
    center_col = int((jL + jR) / 2)
    wave_mask = (time >= wave_start) & (time <= wave_end)
    density_ts = processor.density_data[np.where(wave_mask)[0], r_idx, center_col]
    pert = (density_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
    period, _, _, _ = detect_wave_period(time[wave_mask], pert)
    d_phi_km = chp.compute_horizontal_resolution(processor.params, chp.REFERENCE_ALTITUDE_KM)
    print(f"period={period:.1f} s, d_phi={d_phi_km:.2f} km", flush=True)

    # ------------------------------------------------------------------
    # 1. Signed Pass-1 xcorr audit (replicates lines 444-481 of production)
    # ------------------------------------------------------------------
    print("\n=== 1. SIGNED PASS-1 XCORR AUDIT ===")
    generous_start = wave_start + 1 * period
    generous_end = min(wave_start + 7 * period, wave_end)
    gmask = (time >= generous_start) & (time <= generous_end)
    gidx = np.where(gmask)[0]
    gtimes = time[gmask]
    num_steps = int(np.ceil(chp.MAX_DISTANCE_KM / d_phi_km))

    for direction, ref_col, step in (("left", jL, -1), ("right", jR, +1)):
        cols = [ref_col + step * s for s in range(1, num_steps + 1)
                if 0 <= ref_col + step * s < n_azi]
        ref = processor.density_data[gidx, r_idx, ref_col]
        ref_pert = (ref - bg["density"][r_idx]) / bg["density"][r_idx] * 100

        signed = np.zeros(len(cols) + 1)
        for i, col in enumerate(cols):
            tgt = processor.density_data[gidx, r_idx, col]
            tgt_pert = (tgt - bg["density"][r_idx]) / bg["density"][r_idx] * 100
            lag_p, _ = chp.get_phase_lag_xcorr(ref_pert, tgt_pert, gtimes, period)
            signed[i + 1] = lag_p

        folded = enforce = 0
        prev = 0.0
        for i in range(1, len(signed)):
            if signed[i] < 0:
                folded += 1
            v = abs(signed[i])
            if v < prev:
                enforce += 1
            prev = max(prev, v)
        x = np.arange(len(signed)) * d_phi_km
        print(f"  {direction}: signed lags (P) = "
              + " ".join(f"{v:+.3f}" for v in signed))
        print(f"  {direction}: negative-lag (folding candidates): {folded}/{len(cols)}, "
              f"monotonicity clamp engaged: {enforce}/{len(cols)}; "
              f"first fold at x = "
              f"{x[np.argmax(signed < 0)]:.0f} km" if folded else
              f"  {direction}: no negative signed lags; clamp engaged {enforce}/{len(cols)}")

    # ------------------------------------------------------------------
    # 2. Production retrieval at +/-0.2 P (reference) and +/-0.5 P window
    # ------------------------------------------------------------------
    print("\n=== 2. RMS SEARCH-WIDTH VARIANT ===")
    original = chp.find_optimal_phase_lag_constrained
    for width in (0.2, 0.5):
        chp.find_optimal_phase_lag_constrained = functools.partial(original, search_width=width)
        try:
            res_l = chp.process_horizontal_at_altitude(
                processor, chp.REFERENCE_ALTITUDE_KM, period, bg, time,
                wave_start, wave_end, direction="left")
            res_r = chp.process_horizontal_at_altitude(
                processor, chp.REFERENCE_ALTITUDE_KM, period, bg, time,
                wave_start, wave_end, direction="right")
        finally:
            chp.find_optimal_phase_lag_constrained = original
        lam, lam_err, n, chi2, lags = combined_fit(res_l, res_r, d_phi_km)
        print(f"  width +/-{width} P: lambda_h = {lam:.1f} +/- {lam_err:.1f} km "
              f"(n={n}, red_chi2={chi2:.2f}, max lag {np.nanmax(lags):.3f} P)")


if __name__ == "__main__":
    main()
