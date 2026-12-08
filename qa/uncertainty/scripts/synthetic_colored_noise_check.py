"""
Colored-noise robustness check for the phase-lag extractor.

The S6 pre-wave noise at 231 km is NOT white: measured temporal lag-1
autocorrelation ~0.89 (e-folding ~8 samples at dt=6.5 s) and adjacent-column
spatial correlation ~0.43 (s6_reviewer_facts.py). The synthetic validation
injected i.i.d. Gaussian noise. This check reruns the production extraction
chain at lambda_true = 460 km with:

  white     : i.i.d. Gaussian (validation baseline)
  ar1       : AR(1) in time per column, rho chosen so ACF(1) ~= 0.89,
              marginal std matched to the white case
  ar1+shared: same AR(1) plus a shared (spatially common-mode) AR(1)
              component with variance fraction ~0.4 (adjacent-column
              corr ~0.4), total marginal std matched

reporting bias, scatter, and empirical coverage of the ODR error bar.

Usage: python synthetic_colored_noise_check.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np

from synthetic_phase_lag_validation import (
    PERIOD_S, DT_S, AMPLITUDE, N_PERIODS, Z_KM,
    SPATIAL_UNC_KM, TEMPORAL_UNC_PERIODS, sigma_for_snr,
)
from synthetic_phase_lag_validation import OMEGA
from compare_horizontal_phase_lag_profiles import (
    get_phase_lag_xcorr,
    find_optimal_phase_lag_constrained,
    compute_wavelength_with_uncertainty,
)

LAMBDA_TRUE = 460.0
SNRS = [5, 20]
RHO = 0.89
SHARED_FRAC = 0.4
N_REALIZATIONS = 100
MASTER_SEED = 20260709


def ar1_series(n_samples, n_cols, rho, rng):
    """Independent AR(1) series per column, unit marginal variance."""
    innov_std = np.sqrt(1.0 - rho**2)
    x = np.empty((n_cols, n_samples))
    x[:, 0] = rng.standard_normal(n_cols)
    eps = rng.standard_normal((n_cols, n_samples)) * innov_std
    for t in range(1, n_samples):
        x[:, t] = rho * x[:, t - 1] + eps[:, t]
    return x


def make_noise(kind, n_samples, n_cols, sigma, rng):
    if kind == "white":
        return sigma * rng.standard_normal((n_cols, n_samples))
    if kind == "ar1":
        return sigma * ar1_series(n_samples, n_cols, RHO, rng)
    if kind == "ar1+shared":
        private = ar1_series(n_samples, n_cols, RHO, rng)
        shared = ar1_series(n_samples, 1, RHO, rng)
        mix = (np.sqrt(1 - SHARED_FRAC) * private
               + np.sqrt(SHARED_FRAC) * shared)  # broadcasting row
        return sigma * mix
    raise ValueError(kind)


def run_realization(noise_kind, sigma, rng):
    n_samples = int(round(N_PERIODS * PERIOD_S / DT_S))
    t_s = np.arange(n_samples) * DT_S
    time_periods = t_s / PERIOD_S
    phi0 = rng.uniform(0.0, 2.0 * np.pi)

    k = 2.0 * np.pi / LAMBDA_TRUE
    clean = AMPLITUDE * np.sin(OMEGA * t_s[None, :] - k * Z_KM[:, None] + phi0)
    signals = clean + make_noise(noise_kind, n_samples, len(Z_KM), sigma, rng)

    phase_delays = np.zeros(len(Z_KM))
    for i in range(1, len(Z_KM)):
        lag_p, _ = get_phase_lag_xcorr(signals[0], signals[i], t_s, PERIOD_S)
        phase_delays[i] = abs(lag_p)
    for i in range(1, len(phase_delays)):
        if phase_delays[i] < phase_delays[i - 1]:
            phase_delays[i] = phase_delays[i - 1]

    lags = np.zeros(len(Z_KM))
    for i in range(1, len(Z_KM)):
        lags[i], _ = find_optimal_phase_lag_constrained(
            signals[0], signals[i], time_periods, initial_lag=phase_delays[i])

    temporal_unc = np.full(len(Z_KM), TEMPORAL_UNC_PERIODS)
    spatial_unc = np.full(len(Z_KM), SPATIAL_UNC_KM)
    lam, lam_err, _, _ = compute_wavelength_with_uncertainty(
        Z_KM, lags, temporal_unc, spatial_unc)
    return lam, lam_err


def main():
    seed_seq = np.random.SeedSequence(MASTER_SEED)
    kinds = ["white", "ar1", "ar1+shared"]
    children = seed_seq.spawn(len(kinds) * len(SNRS))

    print("=" * 88)
    print(f"COLORED-NOISE CHECK, lambda_true = {LAMBDA_TRUE:.0f} km, "
          f"{N_REALIZATIONS} realizations, rho={RHO}, shared fraction={SHARED_FRAC}")
    print("=" * 88)
    print(f"{'noise':>12} {'SNR':>4} {'mean_rec':>9} {'bias %':>8} {'emp_std':>8} "
          f"{'mean_odr_err':>12} {'cover68%':>9}")

    cfg = 0
    for kind in kinds:
        for snr in SNRS:
            sigma = sigma_for_snr(AMPLITUDE, snr)
            rng = np.random.default_rng(children[cfg])
            cfg += 1
            lam = np.empty(N_REALIZATIONS)
            err = np.empty(N_REALIZATIONS)
            for r in range(N_REALIZATIONS):
                lam[r], err[r] = run_realization(kind, sigma, rng)
            ok = np.isfinite(lam)
            lam, err = lam[ok], err[ok]
            bias = 100 * np.mean((lam - LAMBDA_TRUE) / LAMBDA_TRUE)
            std = np.std(lam)
            cover = 100 * np.mean(np.abs(lam - LAMBDA_TRUE) <= err)
            print(f"{kind:>12} {snr:>4} {np.mean(lam):>8.1f}km {bias:>+7.2f} "
                  f"{std:>7.1f} {np.mean(err):>11.1f} {cover:>8.1f}", flush=True)


if __name__ == "__main__":
    main()
