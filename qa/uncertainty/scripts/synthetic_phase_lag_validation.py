"""
Synthetic waveform validation of the RMS-minimization + ODR phase-lag /
wavelength extraction pipeline.

This isolates the extraction algorithm from the physical DSMC simulation by
generating clean sinusoidal density perturbations, injecting controlled Gaussian
noise at prescribed signal-to-noise ratios, and checking that the recovered
horizontal wavelengths match the prescribed true wavelengths without systematic
bias.

The extraction functions are imported directly from the production module
(compare_horizontal_phase_lag_profiles.py) so this validates the real code path
used on simulation data, not a separate reimplementation:

    get_phase_lag_xcorr              -> cross-correlation initial phase-lag guess
    find_optimal_phase_lag_constrained -> cyclic RMS minimization within +/-0.2 P
    compute_wavelength_with_uncertainty -> ODR fit, lambda = 1 / slope

Signal model (relative density perturbation):

    dn/n0 (t, z) = A sin(omega t - k z + phi0),   k = 2 pi / lambda_true

For a reference at z0 = 0 the true phase lag is tau(z) = z / lambda_true (in wave
periods), so the ODR slope d tau / dz = 1 / lambda_true and the recovered
wavelength is the inverse slope. Noise: dn_syn = dn + sigma N(0,1) with
sigma = A / sqrt(2 * SNR), matching the power SNR definition (A^2 / 2) / sigma^2.

Usage:
    python synthetic_phase_lag_validation.py
"""

import matplotlib

matplotlib.use("Agg")  # headless: only saving figures

import numpy as np
import matplotlib.pyplot as plt

# Exact production extraction functions (validates the real pipeline)
from compare_horizontal_phase_lag_profiles import (
    get_phase_lag_xcorr,
    find_optimal_phase_lag_constrained,
    compute_wavelength_with_uncertainty,
)

# ============================================================================
# Experiment constants (parity with the physical baseline)
# ============================================================================
PERIOD_S = 660.0                     # forcing period P (11 min)
OMEGA = 2.0 * np.pi / PERIOD_S       # angular forcing frequency
DT_S = 6.5                           # temporal cadence
AMPLITUDE = 0.1                      # driving amplitude A (relative density)

LAMBDAS_TRUE_KM = [350.0, 460.0, 650.0]   # true wavelengths to recover
SNRS = [5, 10, 20, 40]                     # power signal-to-noise ratios

N_PERIODS = 8                        # forcing cycles simulated per realization
N_REALIZATIONS = 200                 # Monte Carlo realizations per (lambda, SNR)
MASTER_SEED = 20240701               # reproducibility

# Spatial grid: horizontal distance from wedge edge (reference at z0 = 0)
Z_MIN_KM, Z_MAX_KM, DZ_KM = 0.0, 300.0, 15.0
Z_KM = np.arange(Z_MIN_KM, Z_MAX_KM + DZ_KM / 2.0, DZ_KM)

# ODR input uncertainties
SPATIAL_UNC_KM = DZ_KM / 2.0             # half a spatial cell
TEMPORAL_UNC_PERIODS = DT_S / PERIOD_S   # one time sample, in wave periods


# ============================================================================
# Synthetic signal generation
# ============================================================================
def synth_signal(z_km, t_s, amplitude, lambda_km, phi0, sigma, rng):
    """Noisy relative-density perturbation sampled at a single position z."""
    k = 2.0 * np.pi / lambda_km
    clean = amplitude * np.sin(OMEGA * t_s - k * z_km + phi0)
    return clean + sigma * rng.standard_normal(t_s.shape)


def sigma_for_snr(amplitude, snr):
    """Noise standard deviation for a target power SNR = (A^2 / 2) / sigma^2."""
    return amplitude / np.sqrt(2.0 * snr)


# ============================================================================
# One Monte Carlo realization: generate -> extract lags -> ODR wavelength
# ============================================================================
def run_realization(lambda_km, sigma, rng, return_profile=False):
    n_samples = int(round(N_PERIODS * PERIOD_S / DT_S))
    t_s = np.arange(n_samples) * DT_S
    time_periods = t_s / PERIOD_S
    phi0 = rng.uniform(0.0, 2.0 * np.pi)

    # Independent (uncorrelated) noise realization at every spatial position
    signals = [
        synth_signal(z, t_s, AMPLITUDE, lambda_km, phi0, sigma, rng) for z in Z_KM
    ]
    wf_ref = signals[0]

    # Step 1: crude cross-correlation initial estimates (in periods).
    # Production uses abs(lag): phase lag must increase with distance.
    phase_delays = np.zeros(len(Z_KM))
    for i in range(1, len(Z_KM)):
        lag_periods, _ = get_phase_lag_xcorr(wf_ref, signals[i], t_s, PERIOD_S)
        phase_delays[i] = abs(lag_periods)

    # Step 2: enforce monotonicity (as in the production preprocessing)
    for i in range(1, len(phase_delays)):
        if phase_delays[i] < phase_delays[i - 1]:
            phase_delays[i] = phase_delays[i - 1]

    # Step 3: cyclic RMS minimization constrained to +/-0.2 P of each estimate
    lags = np.zeros(len(Z_KM))
    for i in range(1, len(Z_KM)):
        opt_lag, _ = find_optimal_phase_lag_constrained(
            wf_ref, signals[i], time_periods, initial_lag=phase_delays[i]
        )
        lags[i] = opt_lag

    temporal_unc = np.full(len(Z_KM), TEMPORAL_UNC_PERIODS)
    spatial_unc = np.full(len(Z_KM), SPATIAL_UNC_KM)

    # Step 3: wavelength via orthogonal distance regression (lambda = 1 / slope)
    lam_rec, lam_err, n_pts, chi2 = compute_wavelength_with_uncertainty(
        Z_KM, lags, temporal_unc, spatial_unc
    )

    if return_profile:
        return lam_rec, lags
    return lam_rec


# ============================================================================
# Monte Carlo sweep across (lambda_true, SNR)
# ============================================================================
def sweep():
    seed_seq = np.random.SeedSequence(MASTER_SEED)
    child_seeds = seed_seq.spawn(len(LAMBDAS_TRUE_KM) * len(SNRS))

    results = {}          # (lambda, snr) -> array of recovered wavelengths
    example_profiles = {} # (lambda, snr) -> (lags, lam_rec) for one realization
    cfg = 0
    for lambda_km in LAMBDAS_TRUE_KM:
        sigma = None
        for snr in SNRS:
            sigma = sigma_for_snr(AMPLITUDE, snr)
            rng = np.random.default_rng(child_seeds[cfg])
            cfg += 1

            recovered = np.empty(N_REALIZATIONS)
            for r in range(N_REALIZATIONS):
                if r == 0:
                    lam_rec, lags = run_realization(
                        lambda_km, sigma, rng, return_profile=True
                    )
                    example_profiles[(lambda_km, snr)] = (lags.copy(), lam_rec)
                else:
                    lam_rec = run_realization(lambda_km, sigma, rng)
                recovered[r] = lam_rec

            results[(lambda_km, snr)] = recovered

    return results, example_profiles


# ============================================================================
# Reporting
# ============================================================================
def summarize(results):
    print("\n" + "=" * 84)
    print("SYNTHETIC PHASE-LAG / WAVELENGTH RECOVERY VALIDATION")
    print("=" * 84)
    print(
        f"P = {PERIOD_S:.0f} s | dt = {DT_S} s | A = {AMPLITUDE} | "
        f"z = {Z_MIN_KM:.0f}-{Z_MAX_KM:.0f} km ({len(Z_KM)} pts, dz = {DZ_KM:.0f} km)"
    )
    print(
        f"{N_REALIZATIONS} Monte Carlo realizations per configuration | "
        f"{N_PERIODS} forcing cycles each"
    )
    print("-" * 84)
    header = (
        f"{'lambda_true':>11} {'SNR':>5} {'mean_rec':>9} {'bias %':>8} "
        f"{'std %':>7} {'RMSE %':>7} {'target':>8} {'verdict':>8}"
    )
    print(header)
    print("-" * 84)

    all_pass = True
    for lambda_km in LAMBDAS_TRUE_KM:
        for snr in SNRS:
            rec = results[(lambda_km, snr)]
            rec = rec[np.isfinite(rec)]
            frac_err = (rec - lambda_km) / lambda_km
            bias_pct = 100.0 * np.mean(frac_err)
            std_pct = 100.0 * np.std(rec / lambda_km)
            rmse_pct = 100.0 * np.sqrt(np.mean(frac_err ** 2))

            target_pct = 5.0 if snr >= 20 else 10.0
            verdict = "PASS" if rmse_pct <= target_pct else "FAIL"
            if verdict == "FAIL":
                all_pass = False

            print(
                f"{lambda_km:>9.0f}km {snr:>5d} {np.mean(rec):>8.1f}km "
                f"{bias_pct:>+7.2f} {std_pct:>6.2f} {rmse_pct:>6.2f} "
                f"{'<' + str(int(target_pct)) + '%':>8} {verdict:>8}"
            )
        print("-" * 84)

    print(
        "\nOverall: "
        + ("ALL CONFIGURATIONS PASS" if all_pass else "SOME CONFIGURATIONS FAIL")
    )
    print(
        "Targets: SNR>=20 (fine grid) RMSE < ~5%; SNR=5 (coarse grid) RMSE < ~10%.\n"
    )
    return all_pass


# ============================================================================
# Summary figure
# ============================================================================
def make_figure(results, example_profiles, fname="synthetic_phase_lag_validation.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # -- Panel 1: recovered vs true wavelength across SNR --
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(SNRS)))
    lam_true_arr = np.array(LAMBDAS_TRUE_KM)
    offsets = np.linspace(-6, 6, len(SNRS))  # jitter so error bars don't overlap
    for j, snr in enumerate(SNRS):
        means = np.array([np.mean(results[(lam, snr)]) for lam in LAMBDAS_TRUE_KM])
        stds = np.array([np.std(results[(lam, snr)]) for lam in LAMBDAS_TRUE_KM])
        ax1.errorbar(
            lam_true_arr + offsets[j],
            means,
            yerr=stds,
            fmt="o",
            color=colors[j],
            capsize=4,
            markersize=8,
            label=f"SNR = {snr}",
        )
    lims = [lam_true_arr.min() - 40, lam_true_arr.max() + 40]
    ax1.plot(lims, lims, "k--", lw=1.5, label="1:1")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("True wavelength (km)")
    ax1.set_ylabel("Recovered wavelength (km)")
    ax1.set_title("Wavelength recovery vs ground truth")
    ax1.legend(frameon=True)

    # -- Panel 2: example phase-lag vs distance fit --
    lam_demo = 460.0
    snr_demo = 20
    lags_demo, lam_rec_demo = example_profiles[(lam_demo, snr_demo)]
    ax2.errorbar(
        Z_KM,
        lags_demo,
        xerr=SPATIAL_UNC_KM,
        yerr=TEMPORAL_UNC_PERIODS,
        fmt="o",
        color="C0",
        capsize=3,
        label="extracted lags",
    )
    z_line = np.array([Z_KM.min(), Z_KM.max()])
    ax2.plot(
        z_line, z_line / lam_demo, "k--", lw=1.5, label=f"truth (1/{lam_demo:.0f})"
    )
    ax2.plot(
        z_line,
        z_line / lam_rec_demo,
        "r-",
        lw=1.5,
        label=f"ODR fit ({lam_rec_demo:.0f} km)",
    )
    ax2.set_xlabel("Distance from edge (km)")
    ax2.set_ylabel("Phase lag (wave periods)")
    ax2.set_title(f"Example fit: lambda_true = {lam_demo:.0f} km, SNR = {snr_demo}")
    ax2.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"Saved figure: {fname}")


# ============================================================================
if __name__ == "__main__":
    results, example_profiles = sweep()
    summarize(results)
    make_figure(results, example_profiles)
