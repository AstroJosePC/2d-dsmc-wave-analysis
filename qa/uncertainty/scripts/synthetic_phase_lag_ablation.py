"""
Mechanism ablation for the phase-lag / ODR wavelength extractor.

Motivated by the pattern in synthetic_phase_lag_validation.png: recovered
wavelengths are pulled toward intermediate values -- biased HIGH by +8..11% at
lambda_true = 350 km (bias GROWING with SNR) and slightly LOW at 650 km (bias
shrinking with SNR), while 460 km recovers cleanly.

Working hypothesis to test (not assume):
  (H1) Cross-correlation lag folding. For a quasi-periodic signal the xcorr of
       target vs reference has near-equal peaks every 1 P; the triangular
       overlap envelope favors the peak closest to zero lag. Columns beyond
       x = lambda/2 have true lag > 0.5 P, so the selected peak is the folded
       negative lag (true - 1 P) and abs() maps it to (1 - true). The
       monotonicity ratchet then flattens the far-column lags near ~0.5 P and
       the +/-0.2 P constrained RMS window cannot escape a wrong seed
       -> slope underestimated -> lambda biased long. Deterministic, hence
       WORSE at high SNR. Only wavelengths with lambda/2 < 300 km (the max
       baseline) are affected: 350 yes (fold at 175 km), 460 marginal
       (fold at 230 km), 650 no.
  (H2) Noise ratchet. The monotonicity clamp rectifies noise-driven lag
       errors upward (lags can only be pushed up, never down), inflating the
       slope -> lambda biased short. Noise-driven, hence worse at LOW SNR;
       explains the negative low-SNR bias at 650 km.

Design: identical synthetic realizations (shared RNG per (lambda, SNR, r))
are pushed through pipeline VARIANTS that switch individual steps on/off, so
every bias delta is attributable to one step:

  production   : xcorr abs() seed -> monotonicity -> constrained RMS +/-0.2 P
  no_mono      : same but WITHOUT the monotonicity clamp
  wide_rms     : monotonicity kept, RMS window widened to +/-0.5 P
  true_seed    : constrained RMS +/-0.2 P seeded with the TRUE lag x/lambda
                 (oracle seed; isolates seed folding from the RMS refiner)
  xcorr_only   : ODR directly on the abs+monotonic xcorr seeds (no RMS step)
  projection   : per-column phase from sin/cos projection at the known
                 forcing frequency, unwrapped across columns (no abs, no
                 clamp, no window) -- reference estimator immune to folding

Each variant is also refit restricted to baseline <= 150 km (inside the
lambda=350 fold point) vs the full 300 km.

Sanity gate: the `production` variant must reproduce the baseline numbers of
synthetic_phase_lag_validation.py (350: ~+9%, 460: ~0%, 650: small negative)
before ablation deltas are trusted.

Usage:
    python synthetic_phase_lag_ablation.py [--quick]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

from compare_horizontal_phase_lag_profiles import (
    get_phase_lag_xcorr,
    find_optimal_phase_lag_constrained,
    compute_wavelength_with_uncertainty,
)

# Same experiment constants as synthetic_phase_lag_validation.py
from synthetic_phase_lag_validation import (
    PERIOD_S,
    OMEGA,
    DT_S,
    AMPLITUDE,
    N_PERIODS,
    Z_KM,
    SPATIAL_UNC_KM,
    TEMPORAL_UNC_PERIODS,
    synth_signal,
    sigma_for_snr,
)

LAMBDAS_TRUE_KM = [350.0, 460.0, 650.0]
SNRS = [5, 40]
N_REALIZATIONS = 100
MASTER_SEED = 20260708

BASELINES_KM = [150.0, 300.0]
VARIANTS = ["production", "no_mono", "wide_rms", "true_seed", "xcorr_only", "projection"]

FIG_NAME = "synthetic_phase_lag_ablation.png"
NPZ_NAME = "synthetic_phase_lag_ablation_results.npz"

# Manuscript export (Figure S4). Same conventions as generate_figure_3_updated.py /
# generate_figure_4_updated.py: 300 dpi, corner panel letters.
FIG_S4_PATH = "figures/figureS4_phase_lag_ablation.png"
FIG_DPI = 300
PANEL_LABEL_KW = dict(fontsize=16, fontweight="bold", va="top")


# ============================================================================
# Lag extraction variants (each: signals -> lag profile in wave periods)
# ============================================================================
def xcorr_seeds(signals, t_s, use_abs=True):
    """Pass-1 style seeds: signed or abs-folded xcorr lag per column."""
    lags = np.zeros(len(signals))
    for i in range(1, len(signals)):
        lag_periods, _ = get_phase_lag_xcorr(signals[0], signals[i], t_s, PERIOD_S)
        lags[i] = abs(lag_periods) if use_abs else lag_periods
    return lags


def enforce_monotonic(lags):
    out = lags.copy()
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            out[i] = out[i - 1]
    return out


def rms_refine(signals, time_periods, seeds, width):
    lags = np.zeros(len(signals))
    for i in range(1, len(signals)):
        opt_lag, _ = find_optimal_phase_lag_constrained(
            signals[0], signals[i], time_periods, initial_lag=seeds[i], search_width=width
        )
        lags[i] = opt_lag
    return lags


def projection_lags(signals, t_s):
    """Reference estimator: per-column phase by projection onto sin/cos at the
    known forcing frequency, unwrapped across columns (no folding possible as
    long as the per-column phase increment stays < pi)."""
    s_basis = np.sin(OMEGA * t_s)
    c_basis = np.cos(OMEGA * t_s)
    ss = np.sum(s_basis * s_basis)
    cc = np.sum(c_basis * c_basis)
    phases = np.empty(len(signals))
    for i, y in enumerate(signals):
        a = np.sum(y * s_basis) / ss  # in-phase (sin) component
        b = np.sum(y * c_basis) / cc  # quadrature (cos) component
        # y ~ A sin(wt - phi) = A[cos(phi) sin(wt) - sin(phi) cos(wt)]
        phases[i] = np.arctan2(-b, a)
    phases = np.unwrap(phases - phases[0])
    # phase DELAY grows with distance: y_i lags reference by phi_i - phi_0
    return phases / (2.0 * np.pi)


def extract_lags(variant, signals, t_s, time_periods, lambda_true):
    if variant == "projection":
        return projection_lags(signals, t_s)
    if variant == "true_seed":
        seeds = Z_KM / lambda_true
        return rms_refine(signals, time_periods, seeds, width=0.2)

    seeds = xcorr_seeds(signals, t_s, use_abs=True)
    if variant != "no_mono":
        seeds = enforce_monotonic(seeds)
    if variant == "xcorr_only":
        return seeds
    width = 0.5 if variant == "wide_rms" else 0.2
    return rms_refine(signals, time_periods, seeds, width=width)


def fit_wavelength(lags, max_baseline_km):
    sel = Z_KM <= max_baseline_km
    z = Z_KM[sel]
    y = lags[sel]
    temporal_unc = np.full(len(z), TEMPORAL_UNC_PERIODS)
    spatial_unc = np.full(len(z), SPATIAL_UNC_KM)
    lam, lam_err, n_pts, chi2 = compute_wavelength_with_uncertainty(
        z, y, temporal_unc, spatial_unc
    )
    return lam, lam_err


# ============================================================================
# Monte Carlo sweep
# ============================================================================
def run_sweep(n_realizations):
    n_samples = int(round(N_PERIODS * PERIOD_S / DT_S))
    t_s = np.arange(n_samples) * DT_S
    time_periods = t_s / PERIOD_S

    seed_seq = np.random.SeedSequence(MASTER_SEED)
    child_seeds = seed_seq.spawn(len(LAMBDAS_TRUE_KM) * len(SNRS))

    # results[(lam, snr, variant, baseline)] -> array of recovered lambdas
    results = {}
    raw_profiles = {}  # (lam, snr) -> dict of example lag profiles per variant

    cfg = 0
    for lam in LAMBDAS_TRUE_KM:
        for snr in SNRS:
            sigma = sigma_for_snr(AMPLITUDE, snr)
            rng = np.random.default_rng(child_seeds[cfg])
            cfg += 1

            store = {(v, b): np.empty(n_realizations) for v in VARIANTS for b in BASELINES_KM}
            for r in range(n_realizations):
                phi0 = rng.uniform(0.0, 2.0 * np.pi)
                signals = np.array(
                    [synth_signal(z, t_s, AMPLITUDE, lam, phi0, sigma, rng) for z in Z_KM]
                )
                example = {}
                for v in VARIANTS:
                    lags = extract_lags(v, signals, t_s, time_periods, lam)
                    if r == 0:
                        example[v] = lags.copy()
                    for b in BASELINES_KM:
                        store[(v, b)][r], _ = fit_wavelength(lags, b)
                if r == 0:
                    # also keep the SIGNED raw xcorr lags for the folding audit
                    example["xcorr_signed"] = xcorr_seeds(signals, t_s, use_abs=False)
                    raw_profiles[(lam, snr)] = example

            for key, arr in store.items():
                results[(lam, snr) + key] = arr
            print(f"  done: lambda={lam:.0f} km, SNR={snr}", flush=True)

    return results, raw_profiles, t_s


# ============================================================================
# Reporting
# ============================================================================
def bias_pct(rec, lam):
    rec = rec[np.isfinite(rec)]
    return 100.0 * np.mean((rec - lam) / lam), 100.0 * np.std(rec / lam), len(rec)


def summarize(results, n_realizations):
    print("\n" + "=" * 100)
    print("PHASE-LAG EXTRACTOR MECHANISM ABLATION")
    print(f"{n_realizations} realizations per cell | shared signals across variants "
          f"| grid 0-300 km, dz 15 km | {N_PERIODS} cycles")
    print("=" * 100)
    for b in BASELINES_KM:
        print(f"\n--- Baseline <= {b:.0f} km ---")
        header = f"{'lambda':>7} {'SNR':>4} |" + "".join(f" {v:>11}" for v in VARIANTS)
        print(header)
        print("-" * len(header))
        for lam in LAMBDAS_TRUE_KM:
            for snr in SNRS:
                cells = []
                for v in VARIANTS:
                    bias, std, n = bias_pct(results[(lam, snr, v, b)], lam)
                    cells.append(f" {bias:>+7.2f}%   " if n else "      n/a  ")
                print(f"{lam:>5.0f}km {snr:>4d} |" + "".join(cells))
        print("(cell value = mean bias % of recovered lambda; positive = too long)")


def sanity_gate(results):
    """Production variant at 300 km baseline must reproduce the known
    validation pattern before ablation deltas are trusted."""
    checks = [
        (350.0, 40, 300.0, 5.0, 15.0),   # strong positive bias
        (460.0, 40, 300.0, -2.5, 2.5),   # unbiased
        (650.0, 40, 300.0, -4.0, 2.0),   # small negative-to-zero
    ]
    print("\nSANITY GATE (production variant vs synthetic_phase_lag_validation.py):")
    ok = True
    for lam, snr, b, lo, hi in checks:
        bias, _, _ = bias_pct(results[(lam, snr, "production", b)], lam)
        verdict = lo <= bias <= hi
        ok &= verdict
        print(f"  lambda={lam:.0f} SNR={snr}: bias {bias:+.2f}% expected in "
              f"[{lo:+.1f}, {hi:+.1f}] -> {'PASS' if verdict else 'FAIL'}")
    print(f"  GATE: {'PASS' if ok else 'FAIL'}")
    return ok


def make_figure(results, raw_profiles, n_realizations):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # -- (a) Folding audit: raw signed xcorr lag vs truth, lambda=350, SNR=40 --
    ax = axes[0, 0]
    ex = raw_profiles[(350.0, 40)]
    truth = Z_KM / 350.0
    ax.plot(Z_KM, truth, "k--", lw=1.5, label="true lag x/350")
    ax.plot(Z_KM, ex["xcorr_signed"], "o-", color="C3", label="raw xcorr lag (signed)")
    ax.plot(Z_KM, np.abs(ex["xcorr_signed"]), "s-", color="C1", alpha=0.7,
            label="abs(xcorr lag)")
    prod = ex["production"]
    ax.plot(Z_KM, prod, "^-", color="C0", label="production lags (after clamp+RMS)")
    ax.axvline(175.0, color="gray", ls=":", label=r"fold point $x=\lambda/2$")
    ax.axhline(0.5, color="gray", ls=":", alpha=0.5)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Phase lag (wave periods)")
    ax.set_title(r"Folding audit: $\lambda$=350 km, SNR=40, one realization")
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, **PANEL_LABEL_KW)
    ax.legend(fontsize=8, loc="lower left")

    # -- (b) Example lag profiles per variant, lambda=350, SNR=40 --
    ax = axes[0, 1]
    ax.plot(Z_KM, truth, "k--", lw=2, label="truth")
    for v in VARIANTS:
        ax.plot(Z_KM, ex[v], "o-", ms=3, alpha=0.8, label=v)
    ax.axvline(175.0, color="gray", ls=":")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Phase lag (wave periods)")
    ax.set_title(r"Lag profiles by variant: $\lambda$=350 km, SNR=40")
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, **PANEL_LABEL_KW)
    ax.legend(fontsize=8, loc="lower right")

    # -- (c,d) Bias by variant, per lambda, SNR=40 and SNR=5 (300 km baseline) --
    width = 0.12
    xpos = np.arange(len(LAMBDAS_TRUE_KM))
    for panel, (ax, snr) in zip("cd", zip(axes[1], SNRS[::-1])):  # SNR=40 left, SNR=5 right
        for k, v in enumerate(VARIANTS):
            biases = [bias_pct(results[(lam, snr, v, 300.0)], lam)[0]
                      for lam in LAMBDAS_TRUE_KM]
            errs = [bias_pct(results[(lam, snr, v, 300.0)], lam)[1] / np.sqrt(n_realizations)
                    for lam in LAMBDAS_TRUE_KM]
            ax.bar(xpos + (k - len(VARIANTS) / 2 + 0.5) * width, biases, width,
                   yerr=errs, capsize=2, label=v)
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{lam:.0f} km" for lam in LAMBDAS_TRUE_KM])
        ax.set_xlabel(r"Imposed wavelength $\lambda$")
        ax.set_ylabel("Mean bias (%)")
        ax.set_title(f"Recovered-$\\lambda$ bias by variant, SNR={snr}, baseline 300 km")
        ax.text(0.02, 0.98, f"({panel})", transform=ax.transAxes, **PANEL_LABEL_KW)
        if panel == "c":
            ax.legend(fontsize=8, ncol=2, loc="lower right")

    fig.tight_layout()
    for path in (FIG_NAME, FIG_S4_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        print(f"\nSaved figure: {path}")


def save_npz(results, n_realizations):
    payload = {
        f"{lam:.0f}_{snr}_{v}_{b:.0f}": arr
        for (lam, snr, v, b), arr in results.items()
    }
    payload["z_km"] = Z_KM
    payload["n_realizations"] = np.array(n_realizations)
    np.savez(NPZ_NAME, **payload)
    print(f"Saved results: {NPZ_NAME}")


# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="10 realizations/cell")
    args = parser.parse_args()

    n_real = 10 if args.quick else N_REALIZATIONS
    print(f"Running ablation sweep: {n_real} realizations per (lambda, SNR) cell",
          flush=True)
    results, raw_profiles, t_s = run_sweep(n_real)
    summarize(results, n_real)
    gate_ok = sanity_gate(results)
    make_figure(results, raw_profiles, n_real)
    save_npz(results, n_real)
    sys.exit(0 if gate_ok else 1)
