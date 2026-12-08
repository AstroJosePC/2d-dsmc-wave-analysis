"""
Paired synthetic scenario ladder: phase-lag/ODR vs Bayesian waveform retrieval.

Both pipelines run on IDENTICAL synthetic realizations (shared seeds), so every
difference in recovered horizontal wavelength is attributable to the method,
not the noise. This is the test that adjudicates the S6 discrepancy
(phase-lag lambda_h ~ 445 km vs Bayesian ~ 514 km at 230 km altitude).

Pipelines under test (no production code modified):
  - Phase-lag: the exact production extractors from
    compare_horizontal_phase_lag_profiles.py (xcorr seed -> monotonicity ->
    constrained RMS -> ODR). Known caveat: bypasses the production Pass-2
    time-windowing, as in synthetic_phase_lag_validation.py.
  - Bayesian: the v2 machinery from s6_bayesian_waveform_retrieval_v2.py
    (reparameterized model, Laplace-seeded adaptive Metropolis).

Geometry mirrors S6 at 230 km: two independent wedge edges, 14 columns per
edge at 22.22 km spacing (out to ~311 km), dt = 6.5 s, P = 661 s, 5 forcing
periods (matching the production Bayesian fit window).

Scenario ladder (each isolates one suspected mechanism):
  A parity     constant SNR=20, plane wave           -> baseline bias + CI coverage
  B decay      A(x)=A0 exp(-x/115 km), sigma_n fixed -> (A/sigma)^2 weighting alone
  C transient  B + pre-arrival quiet + cosine ramp   -> suspected Bayesian long-bias
  D curved     B + two-zone lambda(x): 550 km (x<150) -> 450 km  -> reconciliation test
  E steepening B + phase-locked 2nd harmonic (20%)   -> pure-sinusoid assumption

Scenario A is a calibration gate: if either method is biased there, later
scenarios are uninterpretable and the run aborts (override with --ignore-gate).

Run headless:
    python synthetic_method_comparison.py [--quick] [--scenarios A,B,...] [--ignore-gate]
"""

from __future__ import annotations

import argparse
import time as time_module
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import compare_horizontal_phase_lag_profiles as chp
import s6_bayesian_waveform_retrieval as v1
import s6_bayesian_waveform_retrieval_v2 as v2
from s6_bayesian_waveform_retrieval import WaveDataset

# ============================================================================
# Experiment constants (parity with the S6 production analysis)
# ============================================================================
PERIOD_S = 661.0
OMEGA = 2.0 * np.pi / PERIOD_S
DT_S = 6.5
N_PERIODS = 5
D_PHI_KM = 22.22            # S6 horizontal resolution at 230 km
N_STEPS_OUT = 14            # columns per edge (matches ceil(300/22.22))

A0_PCT = 13.0               # driving amplitude at the edge (percent)
L_ATT_KM = 115.0            # S6 posterior attenuation length
SIGMA_N_PCT = 1.75          # absolute noise floor (percent, S6 posterior sigma)
PARITY_SNR = 20.0           # scenario A: constant power SNR

TWO_ZONE = {"lam_near": 550.0, "lam_far": 450.0, "x_break": 150.0}
HARMONIC_FRACTION = 0.20    # scenario E: 2nd-harmonic amplitude fraction
RAMP_PERIODS = 1.0          # scenario C: cosine ramp duration after arrival

N_REALIZATIONS = 100
MASTER_SEED = 20260707

# Bayesian sampler size per realization (Laplace-seeded, so short chains suffice)
BAYES_N_WALKERS = 4
BAYES_N_STEPS = 4000
MAP_LAMBDA_STARTS = (350.0, 450.0, 650.0)

# Calibration gate (scenario A): |bias| and coverage window
GATE_BIAS_PCT = 2.0
GATE_COVERAGE = (0.55, 0.80)   # binomial noise band around 0.68 for N=100

TIMING_WARN_S = 300.0

SCENARIOS: Dict[str, Dict] = {
    "A": {"title": "parity (no decay, SNR=20)", "decay": False, "transient": False,
          "harmonic": False, "profile": "plane", "lambdas": [350.0, 460.0, 650.0]},
    "B": {"title": "realistic decay", "decay": True, "transient": False,
          "harmonic": False, "profile": "plane", "lambdas": [350.0, 460.0, 650.0]},
    "C": {"title": "decay + onset transient", "decay": True, "transient": True,
          "harmonic": False, "profile": "plane", "lambdas": [460.0]},
    "D": {"title": "decay + two-zone curved phase", "decay": True, "transient": False,
          "harmonic": False, "profile": "two_zone", "lambdas": [np.nan]},
    "E": {"title": "decay + 2nd-harmonic steepening", "decay": True, "transient": False,
          "harmonic": True, "profile": "plane", "lambdas": [460.0]},
}
SCENARIO_ORDER = ["A", "B", "C", "D", "E"]

OUTPUT_DIR = Path("synthetic_method_comparison_figures")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================================
# Synthetic signal generation
# ============================================================================
def phase_of_x(x_km: np.ndarray, profile: str, lam_km: float) -> np.ndarray:
    """Cumulative phase (radians) at distance x for the chosen phase profile."""
    x = np.asarray(x_km, dtype=float)
    if profile == "plane":
        return 2.0 * np.pi * x / lam_km
    if profile == "two_zone":
        near = np.minimum(x, TWO_ZONE["x_break"]) / TWO_ZONE["lam_near"]
        far = np.maximum(x - TWO_ZONE["x_break"], 0.0) / TWO_ZONE["lam_far"]
        return 2.0 * np.pi * (near + far)
    raise ValueError(f"Unknown phase profile: {profile}")


def make_edge_stack(cfg: Dict, lam_km: float, phi0: float, t_s: np.ndarray,
                    rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One wedge edge: (n_cols, n_t) noisy perturbation stack and distances.

    Column 0 is the edge reference (x = 0); columns 1..N_STEPS_OUT step outward.
    """
    x_km = np.arange(N_STEPS_OUT + 1) * D_PHI_KM
    phases = phase_of_x(x_km, cfg["profile"], lam_km)

    if cfg["decay"]:
        amplitude = A0_PCT * np.exp(-x_km / L_ATT_KM)
        sigma_n = SIGMA_N_PCT
    else:
        amplitude = np.full_like(x_km, A0_PCT)
        sigma_n = A0_PCT / np.sqrt(2.0 * PARITY_SNR)

    arg = OMEGA * t_s[None, :] - phases[:, None] + phi0
    clean = amplitude[:, None] * np.sin(arg)
    if cfg["harmonic"]:
        clean = clean + HARMONIC_FRACTION * amplitude[:, None] * np.sin(2.0 * arg)

    if cfg["transient"]:
        # Horizontal phase speed sets arrival; cosine ramp over RAMP_PERIODS.
        lam_speed = TWO_ZONE["lam_far"] if cfg["profile"] == "two_zone" else lam_km
        t_arr = x_km * PERIOD_S / lam_speed
        dt_after = t_s[None, :] - t_arr[:, None]
        ramp = np.clip(dt_after / (RAMP_PERIODS * PERIOD_S), 0.0, 1.0)
        ramp = 0.5 * (1.0 - np.cos(np.pi * ramp))
        clean = clean * ramp

    noisy = clean + sigma_n * rng.standard_normal(clean.shape)
    return noisy, x_km


def make_realization(cfg: Dict, lam_km: float, rng: np.random.Generator):
    """Two independent edges sharing phi0; returns (stacks, x_km, t_s, sigma_n)."""
    n_samples = int(round(N_PERIODS * PERIOD_S / DT_S))
    t_s = np.arange(n_samples) * DT_S
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    left, x_km = make_edge_stack(cfg, lam_km, phi0, t_s, rng)
    right, _ = make_edge_stack(cfg, lam_km, phi0, t_s, rng)
    sigma_n = SIGMA_N_PCT if cfg["decay"] else A0_PCT / np.sqrt(2.0 * PARITY_SNR)
    return (left, right), x_km, t_s, sigma_n


# ============================================================================
# Pipeline 1: production phase-lag extraction (as synthetic_phase_lag_validation)
# ============================================================================
def phase_lag_wavelength(stacks, x_km: np.ndarray, t_s: np.ndarray) -> Tuple[float, float]:
    """Run the production extractors on both edges, combine as production main()."""
    time_periods = t_s / PERIOD_S
    all_lags = []

    for stack in stacks:
        wf_ref = stack[0]
        # Pass 1: cross-correlation seeds (production uses abs lag)
        phase_delays = np.zeros(len(x_km))
        for i in range(1, len(x_km)):
            lag_periods, _ = chp.get_phase_lag_xcorr(wf_ref, stack[i], t_s, PERIOD_S)
            phase_delays[i] = abs(lag_periods)
        # Pass 2: monotonicity enforcement
        for i in range(1, len(phase_delays)):
            if phase_delays[i] < phase_delays[i - 1]:
                phase_delays[i] = phase_delays[i - 1]
        # Pass 3: constrained RMS refinement
        lags = np.zeros(len(x_km))
        for i in range(1, len(x_km)):
            opt_lag, _ = chp.find_optimal_phase_lag_constrained(
                wf_ref, stack[i], time_periods, initial_lag=phase_delays[i]
            )
            lags[i] = opt_lag
        all_lags.append(lags)

    # Combine left + right exactly as production (reference point included once)
    distances = np.concatenate([x_km, x_km[1:]])
    lags = np.concatenate([all_lags[0], all_lags[1][1:]])
    temporal_unc = np.full(len(distances), DT_S / PERIOD_S)
    temporal_unc[0] = 0.0
    spatial_unc = np.full(len(distances), D_PHI_KM)
    spatial_unc[0] = 0.0

    lam, lam_err, _, _ = chp.compute_wavelength_with_uncertainty(
        distances, lags, temporal_unc, spatial_unc
    )
    return float(lam), float(lam_err)


# ============================================================================
# Pipeline 2: v2 Bayesian retrieval on the same arrays
# ============================================================================
def build_wave_dataset(stacks, x_km: np.ndarray, t_s: np.ndarray, sigma_n: float) -> WaveDataset:
    """Assemble the v1/v2 WaveDataset from synthetic stacks (both edges, no refs)."""
    observed = np.vstack([stacks[0][1:], stacks[1][1:]])
    distances = np.concatenate([x_km[1:], x_km[1:]])
    n_cols = observed.shape[0]
    return WaveDataset(
        time_s=t_s,
        time_relative_s=t_s - t_s[0],
        distances_km=distances,
        observed=observed,
        edge_labels=np.array(["left"] * (n_cols // 2) + ["right"] * (n_cols // 2)),
        column_indices=np.arange(n_cols),
        altitude_km=230.0,
        horizontal_resolution_km=D_PHI_KM,
        period_s=PERIOD_S,
        omega_rad_s=OMEGA,
        wave_start_s=0.0,
        wave_end_s=float(t_s[-1]),
        noise_floor=float(sigma_n),
    )


def bayesian_wavelength(dataset: WaveDataset, seed: int,
                        n_walkers: int, n_steps: int) -> Tuple[float, float, float, float]:
    """Full v2 retrieval; returns (lambda_median, lo68, hi68, mean_acceptance)."""
    x_ref = v2.compute_reference_distance(dataset)
    theta_map, _ = v2.fit_map_v2(dataset, x_ref, lam_starts=MAP_LAMBDA_STARTS)
    cov = v2.laplace_covariance(dataset, x_ref, theta_map)
    run = v2.run_adaptive_metropolis(dataset, x_ref, theta_map, cov, seed,
                                     n_walkers=n_walkers, n_steps=n_steps)
    lam_samples = np.exp(run.samples[:, 0])
    lo, med, hi = np.percentile(lam_samples, [16, 50, 84])
    return float(med), float(lo), float(hi), float(np.mean(run.acceptance_rates))


# ============================================================================
# Cell runner: one (scenario, lambda) with N paired realizations
# ============================================================================
def run_cell(name: str, cfg: Dict, lam_km: float, n_realizations: int,
             n_walkers: int, n_steps: int, seed_seq: np.random.SeedSequence) -> Dict:
    """Run both pipelines on n paired realizations; returns raw arrays."""
    child_seeds = seed_seq.spawn(n_realizations)
    out = {
        "pl_lam": np.full(n_realizations, np.nan),
        "pl_err": np.full(n_realizations, np.nan),
        "bay_lam": np.full(n_realizations, np.nan),
        "bay_lo": np.full(n_realizations, np.nan),
        "bay_hi": np.full(n_realizations, np.nan),
        "bay_accept": np.full(n_realizations, np.nan),
    }

    for r in range(n_realizations):
        rng = np.random.default_rng(child_seeds[r])
        t0 = time_module.perf_counter()

        stacks, x_km, t_s, sigma_n = make_realization(cfg, lam_km, rng)

        pl_lam, pl_err = phase_lag_wavelength(stacks, x_km, t_s)
        out["pl_lam"][r] = pl_lam
        out["pl_err"][r] = pl_err

        dataset = build_wave_dataset(stacks, x_km, t_s, sigma_n)
        sampler_seed = int(child_seeds[r].generate_state(1)[0] % (2 ** 31))
        med, lo, hi, accept = bayesian_wavelength(dataset, sampler_seed, n_walkers, n_steps)
        out["bay_lam"][r] = med
        out["bay_lo"][r] = lo
        out["bay_hi"][r] = hi
        out["bay_accept"][r] = accept

        elapsed = time_module.perf_counter() - t0
        if r == 0:
            print(f"    first realization: {elapsed:.1f} s "
                  f"(cell ETA ~{elapsed * n_realizations / 60:.1f} min)")
            if elapsed > TIMING_WARN_S:
                print(f"    WARNING: exceeds {TIMING_WARN_S:.0f} s/realization; "
                      f"consider --quick or fewer realizations")
    return out


def summarize_cell(name: str, lam_truth: float, out: Dict) -> Dict:
    """Bias/spread/RMSE per method + Bayesian and phase-lag 68% coverage."""
    stats = {}
    for method, key in (("phase_lag", "pl_lam"), ("bayesian", "bay_lam")):
        rec = out[key]
        rec = rec[np.isfinite(rec)]
        entry = {"mean": float(np.mean(rec)), "std": float(np.std(rec)), "n": int(len(rec))}
        if np.isfinite(lam_truth):
            frac = (rec - lam_truth) / lam_truth
            entry["bias_pct"] = float(100.0 * np.mean(frac))
            entry["rmse_pct"] = float(100.0 * np.sqrt(np.mean(frac ** 2)))
        stats[method] = entry

    if np.isfinite(lam_truth):
        pl_cover = np.abs(out["pl_lam"] - lam_truth) <= out["pl_err"]
        bay_cover = (out["bay_lo"] <= lam_truth) & (lam_truth <= out["bay_hi"])
        stats["phase_lag"]["coverage"] = float(np.nanmean(pl_cover))
        stats["bayesian"]["coverage"] = float(np.nanmean(bay_cover))

    stats["bay_accept_mean"] = float(np.nanmean(out["bay_accept"]))
    return stats


def print_cell(name: str, lam_truth: float, stats: Dict) -> None:
    truth_txt = f"{lam_truth:.0f} km" if np.isfinite(lam_truth) else "two-zone 550->450 km"
    print(f"  truth = {truth_txt}")
    for method in ("phase_lag", "bayesian"):
        s = stats[method]
        line = f"    {method:<10} mean {s['mean']:6.1f} km  std {s['std']:5.1f} km"
        if "bias_pct" in s:
            line += f"  bias {s['bias_pct']:+6.2f}%  RMSE {s['rmse_pct']:5.2f}%"
        if "coverage" in s:
            line += f"  68% coverage {100 * s['coverage']:4.0f}%"
        print(line)
    print(f"    bayesian sampler mean acceptance: {stats['bay_accept_mean']:.3f}")


# ============================================================================
# Gate + figures
# ============================================================================
def scenario_a_gate(cell_stats: Dict[Tuple[str, float], Dict]) -> bool:
    """Calibration gate at scenario A, lambda = 460 km only (per plan).

    The phase-lag extractor has a KNOWN short-lambda bias (already visible in
    synthetic_phase_lag_validation.py at 350 km); the 350/650 cells are
    reported but not gated.
    """
    ok = True
    for (scen, lam), stats in cell_stats.items():
        if scen != "A" or abs(lam - 460.0) > 1.0:
            continue
        for method in ("phase_lag", "bayesian"):
            bias = stats[method].get("bias_pct", np.nan)
            if not np.isfinite(bias) or abs(bias) > GATE_BIAS_PCT:
                print(f"  GATE FAIL: {method} bias {bias:+.2f}% at lambda={lam:.0f} "
                      f"(limit {GATE_BIAS_PCT}%)")
                ok = False
        cov = stats["bayesian"].get("coverage", np.nan)
        if not (GATE_COVERAGE[0] <= cov <= GATE_COVERAGE[1]):
            print(f"  GATE FAIL: bayesian coverage {100 * cov:.0f}% at lambda={lam:.0f} "
                  f"(window {100 * GATE_COVERAGE[0]:.0f}-{100 * GATE_COVERAGE[1]:.0f}%)")
            ok = False
    print(f"  Scenario A calibration gate: {'PASS' if ok else 'FAIL'}")
    return ok


def make_figures(cell_results: Dict, cell_stats: Dict) -> None:
    """(1) recovered-vs-truth for A/B; (2) distributions for C/D/E; (3) coverage bars."""
    # ---- Figure 1: scenarios A and B, recovered vs truth, both methods ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, scen in zip(axes, ("A", "B")):
        lams = sorted({lam for (s, lam) in cell_results if s == scen and np.isfinite(lam)})
        if not lams:
            ax.axis("off")
            continue
        for offset, method, key, color in ((-8, "phase-lag", "pl_lam", "darkblue"),
                                           (8, "Bayesian", "bay_lam", "crimson")):
            means = [np.nanmean(cell_results[(scen, lam)][key]) for lam in lams]
            stds = [np.nanstd(cell_results[(scen, lam)][key]) for lam in lams]
            ax.errorbar(np.array(lams) + offset, means, yerr=stds, fmt="o",
                        color=color, capsize=4, markersize=9, label=method)
        lims = [min(lams) - 60, max(lams) + 60]
        ax.plot(lims, lims, "k--", lw=1.5, label="1:1")
        ax.set_xlim(lims)
        ax.set_xlabel("True wavelength (km)", fontsize=14)
        ax.set_ylabel("Recovered wavelength (km)", fontsize=14)
        ax.set_title(f"Scenario {scen}: {SCENARIOS[scen]['title']}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.4)
    plt.tight_layout()
    path = OUTPUT_DIR / "scenarios_AB_recovery.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # ---- Figure 2: scenarios C, D, E distributions ----
    present = [s for s in ("C", "D", "E") if any(k[0] == s for k in cell_results)]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(6 * len(present), 7), squeeze=False)
        for ax, scen in zip(axes[0], present):
            key0 = next(k for k in cell_results if k[0] == scen)
            res = cell_results[key0]
            data = [res["pl_lam"][np.isfinite(res["pl_lam"])],
                    res["bay_lam"][np.isfinite(res["bay_lam"])]]
            parts = ax.violinplot(data, positions=[1, 2], showmedians=True, widths=0.7)
            for body, color in zip(parts["bodies"], ("darkblue", "crimson")):
                body.set_facecolor(color)
                body.set_alpha(0.4)
            if scen == "D":
                ax.axhline(TWO_ZONE["lam_near"], color="gray", linestyle="--",
                           label=f"near truth {TWO_ZONE['lam_near']:.0f} km")
                ax.axhline(TWO_ZONE["lam_far"], color="black", linestyle="--",
                           label=f"far truth {TWO_ZONE['lam_far']:.0f} km")
                ax.axhline(514.2, color="crimson", linestyle=":",
                           label="S6 Bayesian 514 km")
                ax.axhline(445.0, color="darkblue", linestyle=":",
                           label="S6 phase-lag ~445 km")
            else:
                truth = key0[1]
                ax.axhline(truth, color="black", linestyle="--", label=f"truth {truth:.0f} km")
            ax.set_xticks([1, 2])
            ax.set_xticklabels(["phase-lag", "Bayesian"], fontsize=12)
            ax.set_ylabel("Recovered wavelength (km)", fontsize=13)
            ax.set_title(f"Scenario {scen}: {SCENARIOS[scen]['title']}",
                         fontsize=12, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(alpha=0.4)
        plt.tight_layout()
        path = OUTPUT_DIR / "scenarios_CDE_distributions.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    # ---- Figure 3: 68% coverage bars ----
    labels, pl_cov, bay_cov = [], [], []
    for (scen, lam), stats in sorted(cell_stats.items()):
        if "coverage" not in stats.get("bayesian", {}):
            continue
        labels.append(f"{scen}\n{lam:.0f}")
        pl_cov.append(100 * stats["phase_lag"]["coverage"])
        bay_cov.append(100 * stats["bayesian"]["coverage"])
    if labels:
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(labels)), 6))
        xs = np.arange(len(labels))
        ax.bar(xs - 0.18, pl_cov, width=0.36, color="darkblue", alpha=0.75, label="phase-lag")
        ax.bar(xs + 0.18, bay_cov, width=0.36, color="crimson", alpha=0.75, label="Bayesian")
        ax.axhline(68, color="black", linestyle="--", label="target 68%")
        ax.axhspan(100 * GATE_COVERAGE[0], 100 * GATE_COVERAGE[1], color="gray", alpha=0.12)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel("68% interval coverage (%)", fontsize=13)
        ax.set_title("Credible/confidence interval coverage by scenario", fontsize=13,
                     fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3, axis="y")
        plt.tight_layout()
        path = OUTPUT_DIR / "coverage_by_scenario.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")


# ============================================================================
# Main
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired synthetic method comparison")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 8 realizations, short chains")
    parser.add_argument("--scenarios", type=str, default=",".join(SCENARIO_ORDER),
                        help="comma-separated subset, e.g. A or A,D")
    parser.add_argument("--ignore-gate", action="store_true",
                        help="continue past a failed scenario-A calibration gate")
    parser.add_argument("--no-cache", action="store_true",
                        help="recompute cells even if a matching results npz exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time_module.perf_counter()

    n_real = 8 if args.quick else N_REALIZATIONS
    n_walkers = 3 if args.quick else BAYES_N_WALKERS
    n_steps = 1500 if args.quick else BAYES_N_STEPS
    requested = [s.strip().upper() for s in args.scenarios.split(",") if s.strip()]
    scenarios = [s for s in SCENARIO_ORDER if s in requested]

    print("=" * 76)
    print("PAIRED SYNTHETIC METHOD COMPARISON (phase-lag vs Bayesian, shared seeds)")
    print("=" * 76)
    print(f"Realizations/cell: {n_real} | Bayesian: {n_walkers} walkers x {n_steps} steps")
    print(f"Scenarios: {scenarios}")

    # Deterministic per-cell seeds, independent of the requested subset.
    # Keyed by (scenario, lambda-index) because NaN (scenario D) is not a
    # usable dict key.
    seed_root = np.random.SeedSequence(MASTER_SEED)
    all_cells = [(scen, i) for scen in SCENARIO_ORDER
                 for i in range(len(SCENARIOS[scen]["lambdas"]))]
    spawned = seed_root.spawn(len(all_cells))
    cell_seeds = dict(zip(all_cells, spawned))

    cell_results, cell_stats = {}, {}
    for scen in scenarios:
        cfg = SCENARIOS[scen]
        print(f"\n--- Scenario {scen}: {cfg['title']} ---")
        for lam_idx, lam in enumerate(cfg["lambdas"]):
            lam = float(lam)
            label = f"lambda_true={lam:.0f} km" if np.isfinite(lam) else "two-zone profile"
            cache_path = OUTPUT_DIR / f"results_scenario_{scen}_{lam:.0f}.npz"

            out = None
            if cache_path.exists() and not args.no_cache:
                with np.load(cache_path) as saved:
                    if int(saved["n_realizations"]) == n_real:
                        out = {key: np.asarray(saved[key]) for key in
                               ("pl_lam", "pl_err", "bay_lam", "bay_lo", "bay_hi",
                                "bay_accept")}
                        print(f"  [{scen}] {label}: loaded cached results "
                              f"({cache_path.name})")

            if out is None:
                print(f"  [{scen}] {label}, {n_real} realizations ...")
                out = run_cell(scen, cfg, lam, n_real, n_walkers, n_steps,
                               cell_seeds[(scen, lam_idx)])
                np.savez_compressed(cache_path, **out, lam_truth=lam,
                                    n_realizations=n_real)

            stats = summarize_cell(scen, lam, out)
            cell_results[(scen, lam)] = out
            cell_stats[(scen, lam)] = stats
            print_cell(scen, lam, stats)

        if scen == "A":
            gate_ok = scenario_a_gate(cell_stats)
            if not gate_ok and not args.ignore_gate and len(scenarios) > 1:
                print("\nABORTING before B-E: scenario A calibration gate failed "
                      "(rerun with --ignore-gate to override).")
                make_figures(cell_results, cell_stats)
                return

    # ---- Summary table ----
    print("\n" + "=" * 76)
    print("SUMMARY (both methods, identical realizations)")
    print("=" * 76)
    header = (f"{'cell':<10}{'truth':<10}{'method':<11}{'mean':<9}{'std':<8}"
              f"{'bias %':<9}{'RMSE %':<9}{'cover %':<8}")
    print(header)
    print("-" * len(header))
    for (scen, lam), stats in sorted(cell_stats.items()):
        truth_txt = f"{lam:.0f}" if np.isfinite(lam) else "550/450"
        for method in ("phase_lag", "bayesian"):
            s = stats[method]
            bias = f"{s.get('bias_pct', float('nan')):+.2f}"
            rmse = f"{s.get('rmse_pct', float('nan')):.2f}"
            cover = f"{100 * s['coverage']:.0f}" if "coverage" in s else "-"
            print(f"{scen:<10}{truth_txt:<10}{method:<11}{s['mean']:<9.1f}{s['std']:<8.1f}"
                  f"{bias:<9}{rmse:<9}{cover:<8}")

    # Scenario D verdict
    d_key = next((k for k in cell_stats if k[0] == "D"), None)
    if d_key is not None:
        d = cell_stats[d_key]
        print("\n[Scenario D verdict] two-zone truth 550 km (x<150) -> 450 km:")
        print(f"  phase-lag reports {d['phase_lag']['mean']:.1f} km "
              f"(S6 observed ~445 km)")
        print(f"  Bayesian  reports {d['bayesian']['mean']:.1f} km "
              f"(S6 observed ~514 km)")
        print("  If the synthetic split reproduces the observed split, the S6")
        print("  discrepancy is explained by distance-weighting of a curved phase")
        print("  profile rather than an error in either method.")

    make_figures(cell_results, cell_stats)

    print(f"\nTotal runtime: {(time_module.perf_counter() - start) / 60:.1f} min")
    print("=" * 76)


if __name__ == "__main__":
    main()
