"""
S6 Bayesian horizontal waveform retrieval.

This script keeps the existing DSMC loading and wedge-geometry contract, but
replaces the phase-lag ODR fit with a direct Bayesian forward model for the
perturbation wavefield at the reference altitude.

The forward model is a damped traveling sinusoid with fixed forcing frequency:

    eta(x, t) = A0 * exp(-x / L_att) * sin(omega * t - 2*pi*x/lambda_h + phi0) + eps
    eps ~ N(0, sigma^2)

The implementation uses a lightweight Metropolis sampler so the workflow stays
self-contained even when optional Bayesian packages are unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time as time_module
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import compare_horizontal_phase_lag_profiles as chp
from optimized_loader import OptimizedDSMCDataProcessor


if sys.platform == "darwin":
    S6_PATH = "/Volumes/MyBook/ArchiveSims/Results_20240722_041906.318"
else:
    S6_PATH = r"Z:\ArchiveSims\Results_20240722_041906.318"

# REFERENCE_ALTITUDE_KM = chp.REFERENCE_ALTITUDE_KM
REFERENCE_ALTITUDE_KM = 230
MAX_DISTANCE_KM = 300.0

# Sampler controls. Increase these first if the posterior still looks noisy.
SAMPLER_N_WALKERS = 32
SAMPLER_N_STEPS = 6000
SAMPLER_BURN_IN = 2000
SAMPLER_SEED = 42

# Proposal width in transformed parameter space:
# [log(lambda), log(L_att), log(A0), phi0, log(sigma)].
# SAMPLER_PROPOSAL_SCALE = np.array([0.06, 0.08, 0.08, 0.12, 0.08], dtype=float)
SAMPLER_PROPOSAL_SCALE = np.array([0.01, 0.015, 0.02, 0.03, 0.015], dtype=float)

# Posterior draw budgets for summaries and figures.
CORNER_SAMPLE_CAP = 2000
PREDICTIVE_DRAW_COUNT = 400

OUTPUT_DIR = chp.FIG_OUTPUT_DIR / "bayesian_waveform"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CORNER_FIG_PATH = OUTPUT_DIR / "s6_bayesian_corner.png"
FIT_FIG_PATH = OUTPUT_DIR / "s6_bayesian_fit.png"
SAMPLES_PATH = OUTPUT_DIR / "s6_bayesian_posterior_samples.npz"
SUMMARY_PATH = OUTPUT_DIR / "s6_bayesian_summary.json"


@dataclass
class WaveDataset:
    """Observed waveform stack for a single altitude."""

    time_s: np.ndarray
    time_relative_s: np.ndarray
    distances_km: np.ndarray
    observed: np.ndarray
    edge_labels: np.ndarray
    column_indices: np.ndarray
    altitude_km: float
    horizontal_resolution_km: float
    period_s: float
    omega_rad_s: float
    wave_start_s: float
    wave_end_s: float
    noise_floor: float


@dataclass
class SamplerResult:
    """Posterior samples and sampler diagnostics."""

    samples: np.ndarray
    log_prob: np.ndarray
    acceptance_rates: np.ndarray
    map_theta: np.ndarray
    map_log_prob: float


@dataclass
class PosteriorState:
    """Posterior outputs reused for figure regeneration."""

    sampler: SamplerResult
    summary: Dict[str, Dict[str, float]]
    dataset: WaveDataset


PARAM_BOUNDS = {
    "log_lambda": (math.log(100.0), math.log(1500.0)),
    "log_latt": (math.log(30.0), math.log(10000.0)),
    "log_amp": (math.log(1e-3), math.log(1e4)),
    "phi0": (0.0, 2.0 * math.pi),
    "log_sigma": (math.log(1e-4), math.log(1e3)),
}


def wrap_phase(phi: float) -> float:
    """Wrap a phase angle into [0, 2*pi)."""

    return float(np.mod(phi, 2.0 * np.pi))


def physical_parameters(theta: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Convert transformed parameters to physical values."""

    lambda_h = float(np.exp(theta[0]))
    attenuation_length = float(np.exp(theta[1]))
    amplitude = float(np.exp(theta[2]))
    phase0 = wrap_phase(theta[3])
    sigma = float(np.exp(theta[4]))
    return lambda_h, attenuation_length, amplitude, phase0, sigma


def log_prior(theta: np.ndarray) -> float:
    """Uniform prior in transformed space with hard physical bounds."""

    bounds = list(PARAM_BOUNDS.values())
    if not all(lower <= value <= upper for value, (lower, upper) in zip(theta, bounds)):
        return -np.inf
    return 0.0


def predict_wave_stack(dataset: WaveDataset, theta: np.ndarray) -> np.ndarray:
    """Evaluate the damped traveling-wave model on the observed stack."""

    lambda_h, attenuation_length, amplitude, phase0, _ = physical_parameters(theta)
    distance_term = np.exp(-dataset.distances_km[:, None] / attenuation_length)
    phase_term = (
        dataset.omega_rad_s * dataset.time_relative_s[None, :]
        - 2.0 * np.pi * dataset.distances_km[:, None] / lambda_h
        + phase0
    )
    return amplitude * distance_term * np.sin(phase_term)


def log_likelihood(dataset: WaveDataset, theta: np.ndarray) -> float:
    """Gaussian log-likelihood for the stacked waveform."""

    _, _, _, _, sigma = physical_parameters(theta)
    if not np.isfinite(sigma) or sigma <= 0.0:
        return -np.inf

    model = predict_wave_stack(dataset, theta)
    residual = dataset.observed - model
    variance = sigma * sigma
    return float(-0.5 * np.sum((residual * residual) / variance + np.log(2.0 * np.pi * variance)))


def log_posterior(dataset: WaveDataset, theta: np.ndarray) -> float:
    """Posterior up to an additive constant."""

    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(dataset, theta)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


def estimate_initial_theta(dataset: WaveDataset) -> np.ndarray:
    """Build a reasonable starting point from the observed data."""

    amp_guess = float(max(np.nanmax(np.abs(dataset.observed)), 1e-2))
    sigma_guess = float(max(dataset.noise_floor, 1e-2))

    return np.array(
        [
            math.log(450.0),
            math.log(800.0),
            math.log(amp_guess),
            math.pi / 2.0,
            math.log(sigma_guess),
        ],
        dtype=float,
    )


def fit_map(dataset: WaveDataset, theta0: np.ndarray) -> Tuple[np.ndarray, float]:
    """Find a maximum a posteriori point to seed the sampler."""

    bounds = [PARAM_BOUNDS[name] for name in ("log_lambda", "log_latt", "log_amp", "phi0", "log_sigma")]

    def objective(theta: np.ndarray) -> float:
        value = log_posterior(dataset, theta)
        return -value if np.isfinite(value) else 1e100

    result = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        return theta0, log_posterior(dataset, theta0)
    return np.asarray(result.x, dtype=float), float(-result.fun)


def run_metropolis_ensemble(
    dataset: WaveDataset,
    map_theta: np.ndarray,
    n_walkers: int = SAMPLER_N_WALKERS,
    n_steps: int = SAMPLER_N_STEPS,
    burn_in: int = SAMPLER_BURN_IN,
    seed: int = SAMPLER_SEED,
) -> SamplerResult:
    """Run independent Metropolis chains around the MAP solution."""

    rng = np.random.default_rng(seed)
    ndim = map_theta.size

    walkers = np.tile(map_theta, (n_walkers, 1))
    walkers += rng.normal(scale=SAMPLER_PROPOSAL_SCALE, size=walkers.shape)
    walkers[:, 3] = np.mod(walkers[:, 3], 2.0 * np.pi)

    current_log_prob = np.array([log_posterior(dataset, walker) for walker in walkers], dtype=float)

    chain = np.empty((n_walkers, n_steps, ndim), dtype=float)
    log_prob_chain = np.empty((n_walkers, n_steps), dtype=float)
    accept_counts = np.zeros(n_walkers, dtype=int)

    for step in range(n_steps):
        for idx in range(n_walkers):
            proposal = walkers[idx] + rng.normal(scale=SAMPLER_PROPOSAL_SCALE, size=ndim)
            proposal[3] = np.mod(proposal[3], 2.0 * np.pi)
            proposal_log_prob = log_posterior(dataset, proposal)

            if np.isfinite(proposal_log_prob):
                log_accept_ratio = proposal_log_prob - current_log_prob[idx]
                if np.log(rng.uniform()) < log_accept_ratio:
                    walkers[idx] = proposal
                    current_log_prob[idx] = proposal_log_prob
                    accept_counts[idx] += 1

            chain[idx, step] = walkers[idx]
            log_prob_chain[idx, step] = current_log_prob[idx]

    burn_in = max(0, min(burn_in, n_steps - 1))
    flat_chain = chain[:, burn_in:, :].reshape(-1, ndim)
    flat_log_prob = log_prob_chain[:, burn_in:].reshape(-1)
    acceptance_rates = accept_counts / float(n_steps)

    best_idx = int(np.nanargmax(log_prob_chain))
    best_walker, best_step = np.unravel_index(best_idx, log_prob_chain.shape)
    map_from_chain = chain[best_walker, best_step]
    map_log_prob = float(log_prob_chain[best_walker, best_step])

    return SamplerResult(
        samples=flat_chain,
        log_prob=flat_log_prob,
        acceptance_rates=acceptance_rates,
        map_theta=np.asarray(map_from_chain, dtype=float),
        map_log_prob=map_log_prob,
    )


def credible_interval(values: np.ndarray) -> Tuple[float, float, float]:
    """Return median and 16th/84th percentiles."""

    q16, q50, q84 = np.percentile(values, [16, 50, 84])
    return float(q50), float(q16), float(q84)


def transform_samples(samples: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert transformed samples into physical parameter arrays."""

    return {
        "lambda_h": np.exp(samples[:, 0]),
        "l_att": np.exp(samples[:, 1]),
        "amplitude": np.exp(samples[:, 2]),
        "phi0": np.mod(samples[:, 3], 2.0 * np.pi),
        "sigma": np.exp(samples[:, 4]),
    }


def summarize_posterior(samples: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Summarize posterior medians and credible intervals in physical units."""

    physical = transform_samples(samples)
    summary = {}
    for name, values in physical.items():
        median, low, high = credible_interval(values)
        summary[name] = {"median": median, "low": low, "high": high}
    return summary


def stack_wave_observations(
    processor: OptimizedDSMCDataProcessor,
    time: np.ndarray,
    wave_start_s: float,
    wave_end_s: float,
    max_distance_km: float,
) -> WaveDataset:
    """Extract the waveform stack used by the Bayesian likelihood."""

    bg = processor.get_background_profiles()
    osc_cols = processor.compute_osc_cols()
    j_left, j_right = int(osc_cols[0]), int(osc_cols[-1])

    params = processor.params
    if params is None:
        raise ValueError("Simulation parameters are not loaded.")

    altitude_idx = int(np.argmin(np.abs(params.radial_cells - REFERENCE_ALTITUDE_KM)))
    actual_altitude_km = float(params.radial_cells[altitude_idx])
    horizontal_resolution_km = float(chp.compute_horizontal_resolution(params, actual_altitude_km))
    n_azi = processor.density_data.shape[2]
    n_steps = int(np.ceil(max_distance_km / horizontal_resolution_km))

    time_mask = (time >= wave_start_s) & (time <= wave_end_s)
    time_window = time[time_mask]
    time_relative = time_window - time_window[0]
    time_indices = np.where(time_mask)[0]

    background_density = bg["density"][altitude_idx]
    column_tracks = []
    distances = []
    edges = []
    columns = []

    for direction, edge_idx, step_sign in (("left", j_left, -1), ("right", j_right, 1)):
        for step in range(1, n_steps + 1):
            col_idx = edge_idx + step_sign * step
            if col_idx < 0 or col_idx >= n_azi:
                break

            density_series = processor.density_data[time_indices, altitude_idx, col_idx]
            perturbation = (density_series - background_density) / background_density * 100.0
            column_tracks.append(perturbation)
            distances.append(step * horizontal_resolution_km)
            edges.append(direction)
            columns.append(col_idx)

    if not column_tracks:
        raise ValueError("No horizontal columns available for the Bayesian fit.")

    observed = np.asarray(column_tracks, dtype=float)
    pre_time_mask = time < wave_start_s
    pre_indices = np.where(pre_time_mask)[0]
    if len(pre_indices) > 5:
        noise_tracks = []
        for col_idx in columns:
            density_series = processor.density_data[pre_indices, altitude_idx, col_idx]
            perturbation = (density_series - background_density) / background_density * 100.0
            noise_tracks.append(perturbation)
        noise_stack = np.asarray(noise_tracks, dtype=float)
        noise_floor = float(np.nanmedian(np.std(noise_stack, axis=1)))
    else:
        noise_floor = float(np.nanstd(observed))
    if not np.isfinite(noise_floor) or noise_floor <= 0.0:
        noise_floor = 1.0

    return WaveDataset(
        time_s=time_window,
        time_relative_s=time_relative,
        distances_km=np.asarray(distances, dtype=float),
        observed=observed,
        edge_labels=np.asarray(edges, dtype=object),
        column_indices=np.asarray(columns, dtype=int),
        altitude_km=actual_altitude_km,
        horizontal_resolution_km=horizontal_resolution_km,
        period_s=float(params.wave_period),
        omega_rad_s=float(params.omega_freq),
        wave_start_s=wave_start_s,
        wave_end_s=wave_end_s,
        noise_floor=noise_floor,
    )


def posterior_predictive_band(
    dataset: WaveDataset,
    samples: np.ndarray,
    column_index: int,
    n_draws: int = PREDICTIVE_DRAW_COUNT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute posterior predictive median and 68 percent band for one column."""

    draw_count = min(n_draws, len(samples))
    if draw_count == 0:
        raise ValueError("No posterior samples available.")

    rng = np.random.default_rng(123)
    draw_ids = rng.choice(len(samples), size=draw_count, replace=False)
    draws = samples[draw_ids]
    x = dataset.distances_km[column_index]
    predictions = []
    for theta in draws:
        lambda_h, attenuation_length, amplitude, phase0, _ = physical_parameters(theta)
        prediction = amplitude * np.exp(-x / attenuation_length) * np.sin(
            dataset.omega_rad_s * dataset.time_relative_s - 2.0 * np.pi * x / lambda_h + phase0
        )
        predictions.append(prediction)

    stack = np.asarray(predictions, dtype=float)
    median = np.median(stack, axis=0)
    lower = np.percentile(stack, 16, axis=0)
    upper = np.percentile(stack, 84, axis=0)
    return median, lower, upper


def plot_corner(samples: np.ndarray, path: Path) -> None:
    """Draw a compact corner plot without extra dependencies."""

    physical = transform_samples(samples)
    labels = [
        r"$\lambda_h\,\mathrm{(km)}$",
        r"$L_{\mathrm{att}}\,\mathrm{(km)}$",
        r"$A_0\,\mathrm{(\%)}$",
        r"$\phi_0\,\mathrm{(rad)}$",
        r"$\sigma\,\mathrm{(\%)}$",
    ]
    values = [physical["lambda_h"], physical["l_att"], physical["amplitude"], physical["phi0"], physical["sigma"]]
    n_dim = len(values)

    fig, axes = plt.subplots(n_dim, n_dim, figsize=(14, 14))
    sample_count = min(len(samples), CORNER_SAMPLE_CAP)
    rng = np.random.default_rng(4)
    sample_ids = rng.choice(len(samples), size=sample_count, replace=False)

    for row in range(n_dim):
        for col in range(n_dim):
            ax = axes[row, col]
            if row < col:
                ax.axis("off")
                continue

            if row == col:
                ax.hist(values[row], bins=35, color="steelblue", alpha=0.8, density=True)
                med, lo, hi = credible_interval(values[row])
                ax.axvline(med, color="crimson", linewidth=2)
                ax.axvspan(lo, hi, color="crimson", alpha=0.15)
            else:
                ax.scatter(
                    values[col][sample_ids],
                    values[row][sample_ids],
                    s=4,
                    alpha=0.22,
                    color="black",
                    rasterized=True,
                )

            if row == n_dim - 1:
                ax.set_xlabel(labels[col])
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(labels[row])
            else:
                ax.set_yticklabels([])

    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fit_summary(dataset: WaveDataset, samples: np.ndarray, path: Path) -> None:
    """Plot observed traces and posterior predictive bands for representative columns."""

    representative_ids = np.unique(
        np.clip(
            np.round(np.linspace(0, len(dataset.distances_km) - 1, 4)).astype(int),
            0,
            len(dataset.distances_km) - 1,
        )
    )

    fig, axes = plt.subplots(len(representative_ids), 1, figsize=(14, 12), sharex=True)
    if len(representative_ids) == 1:
        axes = [axes]

    for ax, idx in zip(axes, representative_ids):
        median, lower, upper = posterior_predictive_band(dataset, samples, int(idx))
        x = dataset.time_relative_s / dataset.period_s
        ax.plot(x, dataset.observed[int(idx)], color="black", linewidth=1.2, label="observed")
        ax.plot(x, median, color="crimson", linewidth=2.0, label="posterior median")
        ax.fill_between(x, lower, upper, color="crimson", alpha=0.15, label="68% band")
        ax.set_ylabel(f"x={dataset.distances_km[int(idx)]:.0f} km")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time since window start (wave periods)")
    axes[0].legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_posterior_artifacts(result: SamplerResult, summary: Dict[str, Dict[str, float]], dataset: WaveDataset) -> None:
    """Persist posterior samples and a compact summary for downstream use."""

    np.savez_compressed(
        SAMPLES_PATH,
        samples=result.samples,
        log_prob=result.log_prob,
        acceptance_rates=result.acceptance_rates,
        map_theta=result.map_theta,
        time_s=dataset.time_s,
        distances_km=dataset.distances_km,
        observed=dataset.observed,
        edge_labels=np.asarray(dataset.edge_labels, dtype=str),
        column_indices=dataset.column_indices,
    )

    serializable = {
        "altitude_km": dataset.altitude_km,
        "horizontal_resolution_km": dataset.horizontal_resolution_km,
        "period_s": dataset.period_s,
        "wave_start_s": dataset.wave_start_s,
        "wave_end_s": dataset.wave_end_s,
        "noise_floor": dataset.noise_floor,
        "summary": summary,
        "mean_acceptance_rate": float(np.mean(result.acceptance_rates)),
        "map_log_prob": float(result.map_log_prob),
    }
    SUMMARY_PATH.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def load_posterior_state() -> PosteriorState:
    """Load saved posterior outputs for figure regeneration."""

    with np.load(SAMPLES_PATH, allow_pickle=False) as saved:
        time_s = np.asarray(saved["time_s"], dtype=float)
        dataset = WaveDataset(
            time_s=time_s,
            time_relative_s=time_s - time_s[0],
            distances_km=np.asarray(saved["distances_km"], dtype=float),
            observed=np.asarray(saved["observed"], dtype=float),
            edge_labels=np.asarray(saved["edge_labels"], dtype=str)
            if "edge_labels" in saved.files
            else np.array([], dtype=str),
            column_indices=np.asarray(saved["column_indices"], dtype=int)
            if "column_indices" in saved.files
            else np.array([], dtype=int),
            altitude_km=float("nan"),
            horizontal_resolution_km=float("nan"),
            period_s=float("nan"),
            omega_rad_s=float("nan"),
            wave_start_s=float("nan"),
            wave_end_s=float("nan"),
            noise_floor=float("nan"),
        )

        summary_data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        summary = summary_data["summary"]
        map_log_prob = float(summary_data["map_log_prob"])

        log_prob = np.asarray(saved["log_prob"], dtype=float)
        sampler = SamplerResult(
            samples=np.asarray(saved["samples"], dtype=float),
            log_prob=log_prob,
            acceptance_rates=np.asarray(saved["acceptance_rates"], dtype=float),
            map_theta=np.asarray(saved["map_theta"], dtype=float),
            map_log_prob=map_log_prob,
        )

        dataset.altitude_km = float(summary_data["altitude_km"])
        dataset.horizontal_resolution_km = float(summary_data["horizontal_resolution_km"])
        dataset.period_s = float(summary_data["period_s"])
        dataset.wave_start_s = float(summary_data["wave_start_s"])
        dataset.wave_end_s = float(summary_data["wave_end_s"])
        dataset.noise_floor = float(summary_data["noise_floor"])

    return PosteriorState(sampler=sampler, summary=summary, dataset=dataset)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the S6 workflow."""

    parser = argparse.ArgumentParser(description="Bayesian S6 horizontal waveform retrieval")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun the Metropolis sampler instead of reusing saved posterior outputs",
    )
    return parser.parse_args()


def build_processor() -> OptimizedDSMCDataProcessor:
    """Load the S6 processor using the production data contract."""

    resolved_path = chp.resolve_simulation_path(S6_PATH)
    processor = OptimizedDSMCDataProcessor(resolved_path)
    processor.load_parameters()
    processor.load_data()
    return processor


def main(force: bool = False) -> None:
    """Run the Bayesian S6 horizontal waveform retrieval."""

    start_time = time_module.perf_counter()

    use_saved_outputs = not force and SAMPLES_PATH.exists() and SUMMARY_PATH.exists()

    if use_saved_outputs:
        posterior_state = load_posterior_state()
        sampler = posterior_state.sampler
        summary = posterior_state.summary
        dataset = posterior_state.dataset
        map_log_prob = sampler.map_log_prob
    else:
        processor = build_processor()
        simulation_time = processor.params.time
        wave_start_s = float(processor.params.start_step_wave * processor.params.timestep)
        wave_end_s = float(processor.params.final_step_wave * processor.params.timestep)
        dataset = stack_wave_observations(processor, simulation_time, wave_start_s, wave_end_s, MAX_DISTANCE_KM)

        theta0 = estimate_initial_theta(dataset)
        map_theta, map_log_prob = fit_map(dataset, theta0)
        sampler = run_metropolis_ensemble(dataset, map_theta)
        summary = summarize_posterior(sampler.samples)
        save_posterior_artifacts(sampler, summary, dataset)

    plot_corner(sampler.samples, CORNER_FIG_PATH)
    plot_fit_summary(dataset, sampler.samples, FIT_FIG_PATH)

    lambda_summary = summary["lambda_h"]
    latt_summary = summary["l_att"]
    amp_summary = summary["amplitude"]
    sigma_summary = summary["sigma"]

    print("=" * 72)
    print("S6 BAYESIAN WAVEFORM RETRIEVAL")
    print("=" * 72)
    print("Mode: " + ("reused saved posterior outputs" if use_saved_outputs else "reran Metropolis sampler"))
    print(f"Altitude: {dataset.altitude_km:.1f} km")
    print(f"Period fixed by forcing: {dataset.period_s:.1f} s")
    print(f"Columns used: {len(dataset.distances_km)}")
    print(f"Noise floor estimate: {dataset.noise_floor:.3f} %")
    print(
        f"lambda_h = {lambda_summary['median']:.1f} km "
        f"(+{lambda_summary['high'] - lambda_summary['median']:.1f}/-{lambda_summary['median'] - lambda_summary['low']:.1f})"
    )
    print(
        f"L_att    = {latt_summary['median']:.1f} km "
        f"(+{latt_summary['high'] - latt_summary['median']:.1f}/-{latt_summary['median'] - latt_summary['low']:.1f})"
    )
    print(
        f"A0       = {amp_summary['median']:.2f} % "
        f"(+{amp_summary['high'] - amp_summary['median']:.2f}/-{amp_summary['median'] - amp_summary['low']:.2f})"
    )
    print(
        f"sigma    = {sigma_summary['median']:.3f} % "
        f"(+{sigma_summary['high'] - sigma_summary['median']:.3f}/-{sigma_summary['median'] - sigma_summary['low']:.3f})"
    )
    print(f"Mean acceptance rate: {np.mean(sampler.acceptance_rates):.3f}")
    elapsed_seconds = time_module.perf_counter() - start_time
    print(f"Total runtime: {elapsed_seconds:.1f} s")
    print(f"Corner plot: {CORNER_FIG_PATH}")
    print(f"Fit plot:    {FIT_FIG_PATH}")
    print(f"Samples:     {SAMPLES_PATH}")
    print(f"Summary:     {SUMMARY_PATH}")
    print(f"MAP log posterior: {map_log_prob:.2f}")
    print("=" * 72)


if __name__ == "__main__":
    arguments = parse_args()
    main(force=arguments.force)
