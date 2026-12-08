"""
S6 Bayesian horizontal waveform retrieval, v2: reparameterized + adaptive sampler.

Stage 0 of the method-reconciliation plan: the forward model and dataset are
IDENTICAL to s6_bayesian_waveform_retrieval.py (v1); only the parameterization
and the sampler change, so any shift in the retrieved lambda_h is attributable
to the sampler fix alone.

What v1 got wrong (diagnosed from its saved outputs): mean acceptance 1.4%,
32 independent Metropolis chains with isotropic diagonal proposals on an
extremely narrow posterior with strong lambda-phi0 and A0-L_att ridges. The
chains barely moved, so the quoted +/-3 km interval is a gross underestimate.

v2 fixes, all dependency-free:
  1. Reparameterization at the amplitude-weighted mean distance x_ref:
       A(x)   = A_c  * exp(-(x - x_ref) / L_att)      (A_c   = amplitude at x_ref)
       phase  = omega*t - 2*pi*(x - x_ref)/lambda + phi_c  (phi_c = phase at x_ref)
     Predictions are mathematically identical to v1's model; the coordinates
     just decorrelate (lambda, phi) and (A, L_att).
  2. Haario-style adaptive-covariance Metropolis seeded by a Laplace
     approximation (numerical Hessian at the MAP); proposal covariance is
     adapted during burn-in only, then frozen (preserves detailed balance).
  3. Hard convergence gates: acceptance in [0.15, 0.5], split-Rhat < 1.01,
     ESS > 400 per parameter, and a second-seed stability check.
  4. Sampler-independent cross-checks: Laplace interval and a profile
     likelihood over a lambda grid. If all three widths agree, the in-model
     statistical error is settled.

By default the observed stack is loaded from v1's saved posterior artifacts
(same OUTPUT_DIR), guaranteeing the exact same data matrix; pass --reload to
rebuild from the raw DSMC output instead.

Run headless:
    conda run -n datasci python s6_bayesian_waveform_retrieval_v2.py [--quick] [--reload]
"""

from __future__ import annotations

import argparse
import json
import math
import time as time_module
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import compare_horizontal_phase_lag_profiles as chp
import s6_bayesian_waveform_retrieval as v1
from s6_bayesian_waveform_retrieval import WaveDataset

# ============================================================================
# Sampler configuration
# ============================================================================
N_WALKERS = 8
N_STEPS = 20000
BURN_FRAC = 0.25
ADAPT_INTERVAL = 500
SEEDS = (42, 4242)

# Convergence gates
GATE_ACCEPT_LO, GATE_ACCEPT_HI = 0.15, 0.50
GATE_RHAT = 1.01
GATE_ESS = 400.0
GATE_SEED_SHIFT_SIGMA = 0.2

# Profile likelihood grid
PROFILE_N_GRID = 50
PROFILE_SPAN_SIGMA = 5.0

PARAM_NAMES = ("log_lambda", "log_latt", "log_amp_c", "phi_c", "log_sigma")

OUTPUT_DIR = chp.FIG_OUTPUT_DIR / "bayesian_waveform" / "v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CORNER_FIG_PATH = OUTPUT_DIR / "s6_bayesian_v2_corner.png"
FIT_FIG_PATH = OUTPUT_DIR / "s6_bayesian_v2_fit.png"
TRACE_FIG_PATH = OUTPUT_DIR / "s6_bayesian_v2_traces.png"
PROFILE_FIG_PATH = OUTPUT_DIR / "s6_bayesian_v2_profile.png"
SAMPLES_PATH = OUTPUT_DIR / "s6_bayesian_v2_posterior_samples.npz"
SUMMARY_PATH = OUTPUT_DIR / "s6_bayesian_v2_summary.json"


# ============================================================================
# Dataset loading (byte-identical to v1 by default)
# ============================================================================
def load_dataset(reload_from_dsmc: bool = False) -> WaveDataset:
    """Load the S6 waveform stack, preferring v1's saved artifacts."""
    if not reload_from_dsmc and v1.SAMPLES_PATH.exists() and v1.SUMMARY_PATH.exists():
        state = v1.load_posterior_state()
        dataset = state.dataset
        # load_posterior_state leaves omega unset; recover it from the period.
        dataset.omega_rad_s = 2.0 * np.pi / dataset.period_s
        print(f"Dataset: reloaded v1 saved stack ({v1.SAMPLES_PATH})")
        return dataset

    processor = v1.build_processor()
    simulation_time = processor.params.time
    wave_start_s = float(processor.params.start_step_wave * processor.params.timestep)
    wave_end_s = float(processor.params.final_step_wave * processor.params.timestep)
    dataset = v1.stack_wave_observations(
        processor, simulation_time, wave_start_s, wave_end_s, v1.MAX_DISTANCE_KM
    )
    print("Dataset: rebuilt from raw DSMC output")
    return dataset


def compute_reference_distance(dataset: WaveDataset) -> float:
    """Amplitude-weighted mean distance (proxy for the (A/sigma)^2 likelihood weight).

    Fixed once from the observed per-column signal variance; must NOT depend on
    the model parameters, otherwise the reparameterization changes the posterior.
    """
    weights = np.var(dataset.observed, axis=1)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    if weights.sum() <= 0:
        return float(np.mean(dataset.distances_km))
    return float(np.sum(weights * dataset.distances_km) / np.sum(weights))


# ============================================================================
# Reparameterized model (identical predictions to v1, new coordinates)
# ============================================================================
def make_bounds(phi_center: float | None) -> list:
    """Prior bounds in transformed space. phi bounds recenter around the MAP
    once it is known, so sampling never crosses a 2*pi wrap."""
    phi_bounds = (-2.0 * math.pi, 4.0 * math.pi) if phi_center is None else (
        phi_center - math.pi,
        phi_center + math.pi,
    )
    return [
        v1.PARAM_BOUNDS["log_lambda"],
        v1.PARAM_BOUNDS["log_latt"],
        (math.log(1e-4), math.log(1e4)),
        phi_bounds,
        v1.PARAM_BOUNDS["log_sigma"],
    ]


def predict_wave_stack_v2(dataset: WaveDataset, theta: np.ndarray, x_ref: float) -> np.ndarray:
    """Damped traveling wave with amplitude and phase referenced at x_ref."""
    lambda_h = np.exp(theta[0])
    attenuation_length = np.exp(theta[1])
    amp_c = np.exp(theta[2])
    phi_c = theta[3]

    dx = dataset.distances_km - x_ref
    amplitude = amp_c * np.exp(-dx / attenuation_length)
    phase = (
        dataset.omega_rad_s * dataset.time_relative_s[None, :]
        - 2.0 * np.pi * dx[:, None] / lambda_h
        + phi_c
    )
    return amplitude[:, None] * np.sin(phase)


def log_posterior_v2(dataset: WaveDataset, theta: np.ndarray, x_ref: float, bounds: list) -> float:
    """Uniform prior within bounds + Gaussian likelihood (same as v1)."""
    if not all(lo <= value <= hi for value, (lo, hi) in zip(theta, bounds)):
        return -np.inf

    sigma = np.exp(theta[4])
    model = predict_wave_stack_v2(dataset, theta, x_ref)
    residual = dataset.observed - model
    variance = sigma * sigma
    return float(-0.5 * np.sum((residual * residual) / variance + np.log(2.0 * np.pi * variance)))


def to_v1_thetas(samples_v2: np.ndarray, x_ref: float) -> np.ndarray:
    """Convert v2 samples to v1's (log lambda, log L_att, log A0, phi0, log sigma)."""
    log_lambda = samples_v2[:, 0]
    log_latt = samples_v2[:, 1]
    log_amp0 = samples_v2[:, 2] + x_ref / np.exp(log_latt)
    phi0 = np.mod(samples_v2[:, 3] + 2.0 * np.pi * x_ref / np.exp(log_lambda), 2.0 * np.pi)
    return np.column_stack([log_lambda, log_latt, log_amp0, phi0, samples_v2[:, 4]])


# ============================================================================
# MAP and Laplace approximation
# ============================================================================
def analytic_initial_theta(dataset: WaveDataset, x_ref: float, lam_start: float = 450.0) -> np.ndarray:
    """Data-driven starting point in the v2 coordinates.

    The phase is estimated analytically by projecting the observed stack onto
    the sin/cos basis of the assumed wavelength. Without this, an optimizer
    started at an arbitrary phase can slide into the zero-amplitude local
    maximum (model = pure noise), which poisons the MAP and the Laplace step.
    """
    dx = dataset.distances_km - x_ref
    base = (
        dataset.omega_rad_s * dataset.time_relative_s[None, :]
        - 2.0 * np.pi * dx[:, None] / lam_start
    )
    sin_b = np.sin(base)
    cos_b = np.cos(base)
    a = float(np.sum(dataset.observed * sin_b) / np.sum(sin_b * sin_b))
    b = float(np.sum(dataset.observed * cos_b) / np.sum(cos_b * cos_b))
    phi_guess = float(np.mod(math.atan2(b, a), 2.0 * np.pi))

    # Attenuation length from the decay of per-column signal std (noise removed).
    noise_var = max(dataset.noise_floor, 1e-6) ** 2
    col_var = np.var(dataset.observed, axis=1)
    signal_std = np.sqrt(np.clip(col_var - noise_var, 1e-12, None))
    strong = col_var > 4.0 * noise_var
    latt_guess = 800.0
    if np.sum(strong) >= 3 and np.ptp(dataset.distances_km[strong]) > 0:
        slope = np.polyfit(dataset.distances_km[strong], np.log(signal_std[strong]), 1)[0]
        if slope < -1e-6:
            latt_guess = float(np.clip(-1.0 / slope, 31.0, 9500.0))
        else:
            latt_guess = 9500.0  # no measurable decay

    ref_col = int(np.argmin(np.abs(dataset.distances_km - x_ref)))
    amp_guess = float(max(math.sqrt(2.0) * signal_std[ref_col], 1e-3))
    sigma_guess = float(max(dataset.noise_floor, 1e-2))
    return np.array(
        [math.log(lam_start), math.log(latt_guess), math.log(amp_guess), phi_guess,
         math.log(sigma_guess)],
        dtype=float,
    )


def fit_map_v2(dataset: WaveDataset, x_ref: float,
               lam_starts: Tuple[float, ...] = (450.0,)) -> Tuple[np.ndarray, float]:
    """MAP in v2 coordinates; multistart over lambda with analytic phase seeds."""
    bounds = make_bounds(phi_center=None)

    def objective(theta: np.ndarray) -> float:
        value = log_posterior_v2(dataset, theta, x_ref, bounds)
        return -value if np.isfinite(value) else 1e100

    best_theta, best_neg = None, np.inf
    for lam_start in lam_starts:
        theta0 = analytic_initial_theta(dataset, x_ref, lam_start)
        # Cheap insurance against a half-cycle phase error in the projection.
        alt = theta0.copy()
        alt[3] = np.mod(alt[3] + math.pi, 2.0 * math.pi)
        if objective(alt) < objective(theta0):
            theta0 = alt
        result = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds)
        if result.fun < best_neg:
            best_neg = float(result.fun)
            best_theta = np.asarray(result.x, dtype=float)

    best_theta[3] = float(np.mod(best_theta[3], 2.0 * np.pi))
    map_log_prob = log_posterior_v2(dataset, best_theta, x_ref, make_bounds(best_theta[3]))
    return best_theta, float(map_log_prob)


def numerical_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of f at x."""
    ndim = x.size
    hessian = np.empty((ndim, ndim), dtype=float)
    for i in range(ndim):
        for j in range(i, ndim):
            ei = np.zeros(ndim)
            ej = np.zeros(ndim)
            ei[i] = step
            ej[j] = step
            fpp = f(x + ei + ej)
            fpm = f(x + ei - ej)
            fmp = f(x - ei + ej)
            fmm = f(x - ei - ej)
            hessian[i, j] = hessian[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * step * step)
    return 0.5 * (hessian + hessian.T)


def laplace_covariance(dataset: WaveDataset, x_ref: float, theta_map: np.ndarray) -> np.ndarray:
    """Inverse Hessian of -log posterior at the MAP, with eigenvalue flooring."""
    bounds = make_bounds(theta_map[3])

    def neg_log_post(theta: np.ndarray) -> float:
        value = log_posterior_v2(dataset, theta, x_ref, bounds)
        return -value if np.isfinite(value) else 1e100

    # Differentiate at a point pulled strictly inside the bounds: a MAP that
    # sits ON a bound (e.g. L_att at its cap when there is no measurable
    # decay) would otherwise put finite-difference stencil points outside the
    # prior, contaminating the whole Hessian with the out-of-bounds sentinel.
    step = 1e-4
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    theta_eval = np.clip(theta_map, lo + 4.0 * step, hi - 4.0 * step)

    hessian = numerical_hessian(neg_log_post, theta_eval, step=step)
    eigvals, eigvecs = np.linalg.eigh(hessian)
    floor = max(1e-8, 1e-10 * float(np.max(np.abs(eigvals))))
    eigvals = np.clip(eigvals, floor, None)
    # Cap covariance eigenvalues (variance in transformed/log space) so a flat
    # or unidentified direction (e.g. L_att with no measurable decay) cannot
    # blow the proposal past the prior bounds.
    variances = np.clip(1.0 / eigvals, None, 4.0)
    return eigvecs @ np.diag(variances) @ eigvecs.T


# ============================================================================
# Adaptive-covariance Metropolis (Haario), adaptation frozen after burn-in
# ============================================================================
@dataclass
class SamplerRunV2:
    """Full chains plus post-burn-in flattened samples and diagnostics."""

    chain: np.ndarray            # (n_walkers, n_steps, ndim)
    log_prob_chain: np.ndarray   # (n_walkers, n_steps)
    samples: np.ndarray          # post-burn flattened (N, ndim)
    log_prob: np.ndarray         # post-burn flattened (N,)
    acceptance_rates: np.ndarray  # post-burn, per walker
    burn_in: int
    map_theta: np.ndarray
    map_log_prob: float


def run_adaptive_metropolis(
    dataset: WaveDataset,
    x_ref: float,
    theta_map: np.ndarray,
    cov0: np.ndarray,
    seed: int,
    n_walkers: int = N_WALKERS,
    n_steps: int = N_STEPS,
    burn_frac: float = BURN_FRAC,
    adapt_interval: int = ADAPT_INTERVAL,
) -> SamplerRunV2:
    """Random-walk Metropolis with Laplace-seeded, burn-in-adapted covariance."""
    rng = np.random.default_rng(seed)
    ndim = theta_map.size
    burn_in = int(burn_frac * n_steps)
    # Ensure adaptation actually fires several times within the burn-in even
    # for short (smoke-test) chains.
    adapt_interval = max(50, min(adapt_interval, burn_in // 4))
    bounds = make_bounds(theta_map[3])
    scale = 2.38 ** 2 / ndim
    jitter = 1e-12 * np.eye(ndim)

    def log_post(theta: np.ndarray) -> float:
        return log_posterior_v2(dataset, theta, x_ref, bounds)

    chol = np.linalg.cholesky(scale * cov0 + jitter)

    # Mildly overdispersed initialization (2x Laplace covariance) for Rhat validity.
    walkers = rng.multivariate_normal(theta_map, 2.0 * cov0, size=n_walkers)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    walkers = np.clip(walkers, lo + 1e-9, hi - 1e-9)

    current_log_prob = np.array([log_post(w) for w in walkers], dtype=float)

    chain = np.empty((n_walkers, n_steps, ndim), dtype=float)
    log_prob_chain = np.empty((n_walkers, n_steps), dtype=float)
    accept_post = np.zeros(n_walkers, dtype=int)

    for step in range(n_steps):
        noise = rng.standard_normal((n_walkers, ndim))
        proposals = walkers + noise @ chol.T
        for idx in range(n_walkers):
            proposal_log_prob = log_post(proposals[idx])
            if np.isfinite(proposal_log_prob) and np.log(rng.uniform()) < proposal_log_prob - current_log_prob[idx]:
                walkers[idx] = proposals[idx]
                current_log_prob[idx] = proposal_log_prob
                if step >= burn_in:
                    accept_post[idx] += 1
        chain[:, step] = walkers
        log_prob_chain[:, step] = current_log_prob

        # Haario adaptation from the full history so far; frozen after burn-in.
        if 0 < step < burn_in and step % adapt_interval == 0:
            history = chain[:, : step + 1].reshape(-1, ndim)
            emp_cov = np.cov(history.T)
            try:
                chol = np.linalg.cholesky(scale * emp_cov + jitter)
            except np.linalg.LinAlgError:
                pass  # keep the previous proposal if the estimate is degenerate

    flat = chain[:, burn_in:].reshape(-1, ndim)
    flat_lp = log_prob_chain[:, burn_in:].reshape(-1)
    acceptance = accept_post / float(n_steps - burn_in)

    best = int(np.argmax(flat_lp))
    return SamplerRunV2(
        chain=chain,
        log_prob_chain=log_prob_chain,
        samples=flat,
        log_prob=flat_lp,
        acceptance_rates=acceptance,
        burn_in=burn_in,
        map_theta=flat[best].copy(),
        map_log_prob=float(flat_lp[best]),
    )


# ============================================================================
# Convergence diagnostics
# ============================================================================
def split_rhat(chains: np.ndarray) -> float:
    """Split-Rhat for one parameter; chains shape (n_walkers, n_samples)."""
    n = chains.shape[1]
    half = n // 2
    segments = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    seg_n = segments.shape[1]
    seg_means = segments.mean(axis=1)
    within = segments.var(axis=1, ddof=1).mean()
    between = seg_n * seg_means.var(ddof=1)
    var_hat = (seg_n - 1) / seg_n * within + between / seg_n
    return float(np.sqrt(var_hat / within)) if within > 0 else np.inf


def _autocorr_func(x: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation function of a 1D series via FFT."""
    n = len(x)
    x = x - x.mean()
    padded = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, n=padded)
    acf = np.fft.irfft(f * np.conj(f))[:n].real
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def integrated_autocorr_time(chains: np.ndarray, c: float = 5.0) -> float:
    """Mean-ACF integrated autocorrelation time with Sokal windowing (emcee-style)."""
    acf = np.mean([_autocorr_func(walker) for walker in chains], axis=0)
    taus = 2.0 * np.cumsum(acf) - 1.0
    idx = np.arange(len(taus))
    mask = idx < c * taus
    window = int(np.argmin(mask)) if np.any(~mask) else len(taus) - 1
    return float(max(taus[window], 1.0))


def compute_diagnostics(run: SamplerRunV2) -> Dict[str, Dict[str, float]]:
    """Per-parameter split-Rhat, autocorrelation time, and ESS (post burn-in)."""
    post = run.chain[:, run.burn_in :, :]
    n_total = post.shape[0] * post.shape[1]
    diagnostics = {}
    for k, name in enumerate(PARAM_NAMES):
        tau = integrated_autocorr_time(post[:, :, k])
        diagnostics[name] = {
            "rhat": split_rhat(post[:, :, k]),
            "tau": tau,
            "ess": n_total / tau,
        }
    return diagnostics


def print_gates(run: SamplerRunV2, diagnostics: Dict[str, Dict[str, float]]) -> bool:
    """Print PASS/FAIL for each convergence gate; return overall pass."""
    mean_accept = float(np.mean(run.acceptance_rates))
    accept_ok = GATE_ACCEPT_LO <= mean_accept <= GATE_ACCEPT_HI
    worst_rhat = max(d["rhat"] for d in diagnostics.values())
    rhat_ok = worst_rhat < GATE_RHAT
    worst_ess = min(d["ess"] for d in diagnostics.values())
    ess_ok = worst_ess > GATE_ESS

    print(f"  Acceptance (mean): {mean_accept:.3f}  "
          f"[gate {GATE_ACCEPT_LO}-{GATE_ACCEPT_HI}]  {'PASS' if accept_ok else 'FAIL'}")
    print(f"  Split-Rhat (worst): {worst_rhat:.4f}  [gate < {GATE_RHAT}]  {'PASS' if rhat_ok else 'FAIL'}")
    print(f"  ESS (worst): {worst_ess:.0f}  [gate > {GATE_ESS:.0f}]  {'PASS' if ess_ok else 'FAIL'}")
    for name, d in diagnostics.items():
        print(f"    {name:<11} Rhat={d['rhat']:.4f}  tau={d['tau']:7.1f}  ESS={d['ess']:8.0f}")
    return accept_ok and rhat_ok and ess_ok


# ============================================================================
# Profile likelihood over lambda
# ============================================================================
def profile_lambda(
    dataset: WaveDataset,
    x_ref: float,
    theta_map: np.ndarray,
    sigma_loglam: float,
    n_grid: int = PROFILE_N_GRID,
    span: float = PROFILE_SPAN_SIGMA,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Profile log-posterior over a lambda grid; returns (lambda_km, logpost, interval).

    interval = (lambda_best, lambda_lo, lambda_hi) from the Delta log L = -1/2 crossing.
    """
    bounds = make_bounds(theta_map[3])
    lam_bounds = bounds[0]
    grid = np.clip(
        theta_map[0] + np.linspace(-span * sigma_loglam, span * sigma_loglam, n_grid),
        lam_bounds[0],
        lam_bounds[1],
    )
    other_bounds = bounds[1:]

    log_posts = np.empty(n_grid)
    seed_rest = theta_map[1:].copy()
    for i, loglam in enumerate(grid):
        def objective(rest: np.ndarray) -> float:
            theta = np.concatenate([[loglam], rest])
            value = log_posterior_v2(dataset, theta, x_ref, bounds)
            return -value if np.isfinite(value) else 1e100

        result = minimize(objective, seed_rest, method="L-BFGS-B", bounds=other_bounds)
        log_posts[i] = -result.fun
        seed_rest = np.asarray(result.x, dtype=float)  # continuation seeding

    lam_km = np.exp(grid)
    best = int(np.argmax(log_posts))
    delta = log_posts - log_posts[best]

    def crossing(indices: np.ndarray) -> float:
        """Interpolate the Delta = -0.5 crossing over the given index range."""
        for a, b in zip(indices[:-1], indices[1:]):
            if (delta[a] + 0.5) * (delta[b] + 0.5) <= 0 and delta[a] != delta[b]:
                frac = (-0.5 - delta[a]) / (delta[b] - delta[a])
                return float(lam_km[a] + frac * (lam_km[b] - lam_km[a]))
        return float("nan")

    lam_lo = crossing(np.arange(best, -1, -1))
    lam_hi = crossing(np.arange(best, n_grid))
    return lam_km, log_posts, (float(lam_km[best]), lam_lo, lam_hi)


# ============================================================================
# Figures
# ============================================================================
def plot_traces(run: SamplerRunV2, path: Path) -> None:
    """Per-parameter trace plots for all walkers, burn-in marked."""
    n_walkers, n_steps, ndim = run.chain.shape
    thin = max(1, n_steps // 2000)
    steps = np.arange(0, n_steps, thin)

    fig, axes = plt.subplots(ndim, 1, figsize=(14, 12), sharex=True)
    labels = [r"$\log\lambda_h$", r"$\log L_{att}$", r"$\log A_c$", r"$\phi_c$", r"$\log\sigma$"]
    for k, (ax, label) in enumerate(zip(axes, labels)):
        for w in range(n_walkers):
            ax.plot(steps, run.chain[w, ::thin, k], linewidth=0.6, alpha=0.6)
        ax.axvline(run.burn_in, color="red", linestyle="--", linewidth=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_title("v2 adaptive Metropolis traces (red dashed = end of burn-in/adaptation)")
    axes[-1].set_xlabel("Step")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_profile(lam_km: np.ndarray, log_posts: np.ndarray, interval: Tuple[float, float, float],
                 mcmc_summary: Dict[str, Dict[str, float]], path: Path) -> None:
    """Profile log-posterior over lambda with the MCMC interval overlaid."""
    fig, ax = plt.subplots(figsize=(10, 7))
    delta = log_posts - log_posts.max()
    ax.plot(lam_km, delta, "o-", color="darkblue", linewidth=2, label="Profile log-posterior")
    ax.axhline(-0.5, color="gray", linestyle="--", label=r"$\Delta\log L = -1/2$ (68%)")
    best, lo, hi = interval
    ax.axvline(best, color="darkblue", linestyle=":", linewidth=1.5)
    if np.isfinite(lo) and np.isfinite(hi):
        ax.axvspan(lo, hi, color="darkblue", alpha=0.10, label=f"Profile 68%: [{lo:.1f}, {hi:.1f}] km")
    lam_mcmc = mcmc_summary["lambda_h"]
    ax.axvspan(lam_mcmc["low"], lam_mcmc["high"], color="crimson", alpha=0.12,
               label=f"MCMC 68%: [{lam_mcmc['low']:.1f}, {lam_mcmc['high']:.1f}] km")
    ax.axvline(lam_mcmc["median"], color="crimson", linewidth=1.5)
    ax.set_xlabel(r"$\lambda_h$ (km)", fontsize=14)
    ax.set_ylabel(r"$\Delta$ log posterior", fontsize=14)
    ax.set_ylim(-13, 0.5)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.4)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Main workflow
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="v2 Bayesian S6 retrieval (reparam + adaptive sampler)")
    parser.add_argument("--quick", action="store_true",
                        help="short smoke-test run (fewer walkers/steps, single seed, coarse profile)")
    parser.add_argument("--reload", action="store_true",
                        help="rebuild the dataset from raw DSMC output instead of v1's saved stack")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time_module.perf_counter()

    n_walkers, n_steps = (4, 3000) if args.quick else (N_WALKERS, N_STEPS)
    seeds = SEEDS[:1] if args.quick else SEEDS
    n_grid = 15 if args.quick else PROFILE_N_GRID

    dataset = load_dataset(reload_from_dsmc=args.reload)
    x_ref = compute_reference_distance(dataset)
    n_cols, n_times = dataset.observed.shape
    print(f"Observed stack: {n_cols} columns x {n_times} time samples")
    print(f"Reference distance x_ref = {x_ref:.1f} km (amplitude-weighted)")

    # ---- MAP + Laplace ----
    theta_map, map_log_prob = fit_map_v2(dataset, x_ref)
    cov_laplace = laplace_covariance(dataset, x_ref, theta_map)
    sigma_loglam = float(np.sqrt(cov_laplace[0, 0]))
    lam_map = float(np.exp(theta_map[0]))
    lam_laplace_lo = lam_map * math.exp(-sigma_loglam)
    lam_laplace_hi = lam_map * math.exp(sigma_loglam)
    print(f"\nMAP: lambda_h = {lam_map:.1f} km, log posterior = {map_log_prob:.2f}")
    print(f"Laplace 68%: [{lam_laplace_lo:.1f}, {lam_laplace_hi:.1f}] km "
          f"(sigma_lambda ~ {lam_map * sigma_loglam:.1f} km)")

    # ---- Sampling (per seed) ----
    runs = []
    all_diags = []
    for seed in seeds:
        print(f"\n--- Adaptive Metropolis, seed {seed} "
              f"({n_walkers} walkers x {n_steps} steps) ---")
        run = run_adaptive_metropolis(dataset, x_ref, theta_map, cov_laplace, seed,
                                      n_walkers=n_walkers, n_steps=n_steps)
        diagnostics = compute_diagnostics(run)
        gates_ok = print_gates(run, diagnostics)
        runs.append(run)
        all_diags.append({"seed": seed, "gates_pass": gates_ok, "params": diagnostics})

    primary = runs[0]
    samples_v1_convention = to_v1_thetas(primary.samples, x_ref)
    summary = v1.summarize_posterior(samples_v1_convention)

    # ---- Seed stability ----
    seed_stable = True
    if len(runs) > 1:
        lam_a = np.exp(runs[0].samples[:, 0])
        lam_b = np.exp(runs[1].samples[:, 0])
        med_a, med_b = float(np.median(lam_a)), float(np.median(lam_b))
        sigma_post = float(0.5 * (np.percentile(lam_a, 84) - np.percentile(lam_a, 16)))
        shift_sigma = abs(med_a - med_b) / sigma_post if sigma_post > 0 else np.inf
        seed_stable = shift_sigma < GATE_SEED_SHIFT_SIGMA
        print(f"\nSeed stability: |{med_a:.2f} - {med_b:.2f}| km = "
              f"{shift_sigma:.3f} posterior sigma [gate < {GATE_SEED_SHIFT_SIGMA}]  "
              f"{'PASS' if seed_stable else 'FAIL'}")

    # ---- Profile likelihood ----
    print("\nProfile likelihood over lambda ...")
    lam_grid, profile_lp, profile_interval = profile_lambda(
        dataset, x_ref, theta_map, sigma_loglam, n_grid=n_grid
    )
    prof_best, prof_lo, prof_hi = profile_interval

    # ---- Figures ----
    v1.plot_corner(samples_v1_convention, CORNER_FIG_PATH)
    v1.plot_fit_summary(dataset, samples_v1_convention, FIT_FIG_PATH)
    plot_traces(primary, TRACE_FIG_PATH)
    plot_profile(lam_grid, profile_lp, profile_interval, summary, PROFILE_FIG_PATH)

    # ---- Persist ----
    np.savez_compressed(
        SAMPLES_PATH,
        samples_v2=primary.samples,
        samples_v1_convention=samples_v1_convention,
        log_prob=primary.log_prob,
        acceptance_rates=primary.acceptance_rates,
        map_theta_v2=theta_map,
        cov_laplace=cov_laplace,
        x_ref=x_ref,
        profile_lambda_km=lam_grid,
        profile_log_post=profile_lp,
        distances_km=dataset.distances_km,
        observed=dataset.observed,
        time_s=dataset.time_s,
    )

    lam = summary["lambda_h"]
    serializable = {
        "x_ref_km": x_ref,
        "altitude_km": dataset.altitude_km,
        "period_s": dataset.period_s,
        "noise_floor": dataset.noise_floor,
        "n_walkers": n_walkers,
        "n_steps": n_steps,
        "seeds": list(seeds),
        "summary": summary,
        "map_lambda_km": lam_map,
        "map_log_prob": map_log_prob,
        "laplace_interval_km": [lam_laplace_lo, lam_laplace_hi],
        "profile_interval_km": [prof_best, prof_lo, prof_hi],
        "mean_acceptance_rate": float(np.mean(primary.acceptance_rates)),
        "diagnostics": all_diags,
        "seed_stable": bool(seed_stable),
        "quick_mode": bool(args.quick),
    }
    SUMMARY_PATH.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    # ---- Attribution block: v1 -> v2, same model, same data ----
    print("\n" + "=" * 72)
    print("ATTRIBUTION: v1 -> v2 (identical model & dataset; sampler fix only)")
    print("=" * 72)
    if v1.SUMMARY_PATH.exists():
        v1_summary = json.loads(v1.SUMMARY_PATH.read_text(encoding="utf-8"))
        v1_lam = v1_summary["summary"]["lambda_h"]
        print(f"v1  lambda_h = {v1_lam['median']:.1f} km  "
              f"68% [{v1_lam['low']:.1f}, {v1_lam['high']:.1f}]  "
              f"(acceptance {v1_summary['mean_acceptance_rate']:.3f}, no Rhat/ESS)")
    else:
        print("v1 summary not found; skipping v1 line.")
    print(f"v2  lambda_h = {lam['median']:.1f} km  "
          f"68% [{lam['low']:.1f}, {lam['high']:.1f}]  "
          f"(acceptance {np.mean(primary.acceptance_rates):.3f})")
    print(f"v2  Laplace 68%: [{lam_laplace_lo:.1f}, {lam_laplace_hi:.1f}] km")
    print(f"v2  Profile 68%: [{prof_lo:.1f}, {prof_hi:.1f}] km (best {prof_best:.1f} km)")
    width_mcmc = lam["high"] - lam["low"]
    width_laplace = lam_laplace_hi - lam_laplace_lo
    width_profile = prof_hi - prof_lo if np.isfinite(prof_hi) and np.isfinite(prof_lo) else float("nan")
    print(f"68% widths: MCMC {width_mcmc:.1f} km | Laplace {width_laplace:.1f} km | "
          f"Profile {width_profile:.1f} km")
    if np.isfinite(width_profile) and width_laplace > 0:
        agree = max(width_mcmc, width_laplace, width_profile) / min(width_mcmc, width_laplace, width_profile)
        print(f"Max/min width ratio: {agree:.2f} "
              f"({'consistent' if agree < 1.3 else 'INCONSISTENT - investigate'})")

    elapsed = time_module.perf_counter() - start_time
    print(f"\nTotal runtime: {elapsed:.1f} s")
    print(f"Corner:  {CORNER_FIG_PATH}")
    print(f"Fit:     {FIT_FIG_PATH}")
    print(f"Traces:  {TRACE_FIG_PATH}")
    print(f"Profile: {PROFILE_FIG_PATH}")
    print(f"Samples: {SAMPLES_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
