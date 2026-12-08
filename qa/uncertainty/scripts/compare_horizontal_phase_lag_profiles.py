"""
Compare horizontal (azimuthal) phase lag profiles across multiple 2D DSMC simulations.

This script applies the hybrid constrained RMS optimization method to compute
horizontal phase propagation from wedge edges outward, up to 400 km distance.

Unlike vertical analysis, the reference is the wedge edge (left or right),
and we track phase lag as a function of horizontal distance from the edge.

Usage:
    python compare_horizontal_phase_lag_profiles.py
"""

import numpy as np
import os
from scipy.optimize import minimize_scalar, curve_fit
from scipy.odr import ODR, Model, RealData
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from optimized_loader import OptimizedDSMCDataProcessor
from helper_funcs import detect_wave_period

sns.set_theme(context="paper", font_scale=2.0, style="whitegrid")

# Figure output directory
FIG_OUTPUT_DIR = Path("horizontal_phase_lag_figures")
FIG_OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# Physical constants
# ============================================================================
OMEGA = 9.5e-3  # rad/s (wave angular frequency)
GAMMA = 5 / 3  # adiabatic index for monatomic gas
R_GAS = 8.314  # J/mol/K
T_ATM = 270  # K (representative temperature)
M_AMU = 16  # g/mol (atomic oxygen)
R_PRIME = R_GAS / M_AMU * 1e3  # J/kg/K
G_MARS = 3.51  # m/s² (Mars surface gravity)
MARS_RADIUS = 3390e3  # meters

# Derived quantities
C_SOUND = np.sqrt(GAMMA * R_PRIME * T_ATM)  # sound speed (m/s)
WAVE_PERIOD = 2 * np.pi / OMEGA  # seconds

# Analysis parameters
MAX_DISTANCE_KM = 300  # Maximum horizontal distance from edge
REFERENCE_ALTITUDE_KM = 230  # Altitude for primary analysis
ALT_MIN_PROFILE = 150  # Minimum altitude for wavelength profile


# ============================================================================
# Sinusoidal fitting utilities
# ============================================================================
def sinusoid_func(t, amplitude, phase, offset):
    """Sinusoidal function with fixed frequency.

    Parameters:
        t: time array
        amplitude: wave amplitude
        phase: phase offset (radians)
        offset: vertical offset
    """
    return amplitude * np.sin(2 * np.pi * t + phase) + offset


def fit_sinusoid_to_waveform(t_data, wf_data, period):
    """Fit sinusoid to waveform data using known period.

    Parameters:
        t_data: time array (in wave periods)
        wf_data: waveform amplitude (normalized)
        period: wave period in time units (already normalized to periods)

    Returns:
        (t_smooth, wf_fit, amplitude, phase, offset): fitted curve and parameters
    """
    # Filter out NaN values
    valid_mask = ~np.isnan(wf_data)
    if np.sum(valid_mask) < 5:
        return None

    t_valid = t_data[valid_mask]
    wf_valid = wf_data[valid_mask]

    # Initial parameter estimates
    offset_init = np.mean(wf_valid)
    amplitude_init = (np.max(wf_valid) - np.min(wf_valid)) / 2
    phase_init = 0.0

    try:
        # Fit: fix frequency (1.0 period = 2π rad cycle), vary amplitude, phase, offset
        popt, _ = curve_fit(
            sinusoid_func,
            t_valid,
            wf_valid,
            p0=[amplitude_init, phase_init, offset_init],
            maxfev=1000
        )

        amplitude, phase, offset = popt

        # Generate smooth curve
        t_smooth = np.linspace(t_valid.min(), t_valid.max(), 200)
        wf_fit = sinusoid_func(t_smooth, amplitude, phase, offset)

        return t_smooth, wf_fit, amplitude, phase, offset
    except:
        # If fitting fails, return None
        return None
ALT_MAX_PROFILE = 300  # Maximum altitude for wavelength profile


# ============================================================================
# Cross-platform path resolution
# ============================================================================
def resolve_simulation_path(windows_path):
    """
    Resolve simulation path for cross-platform compatibility.

    Tries Windows path first (I:\ArchiveSims\...), then falls back to
    macOS path (/Volumes/ArchiveSims/...) if Windows path doesn't exist.

    Parameters:
    -----------
    windows_path : str
        Windows-style path starting with I:\

    Returns:
    --------
    str : Resolved path that exists on the current system

    Raises:
    -------
    FileNotFoundError : If neither Windows nor macOS path exists
    """
    # SHARE-COPY PATCH (2026-12-07, the only change from the repo file): use the run folder
    # bundled in this share folder's data/ directory when it is there.
    _local = Path(os.environ.get("DSMC_QA_DATA", Path(__file__).resolve().parent.parent / "data")) / windows_path.replace("\\", "/").rstrip("/").split("/")[-1]
    if _local.exists():
        return str(_local)

    # Check if Windows path exists (for Windows machines)
    if os.path.exists(windows_path):
        return windows_path

    # Standardize to forward slashes
    unix_path = windows_path.replace("\\", "/")
    
    # Try multiple macOS mount points for I: and Z: drives
    possible_paths = [
        unix_path.replace("I:/", "/Volumes/MyBook/"),
        unix_path.replace("Z:/", "/Volumes/MyBook/"),
        unix_path.replace("I:/", "/Volumes/"),
        unix_path.replace("Z:/", "/Volumes/"),
    ]
    
    for macos_path in possible_paths:
        if os.path.exists(macos_path):
            return macos_path

    # If neither exists, raise error with helpful message
    raise FileNotFoundError(
        f"Simulation directory not found on either platform:\n"
        f"  Windows: {windows_path}\n"
        f"  macOS tried: {possible_paths}\n"
        f"Please check that the simulation data is accessible."
    )


# ============================================================================
# Simulation directories (2D only - no 1D for horizontal analysis)
# ============================================================================
SIMS_2D = [
    {"path": r"I:\ArchiveSims\Results_20240719_003802.440", "label": "128 azi", "n_azi": 128},
    {"path": r"I:\ArchiveSims\Results_20240719_025013.785", "label": "256 azi", "n_azi": 256},
    {"path": r"I:\ArchiveSims\Results_20240719_025200.987", "label": "384 azi", "n_azi": 384},
    {"path": r"I:\ArchiveSims\Results_20250904_113551.097", "label": "512 azi", "n_azi": 512},
    {"path": r"I:\ArchiveSims\Results_20240722_040346.456", "label": "640 azi", "n_azi": 640},
    {"path": r"I:\ArchiveSims\Results_20240722_041906.318", "label": "1024 azi", "n_azi": 1024},
]


# ============================================================================
# Helper functions (adapted from vertical analysis)
# ============================================================================
def get_phase_lag_xcorr(wf_ref, wf_target, time_seconds, period):
    """Compute phase lag using cross-correlation. Returns lag in wave periods."""
    wf_ref_norm = (wf_ref - np.mean(wf_ref)) / np.std(wf_ref)
    wf_target_norm = (wf_target - np.mean(wf_target)) / np.std(wf_target)

    xcorr = np.correlate(wf_target_norm, wf_ref_norm, mode="full")
    lags = np.arange(-len(wf_ref) + 1, len(wf_ref))

    dt_step = time_seconds[1] - time_seconds[0]
    max_lag_samples = int(1.5 * period / dt_step)
    center = len(wf_ref) - 1
    search_start = max(0, center - max_lag_samples)
    search_end = min(len(xcorr), center + max_lag_samples)

    peak_idx = search_start + np.argmax(xcorr[search_start:search_end])
    lag_samples = lags[peak_idx]
    lag_seconds = lag_samples * dt_step
    lag_periods = lag_seconds / period

    return lag_periods, lag_seconds


def find_positive_zero_crossings(signal, times):
    """Find times where signal crosses zero going from negative to positive."""
    crossings = []
    for i in range(1, len(signal)):
        if signal[i - 1] < 0 and signal[i] >= 0:
            frac = -signal[i - 1] / (signal[i] - signal[i - 1])
            t_cross = times[i - 1] + frac * (times[i] - times[i - 1])
            crossings.append(t_cross)
    return np.array(crossings)


def compute_rms_for_shift_masked(shift_periods, wf_ref, wf_target, time_periods):
    """Compute RMS error between reference and phase-shifted target."""
    dt_step = time_periods[1] - time_periods[0]
    lag_samples = int(round(shift_periods / dt_step))

    ref_valid = ~np.isnan(wf_ref)
    target_valid = ~np.isnan(wf_target)

    if np.sum(ref_valid) < 10 or np.sum(target_valid) < 10:
        return np.inf

    wf_ref_norm = np.full_like(wf_ref, np.nan)
    wf_target_norm = np.full_like(wf_target, np.nan)

    wf_ref_norm[ref_valid] = (wf_ref[ref_valid] - np.mean(wf_ref[ref_valid])) / np.std(wf_ref[ref_valid])
    wf_target_norm[target_valid] = (wf_target[target_valid] - np.mean(wf_target[target_valid])) / np.std(
        wf_target[target_valid]
    )

    if lag_samples > 0:
        if lag_samples >= len(wf_target_norm):
            return np.inf
        wf_shifted = np.concatenate([wf_target_norm[lag_samples:], np.full(lag_samples, np.nan)])
    elif lag_samples < 0:
        if -lag_samples >= len(wf_target_norm):
            return np.inf
        wf_shifted = np.concatenate([np.full(-lag_samples, np.nan), wf_target_norm[:lag_samples]])
    else:
        wf_shifted = wf_target_norm.copy()

    both_valid = (~np.isnan(wf_ref_norm)) & (~np.isnan(wf_shifted))
    if np.sum(both_valid) < 10:
        return np.inf

    residual = wf_ref_norm[both_valid] - wf_shifted[both_valid]
    return np.sqrt(np.mean(residual**2))


def find_optimal_phase_lag_constrained(wf_ref, wf_target, time_periods, initial_lag, search_width=0.2, n_points=100):
    """Find phase lag that minimizes RMS alignment error, constrained near initial estimate."""
    search_min = max(0.0, initial_lag - search_width)
    search_max = initial_lag + search_width

    test_lags = np.linspace(search_min, search_max, n_points)
    rms_values = np.array([compute_rms_for_shift_masked(lag, wf_ref, wf_target, time_periods) for lag in test_lags])

    min_idx = np.argmin(rms_values)
    coarse_optimal = test_lags[min_idx]

    refine_bounds = (max(search_min, coarse_optimal - 0.05), min(search_max, coarse_optimal + 0.05))

    result = minimize_scalar(
        lambda x: compute_rms_for_shift_masked(x, wf_ref, wf_target, time_periods),
        bounds=refine_bounds,
        method="bounded",
    )

    return result.x, result.fun


def odr_linregress(x, y, xerr, yerr):
    """Perform Orthogonal Distance Regression accounting for both x and y uncertainties.

    Parameters:
    -----------
    x : np.ndarray
        Independent variable (distance)
    y : np.ndarray
        Dependent variable (phase lag)
    xerr : np.ndarray
        Uncertainties in x (spatial resolution)
    yerr : np.ndarray
        Uncertainties in y (temporal resolution)

    Returns:
    --------
    slope : float
        Best-fit slope
    intercept : float
        Best-fit intercept
    slope_err : float
        Uncertainty in slope
    reduced_chi2 : float
        Reduced chi-squared statistic
    """

    # Define linear model for ODR
    def linear_func(beta, x):
        return beta[0] * x + beta[1]

    # Create model and data objects
    linear_model = Model(linear_func)
    data = RealData(x, y, sx=xerr, sy=yerr)

    # Initial guess from ordinary least squares
    initial_slope = np.polyfit(x, y, 1)[0]
    initial_intercept = np.polyfit(x, y, 1)[1]

    # Run ODR
    odr = ODR(data, linear_model, beta0=[initial_slope, initial_intercept])
    output = odr.run()

    slope = output.beta[0]
    intercept = output.beta[1]
    slope_err = output.sd_beta[0]  # Standard error from covariance matrix

    # Compute reduced chi-squared using ODR's internal calculation
    chi2 = output.sum_square
    dof = len(x) - 2
    reduced_chi2 = chi2 / dof if dof > 0 else np.nan

    return slope, intercept, slope_err, reduced_chi2


def compute_wavelength_with_uncertainty(distances, lags, temporal_uncertainties, spatial_uncertainties):
    """Compute horizontal wavelength from phase lag vs distance using ODR.

    Parameters:
    -----------
    distances : np.ndarray
        Horizontal distances from wedge edge (km)
    lags : np.ndarray
        Phase lags (wave periods)
    temporal_uncertainties : np.ndarray
        Uncertainties in phase lag from time resolution (wave periods)
    spatial_uncertainties : np.ndarray
        Uncertainties in distance from azimuthal grid spacing (km)

    Returns:
    --------
    wavelength : float
        Horizontal wavelength (km)
    wavelength_err : float
        Uncertainty in wavelength (km)
    n_points : int
        Number of points used in fit
    reduced_chi2 : float
        Reduced chi-squared statistic
    """
    valid = (lags > 0.001) & (temporal_uncertainties > 0) & (spatial_uncertainties > 0)
    if np.sum(valid) < 3:
        return np.nan, np.nan, 0, np.nan

    x = distances[valid]
    y = lags[valid]
    xerr = spatial_uncertainties[valid]
    yerr = temporal_uncertainties[valid]

    slope, intercept, slope_err, reduced_chi2 = odr_linregress(x, y, xerr, yerr)
    wavelength = 1.0 / slope if slope != 0 else np.inf
    wavelength_err = slope_err / (slope**2) if slope != 0 else np.inf
    n_points = np.sum(valid)

    return wavelength, wavelength_err, n_points, reduced_chi2


def compute_horizontal_resolution(params, altitude_km):
    """Compute horizontal resolution (km per azimuthal cell) at given altitude."""
    azi_edges_deg = params.azi_edges
    azi_edges_rad = np.deg2rad(azi_edges_deg)
    dphi_rad = np.diff(azi_edges_rad)
    mean_dphi = np.mean(dphi_rad)

    # Arc length at altitude
    r_m = MARS_RADIUS + altitude_km * 1000
    d_phi_km = mean_dphi * r_m / 1000.0

    return d_phi_km


# ============================================================================
# Main processing function for horizontal phase lags at one altitude
# ============================================================================
def process_horizontal_at_altitude(processor, altitude_km, period, bg, time, wave_start, wave_end, direction="left"):
    """
    Process horizontal phase lags at a specific altitude.

    Parameters:
    -----------
    processor : OptimizedDSMCDataProcessor
        Loaded processor
    altitude_km : float
        Altitude for analysis
    period : float
        Wave period in seconds
    bg : dict
        Background profiles
    time : np.ndarray
        Time array
    wave_start, wave_end : float
        Wave injection times
    direction : str
        "left" or "right" - which edge to use as reference

    Returns:
    --------
    dict : Results including distances, phase lags, uncertainties
    """
    params = processor.params
    radial_cells = params.radial_cells

    # Find altitude index
    r_idx = np.argmin(np.abs(radial_cells - altitude_km))
    actual_alt = radial_cells[r_idx]

    # Get horizontal resolution at this altitude
    d_phi_km = compute_horizontal_resolution(params, actual_alt)

    # Get wedge edges
    osc_cols = processor.compute_osc_cols()
    jL, jR = int(osc_cols[0]), int(osc_cols[-1])
    n_azi = processor.density_data.shape[2]

    # Determine number of steps for 400 km
    num_steps = int(np.ceil(MAX_DISTANCE_KM / d_phi_km))

    # Setup based on direction
    if direction == "left":
        ref_col = jL
        # Target columns: jL-1, jL-2, ... (going leftward/outside wedge)
        target_cols = [jL - step for step in range(1, num_steps + 1) if jL - step >= 0]
    else:  # right
        ref_col = jR
        # Target columns: jR+1, jR+2, ... (going rightward/outside wedge)
        target_cols = [jR + step for step in range(1, num_steps + 1) if jR + step < n_azi]

    if len(target_cols) == 0:
        return None

    # ========================================================================
    # FIRST PASS: XCorr phase delays (generous window)
    # ========================================================================
    generous_start = wave_start + 1 * period
    generous_end = min(wave_start + 7 * period, wave_end)
    generous_mask = (time >= generous_start) & (time <= generous_end)
    generous_indices = np.where(generous_mask)[0]
    generous_times = time[generous_mask]

    # Extract reference waveform
    ref_density = processor.density_data[generous_indices, r_idx, ref_col]
    ref_pert = (ref_density - bg["density"][r_idx]) / bg["density"][r_idx] * 100

    # Extract target waveforms and compute initial phase delays
    waveforms_generous = [ref_pert]
    distances = [0.0]  # Reference is at distance 0
    column_indices = [ref_col]

    for i, col_idx in enumerate(target_cols):
        target_density = processor.density_data[generous_indices, r_idx, col_idx]
        target_pert = (target_density - bg["density"][r_idx]) / bg["density"][r_idx] * 100
        waveforms_generous.append(target_pert)
        distances.append((i + 1) * d_phi_km)
        column_indices.append(col_idx)

    waveforms_generous = np.array(waveforms_generous)
    distances = np.array(distances)

    # Compute XCorr phase delays
    phase_delays = np.zeros(len(distances))
    for i in range(1, len(distances)):
        lag_periods, _ = get_phase_lag_xcorr(waveforms_generous[0], waveforms_generous[i], generous_times, period)
        phase_delays[i] = abs(lag_periods)  # Phase should increase with distance

    # Ensure monotonicity
    for i in range(1, len(phase_delays)):
        if phase_delays[i] < phase_delays[i - 1]:
            phase_delays[i] = phase_delays[i - 1]

    # ========================================================================
    # SECOND PASS: Distance-dependent windows (similar to altitude-dependent)
    # ========================================================================
    extended_end = min(wave_start + 6 * period, time[-1])
    wave_mask_full = (time >= generous_start) & (time <= extended_end)
    wave_times_full = time[wave_mask_full]
    wave_indices_full = np.where(wave_mask_full)[0]

    ref_density_full = processor.density_data[wave_indices_full, r_idx, ref_col]
    ref_perturbation = (ref_density_full - bg["density"][r_idx]) / bg["density"][r_idx] * 100
    zero_crossings = find_positive_zero_crossings(ref_perturbation, wave_times_full)

    # Choose cycles 4-5
    if len(zero_crossings) >= 3:
        target_cycle = 4
    else:
        target_cycle = max(2, len(zero_crossings))

    if len(zero_crossings) < target_cycle - 1:
        # Not enough cycles, fall back to using generous window
        cycle_start_time = generous_start
        cycle_end_time = generous_end
    else:
        cycle_start_time = zero_crossings[target_cycle - 2]
        cycle_end_time = (
            zero_crossings[target_cycle] if target_cycle < len(zero_crossings) else cycle_start_time + 2 * period
        )

    # Apply phase delays to define windows
    window_starts = cycle_start_time + phase_delays * period
    window_ends = cycle_end_time + phase_delays * period

    global_start = window_starts.min()
    global_end = min(window_ends.max(), time[-1])

    global_mask = (time >= global_start) & (time <= global_end)
    global_indices = np.where(global_mask)[0]
    global_times = time[global_mask]
    time_in_periods = (global_times - wave_start) / period
    time_full_periods = (wave_times_full - wave_start) / period

    # Extract masked waveforms
    waveforms_masked = []
    for i, col_idx in enumerate(column_indices):
        density_ts = processor.density_data[global_indices, r_idx, col_idx]
        pert = (density_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
        local_mask = (global_times >= window_starts[i]) & (global_times <= window_ends[i])
        pert_masked = np.where(local_mask, pert, np.nan)
        waveforms_masked.append(pert_masked)
    waveforms_masked = np.array(waveforms_masked)

    # Extract full-window waveforms (context for visualization)
    waveforms_full = []
    for col_idx in column_indices:
        density_ts_full = processor.density_data[wave_indices_full, r_idx, col_idx]
        pert_full = (density_ts_full - bg["density"][r_idx]) / bg["density"][r_idx] * 100
        waveforms_full.append(pert_full)
    waveforms_full = np.array(waveforms_full)

    # ========================================================================
    # THIRD PASS: Constrained RMS optimization
    # ========================================================================
    rms_optimal_lags = np.zeros(len(distances))
    rms_optimal_errors = np.zeros(len(distances))

    for i in range(len(distances)):
        if i == 0:
            rms_optimal_lags[i] = 0.0
            rms_optimal_errors[i] = 0.0
        else:
            opt_lag, min_rms = find_optimal_phase_lag_constrained(
                waveforms_masked[0], waveforms_masked[i], time_in_periods, initial_lag=phase_delays[i]
            )
            rms_optimal_lags[i] = opt_lag
            rms_optimal_errors[i] = min_rms

    # Compute uncertainties (temporal resolution)
    dt = time[1] - time[0]
    dt_periods = dt / period
    uncertainties = np.full(len(distances), dt_periods)
    uncertainties[0] = 0.0

    return {
        "altitude_km": actual_alt,
        "direction": direction,
        "distances_km": distances,
        "phase_lags": rms_optimal_lags,
        "uncertainties": uncertainties,
        "d_phi_km": d_phi_km,
        "column_indices": column_indices,
        "waveforms_masked": waveforms_masked,
        "waveforms_full": waveforms_full,
        "time_in_periods": time_in_periods,
        "time_full_periods": time_full_periods,
        "wave_start": wave_start,
    }


# ============================================================================
# Main processing function for a single simulation
# ============================================================================
def process_simulation(sim_info):
    """
    Process a single simulation for horizontal phase lags.

    Parameters:
    -----------
    sim_info : dict
        Dictionary with 'path', 'label', 'n_azi' keys

    Returns:
    --------
    dict : Results including phase lags for left and right directions
    """
    print(f"\n{'=' * 70}")
    print(f"Processing: {sim_info['label']} ({Path(sim_info['path']).name})")
    print(f"{'=' * 70}")

    # Resolve path for cross-platform compatibility
    try:
        resolved_path = resolve_simulation_path(sim_info["path"])
        print(f"Resolved path: {resolved_path}")
    except FileNotFoundError as e:
        print(f"✗ ERROR: {e}")
        raise

    # Load data
    processor = OptimizedDSMCDataProcessor(resolved_path)
    processor.load_parameters()
    processor.load_data()

    print(f"Data loaded: density shape = {processor.density_data.shape}")

    # Debug: Check if surface/escape data is loaded
    print(
        f"DEBUG: Surface data loaded? {hasattr(processor, 'surf_species_data') and processor.surf_species_data is not None}"
    )
    print(
        f"DEBUG: Escape data loaded? {hasattr(processor, 'escape_species_data') and processor.escape_species_data is not None}"
    )

    # Check for required data files
    data_dir = Path(resolved_path)
    pkl_files = list(data_dir.glob("*.pkl"))
    npz_files = list(data_dir.glob("*.npz"))
    npy_files = list(data_dir.glob("*.npy"))
    print(f"DEBUG: Found {len(pkl_files)} .pkl files, {len(npz_files)} .npz files, {len(npy_files)} .npy files")
    if len(pkl_files) <= 3:  # Show all if few files
        print(f"DEBUG: PKL files: {[f.name for f in pkl_files]}")
    if len(npz_files) <= 3:
        print(f"DEBUG: NPZ files: {[f.name for f in npz_files]}")

    # Get wedge info
    try:
        osc_cols = processor.compute_osc_cols()
        jL, jR = int(osc_cols[0]), int(osc_cols[-1])
        print(f"Wedge edges: Left={jL}, Right={jR}")
    except ValueError as e:
        print(f"✗ ERROR computing oscillating columns: {e}")
        print("  This simulation may be missing surface/escape data files.")
        print(f"  Skipping simulation: {sim_info['label']}")
        return None

    # Get time and wave parameters
    time = processor.params.time
    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    bg = processor.get_background_profiles()

    # Detect wave period
    radial_cells = processor.params.radial_cells
    target_alt_idx = np.argmin(np.abs(radial_cells - REFERENCE_ALTITUDE_KM))
    center_col = int((jL + jR) / 2)

    wave_mask = (time >= wave_start) & (time <= wave_end)
    wave_times = time[wave_mask]
    wave_indices = np.where(wave_mask)[0]

    density_ts = processor.density_data[wave_indices, target_alt_idx, center_col]
    perturbation = (density_ts - bg["density"][target_alt_idx]) / bg["density"][target_alt_idx] * 100
    period, freq, _, _ = detect_wave_period(wave_times, perturbation)

    print(f"Detected period: {period:.1f} s")

    # Compute horizontal resolution at reference altitude
    d_phi_km = compute_horizontal_resolution(processor.params, REFERENCE_ALTITUDE_KM)
    print(f"Horizontal resolution at {REFERENCE_ALTITUDE_KM} km: {d_phi_km:.2f} km/cell")

    # Process both directions at reference altitude
    result_left = process_horizontal_at_altitude(
        processor, REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end, direction="left"
    )
    result_right = process_horizontal_at_altitude(
        processor, REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end, direction="right"
    )

    # Compute wavelengths
    wavelength_results = {}

    for name, result in [("left", result_left), ("right", result_right)]:
        if result is not None:
            # Spatial uncertainty: azimuthal cell width
            spatial_unc = np.full(len(result["distances_km"]), d_phi_km)
            spatial_unc[0] = 0.0  # No uncertainty at reference point

            lam, lam_err, n_pts, chi2 = compute_wavelength_with_uncertainty(
                result["distances_km"], result["phase_lags"], result["uncertainties"], spatial_unc
            )
            wavelength_results[name] = (lam, lam_err, n_pts, chi2)
            print(f"  {name.capitalize()} edge: λ_h = {lam:.1f} ± {lam_err:.1f} km (n={n_pts})")

    # Average left and right if both available
    if result_left is not None and result_right is not None:
        # Combine left and right phase lag curves
        combined_distances = np.concatenate([result_left["distances_km"], result_right["distances_km"][1:]])
        combined_lags = np.concatenate([result_left["phase_lags"], result_right["phase_lags"][1:]])
        combined_uncertainties = np.concatenate([result_left["uncertainties"], result_right["uncertainties"][1:]])

        # Spatial uncertainty for combined data
        combined_spatial_unc = np.full(len(combined_distances), d_phi_km)
        combined_spatial_unc[0] = 0.0  # No uncertainty at reference point

        lam_avg, lam_avg_err, n_avg, chi2_avg = compute_wavelength_with_uncertainty(
            combined_distances, combined_lags, combined_uncertainties, combined_spatial_unc
        )
        wavelength_results["average"] = (lam_avg, lam_avg_err, n_avg, chi2_avg)
        print(f"  Combined: λ_h = {lam_avg:.1f} ± {lam_avg_err:.1f} km (n={n_avg})")

    # Process at ALL altitudes in range for altitude dependence
    radial_cells = processor.params.radial_cells
    alt_mask = (radial_cells >= ALT_MIN_PROFILE) & (radial_cells <= ALT_MAX_PROFILE)
    analysis_altitudes = radial_cells[alt_mask]
    print(f"  Processing {len(analysis_altitudes)} altitudes for wavelength profile...")

    altitude_results = {}
    for alt in analysis_altitudes:
        left = process_horizontal_at_altitude(processor, alt, period, bg, time, wave_start, wave_end, direction="left")
        right = process_horizontal_at_altitude(
            processor, alt, period, bg, time, wave_start, wave_end, direction="right"
        )

        if left is not None and right is not None:
            # Use average of left and right
            combined_dist = np.concatenate([left["distances_km"], right["distances_km"][1:]])
            combined_lags = np.concatenate([left["phase_lags"], right["phase_lags"][1:]])
            combined_unc = np.concatenate([left["uncertainties"], right["uncertainties"][1:]])

            # Spatial uncertainty for altitude profile
            combined_spatial = np.full(len(combined_dist), left["d_phi_km"])
            combined_spatial[0] = 0.0

            lam, lam_err, n_pts, chi2 = compute_wavelength_with_uncertainty(
                combined_dist, combined_lags, combined_unc, combined_spatial
            )
            altitude_results[alt] = {
                "wavelength": lam,
                "wavelength_err": lam_err,
                "n_points": n_pts,
                "chi2": chi2,
                "distances": combined_dist,
                "phase_lags": combined_lags,
                "uncertainties": combined_unc,
            }

    return {
        "label": sim_info["label"],
        "n_azi": sim_info["n_azi"],
        "period": period,
        "d_phi_km": d_phi_km,
        "left": result_left,
        "right": result_right,
        "wavelengths": wavelength_results,
        "altitude_results": altitude_results,
    }


# ============================================================================
# Main execution
# ============================================================================
def main():
    print("=" * 70)
    print("HORIZONTAL PHASE LAG COMPARISON")
    print("=" * 70)
    print(f"\nWave period τ = {WAVE_PERIOD:.1f} s")
    print(f"Max horizontal distance: {MAX_DISTANCE_KM} km")
    print(f"Reference altitude: {REFERENCE_ALTITUDE_KM} km")

    # Process all 2D simulations
    results = []
    for sim_info in SIMS_2D:
        try:
            result = process_simulation(sim_info)
            if result is not None:  # Only append successful results
                results.append(result)
            else:
                print(f"⚠ Skipped {sim_info['label']} due to missing data\n")
        except Exception as e:
            print(f"\n✗ ERROR processing {sim_info['label']}: {e}")
            import traceback

            traceback.print_exc()
            continue

    if len(results) == 0:
        print("\nNo simulations processed successfully.")
        return

    # ========================================================================
    # Create comparison plot - Phase lag vs horizontal distance
    # ========================================================================
    print("\n" + "=" * 70)
    print("CREATING COMPARISON PLOTS")
    print("=" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Color palette
    n_sims = len(results)
    colors = plt.cm.viridis(np.linspace(0, 0.9, n_sims))

    # Left panel: Left edge propagation
    ax1 = axes[0]
    sim_labels = {256: "S2", 384: "S3", 512: "S4", 640: "S5", 1024: "S6"}
    for i, result in enumerate(results):
        # Skip 128 azi
        if result["n_azi"] == 128:
            continue

        if result["left"] is not None:
            left = result["left"]
            lam, lam_err, _, _ = result["wavelengths"].get("left", (np.nan, np.nan, 0, np.nan))

            # Spatial uncertainty: azimuthal cell width
            spatial_uncertainty = np.full(len(left["distances_km"]), result["d_phi_km"])
            spatial_uncertainty[0] = 0.0  # No uncertainty at reference point

            label_name = sim_labels.get(result["n_azi"], result["label"])
            ax1.errorbar(
                left["distances_km"],
                left["phase_lags"],
                xerr=spatial_uncertainty,
                yerr=left["uncertainties"],
                fmt="o-",
                color=colors[i],
                label=f"{label_name} (λ={lam:.0f} km)",
                markersize=6,
                linewidth=2,
                capsize=2,
                alpha=0.8,
            )

    ax1.set_xlabel("Distance from Left Edge (km)", fontsize=16)
    ax1.set_ylabel("Phase Lag (wave periods)", fontsize=16)
    ax1.set_title("(a) Left Edge Propagation", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_xlim(0, MAX_DISTANCE_KM)
    ax1.grid(alpha=0.6)

    # Right panel: Right edge propagation
    ax2 = axes[1]
    for i, result in enumerate(results):
        # Skip 128 azi
        if result["n_azi"] == 128:
            continue

        if result["right"] is not None:
            right = result["right"]
            lam, lam_err, _, _ = result["wavelengths"].get("right", (np.nan, np.nan, 0, np.nan))

            # Spatial uncertainty: azimuthal cell width
            spatial_uncertainty = np.full(len(right["distances_km"]), result["d_phi_km"])
            spatial_uncertainty[0] = 0.0  # No uncertainty at reference point

            label_name = sim_labels.get(result["n_azi"], result["label"])
            ax2.errorbar(
                right["distances_km"],
                right["phase_lags"],
                xerr=spatial_uncertainty,
                yerr=right["uncertainties"],
                fmt="s-",
                color=colors[i],
                label=f"{label_name} (λ={lam:.0f} km)",
                markersize=6,
                linewidth=2,
                capsize=2,
                alpha=0.8,
            )

    ax2.set_xlabel("Distance from Right Edge (km)", fontsize=16)
    ax2.set_ylabel("Phase Lag (wave periods)", fontsize=16)
    ax2.set_title("(b) Right Edge Propagation", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10, loc="upper left")
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, MAX_DISTANCE_KM)
    ax2.grid(alpha=0.6)

    plt.tight_layout()
    output_path = FIG_OUTPUT_DIR / "horizontal_phase_lag_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved: {output_path}")

    # ========================================================================
    # Create single combined plot with averaged left+right
    # ========================================================================
    fig2, ax = plt.subplots(1, 1, figsize=(8, 10))
    for i, result in enumerate(results):
        # Skip 128 azi
        if result["n_azi"] == 128:
            continue

        # Use combined left+right data
        if result["left"] is not None and result["right"] is not None:
            left = result["left"]
            right = result["right"]

            # Average left and right at same distances
            max_left = len(left["distances_km"])
            max_right = len(right["distances_km"])
            max_pts = min(max_left, max_right)

            distances = left["distances_km"][:max_pts]
            avg_lags = (left["phase_lags"][:max_pts] + right["phase_lags"][:max_pts]) / 2
            avg_unc = np.sqrt(left["uncertainties"][:max_pts] ** 2 + right["uncertainties"][:max_pts] ** 2) / 2

            # Spatial uncertainty: azimuthal cell width (same for left and right)
            spatial_uncertainty = np.full(max_pts, result["d_phi_km"])
            spatial_uncertainty[0] = 0.0  # No uncertainty at reference point

            lam, lam_err, _, _ = result["wavelengths"].get("average", (np.nan, np.nan, 0, np.nan))

            label_name = sim_labels.get(result["n_azi"], result["label"])
            ax.errorbar(
                avg_lags,
                distances,
                xerr=avg_unc,
                yerr=spatial_uncertainty / 2,
                fmt="o-",
                color=colors[i],
                # label=f"{label_name} (λ_h={lam:.0f} km)",
                label=f"{label_name}",
                markersize=8,
                linewidth=2.5,
                capsize=3,
                alpha=0.85,
            )

    ax.set_xlabel("Phase Lag (wave periods)", fontsize=24)
    ax.set_ylabel("Distance from Wedge Edge (km)", fontsize=24)
    ax.tick_params(axis="both", labelsize=20)
    ax.legend(fontsize=18, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, MAX_DISTANCE_KM + 150)
    ax.grid(alpha=0.6)

    plt.tight_layout()
    output_path = FIG_OUTPUT_DIR / "horizontal_phase_lag_combined.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Saved: {output_path}")
    # ========================================================================
    # Create stacked waveform visualization for selected simulations
    # ========================================================================
    print("\nCreating stacked waveform visualizations...")

    # Select 2 simulations for clarity: coarsest (128) and finest (1024)
    selected_sim_indices = [0, -1]  # First and last

    for sim_idx in selected_sim_indices:
        if sim_idx >= len(results):
            continue

        result = results[sim_idx]

        # Create figure with two panels (left and right edges)
        fig_stack, axes_stack = plt.subplots(1, 2, figsize=(15, 10))

        for panel_idx, direction in enumerate(["left", "right"]):
            edge_result = result[direction]
            if edge_result is None:
                continue

            ax_stack = axes_stack[panel_idx]

            distances = edge_result["distances_km"]
            phase_lags = edge_result["phase_lags"]
            uncertainties = edge_result["uncertainties"]
            waveforms = edge_result["waveforms_masked"]
            waveforms_full = edge_result.get("waveforms_full", waveforms)
            time_periods = edge_result["time_in_periods"]
            time_full_periods = edge_result.get("time_full_periods", time_periods)

            # Select subset of distances for visualization (every few points to avoid clutter)
            # Filter to only include distances <= MAX_DISTANCE_KM
            valid_indices = np.where(distances <= MAX_DISTANCE_KM)[0]

            if len(valid_indices) == 0:
                continue  # Skip if no waveforms within distance limit

            n_waveforms = len(valid_indices)
            step = max(1, n_waveforms // 12)  # Show ~12 waveforms
            display_indices = valid_indices[::step].tolist()
            if len(display_indices) == 0 or display_indices[-1] != valid_indices[-1]:
                if len(valid_indices) > 0:
                    display_indices.append(int(valid_indices[-1]))  # Always include furthest within limit

            # Normalize and stack waveforms
            offsets = np.arange(len(display_indices)) * 2.5  # Vertical spacing

            # Generate viridis colormap for waveforms
            n_colors = len(display_indices)
            colors = plt.cm.viridis(np.linspace(0, 1, n_colors))

            warn_missing_markers = result["n_azi"] == 1024
            debug_distances_km = [222.0, 244.0]  # Debug both problematic distances
            debug_tol_km = max(1.0, result["d_phi_km"] * 0.6)

            for i, idx in enumerate(display_indices):
                wf = waveforms[idx]
                wf_full = waveforms_full[idx]
                valid_mask = ~np.isnan(wf)
                valid_mask_full = ~np.isnan(wf_full)

                if np.sum(valid_mask) < 5:
                    if warn_missing_markers and idx > 0:
                        print(
                            f"⚠ Missing marker ({result['label']} | {direction}): "
                            f"insufficient valid points at {distances[idx]:.0f} km"
                        )
                    continue

                # Normalize waveform (using only tracked-window valid points for statistics)
                wf_valid = wf[valid_mask]
                wf_mean = np.mean(wf_valid)
                wf_std = np.std(wf_valid)
                wf_norm_stats = (wf_valid - wf_mean) / wf_std
                t_valid = time_periods[valid_mask]

                # Normalize full waveform using same statistics (for extended background)
                wf_full_norm = (wf_full - wf_mean) / wf_std

                # Plot extended noisy data first (faded background)
                ax_stack.plot(
                    time_full_periods[valid_mask_full],
                    wf_full_norm[valid_mask_full] + offsets[i],
                    linewidth=1.5,
                    alpha=0.25,
                    color=colors[i],
                )

                # Fit and overlay smooth sinusoid (only within tracked window)
                fit_result = fit_sinusoid_to_waveform(t_valid, wf_norm_stats, result["period"])
                if fit_result is not None:
                    t_smooth, wf_fit, amp, phase_fit, offset_fit = fit_result
                    # Plot smooth fit on top (opaque, only within tracked region)
                    ax_stack.plot(t_smooth, wf_fit + offsets[i], linewidth=3, alpha=0.95, color=colors[i])

                # Add distance label with matching color
                dist_label = f"{distances[idx]:.0f} km"
                ax_stack.text(
                    t_valid[-1] + 0.05,
                    offsets[i],
                    dist_label,
                    fontsize=20,
                    va="center",
                    color=colors[i],
                    fontweight="bold",
                )

                # Mark expected peak position (phase lag)
                if idx > 0:  # Skip reference
                    lag = phase_lags[idx]
                    unc = uncertainties[idx]
                    plotted_peak = False
                    missing_reason = None

                    # Tolerance for boundary check: use 5x temporal uncertainty
                    # Accounts for mismatch between XCorr windows (Pass 2)
                    # and RMS optimal lags (Pass 3) used for marker positioning
                    # Factor of 5 allows for ~5 time steps of discrepancy (0.05 periods)
                    boundary_tolerance = 5 * unc

                    # Debug flag for this specific distance
                    is_debug_distance = warn_missing_markers and any(abs(distances[idx] - d) <= debug_tol_km for d in debug_distances_km)

                    # Find reference peak (first zero crossing after start)
                    ref_wf = waveforms[0]
                    ref_valid = ~np.isnan(ref_wf)
                    if np.sum(ref_valid) > 5:
                        ref_wf_norm = (ref_wf[ref_valid] - np.mean(ref_wf[ref_valid])) / np.std(ref_wf[ref_valid])
                        ref_t = time_periods[ref_valid]

                        # Find first peak in reference
                        ref_positive = ref_wf_norm > 0.5
                        if np.any(ref_positive):
                            ref_peak_t = ref_t[ref_positive][0]
                            expected_peak_t = ref_peak_t + lag

                            # Debug boundary check
                            if is_debug_distance:
                                lower_bound = t_valid.min() - boundary_tolerance
                                upper_bound = t_valid.max() + boundary_tolerance
                                passes_check = lower_bound <= expected_peak_t <= upper_bound
                                print(
                                    f"DEBUG BOUNDARY ({result['label']} | {direction}) {distances[idx]:.1f} km: "
                                    f"expected_peak={expected_peak_t:.3f}, "
                                    f"t_valid_range=[{t_valid.min():.3f}, {t_valid.max():.3f}], "
                                    f"boundary_tol={boundary_tolerance:.3f}, "
                                    f"check_range=[{lower_bound:.3f}, {upper_bound:.3f}], "
                                    f"passes={passes_check}"
                                )

                            # Check if expected peak is in valid range (with tolerance for RMS/XCorr mismatch)
                            if (t_valid.min() - boundary_tolerance) <= expected_peak_t <= (t_valid.max() + boundary_tolerance):
                                # Plot red dot with uncertainty bar (solid marker)
                                ax_stack.errorbar(
                                    expected_peak_t,
                                    offsets[i],
                                    xerr=unc,
                                    fmt="o",
                                    color="red",
                                    markersize=8,
                                    capsize=4,
                                    elinewidth=2,
                                    capthick=2,
                                    zorder=10,
                                )
                                plotted_peak = True

                                if is_debug_distance:
                                    print(
                                        f"  → Marker PLOTTED at t={expected_peak_t:.3f}, offset={offsets[i]:.2f}"
                                    )
                            else:
                                missing_reason = (
                                    "expected peak outside valid window "
                                    f"(t={expected_peak_t:.2f}, range={t_valid.min():.2f}-{t_valid.max():.2f})"
                                )
                                if is_debug_distance:
                                    print(
                                        f"  → Marker REJECTED: {missing_reason}"
                                    )
                        else:
                            missing_reason = "no reference peak above threshold"
                            # Fallback: use global max as reference peak
                            ref_peak_t = ref_t[np.argmax(ref_wf_norm)]
                            expected_peak_t = ref_peak_t + lag
                            if t_valid.min() <= expected_peak_t <= t_valid.max():
                                ax_stack.errorbar(
                                    expected_peak_t,
                                    offsets[i],
                                    xerr=unc,
                                    fmt="o",
                                    color="red",
                                    markersize=8,
                                    capsize=4,
                                    elinewidth=2,
                                    capthick=2,
                                    zorder=10,
                                )
                                plotted_peak = True
                                missing_reason = None
                    else:
                        missing_reason = "insufficient reference samples"

                    if warn_missing_markers and not plotted_peak:
                        reason = missing_reason or "unknown"
                        print(
                            f"⚠ Missing marker ({result['label']} | {direction}): "
                            f"{distances[idx]:.0f} km | {reason}"
                        )
                    if is_debug_distance:
                        ref_count = int(np.sum(ref_valid))
                        tgt_count = int(np.sum(valid_mask))
                        ref_pos_count = int(np.sum(ref_positive)) if np.sum(ref_valid) > 5 else 0
                        # Show where reference peak and expected peak are
                        ref_peak_info = "N/A"
                        expected_peak_info = "N/A"
                        if np.sum(ref_valid) > 5 and np.any(ref_positive):
                            ref_peak_info = f"{ref_peak_t:.3f}"
                            expected_peak_info = f"{expected_peak_t:.3f}"
                        print(
                            f"DEBUG SUMMARY ({result['label']} | {direction}) {distances[idx]:.1f} km: "
                            f"lag={lag:.3f}, unc={unc:.3f}, "
                            f"ref_valid={ref_count}, tgt_valid={tgt_count}, ref_pos={ref_pos_count}, "
                            f"t_range={t_valid.min():.2f}-{t_valid.max():.2f}, "
                            f"ref_peak={ref_peak_info}, expected_peak={expected_peak_info}, plotted={plotted_peak}"
                        )

            # Reference line at time origin (blue dotted)
            if len(display_indices) > 0:
                ax_stack.axvline(time_periods[0], color="blue", linestyle=":", linewidth=2, alpha=0.6)

            # Set xlim to accommodate all markers (not just waveform data)
            # Find the actual time range including expected peak positions
            all_times = [time_full_periods[0], time_full_periods[-1]]
            for idx in display_indices:
                if idx > 0:  # Skip reference
                    lag = phase_lags[idx]
                    ref_wf = waveforms[0]
                    ref_valid = ~np.isnan(ref_wf)
                    if np.sum(ref_valid) > 5:
                        ref_wf_norm = (ref_wf[ref_valid] - np.mean(ref_wf[ref_valid])) / np.std(ref_wf[ref_valid])
                        ref_t = time_periods[ref_valid]
                        ref_positive = ref_wf_norm > 0.5
                        if np.any(ref_positive):
                            ref_peak_t = ref_t[ref_positive][0]
                            expected_peak_t = ref_peak_t + lag
                            all_times.extend([expected_peak_t - uncertainties[idx], expected_peak_t + uncertainties[idx]])

            time_min = min(all_times) - 0.5
            time_max = max(all_times) + 1.0

            # Debug xlim for problematic cases
            if warn_missing_markers:
                print(
                    f"DEBUG XLIM ({result['label']} | {direction}): "
                    f"all_times=[{min(all_times):.3f}, {max(all_times):.3f}], "
                    f"xlim=[{time_min:.3f}, {time_max:.3f}], "
                    f"data_range=[{time_full_periods[0]:.3f}, {time_full_periods[-1]:.3f}]"
                )

            ax_stack.set_xlim(time_min, time_max)
            ax_stack.set_xlabel("Time (wave periods)", fontsize=24)
            ax_stack.set_ylabel("Normalized Density Perturbation + Offset", fontsize=24)
            ax_stack.tick_params(axis="both", labelsize=20)
            edge_name = "Left" if direction == "left" else "Right"
            title = f"({chr(97 + panel_idx)}) {edge_name} Edge"
            ax_stack.set_title(title, fontsize=16, fontweight="bold")
            ax_stack.grid(alpha=0.3)
            ax_stack.set_ylim(-1, offsets[-1] + 2)

            ax_stack.grid(alpha=0.6)
            # Remove y-ticks (offsets are arbitrary)
            ax_stack.set_yticks([])

        # plt.suptitle(f"Horizontal Waveform Propagation: {result['label']}\n" +
        #             f"Altitude = {REFERENCE_ALTITUDE_KM} km | Red circles = Expected peaks from RMS phase lags",
        #             fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()

        filename = f"horizontal_waveforms_stacked_{result['label'].replace(' ', '_')}.png"
        output_path = FIG_OUTPUT_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"✓ Saved: {output_path}")

    # ========================================================================
    # Print summary table
    # ========================================================================
    print("\n" + "=" * 70)
    print("HORIZONTAL WAVELENGTH SUMMARY")
    print("=" * 70)
    print(f"\n{'Simulation':<15} {'N Azi':<8} {'λ_h Left (km)':<18} {'λ_h Right (km)':<18} {'λ_h Avg (km)':<18}")
    print("-" * 80)

    for result in results:
        wl = result["wavelengths"]
        ll, ll_err, _, _ = wl.get("left", (np.nan, np.nan, 0, np.nan))
        lr, lr_err, _, _ = wl.get("right", (np.nan, np.nan, 0, np.nan))
        la, la_err, _, _ = wl.get("average", (np.nan, np.nan, 0, np.nan))

        print(
            f"{result['label']:<15} {result['n_azi']:<8} "
            f"{ll:6.1f} ± {ll_err:4.1f}      "
            f"{lr:6.1f} ± {lr_err:4.1f}      "
            f"{la:6.1f} ± {la_err:4.1f}"
        )

    # ========================================================================
    # Altitude dependence summary (print subset for readability)
    # ========================================================================
    print("\n" + "=" * 70)
    print("ALTITUDE DEPENDENCE OF HORIZONTAL WAVELENGTH")
    print("=" * 70)

    # Get all altitudes from first result for reference
    if results and results[0]["altitude_results"]:
        all_altitudes = sorted(results[0]["altitude_results"].keys())
        # Print subset for readability (every ~5th altitude)
        step = max(1, len(all_altitudes) // 10)
        display_altitudes = all_altitudes[::step]

        print(f"\n{'Altitude (km)':<15}", end="")
        for result in results:
            print(f"{result['label']:<15}", end="")
        print()
        print("-" * (15 + 15 * len(results)))

        for alt in display_altitudes:
            print(f"{alt:<15.0f}", end="")
            for result in results:
                if alt in result["altitude_results"]:
                    lam = result["altitude_results"][alt]["wavelength"]
                    lam_err = result["altitude_results"][alt]["wavelength_err"]
                    print(f"{lam:5.0f}±{lam_err:4.0f}      ", end="")
                else:
                    print(f"{'N/A':<15}", end="")
            print()

        print(f"\n(Showing {len(display_altitudes)} of {len(all_altitudes)} altitudes)")

    # ========================================================================
    # Create altitude profile plot for horizontal wavelength
    # ========================================================================
    fig3, ax3 = plt.subplots(1, 1, figsize=(12, 10))

    for i, result in enumerate(results):
        # Skip 128 azi
        if result["n_azi"] == 128:
            continue

        altitudes = []
        wavelengths = []
        wavelength_errs = []

        # Iterate over all altitudes in this simulation's results
        for alt in sorted(result["altitude_results"].keys()):
            # Filter: only plot altitudes below ALT_MAX_PROFILE
            if alt < ALT_MAX_PROFILE and alt in result["altitude_results"]:
                altitudes.append(alt)
                wavelengths.append(result["altitude_results"][alt]["wavelength"])
                wavelength_errs.append(result["altitude_results"][alt]["wavelength_err"])

        if len(altitudes) > 0:
            altitudes = np.array(altitudes)
            wavelengths = np.array(wavelengths)
            wavelength_errs = np.array(wavelength_errs)

            label_name = sim_labels.get(result["n_azi"], result["label"])
            ax3.errorbar(
                wavelengths,
                altitudes,
                xerr=wavelength_errs,
                fmt="o-",
                color=colors[i],
                label=label_name,
                markersize=10,
                linewidth=2.5,
                capsize=4,
                elinewidth=2,
                alpha=0.85,
            )

    ax3.set_xlabel("Horizontal Wavelength λ_h (km)", fontsize=18)
    ax3.set_ylabel("Altitude (km)", fontsize=18)
    ax3.legend(fontsize=12, loc="lower right")
    ax3.grid(alpha=0.6)

    plt.tight_layout()
    output_path = FIG_OUTPUT_DIR / "horizontal_wavelength_altitude_profiles.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved: {output_path}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
