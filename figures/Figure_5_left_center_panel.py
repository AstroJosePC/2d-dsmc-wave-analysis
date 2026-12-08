"""
Figure 5 left and center panel: stacked density waveforms with phase-lag markers, radial reference P26 (a) and
S6 centre (b). Background: azimuthal column 0 over the minimum-MAD pre-forcing window. Panel letters were added
during layout. Writes outputs/figures/figure5ab_stacked_waveforms_P26_S6.png.

The workflow is the plotting path extracted from
``wavelength_analysis_1D_2D_hybrid.ipynb``:

1. Load each simulation and its standard background profile.
2. Detect the wave period during injection.
3. Estimate altitude phase delays by cross-correlation.
4. Select an exact two-cycle window at the lowest altitude and shift it by
   the phase delays for each altitude.
5. Refine the delays with constrained RMS alignment.
6. Plot normalized, vertically offset waveforms with phase-lag markers.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from optimized_loader import OptimizedDSMCDataProcessor
from helper_funcs import analysis_period, detect_wave_period, output_dir, run_path


DEFAULT_SIM_PATH_1D = str(run_path("P26"))
DEFAULT_SIM_PATH_2D = str(run_path("S6"))
DEFAULT_OUTPUT = str(output_dir("figures") / "figure5ab_stacked_waveforms_P26_S6.png")


@dataclass
class PreparedSimulation:
    """Waveforms and plotting metadata needed for one figure panel."""

    altitudes: np.ndarray
    time_periods: np.ndarray
    masked_waveforms: np.ndarray
    optimal_lags: np.ndarray
    lag_uncertainties: np.ndarray
    cycle_start_periods: float
    cycle_end_periods: float
    max_phase_delay: float


def load_processor(path: str) -> OptimizedDSMCDataProcessor:
    """Load parameters and required fields through the project loader."""
    processor = OptimizedDSMCDataProcessor(path)
    processor.load_parameters()
    processor.load_data()
    return processor


def positive_zero_crossings(signal: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Return interpolated negative-to-positive zero-crossing times."""
    crossings = []
    for index in range(1, len(signal)):
        previous, current = signal[index - 1], signal[index]
        if previous < 0 <= current and current != previous:
            fraction = -previous / (current - previous)
            crossings.append(times[index - 1] + fraction * (times[index] - times[index - 1]))
    return np.asarray(crossings)


def cross_correlation_lag(
    reference: np.ndarray,
    target: np.ndarray,
    times: np.ndarray,
    period: float,
) -> float:
    """Return target delay relative to reference in wave periods."""
    reference_normalized = (reference - np.mean(reference)) / np.std(reference)
    target_normalized = (target - np.mean(target)) / np.std(target)
    correlation = np.correlate(target_normalized, reference_normalized, mode="full")
    lags = np.arange(-len(reference) + 1, len(reference))

    sample_period = times[1] - times[0]
    max_lag_samples = int(1.5 * period / sample_period)
    center = len(reference) - 1
    start = max(0, center - max_lag_samples)
    stop = min(len(correlation), center + max_lag_samples)
    lag_samples = lags[start + np.argmax(correlation[start:stop])]
    return lag_samples * sample_period / period


def rms_for_shift(
    shift_periods: float,
    reference: np.ndarray,
    target: np.ndarray,
    time_periods: np.ndarray,
) -> float:
    """Compute normalized RMS error after shifting a masked target waveform."""
    sample_period = time_periods[1] - time_periods[0]
    shift_samples = int(round(shift_periods / sample_period))
    reference_valid = ~np.isnan(reference)
    target_valid = ~np.isnan(target)
    if reference_valid.sum() < 10 or target_valid.sum() < 10:
        return np.inf

    reference_normalized = np.full_like(reference, np.nan)
    target_normalized = np.full_like(target, np.nan)
    reference_normalized[reference_valid] = (
        reference[reference_valid] - np.mean(reference[reference_valid])
    ) / np.std(reference[reference_valid])
    target_normalized[target_valid] = (
        target[target_valid] - np.mean(target[target_valid])
    ) / np.std(target[target_valid])

    if shift_samples > 0:
        if shift_samples >= len(target_normalized):
            return np.inf
        shifted = np.concatenate((target_normalized[shift_samples:], np.full(shift_samples, np.nan)))
    elif shift_samples < 0:
        if -shift_samples >= len(target_normalized):
            return np.inf
        shifted = np.concatenate((np.full(-shift_samples, np.nan), target_normalized[:shift_samples]))
    else:
        shifted = target_normalized

    valid = ~np.isnan(reference_normalized) & ~np.isnan(shifted)
    if valid.sum() < 10:
        return np.inf
    return float(np.sqrt(np.mean((reference_normalized[valid] - shifted[valid]) ** 2)))


def optimal_lag(
    reference: np.ndarray,
    target: np.ndarray,
    time_periods: np.ndarray,
    initial_lag: float,
) -> float:
    """Refine a cross-correlation lag within the notebook's +/-0.2-T window."""
    lower = max(0.0, initial_lag - 0.2)
    upper = initial_lag + 0.2
    coarse_lags = np.linspace(lower, upper, 100)
    coarse_errors = np.array(
        [rms_for_shift(lag, reference, target, time_periods) for lag in coarse_lags]
    )
    coarse_lag = coarse_lags[np.argmin(coarse_errors)]
    bounds = (max(lower, coarse_lag - 0.05), min(upper, coarse_lag + 0.05))
    result = minimize_scalar(
        rms_for_shift,
        args=(reference, target, time_periods),
        bounds=bounds,
        method="bounded",
    )
    return float(result.x)


def prepare_simulation(
    processor: OptimizedDSMCDataProcessor,
    azimuth_column: int,
) -> PreparedSimulation:
    """Build the exact-cycle, RMS-aligned waveforms used by one panel."""
    time = np.asarray(processor.params.time)
    altitudes_all = np.asarray(processor.params.radial_cells)
    altitude_mask = (altitudes_all >= 150) & (altitudes_all <= 420)
    altitude_indices = np.where(altitude_mask)[0]
    altitudes = altitudes_all[altitude_indices]
    if len(altitudes) == 0:
        raise ValueError("No altitude cells found in the 150-420 km plotting range")

    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    wave_mask = (time >= wave_start) & (time <= wave_end)
    wave_indices = np.where(wave_mask)[0]
    target_altitude = np.argmin(np.abs(altitudes_all - 230))
    background = processor.get_background_profiles()["density"]
    period, _, _, _ = detect_wave_period(
        time[wave_mask],
        (processor.density_data[wave_indices, target_altitude, azimuth_column] - background[target_altitude])
        / background[target_altitude]
        * 100,
    )

    period = analysis_period(period, processor.params)
    generous_mask = (time >= wave_start + period) & (time <= min(wave_start + 7 * period, wave_end))
    generous_times = time[generous_mask]
    generous_indices = np.where(generous_mask)[0]
    waveforms = np.asarray(
        [
            (processor.density_data[generous_indices, index, azimuth_column] - background[index])
            / background[index]
            * 100
            for index in altitude_indices
        ]
    )

    phase_delays = np.zeros(len(altitudes))
    for index in range(1, len(altitudes)):
        phase_delays[index] = cross_correlation_lag(
            waveforms[0], waveforms[index], generous_times, period
        )
        phase_delays[index] = max(phase_delays[index], phase_delays[index - 1])

    reference_mask = (time >= generous_times[0]) & (time <= wave_end)
    reference_times = time[reference_mask]
    reference_indices = np.where(reference_mask)[0]
    reference_signal = (
        processor.density_data[reference_indices, altitude_indices[0], azimuth_column]
        - background[altitude_indices[0]]
    ) / background[altitude_indices[0]] * 100
    crossings = positive_zero_crossings(reference_signal, reference_times)
    if len(crossings) < 3:
        raise ValueError("At least three positive zero crossings are required for the exact-cycle window")

    cycle_start = crossings[2]
    cycle_end = crossings[4] if len(crossings) > 4 else cycle_start + 2 * period
    window_starts = cycle_start + phase_delays * period
    window_ends = cycle_end + phase_delays * period
    global_start = window_starts.min()
    global_end = min(window_ends.max(), time[-1])
    global_mask = (time >= global_start) & (time <= global_end)
    global_times = time[global_mask]
    time_periods = (global_times - wave_start) / period

    masked_waveforms = np.asarray(
        [
            np.where(
                (global_times >= start) & (global_times <= end),
                (processor.density_data[np.where(global_mask)[0], index, azimuth_column] - background[index])
                / background[index]
                * 100,
                np.nan,
            )
            for index, start, end in zip(altitude_indices, window_starts, window_ends)
        ]
    )

    optimal_lags = np.zeros(len(altitudes))
    for index in range(1, len(altitudes)):
        optimal_lags[index] = optimal_lag(
            masked_waveforms[0], masked_waveforms[index], time_periods, phase_delays[index]
        )

    lag_uncertainties = np.full(len(altitudes), (time[1] - time[0]) / period)
    lag_uncertainties[0] = 0.0
    return PreparedSimulation(
        altitudes=altitudes,
        time_periods=time_periods,
        masked_waveforms=masked_waveforms,
        optimal_lags=optimal_lags,
        lag_uncertainties=lag_uncertainties,
        cycle_start_periods=(cycle_start - wave_start) / period,
        cycle_end_periods=(cycle_end - wave_start) / period,
        max_phase_delay=float(phase_delays.max()),
    )


def plot_panel(axis: plt.Axes, simulation: PreparedSimulation, label_offset: float = 0.0) -> None:
    """Render one stacked-waveform panel."""
    display_step = max(1, len(simulation.altitudes) // 12)
    display_indices = range(0, len(simulation.altitudes), display_step)
    offsets = np.linspace(0, len(display_indices) * 2.5, len(display_indices))

    reference = simulation.masked_waveforms[0]
    valid = ~np.isnan(reference)
    reference_waveform = reference[valid]
    reference_times = simulation.time_periods[valid]
    normalized = (reference_waveform - np.mean(reference_waveform)) / np.std(reference_waveform)
    sample_period = reference_times[1] - reference_times[0]
    peaks, _ = find_peaks(normalized, prominence=0.5, distance=int(0.8 / sample_period))
    reference_peak = reference_times[peaks[0]] if len(peaks) else reference_times[np.argmax(normalized)]

    for display_index, offset in zip(display_indices, offsets):
        waveform = simulation.masked_waveforms[display_index]
        valid = ~np.isnan(waveform)
        if valid.sum() <= 10:
            continue
        waveform_values = waveform[valid]
        waveform_normalized = np.full_like(waveform, np.nan)
        waveform_normalized[valid] = (waveform_values - np.mean(waveform_values)) / np.std(waveform_values)
        axis.plot(simulation.time_periods, waveform_normalized + offset, color="black", lw=3, alpha=0.8)

        expected_peak = reference_peak + simulation.optimal_lags[display_index]
        first_valid, last_valid = np.where(valid)[0][[0, -1]]
        if simulation.time_periods[first_valid] <= expected_peak <= simulation.time_periods[last_valid]:
            axis.errorbar(
                expected_peak + label_offset,
                offset + 1.2,
                xerr=simulation.lag_uncertainties[display_index],
                fmt="o",
                color="red",
                markersize=8,
                capsize=4,
                elinewidth=2,
                capthick=2,
                zorder=10,
            )
        axis.text(
            simulation.time_periods[last_valid] + 0.1,
            offset,
            f"{simulation.altitudes[display_index]:.0f} km",
            fontsize=20,
            va="center",
            color="black",
            fontweight="bold" if abs(simulation.altitudes[display_index] - 230) <= 3 else "normal",
        )

    axis.axvline(reference_peak, color="blue", linestyle=":", linewidth=2, alpha=0.6)
    axis.set_xlabel("Time since wave start (wave periods)", fontsize=20)
    axis.set_ylabel("Vertical Normalized Density Perturbation + Offset", fontsize=20)
    axis.set_xlim(
        simulation.cycle_start_periods - 0.2,
        simulation.cycle_end_periods + simulation.max_phase_delay + 0.6,
    )
    axis.tick_params(axis="both", labelsize=18)
    axis.tick_params(axis="y", which="both", left=False, labelleft=False)
    axis.grid(alpha=0.3)


def generate_figure(sim_path_1d: str, sim_path_2d: str, output_path: str) -> Path:
    """Generate and save the final stacked-waveform figure."""
    processor_1d = load_processor(sim_path_1d)
    processor_2d = load_processor(sim_path_2d)
    processor_1d_background = prepare_simulation(processor_1d, 0)
    oscillating_columns = processor_2d.compute_osc_cols()
    center_column = int((oscillating_columns[0] + oscillating_columns[-1]) / 2)
    processor_2d_background = prepare_simulation(processor_2d, center_column)

    sns.set_theme(context="paper", font_scale=1.5, style="ticks")
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    plot_panel(axes[0], processor_1d_background)
    plot_panel(axes[1], processor_2d_background, label_offset=0.04)
    figure.tight_layout()
    destination = Path(output_path)
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return destination


def parse_args() -> argparse.Namespace:
    """Parse input simulation and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-1d", default=DEFAULT_SIM_PATH_1D)
    parser.add_argument("--sim-2d", default=DEFAULT_SIM_PATH_2D)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    generate_figure(arguments.sim_1d, arguments.sim_2d, arguments.output)
