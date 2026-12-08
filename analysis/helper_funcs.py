import pprint
import re
from glob import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks, butter, filtfilt
from scipy.fft import fft, fftfreq, ifft
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, butter, filtfilt
from scipy.fft import fft, ifft
from scipy.interpolate import UnivariateSpline
from matplotlib.backend_bases import MouseButton
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy as sp
import os
import pickle
from typing import Tuple
import math


mars_radius = 3389.5e3  # m

num_part_inject_idx = 7
inject_rate_idx = 11

def extract_grid_edges(grid_ascii_path: str):
    """
    Extract the radial and azimuthal grid edges from Grid.ascii.

    Parameters
    ----------
    grid_ascii_path : str
        Path to .../Info/Grid.ascii

    Returns
    -------
    radial_grid : np.ndarray
        1D array of unique radial grid edges (in meters), sorted.
    azimuth_grid : np.ndarray
        1D array of unique azimuthal grid edges (in degrees), sorted.
    """
    cols = ["cell_num","i_rad","i_zen","i_azi","rad_lower","rad_upper",
            "zen_lower","zen_upper","azi_lower","azi_upper",
            "rad_width","zen_width","azi_width","volume"]
    df = pd.read_csv(grid_ascii_path, header=None, names=cols, sep=r"\s+")

    # Collect and sort unique radial edges
    radial_edges = np.unique(np.concatenate([df["rad_lower"].values, df["rad_upper"].values]))

    # Collect and sort unique azimuthal edges
    azimuth_edges = np.unique(np.concatenate([df["azi_lower"].values, df["azi_upper"].values]))

    return radial_edges, azimuth_edges

def make_volume_lookup(grid_ascii_path: str, prefer_file_volume: bool = True, tol=0.05):
    """
    Build a fast lookup for cell volume V[i_rad, i_azi] from Grid.ascii.
    Indices returned are addressed as 0-based by default (set one_based=True when calling to use file indices).

    --- usage ---
    volume_of = make_volume_lookup(f"{results_path}/Info/Grid.ascii")
    V = volume_of(ir, ia)                 # ir, ia are 0-based
    V_file_indexing = volume_of(1, 1, one_based=True)  # file's 1-based indices

    Parameters
    ----------
    grid_ascii_path : str
        Path to .../Info/Grid.ascii
    prefer_file_volume : bool
        If True and a 'volume' column exists and matches geometry within `tol`, use it.
    tol : float
        Relative tolerance for accepting file 'volume' vs geometric volume.

    Returns
    -------
    cell_volume : callable
        cell_volume(i_rad, i_azi, one_based=False) -> float volume [m^3]
    """
    cols = ["cell_num","i_rad","i_zen","i_azi","rad_lower","rad_upper",
            "zen_lower","zen_upper","azi_lower","azi_upper",
            "rad_width","zen_width","azi_width","volume"]
    df = pd.read_csv(grid_ascii_path, header=None, names=cols, sep=r"\s+")

    # Ensure we have exactly one zenith index (your thick disk slice)
    if df["i_zen"].nunique() != 1:
        raise ValueError(f"Expected a single zenith index; found {df['i_zen'].nunique()}.")

    # Geometry-correct volume from columns (degrees -> radians)
    def geom_vol(row):
        rl, ru = row.rad_lower, row.rad_upper
        th_l, th_u = math.radians(row.zen_lower), math.radians(row.zen_upper)
        ph_l, ph_u = math.radians(row.azi_lower), math.radians(row.azi_upper)
        dphi = ph_u - ph_l
        int_sin = math.cos(th_l) - math.cos(th_u)  # ∫ sinθ dθ
        return (ru**3 - rl**3) * int_sin * dphi / 3.0

    V_geom = df.apply(geom_vol, axis=1).to_numpy()

    # Decide which volume to trust
    V_use = V_geom
    if prefer_file_volume and "volume" in df:
        V_file = df["volume"].to_numpy()
        relerr = np.abs(V_file - V_geom) / np.maximum(np.abs(V_geom), 1e-30)
        if np.all(relerr < tol):
            V_use = V_file  # file volumes are consistent; use them

    # Map to a dense 2D array [i_rad=1..N, i_azi=1..M] -> 0-based numpy array shape (N, M)
    df_sorted = df.sort_values(["i_rad", "i_azi"]).reset_index(drop=True)
    n_rad = int(df_sorted["i_rad"].max())
    n_azi = int(df_sorted["i_azi"].max())

    # Align V_use to the sorted order, then reshape
    V_sorted = V_use[df_sorted.index.to_numpy()]
    V2d = V_sorted.reshape(n_rad, n_azi)

    def cell_volume(i_rad: int, i_azi: int, one_based: bool = False) -> float:
        """
        Return volume [m^3] of cell (i_rad, i_azi).
        - By default, indices are 0-based (NumPy-style).
        - Set one_based=True to pass indices as in Grid.ascii (start at 1).
        """
        ir = i_rad - 1 if one_based else i_rad
        ia = i_azi - 1 if one_based else i_azi
        if not (0 <= ir < n_rad and 0 <= ia < n_azi):
            raise IndexError(f"indices out of bounds: (i_rad={i_rad}, i_azi={i_azi}), one_based={one_based}")
        return float(V2d[ir, ia])

    return cell_volume

# extract timestep from simulation parameters file using regex
def extract_from_info(res_path):
    with open(f"{res_path}/Info/Simulation_Parameters.ascii", "r") as f:
        lines = f.readlines()
        for line in lines:
            # remove spaces before and after the string
            line = line.strip()
            if re.match(r"^Time Step", line):
                timestep = float(re.findall(r"[-+]?\d*\.\d+|\d+", line)[0])
            if re.match(r"^Number of Total Simulations", line):
                nsteps = int(re.findall(r"\d+", line)[0])
            if re.match(r"Particle Weight", line):
                # extract number in exponential notation
                part_weight = float(re.findall(r"[-+]?\d*\.\d+[eE][-+]?\d+", line)[0])
            if re.match(r"^Number of Radial Cells", line):
                num_rad_cells = int(re.findall(r"\d+", line)[0])
    return timestep, nsteps, part_weight, num_rad_cells


def extract_from_info_updated(res_path):
    info_dict = {}
    # extract timestep from simulation parameters file using regex
    with open(f"{res_path}/Info/Simulation_Parameters.ascii", "r") as f:
        lines = f.readlines()
        for line in lines:
            # remove spaces before and after the string
            line = line.strip()
            if re.match(r"^Time Step", line):
                info_dict["timestep"] = float(re.findall(r"[-+]?\d*\.\d+|\d+", line)[0])
            if re.match(r"^Number of Total Simulations", line):
                info_dict["nsteps"] = int(re.findall(r"\d+", line)[0])
            if re.match(r"Particle Weight", line):
                # extract number in exponential notation
                info_dict["part_weight"] = float(re.findall(r"[-+]?\d*\.\d+[eE][-+]?\d+", line)[0])
            if re.match(r"Number of Radial Cells", line):
                info_dict["num_radial_cells"] = int(re.findall(r"\d+", line)[0])
            if re.match(r"Number of Azimuth Cells", line):
                info_dict["num_azi_cells"] = int(re.findall(r"\d+", line)[0])
            if re.match(r"Start Step of Wave Injection", line):
                info_dict["step0_inject"] = int(re.findall(r"\d+", line)[0])
            if re.match(r"End Step of Wave Injection", line):
                info_dict["stepf_inject"] = int(re.findall(r"\d+", line)[0])
            if re.match(r"Wave Injection Frequency", line):
                # extract number in exponential notation
                info_dict["OMEGA"] = float(re.findall(r"[-+]?\d*\.\d+[eE][-+]?\d+", line)[0])

    num_periods = (
        (info_dict["stepf_inject"] - info_dict["step0_inject"] - 1)
        * info_dict["OMEGA"]
        * info_dict["timestep"]
        / (2 * np.pi)
    )
    info_dict["num_periods"] = num_periods

    return info_dict


macro_headers = header = [
    "Time",
    "Avg Time Interval",
    "Radius",
    "Zenith",
    "Azimuth",
    "Cell Number",
    "Number of Particles",
    "Number Density",
    "Radial Velocity",
    "Zenithal Velocity",
    "Azimuthal Velocity",
    "Thermal Velocity",
    "Radial Temperature",
    "Zenithal Temperature",
    "Azimuthal Temperature",
    "Kinetic Temperature",
    "Translational Temperature",
    "Internal Temperature",
    "Overpopulation Temperature",
    "Theoretical Collision Frequency",
    "Mean Free Path",
    "Scale Height",
    "Knudsen Number",
    "Thermal Conductivity Up",
    "Thermal Conductivity Down",
]

macro_properties = macro_headers[6:]

# create dictionary map of macro header names to their index
macro_header_map = {}
for i in range(len(macro_headers)):
    macro_header_map[macro_headers[i]] = i

# create dictionary map of macro property names to their index
macro_property_map = {}
for i in range(len(macro_properties)):
    macro_property_map[macro_properties[i]] = i


def open_macro(path):
    macro_dataframe = pd.read_csv(path, sep=r"\s+", header=None).drop(columns=[19])
    macro_dataframe.columns = macro_headers
    return macro_dataframe


def open_surface(path):
    surf_dataframe = pd.read_csv(path, sep=r"\s+", header=None)
    surf_dataframe.columns = [
        "Time",
        "Average Time Interval",
        "Radius",
        "Zenith",
        "Azimuth",
        "Cell Number",
        "Area",
        "Number of Particles Injected",
        "Number of Particles Returned",
        "Number of Particles Reemitted",
        "Number of Particles on Surface",
        "Injection Rate",
        "Return Rate",
        "Reemission Rate",
    ]
    return surf_dataframe


def open_surface(path) -> pd.DataFrame:
    surf_dataframe = pd.read_csv(path, sep=r"\s+", header=None)
    surf_dataframe.columns = [
        "Time",
        "Avg TimeInterval",
        "Rad",
        "Zen",
        "Azi",
        "Cell Num",
        "Lower Area",
        "Num Part Inject",
        "Num Part Return",
        "Num Part Reemit",
        "Num Part Surf",
        "Inject Rate",
        "Return Rate",
        "Reemit Rate",
        "Return Time",
        "Inject Energy",
        "Return Energy",
    ]
    return surf_dataframe


def extract_macro_data(res_path, n_properties, num_rad_cells, window_size):
    macro_files = glob(f"{res_path}/Macro/Output*_Proc*_Macroscopic.ascii")
    macro_files.sort(key=lambda x: [int(d) for d in re.split(r"(\d+)", x) if d.isdigit()])

    # extract output number from the last file
    number_of_outputs = int(re.split(r"(\d+)", macro_files[-1])[1])

    macro_data = np.zeros((n_properties, number_of_outputs, num_rad_cells))
    timestamps = np.zeros(number_of_outputs)

    for k, i in enumerate(range(0, len(macro_files), window_size)):
        macro_dfs = [open_macro(macro_files[i]) for i in range(i, i + window_size)]
        df = pd.concat(macro_dfs, axis=0, ignore_index=True).sort_values(by="Cell Number")

        df_reshaped = df.values[:, 6:].T
        macro_data[:, k, :] = df_reshaped
        timestamps[k] = df["Time"][0]

    return macro_data, timestamps, number_of_outputs


macro_props = ["Kinetic Temperature", "Number Density", "Radial Velocity", "Azimuthal Velocity"]


def extract_macro_data(res_path, num_radial_cells, num_azi_cells):
    """
    Extract macroscopic data from the macroscopic output files.
    :param res_path: path to the simulation results
    :param number_of_outputs: number of outputs
    :param num_processes: number of processes used in the simulation
    :param num_radial_cells: number of radial cells
    :param num_azi_cells: number of zenithal cells
    :return: macroscopic data, timestamps, number of particles, number of particles per cell
    """
    macro_files = glob(f"{res_path}/Macro/Output*_Proc*_Macroscopic.ascii")
    macro_files.sort(key=lambda x: [int(d) for d in re.split(r"(\d+)", x) if d.isdigit()])

    number_of_outputs = int(re.split(r"(\d+)", macro_files[-1])[-4])
    num_processes = int(re.split(r"(\d+)", macro_files[-1])[-2]) + 1

    time_stamps = np.zeros(number_of_outputs)
    num_particles = np.zeros((number_of_outputs, num_radial_cells))
    num_particle_data = np.zeros((number_of_outputs, num_radial_cells, num_azi_cells))

    macro_grids_data = {prop: np.zeros((number_of_outputs, num_radial_cells, num_azi_cells)) for prop in macro_props}

    for k, i in enumerate(range(0, len(macro_files), num_processes)):
        macro_dfs = [open_macro(macro_files[i]) for i in range(i, i + num_processes)]
        df = pd.concat(macro_dfs, axis=0, ignore_index=True)
        df_sort_rad = df.sort_values(by="Radius")
        df_sort_cell = df.sort_values(by="Cell Number")

        grouped_df = df_sort_rad.groupby("Radius")
        time_stamps[k] = macro_dfs[0]["Time"].values[0]

        num_particles[k, :] = grouped_df.sum()["Number of Particles"].values
        num_particle_data[k, :, :] = df_sort_cell["Number of Particles"].values.T.reshape(
            (num_radial_cells, num_azi_cells)
        )

        data = df_sort_cell[macro_props].values.T.reshape(len(macro_props), num_radial_cells, num_azi_cells)

        for j, prop in enumerate(macro_props):
            macro_grids_data[prop][k, :, :] = data[j, :, :]

    return macro_grids_data, time_stamps, num_particles, num_particle_data


# def extract_surf_data():
#     surf_rates = np.zeros((time_stamps.size, 2))
#     surf_rates_azi = np.zeros((time_stamps.size, 2))
#     surf_rates_surf = np.zeros((time_stamps.size, info_dict["num_azi_cells"]))

#     for k, i in enumerate(range(0, len(surf_files), 12)):
#         surf_dfs = [open_surface(surf_files[i]) for i in range(i, i + 12)]
#         df = pd.concat(surf_dfs, axis=0, ignore_index=True)
#         surf_rates[k, 0] = df["Num Part Inject"].sum()
#         surf_rates[k, 1] = df["Inject Rate"].sum()

#         # sort df by Azi and sum only first 2 rows
#         df = df.sort_values(by=["Azi"])
#         surf_rates_azi[k, 0] = df["Num Part Inject"].iloc[0:2].sum()
#         surf_rates_azi[k, 1] = df["Inject Rate"].iloc[0:2].sum()

#         surf_rates_surf[k, :] = df["Num Part Inject"].values


def process_temperature_deviation_peaks(
    temperature_deviation_azi, is_oscillating_extended, mid_rad_km, cell_150km, top_radius_idx, num_periods, return_indices=False, last_cycle_offset=0,
    **kwargs
):
    """Process temperature deviation peaks, handling cancelled peak detection with masked arrays"""
    temp_deviation_peaks = np.ma.zeros((top_radius_idx - cell_150km + 1, int(num_periods)))
    temp_deviation_last_cycle = np.ma.zeros(top_radius_idx - cell_150km + 1)
    all_peak_indices = []

    for i in range(0, top_radius_idx - cell_150km + 1):
        temperature_deviation_slice = temperature_deviation_azi[is_oscillating_extended, cell_150km + i]
        peaks, peak_indices = process_amplitude(
            -temperature_deviation_slice,
            1,
            num_periods=num_periods,
            altitude=mid_rad_km[cell_150km + i],
            return_peaks=True,
            **kwargs,
        )

        all_peak_indices.append(peak_indices)

        if np.all(np.isnan(peaks)) or len(peak_indices) == 0:
            # If peaks were cancelled or no peaks found, mask this altitude and all higher altitudes
            temp_deviation_peaks[i:] = np.ma.masked
            temp_deviation_last_cycle[i:] = np.ma.masked
            print(f"Temperature peak detection cancelled at altitude {mid_rad_km[cell_150km + i]:.1f} km. "
                  f"Masking this and higher altitudes.")
            # Break out of the loop immediately
            break

        temp_deviation_peaks[i] = -peaks

        # Only compute last cycle if we have enough peaks
        if len(peak_indices) >= 2:
            temperature_deviations_last_cycle = temperature_deviation_slice[peak_indices[-2-last_cycle_offset]:peak_indices[-1-last_cycle_offset]]
            temp_deviation_last_cycle[i] = temperature_deviations_last_cycle.mean()
        else:
            temp_deviation_last_cycle[i] = np.ma.masked

    if return_indices:
        return temp_deviation_peaks, temp_deviation_last_cycle, all_peak_indices

    return temp_deviation_peaks, temp_deviation_last_cycle


def process_growth_num_amp(
    num_density_amplitude_azi, is_oscillating_extended, mid_rad_km, cell_150km, top_radius_idx, num_periods, use_dynamic=False, **kwargs
):
    """Process growth in density amplitude, handling cancelled peak detection with masked arrays

    Args:
        use_dynamic: Whether to use dynamic parameter adjustment based on previous peaks
    """
    # Convert num_periods to integer if it's a numpy array or float
    num_periods = int(num_periods)

    num_den_amp_150km = num_density_amplitude_azi[is_oscillating_extended, cell_150km]
    baseline_peaks_amps, baseline_peak_indices = process_amplitude(
        num_den_amp_150km, 1, altitude=mid_rad_km[cell_150km],
        num_periods=num_periods, return_peaks=True, **kwargs
    )

    # Check if baseline peaks were cancelled or none found
    if np.all(np.isnan(baseline_peaks_amps)) or len(baseline_peak_indices) == 0:
        print("Peak detection cancelled at baseline altitude (150 km). Cannot proceed with growth analysis.")
        return (
            np.ma.masked_all((top_radius_idx - cell_150km + 1, num_periods)),
            np.ma.masked_array(np.full(num_periods, np.nan), mask=True)
        )

    growth_array_size = top_radius_idx - cell_150km + 1
    growth_num_amp_peaks = np.ma.zeros((growth_array_size, int(num_periods)))
    growth_num_amp_peaks[0] = 1.0  # Baseline altitude is always 1.0

    # Store previous peaks for dynamic adjustment
    previous_peaks = baseline_peak_indices

    for i in range(1, growth_array_size):
        current_altitude = mid_rad_km[cell_150km + i]
        num_density_amp_slice = num_density_amplitude_azi[is_oscillating_extended, cell_150km + i]

        peaks, peak_indices = process_amplitude(
            num_density_amp_slice,
            baseline_peaks_amps,
            altitude=current_altitude,
            previous_peaks=previous_peaks if use_dynamic else None,
            use_dynamic=use_dynamic,
            num_periods=num_periods,
            return_peaks=True,
            **kwargs
        )

        if np.all(np.isnan(peaks)) or len(peak_indices) == 0:
            # If peaks were cancelled or none found, mask this altitude and all higher altitudes
            growth_num_amp_peaks[i:] = np.ma.masked
            print(f"Peak detection cancelled at altitude {current_altitude:.1f} km. "
                  f"Masking this and higher altitudes.")
            # Break out of the loop immediately
            break

        growth_num_amp_peaks[i] = peaks

        # Update previous peaks only if they were successfully found
        if len(peak_indices) > 0:
            previous_peaks = peak_indices

    return growth_num_amp_peaks, baseline_peaks_amps


def read_simulation_parameters(file_path):
    parameters = {}
    current_section = None
    num_pattern = re.compile(r"[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?")  # compile regex pattern

    with open(file_path, "r") as file:
        for line in file:  # iterate over file object directly
            line = line.strip()
            if line.endswith("Information") or line == "Simulation Parameters":
                current_section = line
                if current_section not in parameters:
                    parameters[current_section] = []
                parameters[current_section].append({})
            elif line and ":" in line and current_section:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                # Try to extract a numerical value
                if key not in ["Name", "Species 1", "Species 2"]:
                    match = num_pattern.search(value)  # use compiled regex pattern
                    if match:
                        num_value = float(match.group())
                        if (
                            num_value.is_integer() and num_value < 1e15
                        ):  # check if num_value can be converted to int without exception
                            num_value = int(num_value)
                        value = num_value
                if key == "Time Step":
                    if "Simulation Parameters" not in parameters:
                        parameters["Simulation Parameters"] = [{}]
                    parameters["Simulation Parameters"][-1][key] = value
                elif key in ["Name", "Collision Type"] and parameters[current_section][-1]:
                    parameters[current_section].append({key: value})
                else:
                    parameters[current_section][-1][key] = value
    return parameters


def identify_peaks(
    amplitude_data,
    num_periods,
    altitude=None,
    previous_peaks=None,
    use_dynamic=False,
    peak_params=None,
):
    """
    Identify and filter peaks in a 1D amplitude series.

    - Applies optional dynamic parameter adjustment using previous_peaks.
    - Calls scipy.signal.find_peaks with provided/derived parameters.
    - When enough peaks are found, returns the most prominent num_periods peaks.

    Args:
        amplitude_data: 1D array of amplitudes over time.
        num_periods: Number of peaks to select.
        altitude: Optional, only for debug-print context.
        previous_peaks: Optional array of previous altitude peak indices.
        use_dynamic: Whether to adjust detection parameters based on previous_peaks.
        peak_params: Dict for find_peaks parameters; keys can include
                     'prominence', 'distance', 'width', 'height'.

    Returns:
        peaks: 1D array of selected peak indices (filtered to num_periods when available).
        props: Dict of peak properties corresponding to returned peaks.
    """
    # Default peak parameters
    if peak_params is None:
        peak_params = {
            "prominence": 0.01,
            "distance": 12,
            "width": None,
            "height": None,
        }
    else:
        # Ensure all required keys exist (fall back to defaults)
        peak_params = {
            "prominence": peak_params.get("prominence", 0.01),
            "distance": peak_params.get("distance", 12),
            "width": peak_params.get("width", None),
            "height": peak_params.get("height", None),
        }

    # Optional dynamic parameter tuning
    if previous_peaks is not None and use_dynamic and not np.any(np.isnan(previous_peaks)):
        peak_spacing = np.diff(previous_peaks)
        if peak_spacing.size > 0:
            peak_params["distance"] = int(np.mean(peak_spacing) * 0.8)  # 80% of average spacing
        prev_peak_heights = amplitude_data[previous_peaks]
        if prev_peak_heights.size > 0:
            peak_params["prominence"] = np.mean(np.abs(prev_peak_heights)) * 0.3

        # Debug print mirrors previous behavior
        # if altitude is not None:
            # print(f"\nDynamically adjusted parameters at altitude {altitude:.1f} km:")
            # print(f"Distance: {peak_params['distance']}")
            # print(f"Prominence: {peak_params['prominence']:.2e}")

    # Find peaks
    peaks, props = find_peaks(amplitude_data, **peak_params)

    # If enough peaks, select top 'num_periods' by prominence
    if len(peaks) >= int(num_periods):
        order = np.argsort(props["prominences"])[::-1]
        keep = order[: int(num_periods)]
        selected_peaks = np.sort(peaks[keep])
        # Filter props to only selected peaks
        selected_props = {k: v[keep] for k, v in props.items()}
        return selected_peaks, selected_props

    # Otherwise, return raw (insufficient) peaks/props
    return peaks, props


def process_amplitude(amplitude_data, baseline_peak_amps, altitude=None, previous_peaks=None, **kwargs):
    """Process amplitudes in time series data with optional dynamic parameter adjustment.

    Args:
        amplitude_data: Array of amplitude values
        baseline_peak_amps: Reference amplitudes for normalization
        altitude: Current altitude for display
        previous_peaks: Information about peaks from previous altitude for dynamic adjustment
        **kwargs: Additional parameters for peak detection
    """
    # Get required parameters with defaults
    num_periods = int(kwargs.pop("num_periods", 5))
    return_peaks = kwargs.pop("return_peaks", False)
    use_dynamic = kwargs.pop("use_dynamic", False)
    interactive = kwargs.pop("interactive", True)  # False: no manual correction window, failed detections return NaN

    # Extract peak finding parameters
    peak_params = {
        'prominence': kwargs.pop("prominence", 0.01),
        'distance': kwargs.pop("distance", 12),
        'width': kwargs.pop("width", None),
        'height': kwargs.pop("height", None)
    }

    # Delegate to the reusable identifier (no change to external behavior)
    peaks, props = identify_peaks(
        amplitude_data=amplitude_data,
        num_periods=num_periods,
        altitude=altitude,
        previous_peaks=previous_peaks,
        use_dynamic=use_dynamic,
        peak_params=peak_params,
    )

    if len(peaks) >= num_periods:
        peak_amps = amplitude_data[peaks]
        peak_amps = peak_amps / baseline_peak_amps
        if return_peaks:
            return peak_amps, peaks
        return peak_amps

    if not interactive:
        if return_peaks:
            return np.full(num_periods, np.nan), np.array([])
        return np.full(num_periods, np.nan)

    # Make sure any existing plots are cleared
    plt.close('all')

    # Interactive plotting for manual peak selection
    fig, ax = plt.subplots()
    line, = ax.plot(amplitude_data)
    scatter = ax.scatter(peaks, amplitude_data[peaks], color="r")

    if np.iterable(baseline_peak_amps):
        ax.axhline(baseline_peak_amps[-1], color="k", linestyle="--")

    if altitude is not None:
        ax.text(0.01, 0.99, f"Altitude: {altitude:.2f} km", transform=ax.transAxes, va="top", fontsize=12)

    # Show previous peaks if available
    has_legend_elements = False  # Track if we have any labeled elements
    if previous_peaks is not None and not np.any(np.isnan(previous_peaks)):
        ax.axvspan(previous_peaks[0], previous_peaks[-1], color='y', alpha=0.1,
                  label='Previous peak range')
        ax.plot(previous_peaks, amplitude_data[previous_peaks], 'y*',
                label='Previous altitude peaks')
        has_legend_elements = True

    cancel_box = ax.text(
        0.99, 0.01, "Cancel peak detection",
        transform=ax.transAxes, va="bottom", ha="right",
        bbox=dict(boxstyle="round", facecolor="red", alpha=0.3),
        picker=True,
        fontsize=8,
    )

    ax.text(
        0.99, 0.99,
        "Left-click to add, right-click to remove\nClick 'Cancel' for noisy data",
        transform=ax.transAxes, va="top", ha="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        fontsize=8,
    )

    cancelled = False

    def on_pick(event):
        nonlocal cancelled
        if event.artist == cancel_box:
            cancelled = True
            # Close the current figure and clear all plots
            plt.close('all')

    def on_click(event):
        nonlocal peaks
        if event.button is MouseButton.LEFT:
            x, y = event.xdata, event.ydata
            new_peak = np.argmin(np.abs(line.get_xdata() - x))
            peaks = np.append(peaks, new_peak)
            peaks = np.sort(peaks)
            scatter.set_offsets(np.c_[line.get_xdata()[peaks], line.get_ydata()[peaks]])
        elif event.button is MouseButton.RIGHT:
            x, y = event.xdata, event.ydata
            dist = np.hypot(x - line.get_xdata()[peaks], y - line.get_ydata()[peaks])
            closest_peak = np.argmin(dist)
            if dist[closest_peak] < 5:  # Tolerance for click proximity
                peaks = np.delete(peaks, closest_peak)
                scatter.set_offsets(np.c_[line.get_xdata()[peaks], line.get_ydata()[peaks]])

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect('pick_event', on_pick)
    if has_legend_elements:
        plt.legend()

    try:
        plt.show()
    finally:
        # Ensure all plots are closed even if an exception occurs
        plt.close('all')

    if cancelled:
        # Return immediately when cancelled
        if return_peaks:
            return np.full(num_periods, np.nan), np.array([])
        return np.full(num_periods, np.nan)

    # Process peaks after manual selection
    if len(peaks) == num_periods:
        peak_amps = amplitude_data[peaks]
        peak_amps = peak_amps / baseline_peak_amps
        if return_peaks:
            return peak_amps, peaks
        return peak_amps
    else:
        if return_peaks:
            return np.full(num_periods, np.nan), np.array([])
        return np.full(num_periods, np.nan)


def plot_density_amplitude(
    num_density_amplitude_azi,
    is_oscillating_extended,
    rad_cells_df_r1,
    time_stamps,
    altitude,
    color,
    label,
    alpha,
    **kwargs,
) -> None:
    prominence = kwargs.pop("prominence", 0.01)
    filter_window = kwargs.pop("filter_window", 9)
    width = kwargs.pop("width", 3)

    cell = np.argmin(np.abs(rad_cells_df_r1 - (altitude + mars_radius)))
    convolved = savgol_filter(num_density_amplitude_azi[is_oscillating_extended, cell], filter_window, 3)
    peaks, _ = find_peaks(convolved, prominence=prominence, width=width)

    plt.scatter(time_stamps[is_oscillating_extended][peaks], convolved[peaks], color="k", alpha=0.5)
    plt.plot(time_stamps[is_oscillating_extended], convolved, color, alpha=alpha)

    # Check if the label already exists in the legend
    handles, labels = plt.gca().get_legend_handles_labels()
    if label not in labels:
        plt.plot([], [], color=color, label=label)


def plot_density_amp_examples(num_density_amplitude_azi, is_oscillating_extended, rad_cells_df_r1, time_stamps):
    plot_density_amplitude(
        num_density_amplitude_azi, is_oscillating_extended, rad_cells_df_r1, time_stamps, 150e3, "g--", "150km", 0.5
    )
    plot_density_amplitude(
        num_density_amplitude_azi, is_oscillating_extended, rad_cells_df_r1, time_stamps, 230e3, "b--", "230km", 0.99
    )
    plot_density_amplitude(
        num_density_amplitude_azi, is_oscillating_extended, rad_cells_df_r1, time_stamps, 310e3, "r--", "310km", 0.5
    )

    plt.legend(fontsize=14)
    plt.xlabel("Time [secs]")
    plt.ylabel("$n$ Amplitude")
    plt.tight_layout()
    plt.show()


def plot_heating_rate(valid_temps, valid_alts, full_temps, full_alts, slope, slope_H, stats_data, title=None, save_path=None):
    """
    Plot heating rate data with best fit line, confidence bands, and slope uncertainty.

    Args:
        valid_temps: Temperature values used for fitting
        valid_alts: Altitude values used for fitting
        full_temps: All temperature values including masked/invalid points
        full_alts: All altitude values including masked/invalid points
        slope: Computed slope in K/km
        slope_H: Computed slope in K/H
        stats_data: Dictionary containing statistical data:
            - r_value: R-value from linear regression
            - p_value: p-value from linear regression
            - std_err: Standard error of the slope
            - intercept: Y-intercept of the fit line
        title: Optional title for the plot
        save_path: Optional path to save the plot
    """
    from scipy import stats
    import os
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 6))
    H = slope_H / slope

    # Generate points for confidence bands
    x_pred = np.linspace(valid_alts.min(), valid_alts.max(), 100)
    y_pred = slope * x_pred + stats_data['intercept']

    # Number of observations and statistics
    n = len(valid_alts)
    x_mean = np.mean(valid_alts)
    x_dev_sq = np.sum((valid_alts - x_mean)**2)

    # Compute residual standard error
    y_pred_data = slope * valid_alts + stats_data['intercept']
    residuals = valid_temps - y_pred_data
    residual_std = np.sqrt(np.sum(residuals**2) / (n - 2))

    # Compute standard error of regression line
    x_new_dev_sq = (x_pred - x_mean)**2
    SE = residual_std * np.sqrt(1/n + x_new_dev_sq/x_dev_sq)

    # Compute confidence intervals
    alpha = 0.05  # 95% confidence level
    df = n - 2
    t_crit = stats.t.ppf(1 - alpha/2, df)
    slope_ci = (slope - t_crit * stats_data['std_err'],
                slope + t_crit * stats_data['std_err'])
    slope_H_ci = (slope_ci[0] * H, slope_ci[1] * H)

    # Compute pointwise confidence bands (95%)
    ci_pointwise = t_crit * SE

    # Compute simultaneous confidence bands (Working-Hotelling)
    f_value = stats.f.ppf(1 - alpha, 2, n - 2)
    ci_simultaneous = np.sqrt(2 * f_value) * SE

    # Plot all points, showing masked/invalid points differently
    # ax.plot(full_temps, full_alts, 'o', alpha=0.5)
    ax.scatter(full_temps, full_alts, color='C0', alpha=0.8)

    # Plot valid points and best fit line with both confidence bands
    # ax.plot(valid_temps, valid_alts, 'go', label='Valid Points', alpha=0.7)
    ax.plot(y_pred, x_pred, 'r-', label='Best Fit Line')

    # Plot confidence bands
    # ax.fill_betweenx(x_pred, y_pred - ci_pointwise, y_pred + ci_pointwise,
    #                     color='red', alpha=0.1, label='95% Pointwise CI')
    ax.fill_betweenx(x_pred, y_pred - ci_simultaneous, y_pred + ci_simultaneous,
                        color='blue', alpha=0.1, label='Confidence Band')

    # Use math text for uncertainty in the slopes
    stats_text = (
        f"$s = {slope:.2f} \\pm {t_crit * stats_data['std_err']:.2f}\\,\\mathrm{{K/km}}$" "\n"
        f"$\\;\\;\\;\\;\\;\\; [{slope_ci[0]:.2f}, {slope_ci[1]:.2f}]$" "\n\n"
        f"$\\bf{{s_H = {slope_H:.2f} \\pm {t_crit * stats_data['std_err'] * H:.2f}\\,\\mathrm{{K/H_0}}}}$" "\n"
        f"$\\bf{{[ {slope_H_ci[0]:.2f}, {slope_H_ci[1]:.2f} ]}}$" "\n\n"
        f"$R^2 = {stats_data['r_value']**2:.3f}$" "\n"
        f"$p = {stats_data['p_value']:.3e}$" "\n"
        f"$\\sigma = {stats_data['std_err']:.3f}$"
    )

    ax.text(0.98, 0.02, stats_text,
            ha='right', va='bottom', transform=ax.transAxes,
            bbox=dict(edgecolor='black', facecolor='white', alpha=0.8), fontsize=12)

    ax.set_xlabel(r'$T(r) - T_0$ (K)')
    ax.set_ylabel('Altitude (km)')
    # ax.axvline(0, color='k', linestyle='--', alpha=0.3)
    # ax.margins(y=0)

    if title:
        ax.set_title(title)

    # ax.legend(loc='upper left', fontsize=16)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.tight_layout()
        plt.show()

    return fig, ax

def compute_heating_rate_slope(
    temp_deviation_last_cycle, mid_rad_km, cell_150km, top_radius_idx, H, visualize=True, save_path=None, export_data_path=None
) -> Tuple[float, float]:
    """
    Compute heating rate slope with both pointwise and simultaneous confidence bands.

    Args:
        temp_deviation_last_cycle: Temperature deviation data
        mid_rad_km: Altitude array in km
        cell_150km: Starting cell index
        top_radius_idx: Ending cell index
        H: Scale height
        visualize: Whether to create visualization
        save_path: Path to save the plot
        export_data_path: Optional path to export data as NPZ file for external plotting

    Returns:
        Tuple of (slope in K/km, slope in K/H)
    """
    from scipy import stats

    # Get valid (unmasked) data points
    if isinstance(temp_deviation_last_cycle, np.ma.MaskedArray):
        valid_mask = ~temp_deviation_last_cycle.mask
    else:
        valid_mask = ~np.isnan(temp_deviation_last_cycle)

    if not np.any(valid_mask):
        print("No valid temperature deviation data points found for slope calculation")
        return np.nan, np.nan

    altitudes = mid_rad_km[cell_150km:top_radius_idx + 1]
    valid_temps = temp_deviation_last_cycle[valid_mask].ravel()
    valid_alts = altitudes[valid_mask].ravel()

    # Ensure we have enough points for fitting
    if len(valid_alts) < 2:
        print("Not enough valid points for slope calculation")
        return np.nan, np.nan

    # Print debug info
    print(f"Computing slope with {len(valid_alts)} valid points")
    print(f"Altitude range: {valid_alts.min():.1f} - {valid_alts.max():.1f} km")

    # Compute linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(valid_alts, valid_temps)
    slope_H = slope * H

    # Prepare statistical data
    stats_data = {
        'r_value': r_value,
        'p_value': p_value,
        'std_err': std_err,
        'intercept': intercept
    }

    # Export data if requested
    if export_data_path is not None:
        export_heating_rate_data(
            valid_temps, valid_alts, temp_deviation_last_cycle, altitudes,
            slope, slope_H, H, stats_data, export_data_path
        )
        print(f"Heating rate data exported to: {export_data_path}")

    if visualize:
        plot_heating_rate(
            valid_temps, valid_alts,
            temp_deviation_last_cycle, altitudes,
            slope, slope_H, stats_data,
            # title='Temperature Deviation Profile',
            save_path=save_path
        )

    return slope, slope_H


def export_heating_rate_data(valid_temps, valid_alts, full_temps, full_alts, slope, slope_H, H, stats_data, export_path):
    """
    Export all necessary data for heating rate visualization to an NPZ file.

    Args:
        valid_temps: Temperature values used for fitting
        valid_alts: Altitude values used for fitting
        full_temps: All temperature values including masked/invalid points
        full_alts: All altitude values including masked/invalid points
        slope: Computed slope in K/km
        slope_H: Computed slope in K/H
        H: Scale height
        stats_data: Dictionary containing statistical data
        export_path: Path to save the NPZ file
    """
    from scipy import stats

    # Compute confidence interval data
    n = len(valid_alts)
    x_mean = np.mean(valid_alts)
    x_dev_sq = np.sum((valid_alts - x_mean)**2)

    # Compute residual standard error
    y_pred_data = slope * valid_alts + stats_data['intercept']
    residuals = valid_temps - y_pred_data
    residual_std = np.sqrt(np.sum(residuals**2) / (n - 2))

    # Generate prediction points for confidence bands
    x_pred = np.linspace(valid_alts.min(), valid_alts.max(), 100)
    y_pred = slope * x_pred + stats_data['intercept']

    # Compute standard error of regression line
    x_new_dev_sq = (x_pred - x_mean)**2
    SE = residual_std * np.sqrt(1/n + x_new_dev_sq/x_dev_sq)

    # Compute confidence intervals
    alpha = 0.05  # 95% confidence level
    df = n - 2
    t_crit = stats.t.ppf(1 - alpha/2, df)
    slope_ci = (slope - t_crit * stats_data['std_err'],
                slope + t_crit * stats_data['std_err'])
    slope_H_ci = (slope_ci[0] * H, slope_ci[1] * H)

    # Compute pointwise confidence bands (95%)
    ci_pointwise = t_crit * SE

    # Compute simultaneous confidence bands (Working-Hotelling)
    f_value = stats.f.ppf(1 - alpha, 2, n - 2)
    ci_simultaneous = np.sqrt(2 * f_value) * SE

    # Package all data for export
    export_data = {
        # Raw data points
        'valid_temps': valid_temps,
        'valid_alts': valid_alts,
        'full_temps': full_temps,
        'full_alts': full_alts,

        # Regression results
        'slope': slope,
        'slope_H': slope_H,
        'intercept': stats_data['intercept'],
        'H': H,

        # Statistical measures
        'r_value': stats_data['r_value'],
        'r_squared': stats_data['r_value']**2,
        'p_value': stats_data['p_value'],
        'std_err': stats_data['std_err'],

        # Confidence intervals for slopes
        'slope_ci_lower': slope_ci[0],
        'slope_ci_upper': slope_ci[1],
        'slope_H_ci_lower': slope_H_ci[0],
        'slope_H_ci_upper': slope_H_ci[1],
        't_critical': t_crit,

        # Prediction data for plotting
        'x_pred': x_pred,
        'y_pred': y_pred,
        'ci_pointwise': ci_pointwise,
        'ci_simultaneous': ci_simultaneous,

        # Additional statistics
        'n_points': n,
        'residual_std': residual_std,
        'degrees_freedom': df,
        'alpha': alpha,

        # Metadata
        'altitude_range_km': [valid_alts.min(), valid_alts.max()],
        'description': 'Heating rate analysis data for temperature deviation vs altitude'
    }

    np.savez_compressed(export_path, **export_data)


def smoothed_last_peak_growth_num(growth_num_amp_peaks, mid_rad_km, cell_150km, top_radius_idx, visualize=True) -> None:
    growth_num_amp_last_peak = growth_num_amp_peaks[:, -1]

    # growth_num_amp_last_peak_smooth = savgol_filter(growth_num_amp_last_peak, 5, 3)
    # try a butter filter
    b, a = sp.signal.butter(1, 0.25)
    growth_num_amp_last_peak_smooth = sp.signal.filtfilt(b, a, growth_num_amp_last_peak)

    if visualize:
        plt.plot(
            growth_num_amp_last_peak_smooth,
            mid_rad_km[cell_150km : top_radius_idx + 1],
            label="mode " + str(i),
            color="#a367c1",
        )

        plt.plot(growth_num_amp_last_peak, mid_rad_km[cell_150km : top_radius_idx + 1], color="k", alpha=0.25)

        plt.show()

    return growth_num_amp_last_peak_smooth


def plot_overview_of_simulation(time_stamps, num_particle_data, mid_rad_km, surf_rates, surface_flow_rate, azi_center):
    total_particles = num_particle_data.sum(axis=(1, 2))
    average_particles = num_particle_data.mean(axis=(0, 2))
    altitude_at_10_particles = mid_rad_km[np.argmin(np.abs(average_particles - 10.0))]

    # Create the GridSpec layout
    fig = plt.figure(figsize=(12, 8))  # Adjust figure size as needed
    gs = gridspec.GridSpec(2, 2, figure=fig)

    # First subplot: Total Particles over Time
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time_stamps[:], total_particles, label="CO2", lw=5, marker="o", markersize=5)
    # ax1.set_ylim(top=915000)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Total # of Particles")
    ax1.set_title("Total Number of Particles in Domain")

    # Second subplot: Average Particles per Altitude
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(average_particles, mid_rad_km)
    ax2.set_xlabel("Avg # of Particles")
    ax2.set_ylabel("Altitude (km)")
    ax2.set_title("Average # of Particles per Altitude")
    ax2.axvline(x=10, color="red", linestyle="--")
    ax2.axhline(y=altitude_at_10_particles, color="green", linestyle="--", label="Altitude at 10 particles")

    ax2.annotate(
        f"Altitude at 10 particles: {altitude_at_10_particles:.2f} km",
        xy=(10, altitude_at_10_particles),
        xytext=(10, -10),  # Offset from the xy point by 20 points right and 20 points up
        textcoords="offset points",  # Use offset in points for xytext
        arrowprops=dict(facecolor="black", arrowstyle="->"),
        fontsize=12,
        ha="left",
        va="top",
    )

    # Third subplot: Injection Rate over Time
    ax3 = fig.add_subplot(gs[1, :])  # Span both columns in the second row
    # ax3.plot(time_stamps, surf_rates[:, :, inject_rate_idx].sum(axis=-1), label='Live Injection Rate')
    ax3.plot(time_stamps, surf_rates[:, azi_center, inject_rate_idx].mean(axis=1), label="Live Injection Rate")
    # plot surf_rates for every azi index
    # for i in range(num_azi_cells):
    #     ax3.plot(time_stamps, surf_rates[:, i, inject_rate_idx], label=f'Azi: {i}', alpha=0.5)
    ax3.plot(time_stamps, surface_flow_rate, "k--", label="Surface Flow Rate", lw=3)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Injection Rate")
    ax3.set_title("Injection Rate as a function of time")
    ax3.legend(fontsize=12)

    # Adjust overall layout for better spacing
    plt.tight_layout()
    plt.show()


def extract_pickle_data(
    results_path="/mnt/i/ArchiveSims/Results_20240709_173728", pattern="growth_peak_data_3[0-5]azi_*.pkl"
):
    pickle_files = glob(os.path.join(results_path, pattern))
    basenames = [os.path.basename(f) for f in pickle_files]
    pickle_data = {}
    for bname, pfile in zip(basenames, pickle_files):
        with open(pfile, "rb") as f:
            pickle_data[bname] = pickle.load(f)

    return pickle_data, basenames


def filter_temperature_profiles(temp_profiles, filter_type="savgol", **kwargs):
    """
    Apply a Savitzky–Golay or Gaussian filter to each temperature profile to reduce high-frequency noise.

    Args:
        temp_profiles (np.ndarray): A 1D or 2D array of temperature profiles.
        filter_type (str): Filter type: "savgol" or "gaussian".
        **kwargs: For "savgol": window_length (int, default=11), polyorder (int, default=3).
                  For "gaussian": sigma (float, default=2), mode (str, default="reflect").

    Returns:
        np.ndarray: Filtered temperature profiles.
    """
    import numpy as np
    from scipy.signal import savgol_filter
    from scipy.ndimage import gaussian_filter1d

    single_profile = False
    if temp_profiles.ndim == 1:
        temp_profiles = temp_profiles[np.newaxis, :]
        single_profile = True

    filtered_profiles = []
    if filter_type == "savgol":
        window_length = kwargs.get("window_length", 11)
        polyorder = kwargs.get("polyorder", 3)
        for profile in temp_profiles:
            filtered_profiles.append(savgol_filter(profile, window_length, polyorder))
    elif filter_type == "gaussian":
        sigma = kwargs.get("sigma", 2)
        mode = kwargs.get("mode", "reflect")
        for profile in temp_profiles:
            filtered_profiles.append(gaussian_filter1d(profile, sigma, mode=mode))
    else:
        raise ValueError("filter_type must be either 'savgol' or 'gaussian'")

    filtered_profiles = np.array(filtered_profiles)
    if single_profile:
        return filtered_profiles[0]
    return filtered_profiles


def interpolate_reference_data(altitudes, values, target_altitude, label="Reference", smoothing=0.):
    """
    Interpolate reference data to get value at specific altitude using splines.

    Parameters:
    - altitudes: altitude array
    - values: corresponding values array
    - target_altitude: target altitude for interpolation
    - label: descriptive label for the data
    - smoothing: spline smoothing parameter (0 = interpolating spline)

    Returns:
    - dict with interpolated value and metadata
    """
    # Clean and sort data to ensure strictly increasing altitudes
    # Remove duplicates and sort by altitude
    combined = list(zip(altitudes, values))
    # Sort by altitude
    combined_sorted = sorted(combined, key=lambda x: x[0])

    # Remove duplicates by keeping only unique altitudes (keep first occurrence)
    clean_altitudes = []
    clean_values = []
    prev_alt = None

    for alt, val in combined_sorted:
        if prev_alt is None or alt != prev_alt:
            clean_altitudes.append(alt)
            clean_values.append(val)
            prev_alt = alt

    clean_altitudes = np.array(clean_altitudes)
    clean_values = np.array(clean_values)

    # Create spline interpolator with cleaned data
    spline = UnivariateSpline(clean_altitudes, clean_values, s=smoothing)

    # Get interpolated value
    interpolated_value = spline(target_altitude)

    # Find nearest data points for context (using original data)
    altitude_diffs = np.abs(altitudes - target_altitude)
    nearest_idx = np.argmin(altitude_diffs)

    return {
        'interpolated_value': float(interpolated_value),
        'target_altitude': target_altitude,
        'nearest_altitude': altitudes[nearest_idx],
        'nearest_value': values[nearest_idx],
        'altitude_difference': abs(altitudes[nearest_idx] - target_altitude),
        'log_interpolated': np.log(interpolated_value),
        'label': label,
        'n_clean_points': len(clean_altitudes),
        'n_original_points': len(altitudes)
    }


def measure_exponential_slopes(x_data, y_data, label):
    """
    Measure the slope of an exponential curve by fitting in log space.

    Parameters:
    - x_data: x values (altitude in km)
    - y_data: y values (growth ratios)
    - label: descriptive label for the curve

    Returns:
    - slope: slope in log space (1/km)
    - r_squared: goodness of fit
    """
    # Remove any invalid values
    valid_mask = (y_data > 0) & np.isfinite(x_data) & np.isfinite(y_data)
    x_clean = x_data[valid_mask]
    y_clean = y_data[valid_mask]

    if len(x_clean) < 2:
        return np.nan, np.nan

    # Fit in log space: log(y) = slope * x + intercept
    log_y = np.log(y_clean)
    coeffs = np.polyfit(x_clean, log_y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # Calculate R²
    log_y_pred = slope * x_clean + intercept
    ss_res = np.sum((log_y - log_y_pred) ** 2)
    ss_tot = np.sum((log_y - np.mean(log_y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    return slope, r_squared

# Detect oscillation period using autocorrelation and FFT
def detect_wave_period(time, signal):
    """Detect dominant oscillation period using FFT and autocorrelation"""
    dt = np.mean(np.diff(time))
    n = len(signal)

    # Remove DC component and linear trend
    signal_detrended = signal - np.mean(signal)
    coeffs = np.polyfit(time, signal_detrended, 1)
    signal_detrended = signal_detrended - np.polyval(coeffs, time)

    # FFT analysis
    fft_signal = fft(signal_detrended)
    freqs = fftfreq(n, dt)
    power_spectrum = np.abs(fft_signal)**2

    # Find dominant frequency (exclude DC)
    pos_freqs = freqs[freqs > 0]
    pos_power = power_spectrum[freqs > 0]

    # Find peak frequency
    peak_idx = np.argmax(pos_power)
    dominant_freq = pos_freqs[peak_idx]
    period = 1.0 / dominant_freq

    return period, dominant_freq, pos_freqs, pos_power

def exponential_decay_model(distance, a, b, c):
    """Standard three-parameter exponential decay model."""
    distance = np.asarray(distance, dtype=float)
    return a * np.exp(-b * distance) + c


def robust_linear_phase_fit(x_values, phase_values, max_iterations=3, sigma_clip=2.5):
    """Iteratively fit phase = slope * x + intercept with sigma clipping."""
    x_values = np.asarray(x_values, dtype=float)
    phase_values = np.asarray(phase_values, dtype=float)

    mask = np.isfinite(x_values) & np.isfinite(phase_values)
    current_x = x_values[mask]
    current_y = phase_values[mask]
    cov = None

    if current_x.size < 3:
        return np.nan, np.nan, None

    for _ in range(max_iterations):
        if current_x.size < 3:
            return np.nan, np.nan, None
        try:
            params, cov = np.polyfit(current_x, current_y, 1, cov=True)
        except np.linalg.LinAlgError:
            return np.nan, np.nan, None

        slope, intercept = params
        fitted = slope * current_x + intercept
        residuals = current_y - fitted
        sigma = np.std(residuals)

        if sigma == 0 or current_x.size <= 3:
            return slope, intercept, cov

        outliers = np.abs(residuals) > sigma_clip * sigma
        if not np.any(outliers):
            return slope, intercept, cov

        keep_mask = ~outliers
        if np.sum(keep_mask) < 3:
            return np.nan, np.nan, None

        current_x = current_x[keep_mask]
        current_y = current_y[keep_mask]

    return slope, intercept, cov


def robust_exponential_decay_fit(distance, amplitude, initial_guess=None, bounds=None,
                                 sigma_clip=2.5, max_iterations=3):
    """
    Robustly fit amplitude ≈ a * exp(-b * distance) + c with iterative sigma clipping.
    Returns (popt, pcov); popt is NaN-filled on failure.
    """
    distance = np.asarray(distance, dtype=float)
    amplitude = np.asarray(amplitude, dtype=float)

    mask = np.isfinite(distance) & np.isfinite(amplitude)
    current_x = distance[mask]
    current_y = amplitude[mask]

    if current_x.size < 3:
        return np.full(3, np.nan), None

    if initial_guess is None:
        a0 = np.nanmax(current_y) if current_y.size else 1.0
        b0 = 1.0 / max(np.nanmax(current_x) - np.nanmin(current_x), 1.0)
        c0 = np.nanmin(current_y) if current_y.size else 0.0
        initial_guess = (a0, b0, c0)

    if bounds is None:
        bounds = ([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf])

    for _ in range(max_iterations):
        if current_x.size < 3:
            break
        try:
            popt, pcov = curve_fit(
                exponential_decay_model,
                current_x,
                current_y,
                p0=initial_guess,
                bounds=bounds,
                maxfev=5000,
            )
        except (RuntimeError, ValueError):
            return np.full(3, np.nan), None

        fitted = exponential_decay_model(current_x, *popt)
        residuals = current_y - fitted
        sigma = np.std(residuals)

        if sigma == 0 or current_x.size <= 3:
            return popt, pcov

        outliers = np.abs(residuals) > sigma_clip * sigma
        if not np.any(outliers):
            return popt, pcov

        keep_mask = ~outliers
        if np.sum(keep_mask) < 3:
            return np.full(3, np.nan), None

        current_x = current_x[keep_mask]
        current_y = current_y[keep_mask]

    return popt, pcov

# =====================================================================================================================
# Revision 6 (v2.0.0): methods behind the figures and tables of the revised manuscript
# =====================================================================================================================
# Every function below works on an OptimizedDSMCDataProcessor (optimized_loader.py) after load_parameters() and
# load_data(). Derived results are cached in $DSMC_OUTPUT_PATH/analysis (default: outputs/analysis) and reused.

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib.colors
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy import stats
from scipy.odr import ODR, Model, RealData
from scipy.optimize import minimize_scalar
from scipy.stats import chi2 as chi2dist

# --- Data, outputs and runs ------------------------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DSMC_DATA_PATH", REPO_DIR / "data")).expanduser()
OUTPUT_DIR = Path(os.environ.get("DSMC_OUTPUT_PATH", REPO_DIR / "outputs")).expanduser()

# Run name -> folder under DATA_DIR, and its number of azimuthal cells
RUN_FOLDERS = {"P26": "P26", "S1": "S1_128_azi", "S2": "S2_256_azi", "S3": "S3_384_azi", "S4": "S4_512_azi",
               "S5": "S5_640_azi", "S6": "S6_1024_azi"}
N_PHI = {"P26": 1, "S1": 128, "S2": 256, "S3": 384, "S4": 512, "S5": 640, "S6": 1024}
RUNS_2D = ("S1", "S2", "S3", "S4", "S5", "S6")


def run_path(name):
    """Folder of run `name` (P26, S1-S6) under DATA_DIR."""
    return DATA_DIR / RUN_FOLDERS[name]


def output_dir(kind):
    """OUTPUT_DIR/<kind> (analysis, figures or tables), created if needed."""
    path = OUTPUT_DIR / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def keep_plot_style():
    """Keep the calling script's rcParams and single-letter colour codes. optimized_loader calls sns.set_theme when
    first imported, which happens here on the first load_run() or when a cached result is unpickled."""
    codes = {c: matplotlib.colors.colorConverter.colors[c] for c in "bgrmyck"}
    with plt.rc_context():
        yield
    matplotlib.colors.colorConverter.colors.update(codes)
    matplotlib.colors.colorConverter.cache.clear()


def _loader_class():
    """OptimizedDSMCDataProcessor, imported here to avoid a circular import."""
    with keep_plot_style():
        from optimized_loader import OptimizedDSMCDataProcessor
    return OptimizedDSMCDataProcessor


def load_run(name):
    """OptimizedDSMCDataProcessor for run `name`, with parameters and fields loaded."""
    processor = _loader_class()(str(run_path(name)))
    processor.load_parameters()
    processor.load_data()
    return processor


# --- Pre-forcing background ------------------------------------------------------------------------------------------
# "mad_column0": azimuthal column 0 over the pre-forcing window with the smallest median absolute deviation
#                (OptimizedDSMCDataProcessor.get_background_profiles). Used for Figures 2, 4a, 4b, 5, 6, S4 and lambda_h.
# "azimean_preforcing": mean over the last PREFORCING_SNAPSHOTS outputs before forcing and over all azimuthal
#                columns (t = 4908-5012 s in every S run). Used for growth, lock-in attenuation and transport.
BACKGROUND_METHODS = ("mad_column0", "azimean_preforcing")
PREFORCING_SNAPSHOTS = 17
PADDING = 700  # seconds after the end of forcing kept in the growth and heating analyses


def forcing_start_index(params):
    """First output with time >= the forcing start."""
    return int(np.searchsorted(params.time, params.start_step_wave * params.timestep, side="left"))


def background_profiles(processor, method="mad_column0"):
    """{"density", "temperature", "window"} of the pre-forcing background (see BACKGROUND_METHODS)."""
    if method == "mad_column0":
        bg = processor.get_background_profiles()
        return {"density": bg["density"], "temperature": bg["temperature"], "window": dict(processor.bg_window)}
    if method != "azimean_preforcing":
        raise ValueError(f"Unknown background method {method!r}; choose from {BACKGROUND_METHODS}")
    params, density, temperature = processor.params, processor.density_data, processor.temperature_data
    end = forcing_start_index(params)
    start = end - PREFORCING_SNAPSHOTS
    print(f"Background: outputs {start}-{end - 1} (t = {params.time[start]:.1f}-{params.time[end - 1]:.1f} s), "
          f"mean over time and {density.shape[2]} azimuth columns")
    return {"density": density[start:end].mean(axis=(0, 2)), "temperature": temperature[start:end].mean(axis=(0, 2)),
            "window": {"start": start, "end": end - 1}}


def forcing_time_mask(params, padding):
    """True for output times from the forcing start to the forcing end + padding [s]."""
    t = params.time
    return (params.start_step_wave * params.timestep <= t) & (t <= params.final_step_wave * params.timestep + padding)


def altitude_index(radial_cells, altitude_km, rule="first_above"):
    """Cell for altitude_km: the first cell above it ("first_above") or the nearest cell ("nearest")."""
    if rule == "first_above":
        return int(np.where(radial_cells > altitude_km)[0][0])
    if rule == "nearest":
        return int(np.abs(radial_cells - altitude_km).argmin())
    raise ValueError(f"Unknown altitude cell rule {rule!r}")


# --- Density-amplitude growth (Figure 3a, Figure 7, Table 2, Table 4, SI Figure S2) ----------------------------------
GROWTH_PEAK_KWARGS = {"prominence": 1e-1, "distance": 12}
# Growth recipe of the revised manuscript: azimuthal-mean background, base/top at the cells nearest 150 / 320 km
GROWTH_RECIPE = {"background": "azimean_preforcing", "altitude_cells": "nearest"}


def compute_density_growth(processor, alt_range=(150, 320), background="mad_column0", altitude_cells="first_above",
                           use_dynamic_peak_detection=True):
    """Per forced column: peak relative density perturbation of each forcing cycle at each altitude, normalised by
    the peaks at the base cell (process_growth_num_amp). Returns {"growth_results": {column: {...} or None}, ...}."""
    params = processor.params
    columns = np.asarray(processor.compute_osc_cols())
    bg = background_profiles(processor, background)["density"]
    perturbation = (processor.density_data - bg[None, :, None]) / bg[None, :, None]
    time_mask = forcing_time_mask(params, PADDING)
    cell_min_idx = altitude_index(params.radial_cells, alt_range[0], altitude_cells)
    cell_max_idx = altitude_index(params.radial_cells, alt_range[1], altitude_cells)
    growth_results = {}
    for azi in columns:
        try:
            growth_peaks, baseline_peaks = process_growth_num_amp(
                perturbation[..., azi], time_mask, params.radial_cells, cell_min_idx, cell_max_idx,
                params.num_periods, use_dynamic=use_dynamic_peak_detection, interactive=False, **GROWTH_PEAK_KWARGS)
            growth_results[int(azi)] = {"growth_peaks": growth_peaks, "baseline_peaks": baseline_peaks,
                                        "radial_distances": params.radial_cells, "cell_min_idx": cell_min_idx,
                                        "cell_max_idx": cell_max_idx}
        except Exception as e:
            print(f"Warning: peak processing failed for azimuth column {azi}: {e}")
            growth_results[int(azi)] = None
    return {"growth_results": growth_results, "azimuthal_indices": columns, "alt_range": alt_range,
            "params": params, "background": background, "altitude_cells": altitude_cells}


def cached_growth(name, background="mad_column0", altitude_cells="first_above", recompute=False):
    """compute_density_growth for run `name`, cached in OUTPUT_DIR/analysis."""
    suffix = ("" if background == "mad_column0" else f"_{background}") + \
             ("" if altitude_cells == "first_above" else f"_{altitude_cells}")
    path = output_dir("analysis") / f"density_growth_{name}{suffix}.pkl"
    if path.exists() and not recompute:
        with open(path, "rb") as f, keep_plot_style():  # unpickling imports optimized_loader
            return pickle.load(f)
    growth_data = compute_density_growth(load_run(name), background=background, altitude_cells=altitude_cells)
    growth_data["alias"] = name
    with open(path, "wb") as f:
        pickle.dump(growth_data, f)
    print(f"Saved {path}")
    return growth_data


def growth_curve(growth_data, azimuthal_idx, n_last_peaks=5):
    """(altitudes [km], median growth over the last n_last_peaks cycles) for one column."""
    results = growth_data["growth_results"].get(int(azimuthal_idx))
    if results is None:
        raise ValueError(f"No growth data for azimuthal index {azimuthal_idx}")
    growth_peaks = results["growth_peaks"]
    altitudes = results["radial_distances"][results["cell_min_idx"]: results["cell_max_idx"] + 1]
    last_peaks = growth_peaks if growth_peaks.shape[1] < n_last_peaks else growth_peaks[:, -n_last_peaks:]
    return altitudes, np.median(last_peaks, axis=1)


def centre_and_edge_columns(columns):
    """The two central forced columns and the outermost forced column at each edge (Table 2, Figure 3)."""
    columns = list(columns)
    mid = len(columns) // 2
    return {"center": [int(columns[mid - 1]), int(columns[mid])], "edge": [int(columns[0]), int(columns[-1])]}


def centre_and_edge_growth(growth_data, n_last_peaks=2):
    """Growth profiles averaged over the two central and over the two edge forced columns (Figure 3a, Table 2)."""
    pairs = centre_and_edge_columns(growth_data["azimuthal_indices"])
    out = {"columns": pairs, "n_last_peaks": n_last_peaks}
    for name, cols in pairs.items():
        curves = []
        for col in cols:
            altitudes, curve = growth_curve(growth_data, col, n_last_peaks=n_last_peaks)
            curves.append(np.ma.filled(np.ma.asarray(curve, dtype=float), np.nan))
        out["altitudes"] = np.asarray(altitudes, dtype=float)
        out[name] = np.mean(curves, axis=0)
    return out


def exponential_growth_slope(altitudes, growth, target_alt_km=230.0):
    """Log-space exponential slope (1/km), R^2, and the growth factor c = ln G(target_alt_km) from a spline."""
    x = np.asarray(altitudes, dtype=float)
    y = np.ma.filled(np.ma.asarray(growth, dtype=float), np.nan)
    valid = (y > 0) & np.isfinite(x) & np.isfinite(y)
    x_clean, y_clean = x[valid], y[valid]
    if len(x_clean) < 2:
        return {"slope_km": np.nan, "r2": np.nan, "g_at_target": np.nan, "c_at_target": np.nan}
    log_y = np.log(y_clean)
    slope, intercept = np.polyfit(x_clean, log_y, 1)
    ss_res = np.sum((log_y - (slope * x_clean + intercept)) ** 2)
    ss_tot = np.sum((log_y - np.mean(log_y)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    order = np.argsort(x_clean)
    xs, ys = x_clean[order], y_clean[order]
    _, uniq_idx = np.unique(xs, return_index=True)
    g_target = float(UnivariateSpline(xs[uniq_idx], ys[uniq_idx], s=0.0)(target_alt_km))
    return {"slope_km": float(slope), "r2": r2, "g_at_target": g_target,
            "c_at_target": float(np.log(g_target)) if g_target > 0 else np.nan}


# --- Heating: cycle-averaged temperature perturbation and its gradient (Figure 3b, Table 2) --------------------------
# Deviation from a constant T0 = 270 K; per altitude, mean dT between the last two troughs (cells first above
# 150 to first above 320 km); least-squares slope in K/H0 with a Student-t interval.
T0_K = 270.0
H0_KM = 8.314 / 16.0 * 1e3 * T0_K / 3.51 / 1e3  # isothermal scale height of atomic O at 270 K, g = 3.51 m/s^2
T23_SLOPE_K_H = 9.4  # 1D Cartesian (T23) heating gradient [K/H0]


def compute_temperature_last_cycle(processor, alt_range=(150, 320), altitude_cells="first_above", t0=T0_K):
    """Last-cycle mean dT profile of every forced column."""
    params = processor.params
    columns = np.asarray(processor.compute_osc_cols())
    deviation = processor.temperature_data - t0
    time_mask = forcing_time_mask(params, PADDING)
    c0 = altitude_index(params.radial_cells, alt_range[0], altitude_cells)
    c1 = altitude_index(params.radial_cells, alt_range[1], altitude_cells)
    last_cycle, peaks = {}, {}
    for azi in columns:
        peaks[int(azi)], last_cycle[int(azi)] = process_temperature_deviation_peaks(
            deviation[..., azi], time_mask, params.radial_cells, c0, c1, params.num_periods,
            use_dynamic=True, interactive=False, **GROWTH_PEAK_KWARGS)
    return {"temp_last_cycle": last_cycle, "temp_peaks": peaks, "altitudes": np.asarray(params.radial_cells[c0:c1 + 1]),
            "cell_min_idx": c0, "cell_max_idx": c1, "azimuthal_indices": columns, "t0": t0}


def cached_temperature_last_cycle(name, recompute=False):
    """compute_temperature_last_cycle for run `name`, cached in OUTPUT_DIR/analysis."""
    path = output_dir("analysis") / f"temperature_last_cycle_{name}.pkl"
    if path.exists() and not recompute:
        with open(path, "rb") as f, keep_plot_style():  # unpickling imports optimized_loader
            return pickle.load(f)
    temp = compute_temperature_last_cycle(load_run(name))
    temp["alias"] = name
    with open(path, "wb") as f:
        pickle.dump(temp, f)
    print(f"Saved {path}")
    return temp


def heating_slope(altitudes, temperature, h_km=H0_KM, level=0.95):
    """OLS slope of <dT> against altitude with its standard error and Student-t interval (dof = n - 2)."""
    t = np.ma.filled(np.ma.asarray(temperature, dtype=float), np.nan)
    z = np.asarray(altitudes, dtype=float)
    ok = np.isfinite(t)
    fit = stats.linregress(z[ok], t[ok])
    n = int(ok.sum())
    q = stats.t.ppf(0.5 + level / 2, n - 2)
    return {"n": n, "z_min": float(z[ok].min()), "z_max": float(z[ok].max()),
            "slope_K_km": fit.slope, "intercept_K": fit.intercept, "se_K_km": fit.stderr,
            "slope_K_H": fit.slope * h_km, "se_K_H": fit.stderr * h_km,
            "ci_half_K_H": q * fit.stderr * h_km, "t_quantile": q, "r2": fit.rvalue ** 2, "level": level}


def group_heating_slopes(temp, h_km=H0_KM, level=0.95):
    """heating_slope of the profile averaged over the centre pair and over the edge pair of forced columns."""
    out = {}
    for name, cols in centre_and_edge_columns(temp["azimuthal_indices"]).items():
        profile = np.ma.mean(np.ma.vstack([temp["temp_last_cycle"][c] for c in cols]), axis=0)
        out[name] = {"columns": cols, **heating_slope(temp["altitudes"], profile, h_km, level)}
    return out


# --- Resolution: G_max against N_phi, Eq. 10 fit (Figure 7, Table 4) -------------------------------------------------
# G_max per run = largest last-cycle growth over forced columns and altitudes; Eq. 10: G_max(N) = A - B / N.
GROWTH = "Density Amplitude Growth"
ALTITUDE = "Radial Distance"


def last_cycle_profiles(names=RUNS_2D, **recipe):
    """Last-cycle growth per run, forced column and altitude (columns as in 2d_growth_peak_data.parquet)."""
    frames = []
    for name in names:
        growth_data = cached_growth(name, **(recipe or GROWTH_RECIPE))
        for azi, res in growth_data["growth_results"].items():
            if res is None:
                continue
            altitudes = res["radial_distances"][res["cell_min_idx"]: res["cell_max_idx"] + 1]
            last = np.ma.filled(np.ma.asarray(res["growth_peaks"][:, -1], dtype=float), np.nan)
            frames.append(pd.DataFrame({"Simulation": name, "Azi Cells": N_PHI[name], "Azi": f"{azi}azi",
                                        "Azi Num": int(azi), ALTITUDE: altitudes, GROWTH: last}))
    return pd.concat(frames, ignore_index=True)


def gmax_table(profiles):
    """One row per run: N_phi, G_max, and the altitude and column where it sits."""
    rows = []
    for sim, sub in profiles.groupby("Simulation", sort=False):
        i = sub[GROWTH].idxmax()
        rows.append({"Simulation": sim, "N_phi": int(sub["Azi Cells"].iloc[0]), "G_max": sub.loc[i, GROWTH],
                     "alt_at_max_km": sub.loc[i, ALTITUDE], "azi_at_max": sub.loc[i, "Azi"],
                     "n_columns": sub["Azi"].nunique()})
    return pd.DataFrame(rows).sort_values("N_phi", ignore_index=True)


def radial_growth_reference(n_last_peaks=2):
    """Primary Figure 3/Table 2 P26 reduction, matching S6's declared recipe.

    Final 17 pre-forcing outputs; nearest native 150/320 km cells; median
    of final two cycle-normalized profiles. Cadences and collision laws differ.
    This is distinct from the historical fifth-cycle Figure 7 benchmark.
    """
    data = cached_growth("P26", **GROWTH_RECIPE)
    columns = [c for c, r in data["growth_results"].items() if r is not None]
    if len(columns) != 1:
        raise ValueError("Expected exactly one P26 radial column")
    return growth_curve(data, columns[0], n_last_peaks=n_last_peaks)


def p26_reference():
    """Historical P26 fifth-cycle maximum; legacy low-MAD/first-above recipe.

    Figure 7/SI S2 benchmark only, not the primary Figure 3/Table 2 statistic.
    """
    growth_data = cached_growth("P26")
    (res,) = [r for r in growth_data["growth_results"].values() if r is not None]
    return float(np.nanmax(np.ma.filled(np.ma.asarray(res["growth_peaks"][:, -1], dtype=float), np.nan)))


def inverse_n(x, A, B):
    """Eq. 10: G_max(N) = A - B / N."""
    return A - B / x


def fit_inverse_n(n_phi, g_max):
    """(popt, pcov) of Eq. 10, unweighted."""
    return curve_fit(inverse_n, n_phi, g_max)


def band_quantile(level=0.95, dist="t", n_points=None):
    """Two-sided quantile: Student-t with n_points - 2 degrees of freedom, or normal."""
    q = 1 - (1 - level) / 2
    return stats.t.ppf(q, n_points - 2) if dist == "t" else stats.norm.ppf(q)


def fit_band(x, popt, pcov, level=0.95, dist="t", n_points=None):
    """(y_fit, y_lower, y_upper) of Eq. 10 with the delta-method band on (A, B)."""
    x = np.asarray(x, dtype=float)
    y_fit = inverse_n(x, *popt)
    perr = np.sqrt(np.diag(pcov))
    z = band_quantile(level, dist, n_points)
    dy_dA = np.ones_like(x)
    dy_dB = -1 / x
    y_err = np.sqrt((dy_dA * perr[0])**2 + (dy_dB * perr[1])**2 + 2 * dy_dA * dy_dB * pcov[0, 1])
    return y_fit, y_fit - z * y_err, y_fit + z * y_err


def fit_summary(gmax, popt, pcov, level=0.95, dist="t"):
    """A, B with standard errors and intervals, corr(A, B), residual RMS and R^2 of the Eq. 10 fit."""
    n, g = gmax["N_phi"].to_numpy(float), gmax["G_max"].to_numpy(float)
    perr = np.sqrt(np.diag(pcov))
    z = band_quantile(level, dist, len(n))
    resid = g - inverse_n(n, *popt)
    return {"A": popt[0], "A_err": perr[0], "A_lo": popt[0] - z * perr[0], "A_hi": popt[0] + z * perr[0],
            "B": popt[1], "B_err": perr[1], "B_lo": popt[1] - z * perr[1], "B_hi": popt[1] + z * perr[1],
            "corr_AB": pcov[0, 1] / (perr[0] * perr[1]), "rms_resid": float(np.sqrt(np.mean(resid**2))),
            "r2": float(1 - np.sum(resid**2) / np.sum((g - g.mean())**2)),
            "level": level, "dist": dist, "quantile": float(z), "n_points": len(n)}


# --- Reference growth curves: T23 (Tian et al., 2023) and the spherical 1D model --------------------------------------
# Wave growth data from Tian et al. (2023)
TIAN_GROWTH_DATA = '''
1.0008130081300812, 150
0.9595528455284552, 151.19565217391303
0.9359756097560976, 152.73291925465838
0.9182926829268292, 154.44099378881987
0.9182926829268292, 156.49068322981367
0.9477642276422764, 158.3695652173913
1.0008130081300812, 159.0527950310559
1.0479674796747966, 159.90683229813664
1.0833333333333333, 161.1024844720497
1.0833333333333333, 161.1024844720497
1.1010162601626017, 161.95652173913044
1.106910569105691, 163.15217391304347
1.1186991869918699, 164.17701863354037
1.0951219512195123, 165.54347826086956
1.0951219512195123, 165.54347826086956
1.136382113821138, 168.1055900621118
1.136382113821138, 168.1055900621118
1.159959349593496, 169.30124223602485
1.1658536585365855, 171.1801242236025
1.1304878048780487, 171.86335403726707
1.0951219512195123, 172.37577639751552
1.1245934959349593, 173.22981366459626
1.1776422764227643, 173.74223602484471
1.1953252032520325, 174.42546583850933
1.2130081300813007, 174.93788819875778
1.2130081300813007, 174.93788819875778
1.2660569105691057, 176.4751552795031
1.2660569105691057, 176.4751552795031
1.3132113821138212, 176.8167701863354
1.366260162601626, 178.01242236024845
1.4075203252032522, 179.37888198757764
1.4252032520325204, 180.91614906832297
1.4134146341463416, 182.11180124223603
1.3957317073170732, 183.47826086956522
1.3839430894308942, 185.01552795031057
1.3957317073170732, 187.2360248447205
1.4075203252032522, 188.09006211180125
1.4075203252032522, 188.09006211180125
1.4428861788617886, 188.77329192546583
1.4782520325203252, 190.13975155279502
1.5077235772357724, 190.82298136645963
1.5430894308943088, 191.33540372670808
1.584349593495935, 192.70186335403727
1.5961382113821139, 193.38509316770185
1.5961382113821139, 193.38509316770185
1.5902439024390245, 194.9223602484472
1.6315040650406503, 196.80124223602485
1.6550813008130083, 198.50931677018633
1.7022357723577235, 199.87577639751552
1.8083333333333336, 200.90062111801242
1.8083333333333336, 200.90062111801242
1.7729674796747967, 200.72981366459626
1.8083333333333336, 202.9503105590062
1.8495934959349594, 203.9751552795031
1.896747967479675, 205.17080745341616
1.9497967479674796, 206.70807453416148
1.9674796747967482, 207.73291925465838
1.9733739837398376, 211.14906832298135
2.0441056910569104, 212.3447204968944
2.1089430894308943, 215.24844720496895
2.1678861788617887, 216.78571428571428
2.203252032520325, 217.81055900621118
2.226829268292683, 219.51863354037266
2.226829268292683, 220.88509316770185
2.2916666666666665, 222.0807453416149
2.338821138211382, 223.1055900621118
2.4272357723577236, 226.00931677018633
2.5215447154471544, 228.22981366459626
2.5215447154471544, 228.22981366459626
2.4920731707317074, 227.54658385093165
2.391869918699187, 224.81366459627327
2.5569105691056913, 229.4254658385093
2.5922764227642277, 230.79192546583852
2.6453252032520327, 232.15838509316768
2.733739837398374, 233.69565217391303
2.798577235772358, 235.40372670807454
2.8869918699186994, 237.96583850931677
2.98130081300813, 240.8695652173913
3.099186991869919, 244.45652173913044
3.211178861788618, 248.04347826086956
3.276016260162602, 250.77639751552795
3.3113821138211383, 252.82608695652175
3.452845528455285, 255.9006211180124
3.5825203252032525, 258.9751552795031
3.700406504065041, 261.0248447204969
3.835975609756098, 263.5869565217391
3.965650406504065, 265.9782608695652
4.12479674796748, 268.5403726708074
4.3134146341463415, 271.6149068322981
4.460772357723577, 274.17701863354034
4.584552845528456, 276.7391304347826
4.696544715447154, 279.81366459627327
4.808536585365854, 282.5465838509317
4.920528455284552, 284.7670807453416
5.056097560975609, 287.67080745341616
5.173983739837398, 290.2329192546584
5.291869918699187, 292.4534161490683
5.462804878048781, 295.3571428571429
5.627845528455285, 298.43167701863354
5.828252032520325, 301.1645962732919
5.952032520325203, 303.72670807453414
6.140650406504065, 306.97204968944095
'''
# Convert Tian data to numpy arrays
tian_data_array = np.array([list(map(float, line.split(",")))
                           for line in TIAN_GROWTH_DATA.strip().split("\n")])
TIAN_GROW = tian_data_array[:, 0]
TIAN_ALTITUDES = tian_data_array[:, 1]
# Wave growth data from spherical 1D model
# LEGACY ONLY: untraced supplied 22-point curve; retired from primary comparisons.
SPHERICAL_1D_DATA = '''
4.994565217391305, 313.91616766467064
4.899456521739131, 312.23952095808386
4.759963768115942, 309.38922155688624
4.607789855072464, 306.3712574850299
4.385869565217392, 302.17964071856284
4.0815217391304355, 296.47904191616766
3.916666666666667, 293.4610778443114
3.5552536231884058, 284.07185628742513
3.3967391304347827, 274.01197604790417
2.921195652173913, 263.9520958083832
2.33786231884058, 244
2.261775362318841, 234.4431137724551
1.9891304347826089, 223.88023952095807
1.7798913043478262, 213.31736526946108
1.5769927536231885, 200.5748502994012
1.4248188405797102, 189.34131736526945
1.3677536231884058, 184.1437125748503
1.2092391304347827, 175.4251497005988
1.190217391304348, 171.73652694610777
1.1331521739130435, 163.8562874251497
1.0570652173913044, 158.99401197604791
1, 150.61077844311376
'''
# Convert spherical 1D data to numpy arrays
spherical_1d_array = np.array([list(map(float, line.split(",")))
                              for line in SPHERICAL_1D_DATA.strip().split("\n")])
SPHERICAL_1D_GROW = spherical_1d_array[:, 0]
SPHERICAL_1D_ALTITUDES = spherical_1d_array[:, 1]
# Peak of the Tian et al. (2023) 1D Cartesian growth curve: the T23 reference line
T23_GROWTH_MAX = TIAN_GROW.max()
# Smooth 27-point digitised Tian et al. (2023) 1D Cartesian growth curve used in Figure 3a
TIAN_FIG3_DATA = '''
1.017909439016246, 150.57948303858404
1.0725718607400097, 158.34256714001563
1.153737274814689, 167.49702251229667
1.3956875091515908, 183.8869581036869
1.5444907682885036, 192.30683573243584
1.6975455491150422, 200.0915730440512
1.900201416320553, 208.11311908950768
2.0950628270950817, 214.73318838517866
2.316673395166841, 222.20356338421942
2.561819172591888, 232.49030338887752
2.7731805365904414, 240.47209281915315
2.9900081427613685, 248.34692768945735
3.2238418356908025, 255.45978889620045
3.487436180447623, 261.37687258602926
3.751030525204437, 268.0377253735611
4.014624869961253, 273.5069481013321
4.537562037785263, 284.1529770150856
6.182840387849028, 310.40257288221983
5.958000815962361, 307.02798218271016
5.663979837341338, 302.8090097893674
5.439140265454671, 299.0982323194296
5.173944872972962, 294.5447043088934
4.776151784250398, 287.2941788300541
4.2803517026541655, 278.1890801928631
1.253665158025981, 174.640377196619
6.5806334765715855, 315.63597773849114
6.3903846080521, 313.1038113489329
'''
_tian_fig3_arr = np.array([list(map(float, line.split(",")))
                           for line in TIAN_FIG3_DATA.strip().split("\n")])
_tian_fig3_arr = _tian_fig3_arr[np.argsort(_tian_fig3_arr[:, 1])]
TIAN_FIG3_GROW = _tian_fig3_arr[:, 0]
TIAN_FIG3_ALTITUDES = _tian_fig3_arr[:, 1]


# --- Figure 3 panels --------------------------------------------------------------------------------------------------
FIG3_COLORS = {
    "1d_cart": "r",
    "1d_sph": "#a66a00",
    "2d_center": "#337538",
    "2d_edges": "#2e2585",
    "exobase": "#555555",
}
EXOBASE_ALT_KM = 230.0
def plot_figure3_left_panel(
    ax,
    growth_summary: Dict[str, Any],
    exobase_alt_km: float = EXOBASE_ALT_KM,
    panel_label: Optional[str] = "(a)",
):
    """Fig 3(a): Centerline and edge relative density-amplitude growth vs altitude."""
    altitudes = growth_summary["altitudes"]
    ax.plot(TIAN_FIG3_GROW, TIAN_FIG3_ALTITUDES, ls="--", color=FIG3_COLORS["1d_cart"],
            linewidth=3, label="1D Cartesian")
    radial_z, radial_g = radial_growth_reference()
    ax.plot(radial_g, radial_z, ls="-", color=FIG3_COLORS["1d_sph"],
            linewidth=3, label="1D radial (P26 archive)")
    ax.plot(growth_summary["center"], altitudes, ls="-", color=FIG3_COLORS["2d_center"],
            linewidth=3.2, label="2D center (S6)")
    ax.plot(growth_summary["edge"], altitudes, ls="-", color=FIG3_COLORS["2d_edges"],
            linewidth=3.2, label="2D edges (S6)")

    ax.axhline(exobase_alt_km, color=FIG3_COLORS["exobase"], linestyle=":", linewidth=2.2,
               alpha=0.9, label=f"Exobase (~{int(exobase_alt_km)} km)", zorder=2)

    ax.set_ylabel("Altitude (km)", fontsize=20)
    ax.set_xlabel(r"$n(z)$ Amplitude Peak / $n(\mathrm{150\ km})$ Amplitude Peak", fontsize=18)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 6.0)
    ax.set_ylim(149.0, 330.0)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())

    ax.legend(loc="lower right", frameon=True, framealpha=0.92, facecolor="white",
              edgecolor="#cccccc", fontsize=14)
    if panel_label:
        ax.text(0.02, 0.98, panel_label, transform=ax.transAxes, fontsize=20, fontweight="bold", va="top")
    return ax


def plot_figure3_right_panel(
    ax,
    temp_s6: Dict[str, Any],
    temp_1d: Dict[str, Any],
    h_km: float = H0_KM,
    t23_slope_K_H: float = T23_SLOPE_K_H,
    exobase_alt_km: float = EXOBASE_ALT_KM,
    panel_label: Optional[str] = "(b)",
):
    """Fig 3(b): Cycle-averaged temperature perturbation <dT> and linear least-squares fits."""
    x_alt = np.asarray(temp_s6["altitudes"], dtype=float)
    pairs = centre_and_edge_columns(temp_s6["azimuthal_indices"])
    y_center = np.ma.filled(
        np.ma.mean(np.ma.vstack([temp_s6["temp_last_cycle"][c] for c in pairs["center"]]), axis=0),
        np.nan,
    )
    y_edge = np.ma.filled(
        np.ma.mean(np.ma.vstack([temp_s6["temp_last_cycle"][c] for c in pairs["edge"]]), axis=0),
        np.nan,
    )
    s6_fits = group_heating_slopes(temp_s6, h_km=h_km)
    fit_center, fit_edge = s6_fits["center"], s6_fits["edge"]

    alt_1d = np.asarray(temp_1d["altitudes"], dtype=float)
    col_1d = int(temp_1d["azimuthal_indices"][0])
    y_1d = np.ma.filled(np.ma.asarray(temp_1d["temp_last_cycle"][col_1d], dtype=float), np.nan)
    fit_1d = heating_slope(alt_1d, y_1d, h_km=h_km)
    x_pred_1d = np.linspace(fit_1d["z_min"], fit_1d["z_max"], 100)
    y_pred_1d = fit_1d["slope_K_km"] * x_pred_1d + fit_1d["intercept_K"]

    # 1D Cartesian reference line (9.4 K/H0), anchored at the mean of S6 center and edge base points
    line_t23 = t23_slope_K_H * (x_alt - x_alt[0]) / h_km + np.mean([y_center[0], y_edge[0]])
    ax.plot(line_t23, x_alt, color=FIG3_COLORS["1d_cart"], linestyle="--", linewidth=3, label="1D Cartesian")

    # 1D Spherical (P26) scatter + linear fit
    ax.scatter(y_1d, alt_1d, color=FIG3_COLORS["1d_sph"], alpha=0.35, edgecolors="k",
               linewidths=0.5, s=40, zorder=3)
    ax.plot(y_pred_1d, x_pred_1d, color=FIG3_COLORS["1d_sph"], linewidth=3.5,
            label="1D radial (P26)", zorder=4)

    # 2D Spherical Center scatter + linear fit
    ax.scatter(y_center, x_alt, color=FIG3_COLORS["2d_center"], alpha=0.35, edgecolors="k",
               linewidths=0.5, s=45, zorder=3)
    ax.plot(fit_center["slope_K_km"] * x_alt + fit_center["intercept_K"], x_alt,
            color=FIG3_COLORS["2d_center"], linestyle="-", linewidth=3.5,
            label="2D center (S6)", zorder=4)

    # 2D Spherical Edges scatter + linear fit
    ax.scatter(y_edge, x_alt, color=FIG3_COLORS["2d_edges"], alpha=0.35, edgecolors="k",
               linewidths=0.5, s=45, zorder=3)
    ax.plot(fit_edge["slope_K_km"] * x_alt + fit_edge["intercept_K"], x_alt,
            color=FIG3_COLORS["2d_edges"], linestyle="-", linewidth=3.5,
            label="2D edges (S6)", zorder=4)

    ax.axhline(exobase_alt_km, color=FIG3_COLORS["exobase"], linestyle=":", linewidth=2.2,
               alpha=0.9, label=f"Exobase (~{int(exobase_alt_km)} km)", zorder=2)

    ax.set_ylabel("Altitude (km)", fontsize=20)
    ax.set_xlabel(r"$\langle T \rangle - T_0$ (K)", fontsize=20)
    ax.set_ylim(149.0, 330.0)

    ax.legend(loc="lower right", frameon=True, framealpha=0.92, facecolor="white",
              edgecolor="#cccccc", fontsize=18)
    if panel_label:
        ax.text(0.02, 0.98, panel_label, transform=ax.transAxes, fontsize=20, fontweight="bold", va="top")
    return ax


def plot_figure3_manuscript(
    growth_summary: Dict[str, Any],
    temp_s6: Dict[str, Any],
    temp_1d: Dict[str, Any],
    figsize=(18, 8.5),
):
    """Combined two-panel manuscript Figure 3: (a) density-amplitude growth, (b) <dT> and heating slopes."""
    rc = {
        **sns.axes_style("whitegrid"),
        **sns.plotting_context("paper", font_scale=1.8),
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    }
    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
        plot_figure3_left_panel(ax1, growth_summary, panel_label="(a)")
        plot_figure3_right_panel(ax2, temp_s6, temp_1d, panel_label="(b)")
        ax2.set_ylabel("")
        fig.tight_layout()
    return fig


# --- Lock-in attenuation against distance from the source edge (Figure 4c, Tables 3 and S3, SI Figures S5 and S6) -----
AZI_CELLS = (128, 256, 384, 512, 640, 1024)

LABELS_REMAP = {128: "S1", 256: "S2", 384: "S3", 512: "S4", 640: "S5", 1024: "S6"}

VIRIDIS_COLORS = [plt.get_cmap("viridis")(i / (len(AZI_CELLS) - 1)) for i in range(len(AZI_CELLS))]

PERIOD_DETECTION_ALTITUDE_KM = 230.0

N_CYCLES_START = 3

N_CYCLES_END = 5

QUIESCENT_WINDOW_S = 1000.0

CACHE_MAX_DISTANCE_KM = 800.0

DEFAULT_SNR_CUT = 3.0

DEFAULT_N_BOOT = 2000

DEFAULT_SEED = 20260908  # bootstrap seed behind Table S3

MIN_FIT_POINTS = 4       # Table S3: fewer points above the floor do not constrain L_att

K0_FIT_START = 0


# Revision verification: explicit period policy, separate output roots per mode.
def analysis_period(detected_period, params):
    mode = os.environ.get("DSMC_PERIOD_MODE", "imposed")
    if mode not in ("imposed", "fft"):
        raise ValueError("DSMC_PERIOD_MODE must be imposed or fft")
    return float(params.wave_period) if mode == "imposed" else float(detected_period)

def _dominant_frequency(time: np.ndarray, signal: np.ndarray) -> float:
    """FFT dominant frequency after removing a linear trend, as in detect_wave_period."""
    time = np.asarray(time, dtype=float)
    signal = np.asarray(signal, dtype=float)
    if time.size < 3 or signal.size != time.size:
        raise ValueError("Need at least three matching time and signal samples.")
    dt = float(np.mean(np.diff(time)))
    detrended = signal - np.mean(signal)
    coeffs = np.polyfit(time, detrended, 1)
    detrended -= np.polyval(coeffs, time)
    frequencies = np.fft.rfftfreq(time.size, dt)
    power = np.abs(np.fft.rfft(detrended)) ** 2
    positive = frequencies > 0
    if not positive.any():
        raise ValueError("Could not detect a positive forcing frequency.")
    return float(frequencies[positive][np.argmax(power[positive])])

def lockin_projection(series: np.ndarray, times: np.ndarray, omega: float) -> np.ndarray:
    """Complex lock-in amplitude at angular frequency ``omega`` (time on axis 0)."""
    kernel = np.exp(-1j * omega * np.asarray(times))
    shape = (-1,) + (1,) * (series.ndim - 1)
    return 2.0 * np.sum(series * kernel.reshape(shape), axis=0) / len(times)

def compute_symmetric_lockin_reduction(
    run,
    *,
    background_method: str = "azimean_preforcing",
    cache_max_distance_km: float = CACHE_MAX_DISTANCE_KM,
) -> dict:
    """Reduce a loaded run (OptimizedDSMCDataProcessor) to symmetric lock-in amplitudes by signed distance.

    Pairing is ``j_left-k`` with ``j_right+k`` and signed distance is
    ``(k-1/2)*(R+z)*dphi``. Thus ``k=0`` ends at the physical source edge, while
    negative distances lie inside the source. The background defaults to the
    refactored S1-S6 common pre-forcing azimuthal mean.
    """
    if run.params is None or run.density_data is None:
        raise ValueError("Call run.load_parameters() and run.load_data() before reduction.")
    params = run.params
    density = np.asarray(run.density_data)
    radial = np.asarray(params.radial_cells, dtype=float)
    times = np.asarray(params.time, dtype=float)
    if density.ndim != 3 or density.shape[:2] != (times.size, radial.size):
        raise ValueError("Expected density shape (time, altitude, azimuth) aligned with params.")

    background = np.asarray(background_profiles(run, background_method)["density"], dtype=float)
    if background.shape != radial.shape:
        raise ValueError("Background density must align with the native radial grid.")

    osc_cols = run.compute_osc_cols()
    j_left, j_right = int(osc_cols[0]), int(osc_cols[-1])
    edges = np.deg2rad(np.asarray(params.azi_edges, dtype=float))
    dphi_all = np.diff(edges)
    dphi = float(np.mean(dphi_all))
    if dphi <= 0 or np.std(dphi_all) / dphi >= 1e-6:
        raise ValueError("The attenuation distance axis assumes a uniform azimuthal grid.")

    n_time, n_alt, n_phi = density.shape
    n_wedge = j_right - j_left + 1
    cell_min_km = (float(params.mars_radius) + float(radial.min())) * dphi
    k_out = int(np.ceil(cache_max_distance_km / cell_min_km)) + 1
    k = np.arange(-(n_wedge // 2 - 1), min(k_out, j_left, n_phi - 1 - j_right) + 1)

    wave_start = float((params.start_step_wave * params.timestep))
    wave_end = float((params.final_step_wave * params.timestep))
    wave_indices = np.where((times >= wave_start) & (times <= wave_end))[0]
    period_idx = int(np.argmin(np.abs(radial - PERIOD_DETECTION_ALTITUDE_KM)))
    center_col = (j_left + j_right) // 2
    center_pert = (density[wave_indices, period_idx, center_col] - background[period_idx]) / background[period_idx]
    frequency = 1.0 / analysis_period(1.0 / _dominant_frequency(times[wave_indices], center_pert), params)
    omega = 2.0 * np.pi * frequency
    period = 1.0 / frequency

    cycles = []
    for cycle in range(N_CYCLES_START, N_CYCLES_END):
        start = wave_start + cycle * period
        idx = np.where((times >= start) & (times < min(start + period, wave_end)))[0]
        if idx.size == 0:
            raise ValueError(f"No samples in forcing cycle {cycle + 1}.")
        cycles.append(idx)
    quiet_all = np.where((times >= max(float(times[0]), wave_start - QUIESCENT_WINDOW_S)) & (times < wave_start))[0]
    quiet = quiet_all[times[quiet_all] >= wave_start - period]
    if quiet.size < 2:
        raise ValueError("Need at least two pre-forcing samples for the noise projection; record whether they span a full period.")

    z_cycles = np.zeros((len(cycles), n_alt, k.size), dtype=complex)
    z_quiet = np.zeros((n_alt, k.size), dtype=complex)
    inverse_background = 1.0 / background
    for i, offset in enumerate(k):
        left_col, right_col = j_left - offset, j_right + offset
        left = (density[:, :, left_col] - background[None, :]) * inverse_background[None, :]
        right = (density[:, :, right_col] - background[None, :]) * inverse_background[None, :]
        for ci, indices in enumerate(cycles):
            z_left = lockin_projection(left[indices], times[indices], omega)
            z_right = lockin_projection(right[indices], times[indices], omega)
            z_cycles[ci, :, i] = 0.5 * (z_left + z_right)
        quiet_pair = 0.5 * (left[quiet] + right[quiet])
        z_quiet[:, i] = lockin_projection(quiet_pair, times[quiet], omega)

    z_mean = z_cycles.mean(axis=0)
    exterior = k >= 1
    return {
        "n_azi": int(density.shape[2]), "radial_cells": radial, "k": k,
        "s_km": (k[None, :] - 0.5) * (float(params.mars_radius) + radial[:, None]) * dphi,
        "j_left": j_left, "j_right": j_right, "n_phi": n_phi, "n_wedge": n_wedge,
        "dphi": dphi, "mars_radius_km": float(params.mars_radius),
        "period_s": period, "frequency_hz": frequency, "omega": omega,
        "Z_sym": z_mean, "Z_sym_cycles": z_cycles, "Z_quiet": z_quiet,
        "sigma_c": np.sqrt(np.mean(np.abs(z_quiet) ** 2, axis=1)),
        "sigma_c_exterior": np.sqrt(np.mean(np.abs(z_quiet[:, exterior]) ** 2, axis=1)),
        "sigma_c_interior": np.sqrt(np.mean(np.abs(z_quiet[:, ~exterior]) ** 2, axis=1)),
        "background_method": background_method,
        "cycle_start_s": float(times[cycles[0][0]]), "cycle_end_s": float(times[cycles[-1][-1]]),
        "quiet_start_s": float(times[quiet[0]]), "quiet_end_s": float(times[quiet[-1]]),
    }

def fit_range(amplitude, distance_km, sigma_c: float, i0: int, snr_cut: float, max_distance_km: float):
    """Contiguous outward fit range above the lock-in noise threshold."""
    ok = np.isfinite(amplitude) & np.isfinite(distance_km) & (amplitude > snr_cut * sigma_c) & (distance_km <= max_distance_km)
    i_end = i0 - 1
    for i in range(i0, amplitude.size):
        if not ok[i]:
            break
        i_end = i
    return i0, i_end

def _exp_decay(d, a0, length):
    return a0 * np.exp(-d / length)

def fit_exp_at(amplitude, distance_km, sigma_c: float, i0: int, i_end: int) -> dict:
    """Exponential fit over points i0..i_end, with goodness-of-fit diagnostics
    (L, a0 plus n, R^2, chi2, p, r_0, mask)."""
    m = np.arange(i0, i_end + 1)
    x = np.asarray(distance_km, dtype=float)[m]
    y = np.asarray(amplitude, dtype=float)[m]
    n = x.size
    out = {"n": n, "s0": float(x[0]) if n else np.nan, "s_end": float(x[-1]) if n else np.nan}
    if n < 3:
        return out | {"L": np.nan, "a0": np.nan, "sigma_cov": np.nan, "r2": np.nan,
                      "chi2_dof": np.nan, "p": np.nan, "r0": np.nan, "mask": None}
    popt, pcov = curve_fit(_exp_decay, x, y, p0=(float(y.max()), 120.0),
                           sigma=np.full(n, sigma_c), absolute_sigma=True,
                           bounds=([0.0, 1.0], [np.inf, 1e5]), maxfev=40000)
    fitted = _exp_decay(x, *popt)
    resid = (y - fitted) / sigma_c
    chi2 = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    mask = np.zeros(np.asarray(amplitude).size, bool)
    mask[m] = True
    return out | {
        "L": float(popt[1]), "a0": float(popt[0]),
        "sigma_cov": float(np.sqrt(pcov[1, 1])) if np.isfinite(pcov[1, 1]) and pcov[1, 1] > 0 else np.nan,
        "r2": 1.0 - float(np.sum((y - fitted) ** 2)) / ss_tot if ss_tot > 0 else np.nan,
        "chi2_dof": chi2 / (n - 2), "p": float(chi2dist.sf(chi2, n - 2)),
        "r0": float(resid[0]), "mask": mask,
    }

def bootstrap_attenuation(distance_km, amplitude, mask, n_boot: int, rng) -> float:
    """Residual bootstrap of the unweighted exponential fit; returns sigma_L.

    Residuals are
    inflated by sqrt(n/(n-2)) for the two fitted parameters and resampled with replacement.
    """
    d_fit = np.asarray(distance_km)[mask]
    a_fit = np.asarray(amplitude)[mask]
    if d_fit.size < 3:
        return np.nan
    span = float(max(d_fit.max() - d_fit.min(), 1.0))
    popt, _ = curve_fit(_exp_decay, d_fit, a_fit, p0=(float(a_fit.max()), span / 2.0),
                        bounds=([0.0, 1.0], [np.inf, 1e5]), maxfev=20000)
    fitted = _exp_decay(d_fit, *popt)
    residuals = (a_fit - fitted) * np.sqrt(d_fit.size / max(d_fit.size - 2, 1))
    draws = np.full(n_boot, np.nan)
    for i in range(n_boot):
        synthetic = fitted + rng.choice(residuals, size=residuals.size, replace=True)
        try:
            p_boot, _ = curve_fit(_exp_decay, d_fit, synthetic, p0=popt,
                                  bounds=([0.0, 1.0], [np.inf, 1e5]), maxfev=5000)
            draws[i] = p_boot[1]
        except RuntimeError:
            continue
    return float(np.nanstd(draws, ddof=1))

def start_stability(red: dict, zi: int, snr_cut: float, max_distance_km: float) -> float:
    """L with the fit start moved one pair outward (k0 = +1), or nan if under 3 points."""
    k, A = np.asarray(red["k"]), np.abs(np.asarray(red["Z_sym"]))[zi]
    s, sc = np.asarray(red["s_km"])[zi], float(np.asarray(red["sigma_c"])[zi])
    i0 = int(np.where(k == K0_FIT_START + 1)[0][0])
    _, i_end = fit_range(A, s, sc, i0, snr_cut, max_distance_km)
    return fit_exp_at(A, s, sc, i0, i_end)["L"]

def attenuation_table(red: dict, altitudes_km: Sequence[float] = (150.0, 230.0, 320.0), *,
                      snr_cut: float = DEFAULT_SNR_CUT, max_distance_km: float = 400.0,
                      n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                      min_points: int = MIN_FIT_POINTS) -> list[dict]:
    """Table S3 rows for one reduction: L_att with the bootstrap and cycle-to-cycle terms.

    Recipe: fixed start k0 = 0,
    contiguous points above snr_cut*sigma_c, a 2000-draw residual bootstrap (one rng per run,
    seeded with ``seed``, drawn in altitude order), and half the difference of the lengths
    fitted to the cycle-4 and cycle-5 moduli over the same range, combined in quadrature.
    ``L_att_km`` is nan when fewer than ``min_points`` points pass (the table's dashes).
    """
    k = np.asarray(red["k"])
    s_all, radial = np.asarray(red["s_km"]), np.asarray(red["radial_cells"])
    A, A_cyc = np.abs(np.asarray(red["Z_sym"])), np.abs(np.asarray(red["Z_sym_cycles"]))
    i0 = int(np.where(k == K0_FIT_START)[0][0])
    rng = np.random.default_rng(seed)
    rows = []
    for target in altitudes_km:
        zi = int(np.argmin(np.abs(radial - target)))
        s, a, sc = s_all[zi], A[zi], float(np.asarray(red["sigma_c"])[zi])
        _, i_end = fit_range(a, s, sc, i0, snr_cut, max_distance_km)
        fit = fit_exp_at(a, s, sc, i0, i_end)
        sigma_boot = sigma_cycle = np.nan
        L_cyc = [np.nan, np.nan]
        if fit["mask"] is not None:
            sigma_boot = bootstrap_attenuation(s, a, fit["mask"], n_boot, rng)
            L_cyc = [fit_exp_at(A_cyc[c, zi], s, sc, i0, i_end)["L"] for c in range(A_cyc.shape[0])]
            sigma_cycle = 0.5 * abs(L_cyc[0] - L_cyc[1])
        quotable = fit["n"] >= min_points
        L_plus1 = start_stability(red, zi, snr_cut, max_distance_km)
        rows.append({
            "run": str(red.get("alias", LABELS_REMAP.get(int(red["n_azi"]), red["n_azi"]))),
            "n_azi": int(red["n_azi"]), "target_altitude_km": float(target),
            "altitude_km": float(radial[zi]),
            "cell_width_km": float((float(red["mars_radius_km"]) + radial[zi]) * float(red["dphi"])),
            "L_att_km": fit["L"] if quotable else np.nan, "L_fit_km": fit["L"],
            "sigma_L_boot_km": sigma_boot, "sigma_L_cycle_km": sigma_cycle,
            "sigma_L_total_km": float(np.hypot(sigma_boot, sigma_cycle)),
            "L_cycle4_km": L_cyc[0], "L_cycle5_km": L_cyc[1],
            "n_points": fit["n"], "n_exterior": int(np.sum(fit["mask"] & (k >= 1))) if fit["mask"] is not None
            else int(max(i_end - i0, 0)),
            "r_squared": fit["r2"], "chi2_dof": fit["chi2_dof"], "p_chi2": fit["p"], "r_inner": fit["r0"],
            "a0": fit["a0"], "s_end_km": fit["s_end"], "sigma_c": sc,
            "sigma_c_interior": float(np.asarray(red["sigma_c_interior"])[zi]),
            "sigma_c_exterior": float(np.asarray(red["sigma_c_exterior"])[zi]),
            "A_k0": float(a[i0]), "A_edge_interp": float(0.5 * (a[i0] + a[i0 + 1])),
            "L_start_plus1_km": L_plus1, "start_drift_pct": 100.0 * (L_plus1 - fit["L"]) / fit["L"],
        })
    return rows

def plateau_scan(red: dict, zi: int):
    """Outermost interior boundary at which a constant still describes A_c (chi2 p > 0.05)."""
    k, A = np.asarray(red["k"]), np.abs(np.asarray(red["Z_sym"]))[zi]
    s, sc = np.asarray(red["s_km"])[zi], float(np.asarray(red["sigma_c"])[zi])
    best = None
    for ib in range(3, int(np.where(k == 1)[0][0]) + 1):
        y = A[:ib + 1]
        a0 = float(y.mean())
        if chi2dist.sf(float(np.sum((y - a0) ** 2) / sc ** 2), y.size - 1) > 0.05:
            best = {"A0": a0, "s_b": float(s[ib]), "n": y.size}
    return best

def onset_scan(red: dict, zi: int, snr_cut: float, max_distance_km: float):
    """Innermost fit start at which one exponential is adequate (p > 0.05 and |r_0| <= 2)."""
    k, A = np.asarray(red["k"]), np.abs(np.asarray(red["Z_sym"]))[zi]
    s, sc = np.asarray(red["s_km"])[zi], float(np.asarray(red["sigma_c"])[zi])
    for k0 in range(-12, 7):
        hit = np.where(k == k0)[0]
        if hit.size == 0:
            continue
        _, i_end = fit_range(A, s, sc, int(hit[0]), snr_cut, max_distance_km)
        fit = fit_exp_at(A, s, sc, int(hit[0]), i_end)
        if fit["n"] >= 4 and fit["p"] > 0.05 and abs(fit["r0"]) <= 2.0:
            return fit | {"k0": k0}
    return None

def plot_two_branch(red: dict, altitudes_km: Sequence[float] = (150.0, 230.0, 320.0), *,
                    rows: Sequence[dict] | None = None, snr_cut: float = DEFAULT_SNR_CUT,
                    max_distance_km: float = 400.0, x_limits_km: tuple[float, float] = (-700.0, 420.0)):
    """SI Figure S5: interior plateau and exterior exponential with the transition zone shaded.

    Left column: A_c on a log
    axis, interior pairs open squares, exterior pairs filled; each branch solid over its accepted
    range and dotted where extrapolated. Right column: exterior residuals in units of sigma_c.
    The label quotes L with the bootstrap + cycle budget from ``rows`` when given.
    """
    import seaborn as sns
    sns.set_theme(context="paper", font_scale=1.25, style="ticks")
    x_lo, x_hi = x_limits_km
    k, s_all, A = np.asarray(red["k"]), np.asarray(red["s_km"]), np.abs(np.asarray(red["Z_sym"]))
    radial, sigma_c = np.asarray(red["radial_cells"]), np.asarray(red["sigma_c"])
    interior, exterior = k <= 0, k >= 1
    i0 = int(np.where(k == K0_FIT_START)[0][0])
    colours = [plt.get_cmap("plasma")(v) for v in (0.10, 0.45, 0.75)]
    fig, axes = plt.subplots(len(altitudes_km), 2, figsize=(12.5, 10.5),
                             gridspec_kw={"width_ratios": [2.3, 1.0]})
    axes = np.atleast_2d(axes)
    for row, (target, colour) in enumerate(zip(altitudes_km[::-1], colours[::-1])):
        ax, axr = axes[row, 0], axes[row, 1]
        zi = int(np.argmin(np.abs(radial - target)))
        sc, s = float(sigma_c[zi]), s_all[zi]
        _, i_end = fit_range(A[zi], s, sc, i0, snr_cut, max_distance_km)
        fit = fit_exp_at(A[zi], s, sc, i0, i_end)
        plat = plateau_scan(red, zi)
        onset = onset_scan(red, zi, snr_cut, max_distance_km)
        s_on = onset["s0"] if onset else s[i0]
        if plat is not None:
            ax.axvspan(plat["s_b"], s_on, color="0.88", zorder=0)
        ax.axvline(0.0, color="0.35", lw=1.2, zorder=1)
        ax.axhline(snr_cut * sc, color="0.45", ls="--", lw=1.2, zorder=1)
        ax.plot(s[interior], A[zi][interior], "s", ms=5.5, mfc="none", mew=1.4, color=colour, zorder=3)
        ax.plot(s[exterior], A[zi][exterior], "o", ms=5.5, color=colour, zorder=3)
        if plat is not None:
            ax.plot([x_lo, plat["s_b"]], [plat["A0"]] * 2, "-", color="k", lw=2.2, zorder=4)
            ax.plot([plat["s_b"], s_on], [plat["A0"]] * 2, ":", color="k", lw=1.5, zorder=4)
        grid = np.linspace(x_lo, s[i_end], 400)
        ax.plot(grid, _exp_decay(grid, fit["a0"], fit["L"]), ":", color="k", lw=1.5, zorder=4)
        shown = grid >= s[i0]
        ax.plot(grid[shown], _exp_decay(grid[shown], fit["a0"], fit["L"]), "-", color="k", lw=2.2, zorder=4)
        ax.plot(s[i0], A[zi][i0], "*", ms=19, color=colour, mec="k", mew=0.8, zorder=6)
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0.5 * sc, 3.0 * (plat["A0"] if plat else A[zi].max()))
        ax.set_ylabel(r"$A_c = |Z|$")
        ax.grid(alpha=0.25)
        sig = fit["sigma_cov"]
        if rows is not None:
            match = [r for r in rows if r["n_azi"] == int(red["n_azi"]) and abs(r["altitude_km"] - radial[zi]) < 0.5]
            if match and np.isfinite(match[0]["sigma_L_total_km"]):
                sig = match[0]["sigma_L_total_km"]
        ax.text(0.015, 0.065, f"$r-R_M \\approx {radial[zi]:.0f}$ km   |   "
                f"$L = {fit['L']:.1f} \\pm {sig:.1f}$ km, $n = {fit['n']}$",
                transform=ax.transAxes, fontsize=11)
        ax.text(x_hi, snr_cut * sc, f"  ${snr_cut:g}\\sigma_c$", fontsize=10, color="0.35",
                va="center", ha="left", clip_on=False)
        axr.axhline(0.0, color="0.45", ls=":", lw=1.2)
        for level in (-2, 2):
            axr.axhline(level, color="0.75", ls="--", lw=1.0)
        m = np.arange(i0, i_end + 1)
        axr.plot(s[m], (A[zi][m] - _exp_decay(s[m], fit["a0"], fit["L"])) / sc, "o-", ms=5, lw=1.0, color=colour)
        axr.axvline(0.0, color="0.6", lw=1.0)
        axr.set_ylim(-4, 4)
        axr.set_ylabel(r"residual $/\,\sigma_c$")
        axr.grid(alpha=0.25)
    axes[0, 0].text(0.04, 0.12, "wedge interior", transform=axes[0, 0].transAxes, fontsize=11, color="0.35")
    axes[-1, 0].set_xlabel(r"signed distance from wedge edge, $s$ (km)")
    axes[-1, 1].set_xlabel(r"$s$ (km)")
    handles = [
        Line2D([0], [0], marker="s", color="0.35", mfc="none", mew=1.4, ls="none", ms=6, label="interior pair ($k \\leq 0$)"),
        Line2D([0], [0], marker="o", color="0.35", ls="none", ms=6, label="exterior pair ($k \\geq 1$)"),
        Line2D([0], [0], marker="*", color="0.35", mec="k", ls="none", ms=13, label="fit start, $k=0$"),
        Line2D([0], [0], color="k", lw=2.2, label="branch over its accepted range"),
        Line2D([0], [0], color="k", lw=1.5, ls=":", label="same branch, extrapolated"),
        Line2D([0], [0], color="0.88", lw=8, label="transition zone (neither model)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=10, frameon=False, columnspacing=1.4, handletextpad=0.6)
    fig.subplots_adjust(top=0.91)
    return fig

def lockin_time_windows(run, red: dict, altitude_km: float = PERIOD_DETECTION_ALTITUDE_KM,
                        distances_km: Sequence[float] = (0.0, 355.0), *,
                        background_method: str = "azimean_preforcing") -> list[dict]:
    """Pair-averaged time series in forcing cycles 4-5 at chosen distances from the edge.

    Each distance d is bracketed by the symmetric pairs k and k+1 with
    s_k <= d < s_{k+1}; their four columns are averaged, so the series is centred at
    k*cell exactly (s = 0 for k = 0, 1) and its lock-in amplitude is the mean of the two
    pairs' complex amplitudes. Uses the reduction's period, omega and cycle windows.
    """
    params, density = run.params, np.asarray(run.density_data)
    times, radial = np.asarray(params.time, dtype=float), np.asarray(params.radial_cells, dtype=float)
    background = np.asarray(background_profiles(run, background_method)["density"], dtype=float)
    zi = int(np.argmin(np.abs(radial - altitude_km)))
    j_left, j_right, omega, period = int(red["j_left"]), int(red["j_right"]), float(red["omega"]), float(red["period_s"])
    cell_km = (float(red["mars_radius_km"]) + radial[zi]) * float(red["dphi"])
    wave_start, wave_end = float((params.start_step_wave * params.timestep)), float((params.final_step_wave * params.timestep))
    cycles = []
    for cycle in range(N_CYCLES_START, N_CYCLES_END):
        start = wave_start + cycle * period
        cycles.append(np.where((times >= start) & (times < min(start + period, wave_end)))[0])
    out = []
    for d in distances_km:
        k_lo = int(np.floor(d / cell_km + 0.5))
        cols = [j_left - k_lo, j_right + k_lo, j_left - k_lo - 1, j_right + k_lo + 1]
        delta = (density[:, zi, cols] - background[zi]) / background[zi]
        series = delta.mean(axis=1)
        z_cyc = [lockin_projection(series[idx], times[idx], omega) for idx in cycles]
        out.append({"altitude_km": float(radial[zi]), "s_km": k_lo * cell_km, "k_pairs": (k_lo, k_lo + 1),
                    "times": [times[idx] for idx in cycles], "series": [series[idx] for idx in cycles],
                    "Z": complex(np.mean(z_cyc)), "sigma_c": float(np.asarray(red["sigma_c"])[zi]),
                    "period_s": period, "omega": omega})
    return out

def plot_lockin_time_windows(windows: Sequence[dict]):
    """SI Figure S6: cycle-4/5 pair-averaged series and the cycle-averaged projection."""
    import seaborn as sns
    sns.set_theme(context="talk", font_scale=1.2, style="whitegrid")  # the published panel's look
    fig, axes = plt.subplots(len(windows), 1, figsize=(9, 6), sharex=True)
    for ax, w in zip(np.atleast_1d(axes), windows):
        for i, (t, y) in enumerate(zip(w["times"], w["series"])):
            ax.plot(t, y, "o-", ms=3, alpha=0.45, label="normalized density" if i == 0 else "_nolegend_")
            ax.plot(t, np.real(w["Z"] * np.exp(1j * w["omega"] * t)), "k-", lw=2,
                    label="forcing-frequency projection" if i == 0 else "_nolegend_")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, yhi + 0.14 * (yhi - ylo))
        ax.text(
            0.018, 0.92,
            f"{round(w['altitude_km'], -1):.0f} km, $s = {w['s_km']:.0f}$ km",
            transform=ax.transAxes, fontsize=15,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
        )
        ax.set_ylabel(r"$(n-n_0)/n_0$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10.5, loc="upper right", frameon=True, framealpha=0.9, handlelength=2.0)
    np.atleast_1d(axes)[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig

def plot_attenuation_panels(
    reductions: Mapping[int, dict],
    plot_azi: Sequence[int] = (512, 640, 1024),
    altitudes_km: Sequence[float] = (150.0, 230.0, 320.0),
    *,
    snr_cut: float = DEFAULT_SNR_CUT,
    max_distance_km: float = 400.0,
    x_limits_km: tuple[float, float] = (-70.0, 400.0),
):
    """Draw the manuscript Figure 4c signed-distance attenuation stack.

    Negative signed distance is labeled ``source interior`` and zero is marked
    ``source edge``. Returns a Figure; callers choose where to save it.
    """
    panel_azi = [int(n) for n in plot_azi if int(n) in reductions]
    if not panel_azi:
        raise ValueError("No requested azimuthal resolutions are present in reductions.")
    colors = [VIRIDIS_COLORS[AZI_CELLS.index(n)] for n in panel_azi]
    fig, axes = plt.subplots(len(altitudes_km), 1, figsize=(5.0, 10.0), sharex=True)
    axes = np.atleast_1d(axes)
    for row, target in enumerate(altitudes_km[::-1]):
        ax = axes[row]
        ax.axvspan(x_limits_km[0], 0.0, color="0.92", zorder=0)
        ax.axvline(0.0, color="0.35", lw=1.2, zorder=1)
        top = 0.0
        for n_azi, color in zip(panel_azi, colors):
            red = reductions[n_azi]
            k = np.asarray(red["k"])
            distance = np.asarray(red["s_km"])
            amplitude_cube = np.abs(red["Z_sym"])
            zi = int(np.argmin(np.abs(np.asarray(red["radial_cells"]) - target)))
            sigma = float(np.asarray(red["sigma_c"])[zi])
            i0 = int(np.where(k == K0_FIT_START)[0][0])
            visible = (distance[zi] >= x_limits_km[0]) & (distance[zi] <= x_limits_km[1]) & (k >= K0_FIT_START)
            d, a = distance[zi][visible], amplitude_cube[zi][visible]
            detected = a > snr_cut * sigma
            ax.errorbar(d[detected], a[detected], yerr=2 * sigma, marker="o", ms=6,
                        lw=1.8, alpha=0.7, elinewidth=1.2, color=color, zorder=3)
            weak = ~detected
            if weak.any():
                ax.plot(d[weak], a[weak], "o", ms=6, mfc="white", mec=color, mew=1.5, zorder=5)
            if a.size:
                top = max(top, float(np.nanmax(a)))

        ref = reductions.get(1024)
        if ref is not None:
            zi = int(np.argmin(np.abs(np.asarray(ref["radial_cells"]) - target)))
            sigma = float(np.asarray(ref["sigma_c"])[zi])
            k = np.asarray(ref["k"])
            i0 = int(np.where(k == K0_FIT_START)[0][0])
            amplitude = np.abs(np.asarray(ref["Z_sym"])[zi])
            _, i_end = fit_range(amplitude, np.asarray(ref["s_km"])[zi], sigma, i0, snr_cut, max_distance_km)
            fit = fit_exp_at(amplitude, np.asarray(ref["s_km"])[zi], sigma, i0, i_end)
            if np.isfinite(fit["L"]):
                ax.axvline(fit["L"], color="0.45", ls="--", lw=2.0, alpha=0.8, zorder=2)
            actual_altitude = float(np.asarray(ref["radial_cells"])[zi])
        else:
            actual_altitude = float(target)
        ax.set_ylim(0.0, 1.15 * top if top > 0 else 1.0)
        ax.text(0.97, 0.92, rf"$r-R_M \approx$ {round(actual_altitude, -1):.0f} km",
                transform=ax.transAxes, fontsize=15, va="top", ha="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.2))
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=15, which="both", direction="out", top=False, right=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))

    axes[0].text(0.035, 0.10, "source interior", transform=axes[0].transAxes,
                 fontsize=11, color="0.35", ha="left", va="bottom")
    axes[0].text(0.0, 0.90, "source edge", transform=axes[0].get_xaxis_transform(),
                 fontsize=10, color="0.35", ha="left", va="top")
    axes[len(axes) // 2].set_ylabel(r"Coherent density amplitude  $A_c = |Z|$", fontsize=17)
    axes[-1].set_xlabel("Signed distance from source edge, $s$ (km)", fontsize=17)
    axes[-1].set_xlim(*x_limits_km)

    handles = [Line2D([0], [0], color=color, marker="o", ms=6, lw=2,
                      label=f"{LABELS_REMAP[n]} ({n} cells)") for n, color in zip(panel_azi, colors)]
    handles += [
        Line2D([0], [0], color="0.35", marker="o", ms=6, mfc="white", mew=1.5, ls="none",
               label=f"below ${snr_cut:g}\\sigma_c$ (excluded)"),
        Line2D([0], [0], color="0.45", ls="--", lw=2, label=r"$L_{\rm att}$ (S6)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               fontsize=9, frameon=False, columnspacing=1.0, handletextpad=0.5)
    fig.subplots_adjust(top=0.90, hspace=0.10)
    return fig


# --- Pre-forcing transport profiles of S6: mean free path, thermal speed, viscosity (Table 3, Figure 4b) --------------
CHAPMAN_ENSKOG_NU_PREFACTOR = 5.0 * np.pi / 32.0   # Bird (1994, Ch. 4) hard-sphere nu / (c_bar * lambda)

VHS_OMEGA_ATOMIC_O = 0.67                          # HARRAH MOD_Species.f90 / MOD_Collisions.f90 O-O VHS exponent

VHS_SIGMA_REF_M2 = 4.5e-20                         # HARRAH O-O VHS reference cross section [m^2] at T_ref = 273 K

VHS_T_REF_K = 273.0

ATOMIC_O_MASS_AMU = 15.999

BOLTZMANN_K_JK = 1.380649e-23

AMU_KG = 1.66053906660e-27

MONATOMIC_GAMMA = 5.0 / 3.0                        # Elastic atomic O collisions (3 translational DOF)

MONATOMIC_PRANDTL = 2.0 / 3.0                      # Chapman-Enskog / Eucken monatomic Prandtl number

def vhs_viscosity_factor(omega: float = VHS_OMEGA_ATOMIC_O) -> float:
    """First Chapman-Enskog ratio relative to HS at the same diagnostic mean free path.

    Default: solver sigma at mean relative speed, 6*(pi/4)**(w-.5)/Gamma(4.5-w).
    Set DSMC_VISCOSITY_MODE=bird only for the alternative reference normalization.
    This is a continuum comparison coefficient, not a measured kinetic damping rate.
    """
    from scipy.special import gamma as gamma_function
    if os.environ.get("DSMC_VISCOSITY_MODE", "solver") == "bird":
        return 24.0 / ((5.0 - 2.0 * omega) * (7.0 - 2.0 * omega))
    # sigma_ref is defined at mean relative speed; diagnostic lambda = 1/(sqrt(2)*n*sigma_lambda).
    nu_index = omega - 0.5
    return 6.0 * (np.pi / 4.0) ** nu_index / gamma_function(4.0 - nu_index)

def compute_preforcing_transport_profiles(
    run,
    *,
    n_snapshots: int | None = None,
    vhs_omega: float = VHS_OMEGA_ATOMIC_O,
    gamma: float = MONATOMIC_GAMMA,
    prandtl: float = MONATOMIC_PRANDTL,
) -> dict:
    """Compute domain-averaged pre-forcing vertical profiles of lambda(z), c_bar(z), nu(z), D(z), and delta(z).

    Reads the run folder's preforcing_fields.npz. Uses the standard S1-S6 pre-forcing steady-state window (last ``PREFORCING_SNAPSHOTS`` = 17
    outputs strictly prior to ``wave_start_time``, averaged over all azimuthal cells and snapshots).
    """
    run.load_parameters()
    params = run.params
    end_idx = forcing_start_index(params)
    if n_snapshots is None:
        n_snapshots = PREFORCING_SNAPSHOTS
    start_idx = end_idx - int(n_snapshots)
    if start_idx < 0:
        raise ValueError(f"Requested {n_snapshots} pre-forcing snapshots, but forcing starts at index {end_idx}.")
    time_slice = slice(start_idx, end_idx)
    pre_times = np.asarray(params.time[time_slice], dtype=float)
    altitude_km = np.asarray(params.radial_cells, dtype=float)

    # the solver's own fields over the pre-forcing window, saved in the run folder; density and temperature
    # from density_data.npy and temperature_data.npy
    saved = np.load(Path(run.data_dir) / "preforcing_fields.npz")
    if (int(saved["start_index"]), int(saved["end_index"])) != (start_idx, end_idx):
        raise ValueError("preforcing_fields.npz holds a different pre-forcing window")

    def _slice_field(field_name: str) -> np.ndarray:
        if field_name in saved.files:
            return np.asarray(saved[field_name], dtype=float)
        arr = np.load(Path(run.data_dir) / f"{field_name}_data.npy", mmap_mode="r")
        return np.asarray(arr[time_slice], dtype=float)

    mfp_2d = _slice_field("mean_free_path")
    c_2d = _slice_field("thermal_vel")
    scale_h_2d = _slice_field("scale_height")
    kn_2d = _slice_field("knudsen")
    density_2d = _slice_field("density")
    temp_trans_2d = _slice_field("temp_trans")
    temp_kin_2d = _slice_field("temperature")
    num_part_2d = _slice_field("number_particles")

    n_azi = int(mfp_2d.shape[2])

    # Direct azimuthal + pre-forcing steady-state average across (time, azimuth)
    mean_free_path_m = mfp_2d.mean(axis=(0, 2))
    thermal_speed_ms = c_2d.mean(axis=(0, 2))
    scale_height_m = scale_h_2d.mean(axis=(0, 2))
    density_m3 = density_2d.mean(axis=(0, 2))
    temp_trans_cell_K = temp_trans_2d.mean(axis=(0, 2))
    temp_kin_cell_K = temp_kin_2d.mean(axis=(0, 2))
    mean_particles_per_cell = num_part_2d.mean(axis=(0, 2))

    # Particle-weighted & occupied-cell diagnostics (relevant above ~570 km where fine cells can have <=1 particle)
    valid_mask = (temp_trans_2d > 0.0) & (mfp_2d > 0.0) & (mfp_2d < 0.99e9)
    valid_cell_fraction = valid_mask.mean(axis=(0, 2))
    part_sum = np.sum(num_part_2d, axis=(0, 2))
    thermal_speed_pw_ms = np.where(part_sum > 0, np.sum(c_2d * num_part_2d, axis=(0, 2)) / part_sum, np.nan)
    temp_trans_pw_K = np.where(part_sum > 0, np.sum(temp_trans_2d * num_part_2d, axis=(0, 2)) / part_sum, np.nan)

    mean_free_path_valid_m = np.array([
        mfp_2d[:, i, :][valid_mask[:, i, :]].mean() if valid_mask[:, i, :].any() else np.nan
        for i in range(altitude_km.size)
    ], dtype=float)
    thermal_speed_valid_ms = np.array([
        c_2d[:, i, :][valid_mask[:, i, :]].mean() if valid_mask[:, i, :].any() else np.nan
        for i in range(altitude_km.size)
    ], dtype=float)
    scale_height_valid_m = np.array([
        scale_h_2d[:, i, :][valid_mask[:, i, :]].mean() if valid_mask[:, i, :].any() else np.nan
        for i in range(altitude_km.size)
    ], dtype=float)

    # Exact HARRAH VHS formula applied to domain-averaged density_m3 and temp_trans_pw_K (immune to empty-cell sentinels)
    m_kg = ATOMIC_O_MASS_AMU * AMU_KG
    c_mb_ms = np.sqrt(8.0 * BOLTZMANN_K_JK * temp_trans_pw_K / (np.pi * m_kg))
    v_rel_ms = np.sqrt(4.0 * BOLTZMANN_K_JK * temp_trans_pw_K / (np.pi * m_kg))
    coll_freq_s = 2.0 * density_m3 * VHS_SIGMA_REF_M2 * v_rel_ms * (VHS_T_REF_K / temp_trans_pw_K) ** (vhs_omega - 0.5)
    mean_free_path_from_bg_m = c_mb_ms / coll_freq_s

    knudsen_number = mean_free_path_m / scale_height_m
    knudsen_from_bg = mean_free_path_from_bg_m / scale_height_valid_m

    # Exobase altitude where lambda(z) == H(z) (Kn == 1) via log-linear interpolation
    log_kn = np.log(knudsen_number)
    cross_idx = int(np.where(np.diff(np.sign(log_kn)) > 0)[0][0])
    frac = -log_kn[cross_idx] / (log_kn[cross_idx + 1] - log_kn[cross_idx])
    exobase_altitude_km = float(altitude_km[cross_idx] + frac * (altitude_km[cross_idx + 1] - altitude_km[cross_idx]))

    # Period P and angular frequency omega configured in simulation parameters
    period_s = float(params.wave_period)
    omega_rad_s = float(params.omega_freq)

    # 1. Standard Chapman-Enskog prefactor: nu = (5*pi/32) * c_bar * lambda
    ce_prefactor = CHAPMAN_ENSKOG_NU_PREFACTOR
    diff_factor = 4.0 / 3.0 + (gamma - 1.0) / prandtl  # = 7/3 for monatomic O (gamma=5/3, Pr=2/3)
    nu_m2s = ce_prefactor * thermal_speed_ms * mean_free_path_m
    D_m2s = diff_factor * nu_m2s
    delta_m = np.sqrt(D_m2s * period_s / np.pi)
    delta_km = delta_m / 1.0e3

    # 2. VHS viscosity temperature-index corrected variant (omega = 0.67, Bird 1994 Eq. 3.65 / 4.64)
    vhs_corr = vhs_viscosity_factor(vhs_omega)
    vhs_prefactor = ce_prefactor * vhs_corr
    nu_vhs_m2s = vhs_prefactor * thermal_speed_ms * mean_free_path_m
    D_vhs_m2s = diff_factor * nu_vhs_m2s
    delta_vhs_km = np.sqrt(D_vhs_m2s * period_s / np.pi) / 1.0e3

    # 3. Background-reconstructed transport profiles (eliminates empty-cell effects above ~570 km)
    nu_from_bg_m2s = ce_prefactor * thermal_speed_pw_ms * mean_free_path_from_bg_m
    D_from_bg_m2s = diff_factor * nu_from_bg_m2s
    delta_from_bg_km = np.sqrt(D_from_bg_m2s * period_s / np.pi) / 1.0e3

    return {
        "n_azi": n_azi,
        "altitude_km": altitude_km,
        "mean_free_path_m": mean_free_path_m,
        "thermal_speed_ms": thermal_speed_ms,
        "nu_m2s": nu_m2s,
        "D_m2s": D_m2s,
        "delta_km": delta_km,
        "nu_vhs_m2s": nu_vhs_m2s,
        "D_vhs_m2s": D_vhs_m2s,
        "delta_vhs_km": delta_vhs_km,
        "scale_height_m": scale_height_m,
        "scale_height_km": scale_height_m / 1.0e3,
        "knudsen_number": knudsen_number,
        "density_m3": density_m3,
        "temp_trans_K": temp_trans_cell_K,
        "temp_kin_K": temp_kin_cell_K,
        "mean_particles_per_cell": mean_particles_per_cell,
        "valid_cell_fraction": valid_cell_fraction,
        "mean_free_path_valid_m": mean_free_path_valid_m,
        "thermal_speed_valid_ms": thermal_speed_valid_ms,
        "thermal_speed_pw_ms": thermal_speed_pw_ms,
        "temp_trans_pw_K": temp_trans_pw_K,
        "mean_free_path_from_bg_m": mean_free_path_from_bg_m,
        "knudsen_from_bg": knudsen_from_bg,
        "nu_from_bg_m2s": nu_from_bg_m2s,
        "D_from_bg_m2s": D_from_bg_m2s,
        "delta_from_bg_km": delta_from_bg_km,
        "exobase_altitude_km": exobase_altitude_km,
        "wave_start_time_s": float((params.start_step_wave * params.timestep)),
        "wave_start_step": int(round((params.start_step_wave * params.timestep) / params.timestep)),
        "forcing_start_index": int(end_idx),
        "preforcing_start_index": int(start_idx),
        "preforcing_end_index": int(end_idx - 1),
        "preforcing_n_snapshots": int(n_snapshots),
        "preforcing_time_start_s": float(pre_times[0]),
        "preforcing_time_end_s": float(pre_times[-1]),
        "preforcing_times_s": pre_times,
        "wave_period_s": period_s,
        "omega_freq_rad_s": omega_rad_s,
        "ce_prefactor": ce_prefactor,
        "vhs_omega": float(vhs_omega),
        "vhs_correction_factor": float(vhs_corr),
        "vhs_prefactor": float(vhs_prefactor),
        "gamma": float(gamma),
        "prandtl": float(prandtl),
        "stokes_diffusivity_factor": float(diff_factor),
    }


def cached_transport_profiles(name="S6", recompute=False):
    """compute_preforcing_transport_profiles for run `name`, cached in OUTPUT_DIR/analysis."""
    path = output_dir("analysis") / f"preforcing_transport_{name}_azimean_preforcing.npz"
    if path.exists() and not recompute:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    profiles = compute_preforcing_transport_profiles(_loader_class()(str(run_path(name))))
    np.savez_compressed(path, **profiles)
    print(f"Saved {path}")
    return profiles


def cached_lockin_reduction(name, background="azimean_preforcing", recompute=False):
    """compute_symmetric_lockin_reduction for run `name`, cached in OUTPUT_DIR/analysis."""
    path = output_dir("analysis") / f"lockin_attenuation_{name}_{background}.npz"
    if not path.exists() or recompute:
        reduction = compute_symmetric_lockin_reduction(load_run(name), background_method=background)
        reduction["alias"] = np.asarray(name)
        np.savez_compressed(path, **reduction)
        print(f"Saved {path}")
    with np.load(path) as f:
        red = {key: f[key] for key in f.files}
    red["alias"] = name
    return red


# --- Vertical phase lag and lambda_z (Figure 5c, Section 3.3) ---------------------------------------------------------
ALT_MIN_KM = 150.0  # lowest altitude, also the phase reference

ALT_MAX_KM = 420.0

PERIOD_ALT_KM = 230.0  # altitude whose perturbation sets the detected period

SPLIT_ALT_KM = 280.0  # lower / upper lambda_z segments

SEGMENTS = ("full", "lower", "upper")

# Columns scanned for the quoted lambda_z: offsets evenly spread across the central half of the forced
# wedge, as fractions of its width (duplicates dropped on coarse grids: S1 keeps 7 distinct columns).
COLUMN_FRACTIONS = np.linspace(-0.25, 0.25, 11)

OFFSET_REFERENCE_ALT_KM = 230.0  # altitude at which column offsets are converted to km

XCORR_WINDOW_PERIODS = (1, 7)  # first pass: forcing periods 1-7

XCORR_MAX_LAG_PERIODS = 1.5

TARGET_CYCLE = 4  # second pass: zero crossings TARGET_CYCLE-2 .. TARGET_CYCLE

RMS_SEARCH_WIDTH = 0.2  # third pass: +- periods around the first-pass lag

RMS_GRID_POINTS = 100

RMS_REFINE_HALF_WIDTH = 0.05

def xcorr_lag(wf_ref, wf_target, time_seconds, period) -> float:
    """Lag of wf_target behind wf_ref [periods]: cross-correlation peak within +-1.5 periods."""
    ref = (wf_ref - np.mean(wf_ref)) / np.std(wf_ref)
    tgt = (wf_target - np.mean(wf_target)) / np.std(wf_target)
    xcorr = np.correlate(tgt, ref, mode="full")
    lags = np.arange(-len(wf_ref) + 1, len(wf_ref))
    dt_step = time_seconds[1] - time_seconds[0]
    max_lag = int(XCORR_MAX_LAG_PERIODS * period / dt_step)
    centre = len(wf_ref) - 1
    lo, hi = max(0, centre - max_lag), min(len(xcorr), centre + max_lag)
    return lags[lo + np.argmax(xcorr[lo:hi])] * dt_step / period

def positive_zero_crossings(signal, times) -> np.ndarray:
    """Times where the signal crosses zero upward (linear interpolation)."""
    out = []
    for i in range(1, len(signal)):
        if signal[i - 1] < 0 and signal[i] >= 0:
            frac = -signal[i - 1] / (signal[i] - signal[i - 1])
            out.append(times[i - 1] + frac * (times[i] - times[i - 1]))
    return np.array(out)

def _standardise(wf):
    out = np.full_like(wf, np.nan)
    ok = ~np.isnan(wf)
    out[ok] = (wf[ok] - np.mean(wf[ok])) / np.std(wf[ok])
    return out

def rms_for_shift(shift_periods, wf_ref, wf_target, time_periods) -> float:
    """RMS difference of the standardised reference and the target advanced by shift_periods."""
    lag = int(round(shift_periods / (time_periods[1] - time_periods[0])))
    if np.sum(~np.isnan(wf_ref)) < 10 or np.sum(~np.isnan(wf_target)) < 10:
        return np.inf
    ref, tgt = _standardise(wf_ref), _standardise(wf_target)
    if abs(lag) >= len(tgt):
        return np.inf
    if lag > 0:
        shifted = np.concatenate([tgt[lag:], np.full(lag, np.nan)])
    elif lag < 0:
        shifted = np.concatenate([np.full(-lag, np.nan), tgt[:lag]])
    else:
        shifted = tgt.copy()
    both = ~np.isnan(ref) & ~np.isnan(shifted)
    if np.sum(both) < 10:
        return np.inf
    return float(np.sqrt(np.mean((ref[both] - shifted[both]) ** 2)))

def optimal_lag(wf_ref, wf_target, time_periods, initial_lag) -> Tuple[float, float]:
    """RMS-minimising lag [periods] within +-RMS_SEARCH_WIDTH of initial_lag (never below 0)."""
    lo, hi = max(0.0, initial_lag - RMS_SEARCH_WIDTH), initial_lag + RMS_SEARCH_WIDTH
    grid = np.linspace(lo, hi, RMS_GRID_POINTS)
    rms = np.array([rms_for_shift(g, wf_ref, wf_target, time_periods) for g in grid])
    best = grid[np.argmin(rms)]
    bounds = (max(lo, best - RMS_REFINE_HALF_WIDTH), min(hi, best + RMS_REFINE_HALF_WIDTH))
    res = minimize_scalar(lambda x: rms_for_shift(x, wf_ref, wf_target, time_periods), bounds=bounds,
                          method="bounded")
    return float(res.x), float(res.fun)

def odr_line(x, y, xerr, yerr):
    """Orthogonal-distance straight-line fit: (slope, intercept, slope SE, reduced chi^2)."""
    out = ODR(RealData(x, y, sx=xerr, sy=yerr), Model(lambda b, xx: b[0] * xx + b[1]),
              beta0=list(np.polyfit(x, y, 1))).run()
    dof = len(x) - 2
    return out.beta[0], out.beta[1], out.sd_beta[0], (out.sum_square / dof if dof > 0 else np.nan)

def vertical_wavelength(alts, lags, lag_err, alt_err) -> Tuple[float, float, int, float]:
    """lambda_z [km] = 1 / slope of lag vs altitude, its SE, points used, reduced chi^2 (lags > 0.001 only)."""
    ok = (lags > 0.001) & (lag_err > 0) & (alt_err > 0)
    if ok.sum() < 3:
        return np.nan, np.nan, 0, np.nan
    slope, _, slope_se, chi2 = odr_line(alts[ok], lags[ok], alt_err[ok], lag_err[ok])
    if slope == 0:
        return np.inf, np.inf, int(ok.sum()), chi2
    return 1.0 / slope, slope_se / slope ** 2, int(ok.sum()), chi2

# ------------------------------------------------------------------ one column
def column_phase_lags(run, bg_density: np.ndarray, column: int) -> Dict[str, Any]:
    """Three-pass phase lags vs altitude in one azimuth column, and its lambda_z (full/lower/upper)."""
    p = run.params
    time = np.asarray(p.time)
    wave_start, wave_end = p.start_step_wave * p.timestep, p.final_step_wave * p.timestep
    dens = run.density_data

    def pert(t_idx, z_idx):
        return (dens[t_idx, z_idx, column] - bg_density[z_idx]) / bg_density[z_idx] * 100

    # 0. period at 230 km
    wave_mask = (time >= wave_start) & (time <= wave_end)
    z230 = int(np.argmin(np.abs(p.radial_cells - PERIOD_ALT_KM)))
    period = analysis_period(detect_wave_period(time[wave_mask], pert(np.where(wave_mask)[0], z230))[0], p)

    alt_idx = np.where((p.radial_cells >= ALT_MIN_KM) & (p.radial_cells <= ALT_MAX_KM))[0]
    alts = np.asarray(p.radial_cells)[alt_idx]
    alt_err = (np.diff(p.radial_edges) / 1e3)[alt_idx]

    # 1. cross-correlation over forcing periods 1-7
    g0 = wave_start + XCORR_WINDOW_PERIODS[0] * period
    g_mask = (time >= g0) & (time <= min(wave_start + XCORR_WINDOW_PERIODS[1] * period, wave_end))
    g_idx, g_times = np.where(g_mask)[0], time[g_mask]
    wf_g = np.array([pert(g_idx, z) for z in alt_idx])
    xlag = np.zeros(len(alt_idx))
    for i in range(1, len(alt_idx)):
        xlag[i] = xcorr_lag(wf_g[0], wf_g[i], g_times, period)
    xlag = np.maximum.accumulate(xlag)  # non-decreasing with altitude

    # 2. two-cycle window at the reference altitude, shifted by the first-pass lags
    f_mask = (time >= g0) & (time <= wave_end)
    crossings = positive_zero_crossings(pert(np.where(f_mask)[0], alt_idx[0]), time[f_mask])
    cycle = TARGET_CYCLE if len(crossings) >= 3 else max(2, len(crossings))
    c_start = crossings[cycle - 2]
    c_end = crossings[cycle] if cycle < len(crossings) else c_start + 2 * period
    w_start, w_end = c_start + xlag * period, c_end + xlag * period
    a_mask = (time >= w_start.min()) & (time <= min(w_end.max(), time[-1]))
    a_idx, a_times = np.where(a_mask)[0], time[a_mask]
    t_periods = (a_times - wave_start) / period
    wf = np.array([np.where((a_times >= s) & (a_times <= e), pert(a_idx, z), np.nan)
                   for z, s, e in zip(alt_idx, w_start, w_end)])

    # 3. constrained RMS alignment
    lag = np.zeros(len(alt_idx))
    rms = np.zeros(len(alt_idx))
    for i in range(1, len(alt_idx)):
        lag[i], rms[i] = optimal_lag(wf[0], wf[i], t_periods, xlag[i])

    lag_err = np.full(len(alt_idx), (time[1] - time[0]) / period)
    lag_err[0] = 0.0

    # 4. lambda_z
    lam = {"full": vertical_wavelength(alts, lag, lag_err, alt_err)}
    low = alts <= SPLIT_ALT_KM
    lam["lower"] = vertical_wavelength(alts[low], lag[low], lag_err[low], alt_err[low])
    lam["upper"] = vertical_wavelength(alts[~low], lag[~low], lag_err[~low], alt_err[~low])
    return dict(column=column, altitudes=alts, cell_width_km=alt_err, phase_lag=lag, phase_lag_xcorr=xlag,
                phase_lag_unc=lag_err, rms_residual=rms, period=float(period), wave_start=float(wave_start),
                window_start_s=float(c_start), window_end_s=float(c_end), wavelengths=lam,
                waveforms=wf, time_in_periods=t_periods)

# ------------------------------------------------------------------ one run
def scan_columns(run, n_azi: int) -> Tuple[int, List[int], List[float], np.ndarray]:
    """(centre column, scanned columns, their offsets in km at 230 km, forced columns); 1D: column 0."""
    if n_azi == 1:
        return 0, [0], [0.0], np.array([0])
    osc = run.compute_osc_cols()
    centre = int((osc[0] + osc[-1]) / 2)
    n_wedge = osc[-1] - osc[0] + 1
    cell_km = np.deg2rad(360.0 / n_azi) * (float(run.params.mars_radius) + OFFSET_REFERENCE_ALT_KM)
    offsets = sorted({int(round(f * n_wedge)) for f in COLUMN_FRACTIONS})
    return centre, [centre + o for o in offsets], [o * cell_km for o in offsets], osc

def run_phase_lags(run, n_azi: int, background: str) -> Dict[str, Any]:
    """Centre-column lags (the figure) and the lambda_z of every scanned column (the quoted values)."""
    bg = background_profiles(run, background)
    centre, cols, off_km, osc = scan_columns(run, n_azi)
    results = [column_phase_lags(run, bg["density"], c) for c in cols]
    return dict(centre=results[cols.index(centre)], columns=results, offsets_cells=[c - centre for c in cols],
                offsets_km=off_km, centre_column=centre, forced_columns=osc, background=background,
                background_window=bg["window"])

def column_summary(lam_by_column: Dict[str, np.ndarray], is_centre: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Per segment: centre-column value and mean / std (ddof 1) / range over the scanned columns."""
    out = {}
    for seg in SEGMENTS:
        vals, errs = lam_by_column[f"lambda_{seg}_km"], lam_by_column[f"lambda_{seg}_err_km"]
        out[seg] = dict(centre_column=float(vals[is_centre][0]), centre_odr_err=float(errs[is_centre][0]),
                        mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
                        min=float(vals.min()), max=float(vals.max()), median_odr_err=float(np.median(errs)),
                        n_columns=int(vals.size))
    return out


# --- Horizontal phase lag and lambda_h, averaged edges (Figure 6b, Table 4) -------------------------------------------
# Physical constants and analysis parameters (as the original)
OMEGA = 9.5e-3  # rad/s
WAVE_PERIOD = 2 * np.pi / OMEGA
MARS_RADIUS = 3390e3  # meters
MAX_DISTANCE_KM = 300
REFERENCE_ALTITUDE_KM = 230
def shift_with_mask(data, mask, lag_samples):
    """Shift data and mask arrays by lag_samples."""
    if abs(lag_samples) >= len(data):
        return None, None
    if lag_samples > 0:
        pad = np.zeros(lag_samples, dtype=data.dtype)
        pad_mask = np.ones(lag_samples, dtype=bool)
        return np.concatenate([data[lag_samples:], pad]), np.concatenate([mask[lag_samples:], pad_mask])
    if lag_samples < 0:
        pad = np.zeros(-lag_samples, dtype=data.dtype)
        pad_mask = np.ones(-lag_samples, dtype=bool)
        return np.concatenate([pad, data[:lag_samples]]), np.concatenate([pad_mask, mask[:lag_samples]])
    return data.copy(), mask.copy()


def horizontal_phase_lags(processor, label, n_azi):
    """Sections 2 (3-pass phase lag) of the original for one run; returns its result dictionary."""
    sim = {"label": label, "n_azi": n_azi}
    # Get parameters
    time = processor.params.time
    radial_cells = processor.params.radial_cells
    wave_start = processor.params.start_step_wave * processor.params.timestep
    wave_end = processor.params.final_step_wave * processor.params.timestep
    bg = processor.get_background_profiles()
    r_idx = np.argmin(np.abs(radial_cells - REFERENCE_ALTITUDE_KM))

    # Get wedge edges
    osc_cols = processor.compute_osc_cols()
    jL = int(osc_cols[0])
    jR = int(osc_cols[-1])
    center_col = int((jL + jR) / 2)

    # Detect wave period
    wave_mask = (time >= wave_start) & (time <= wave_end)
    wave_indices = np.where(wave_mask)[0]
    density_ts = processor.density_data[wave_indices, r_idx, center_col]
    perturbation = (density_ts - bg["density"][r_idx]) / bg["density"][r_idx] * 100
    period = analysis_period(detect_wave_period(time[wave_mask], perturbation)[0], processor.params)

    # Compute horizontal resolution
    azi_edges_rad = np.deg2rad(processor.params.azi_edges)
    d_phi_km = np.mean(np.diff(azi_edges_rad)) * (MARS_RADIUS + REFERENCE_ALTITUDE_KM * 1000) / 1000.0

    # Generous window
    generous_start = wave_start + 1 * period
    generous_end = min(wave_start + 7 * period, wave_end)
    generous_mask = (time >= generous_start) & (time <= generous_end)
    generous_times = time[generous_mask]
    generous_indices = np.where(generous_mask)[0]

    # Extract and average LEFT+RIGHT waveforms
    num_steps = int(np.ceil(MAX_DISTANCE_KM / d_phi_km))
    num_azimuth = processor.density_data.shape[2]

    waveforms = []
    distances = []

    for step in range(num_steps + 1):
        left_col = jL - step
        right_col = jR + step

        if left_col >= 0 and right_col < num_azimuth:
            left_dens = processor.density_data[generous_indices, r_idx, left_col]
            right_dens = processor.density_data[generous_indices, r_idx, right_col]
            avg_dens = (left_dens + right_dens) / 2.0
            pert = (avg_dens - bg["density"][r_idx]) / bg["density"][r_idx] * 100
            waveforms.append(pert)
            distances.append(step * d_phi_km)

    waveforms = np.array(waveforms)
    distances = np.array(distances)

    if np.isnan(waveforms).any():
        raise ValueError(f"NaNs in waveforms for {sim['label']}")

    # PASS 1: Cross-correlation
    dt_step = generous_times[1] - generous_times[0]
    max_lag_samples = int(1.5 * period / dt_step)
    ref_norm = (waveforms[0] - np.mean(waveforms[0])) / np.std(waveforms[0])

    phase_delays = np.zeros(len(distances))
    for i in range(1, len(distances)):
        wf_norm = (waveforms[i] - np.mean(waveforms[i])) / np.std(waveforms[i])
        xcorr = np.correlate(wf_norm, ref_norm, mode="full")
        lags = np.arange(-len(ref_norm) + 1, len(ref_norm))
        center = len(ref_norm) - 1
        search_slice = slice(max(0, center - max_lag_samples), min(len(xcorr), center + max_lag_samples))
        peak_idx = search_slice.start + np.argmax(xcorr[search_slice])
        phase_delays[i] = abs(lags[peak_idx] * dt_step / period)
        if phase_delays[i] < phase_delays[i - 1]:
            phase_delays[i] = phase_delays[i - 1]

    # PASS 2: Adaptive windowing
    extended_end = min(wave_start + 6 * period, time[-1])
    wave_mask_full = (time >= generous_start) & (time <= extended_end)
    wave_times_full = time[wave_mask_full]
    wave_indices_full = np.where(wave_mask_full)[0]

    ref_left = processor.density_data[wave_indices_full, r_idx, jL]
    ref_right = processor.density_data[wave_indices_full, r_idx, jR]
    ref_pert_full = ((ref_left + ref_right) / 2.0 - bg["density"][r_idx]) / bg["density"][r_idx] * 100

    zero_crossings = []
    for i in range(1, len(ref_pert_full)):
        if ref_pert_full[i - 1] < 0 and ref_pert_full[i] >= 0:
            frac = -ref_pert_full[i - 1] / (ref_pert_full[i] - ref_pert_full[i - 1])
            zero_crossings.append(wave_times_full[i - 1] + frac * (wave_times_full[i] - wave_times_full[i - 1]))
    zero_crossings = np.array(zero_crossings)

    target_cycle = 3 if len(zero_crossings) >= 2 else max(2, len(zero_crossings))
    cycle_start = zero_crossings[target_cycle - 2] if len(zero_crossings) >= target_cycle - 1 else generous_start
    cycle_end = zero_crossings[target_cycle] if target_cycle < len(zero_crossings) else cycle_start + 2 * period

    window_starts = cycle_start + phase_delays * period
    window_ends = cycle_end + phase_delays * period
    global_start = window_starts.min()
    global_end = min(window_ends.max(), time[-1])

    global_mask = (time >= global_start) & (time <= global_end)
    global_times = time[global_mask]
    global_indices = np.where(global_mask)[0]

    waveforms_masked = []
    waveforms_mask = []

    for i in range(len(distances)):
        step = i
        left_col = jL - step
        right_col = jR + step

        if left_col >= 0 and right_col < num_azimuth:
            left_dens = processor.density_data[global_indices, r_idx, left_col]
            right_dens = processor.density_data[global_indices, r_idx, right_col]
            avg_dens = (left_dens + right_dens) / 2.0
            pert = (avg_dens - bg["density"][r_idx]) / bg["density"][r_idx] * 100

            if np.isnan(pert).any():
                raise ValueError(f"NaNs in masked window for {sim['label']}")

            local_mask = (global_times >= window_starts[i]) & (global_times <= window_ends[i])
            waveforms_masked.append(pert)
            waveforms_mask.append(~local_mask)

    waveforms_masked = np.array(waveforms_masked)
    waveforms_mask = np.array(waveforms_mask)

    # PASS 3: 2-stage RMS optimization
    dt_periods = (time[1] - time[0]) / period
    rms_optimal_lags = np.zeros(len(distances))

    for i in range(1, len(distances)):
        ref_mask = waveforms_mask[0]
        target_mask = waveforms_mask[i]
        ref_valid = ~ref_mask
        target_valid = ~target_mask

        if np.sum(ref_valid) < 10 or np.sum(target_valid) < 10:
            rms_optimal_lags[i] = phase_delays[i]
            continue

        ref_data = waveforms_masked[0]
        target_data = waveforms_masked[i]

        ref_std = np.std(ref_data[ref_valid])
        target_std = np.std(target_data[target_valid])
        if ref_std == 0 or target_std == 0:
            raise ValueError(f"Zero std for {sim['label']}")

        ref_mean = np.mean(ref_data[ref_valid])
        target_mean = np.mean(target_data[target_valid])
        ref_n = (ref_data - ref_mean) / ref_std
        target_n = (target_data - target_mean) / target_std

        # Stage 1: Coarse
        search_min = max(0, phase_delays[i] - 0.2)
        search_max = phase_delays[i] + 0.2
        test_lags = np.linspace(search_min, search_max, 80)
        rms_vals = np.full_like(test_lags, np.inf, dtype=float)

        for j, shift in enumerate(test_lags):
            lag_samples = int(round(shift / dt_periods))
            shifted, shifted_mask = shift_with_mask(target_n, target_mask, lag_samples)
            if shifted is None:
                continue
            both_valid = (~ref_mask) & (~shifted_mask)
            if np.sum(both_valid) >= 10:
                rms_vals[j] = np.sqrt(np.mean((ref_n[both_valid] - shifted[both_valid]) ** 2))

        coarse_idx = int(np.argmin(rms_vals))
        coarse = test_lags[coarse_idx]

        # Stage 2: Fine
        refine_min = max(search_min, coarse - 0.05)
        refine_max = min(search_max, coarse + 0.05)
        refine_lags = np.linspace(refine_min, refine_max, 80)
        refine_rms = np.full_like(refine_lags, np.inf, dtype=float)

        for j, shift in enumerate(refine_lags):
            lag_samples = int(round(shift / dt_periods))
            shifted, shifted_mask = shift_with_mask(target_n, target_mask, lag_samples)
            if shifted is None:
                continue
            both_valid = (~ref_mask) & (~shifted_mask)
            if np.sum(both_valid) >= 10:
                refine_rms[j] = np.sqrt(np.mean((ref_n[both_valid] - shifted[both_valid]) ** 2))

        rms_optimal_lags[i] = refine_lags[int(np.argmin(refine_rms))]

    if np.isnan(rms_optimal_lags).any():
        raise ValueError(f"NaNs in rms_optimal_lags for {sim['label']}")

    return {
        "label": sim["label"],
        "n_azi": n_azi,
        "distances": distances,
        "phase_lags": rms_optimal_lags,
        "dt_periods": dt_periods,
        "d_phi_km": d_phi_km,
        "period_s": period,
    }


def linear_func(B, x):
    """Linear model: y = B[0] + B[1]*x"""
    return B[0] + B[1] * x


def fit_wavelength(res):
    """Section 4 of the original (ODR fit of lag against distance) for one run's result."""
    n_azi = res["n_azi"]
    distances = res["distances"]
    phase_lags = res["phase_lags"]
    dt_periods = res["dt_periods"]
    d_phi_km = res["d_phi_km"]

    # Apply mask
    mask = distances <= MAX_DISTANCE_KM
    x_data = distances[mask]
    y_data = phase_lags[mask]

    # Uncertainties
    x_err = d_phi_km / 2.0
    y_err = dt_periods

    # ODR fit
    linear_model = Model(linear_func)
    data = RealData(x_data, y_data, sx=x_err, sy=y_err)
    odr = ODR(data, linear_model, beta0=[0.0, 0.001])
    output = odr.run()

    intercept = output.beta[0]
    slope = output.beta[1]
    intercept_err = output.sd_beta[0]
    slope_err = output.sd_beta[1]

    wavelength = 1.0 / slope
    wavelength_err = slope_err / (slope**2)

    return {
        "n_azi": n_azi,
        "label": res["label"],
        "slope": slope,
        "slope_err": slope_err,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "wavelength_km": wavelength,
        "wavelength_err_km": wavelength_err,
        "n_points": int(mask.sum()),
    }


# --- S6 horizontal wavelength against the largest fitted distance (Section 3.4, SI Figure S4) -------------------------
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
def process_horizontal_at_altitude(processor, altitude_km, period, bg, time, wave_start, wave_end, direction="left",
                                   max_distance_km=MAX_DISTANCE_KM):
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
    num_steps = int(np.ceil(max_distance_km / d_phi_km))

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


# Retrievable phase-lag ceiling from the synthetic validation (wave periods).
CEILING_PERIODS = 0.68

# Below 300 km sweep finely; above 300 km step coarser. Actual list is trimmed
# to what the domain allows after we know the wedge edges and d_phi.
CANDIDATE_BASELINES = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800]

# Restrict the figure to the interpretable window (<= 800 km). The domain-edge
# probe (B ~ 9400 km) is a deliberately-broken sanity anchor -- it stays in the
# printed table but would blow the y-axis out to ~25000 km if plotted.
PLOT_CAP = 800

# Paul Tol high-contrast palette (colorblind-safe).
TOL_BLUE = "#004488"

# Journal-style rcParams (white background, small sans-serif, outward ticks);
# applied via rc_context so the seaborn theme set on chp import never leaks in.
JOURNAL_RC = {
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "0.15",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.top": False,
    "ytick.right": False,
}

def run_retrieval_at_max(processor, period, bg, time, wave_start, wave_end, d_phi_km, max_km):
    """Phase lags out to max_km from both source edges, combined; returns (distances, lags, temporal_unc, spatial_unc)."""
    rl = process_horizontal_at_altitude(processor, REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end,
                                        direction="left", max_distance_km=max_km)
    rr = process_horizontal_at_altitude(processor, REFERENCE_ALTITUDE_KM, period, bg, time, wave_start, wave_end,
                                        direction="right", max_distance_km=max_km)

    # Combine left + right exactly as production main() does.
    d = np.concatenate([rl["distances_km"], rr["distances_km"][1:]])
    l = np.concatenate([rl["phase_lags"], rr["phase_lags"][1:]])
    u = np.concatenate([rl["uncertainties"], rr["uncertainties"][1:]])
    s = np.full(len(d), d_phi_km)
    s[0] = 0.0
    return d, l, u, s

def fit_all(d, l, u, s):
    """Fit lambda_h over ALL supplied points; also return slope/intercept/max_lag."""
    lam, lam_err, n_pts, chi2 = compute_wavelength_with_uncertainty(d, l, u, s)
    valid = (l > 0.001) & (u > 0) & (s > 0)
    slope = intercept = max_lag = max_dist = np.nan
    if np.sum(valid) >= 3:
        slope, intercept, _, _ = odr_linregress(d[valid], l[valid], s[valid], u[valid])
        max_lag = l[valid].max()
        max_dist = d[valid].max()
    return lam, lam_err, int(n_pts), chi2, slope, intercept, max_lag, max_dist

def fit_over_cutoff(d, l, u, s, cutoff_km):
    """Fit lambda_h over points with distance <= cutoff_km (fit-window-only)."""
    mask = d <= cutoff_km
    return fit_all(d[mask], l[mask], u[mask], s[mask])

def split_left_right(d, l):
    """Split the combined production arrays back into (left, right) series.

    run_retrieval_at_max() concatenates [left, right[1:]], so the single index
    where distance decreases marks the left/right boundary.
    """
    step = np.where(np.diff(d) < 0)[0]
    k = int(step[0]) + 1 if step.size else len(d)
    return (d[:k], l[:k]), (d[k:], l[k:])

def plot_lag_points(ax, big_d, big_l, cutoff_km=300.0):
    """Panel (a) data points: marker shape = wedge side, fill = used/excluded."""
    (dL, lL), (dR, lR) = split_left_right(big_d, big_l)
    for dd, ll, mk, ms, side in ((dL, lL, "o", 3.5, "left"), (dR, lR, "^", 4.0, "right")):
        u = dd <= cutoff_km
        ax.plot(dd[u], ll[u], mk, ms=ms, color="0.15", ls="none", zorder=5,
                label=f"{side} of wedge")
        ax.plot(dd[~u], ll[~u], mk, ms=ms, mfc="white", mec="0.6", ls="none",
                zorder=4)
    # Proxy entry so the open (excluded) style is explained once for both shapes.
    ax.plot([], [], "o", ms=3.5, mfc="white", mec="0.6", ls="none",
            label=rf"open: excluded ($x > {cutoff_km:.0f}$ km)")

def make_figure_minimal(res, png_path, pdf_path):
    """Second, reduced version: only the essential content, direct labels.

    (a) Phase lags + the single adopted ODR fit (no deep-fit overlay).
    (b) Retrieved lambda_h vs baseline B, coupled sweep only (the re-fit-only
        sweep is indistinguishable -- stated in the caption, not plotted).
    Legends are limited to the two point styles in (a); everything else is
    labeled in place.
    """
    B = np.asarray(res["baselines"], dtype=float)
    keep = B <= PLOT_CAP
    B = B[keep]
    lam_c = np.asarray(res["coupled_lam"], dtype=float)[keep]
    err_c = np.asarray(res["coupled_err"], dtype=float)[keep]
    maxlag_c = np.asarray(res["coupled_maxlag"], dtype=float)[keep]
    slope_c = np.asarray(res["coupled_slope"], dtype=float)[keep]
    icpt_c = np.asarray(res["coupled_intercept"], dtype=float)[keep]
    big_d = np.asarray(res["big_d"], dtype=float)
    big_l = np.asarray(res["big_l"], dtype=float)

    i300 = int(np.argmin(np.abs(B - 300.0)))
    lam300, err300 = lam_c[i300], err_c[i300]
    crossed = B[np.isfinite(maxlag_c) & (maxlag_c >= CEILING_PERIODS)]
    ceil_cross = float(crossed.min()) if crossed.size else None

    mm = 1.0 / 25.4
    with plt.rc_context(JOURNAL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180 * mm, 80 * mm))
        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # ----- (a) phase lags + adopted fit only -----
        plot_lag_points(ax1, big_d, big_l)

        xl = np.linspace(0.0, 300.0, 50)
        yfit = slope_c[i300] * xl + icpt_c[i300]
        ax1.plot(xl, yfit, color=TOL_BLUE, lw=1.5, zorder=6)
        ax1.text(315.0, yfit[-1] - 0.06,
                 rf"$\lambda_h = {lam300:.0f} \pm {err300:.0f}$ km",
                 color=TOL_BLUE, fontsize=8, ha="left", va="center")

        ax1.axhline(CEILING_PERIODS, color="0.4", lw=0.9, ls=":", zorder=3)
        ax1.text(0.985, CEILING_PERIODS + 0.02,
                 rf"empirical benchmark ($\tau = {CEILING_PERIODS}\,P$)",
                 transform=ax1.get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=7, color="0.4")

        ax1.set_xlabel("Distance from source edge, $x$ (km)")
        ax1.set_ylabel(r"Phase lag, $\tau$ (wave periods)")
        ax1.legend(loc="upper left", handlelength=1.2, borderaxespad=0.4)
        ax1.text(-0.16, 1.0, "(a)", transform=ax1.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        # ----- (b) coupled sweep only, direct annotations -----
        if ceil_cross is not None:
            span_hi = B.max() * 1.04
            ax2.axvspan(ceil_cross, span_hi, color="0.93", zorder=0)
            ax2.text((ceil_cross + span_hi) / 2.0, 0.97,
                     "beyond benchmark range\n" + r"($\tau_\mathrm{max} > %.2f\,P$)" % CEILING_PERIODS,
                     transform=ax2.get_xaxis_transform(), ha="center", va="top",
                     fontsize=7, color="0.35")

        ax2.axhspan(lam300 - err300, lam300 + err300, color=TOL_BLUE, alpha=0.12,
                    zorder=1)
        ax2.axhline(lam300, color=TOL_BLUE, lw=0.8, alpha=0.7, zorder=1)

        ax2.errorbar(B, lam_c, yerr=err_c, fmt="o-", color="0.1", ms=4, lw=1.1,
                     elinewidth=0.9, capsize=2, zorder=4)
        ax2.plot([300.0], [lam300], "o", ms=9, mfc="none", mec=TOL_BLUE, mew=1.2,
                 zorder=5)
        ax2.annotate(rf"coupled fit: $\lambda_h = {lam300:.0f} \pm {err300:.0f}$ km",
                     xy=(300.0, lam300 + err300), xytext=(330.0, lam300 + 55.0),
                     fontsize=8, color=TOL_BLUE, ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=TOL_BLUE, lw=0.7,
                                     shrinkA=2, shrinkB=2))

        ax2.set_xlabel(r"Maximum fitted distance, $x_{\max}$ (km)")
        ax2.set_ylabel(r"Retrieved $\lambda_h$ (km)")
        ax2.text(-0.16, 1.0, "(b)", transform=ax2.transAxes, fontsize=10,
                 fontweight="bold", va="bottom")

        fig.tight_layout(w_pad=2.0)
        fig.savefig(png_path, dpi=400, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved {png_path} and {pdf_path}")
