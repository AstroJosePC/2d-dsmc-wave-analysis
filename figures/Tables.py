"""
Tables 1-4 and SI Tables S1, S3 and S5
    Table 1, SI Tables S1 and S5 (grid and forcing columns): read from each run's Info/Simulation_Parameters.ascii
        and forced_columns.txt. Cell widths are arc lengths of one azimuthal cell at r0 (Delta0) and at 230 km
        (Delta230); the source width is the number of forced cells times Delta0.
    Table 2: growth factor c = ln G(230 km) and exponential slope (S6 centre and edge columns, P26, T23) and the
        heating gradient d<dT>/dz in K/H0 (as Figure_3_left_right_panel.py).
    SI Table S3: lock-in attenuation length L_att with bootstrap and cycle-to-cycle uncertainty, S2-S6.
    Table 3: lateral structure of the S6 wave packet at ~150, ~230 and ~320 km.
    Table 4: per-run resolution metrics; needs outputs/tables/table_lambda_h_averaged.csv from
        Figure_6_right_panel.py.
Writes outputs/tables/{table1_s1_s5_run_configuration, table2_growth_and_heating_S6,
table_s3_lockin_attenuation_azimean_preforcing, table3_lateral_structure_S6, table4_resolution}.csv.
"""

import csv

import numpy as np
import pandas as pd

from helper_funcs import (DEFAULT_N_BOOT, DEFAULT_SEED, DEFAULT_SNR_CUT, GROWTH_RECIPE, radial_growth_reference, T23_SLOPE_K_H, TIAN_FIG3_ALTITUDES, TIAN_FIG3_GROW, attenuation_table,
                          cached_growth, cached_lockin_reduction, cached_temperature_last_cycle,
                          cached_transport_profiles, centre_and_edge_growth, exponential_growth_slope,
                          fit_inverse_n, gmax_table, group_heating_slopes, heating_slope, last_cycle_profiles,
                          output_dir, run_path)

RUNS = ("P26", "S1", "S2", "S3", "S4", "S5", "S6")
LAMBDA_H_KM = None  # set from primary averaged-edge S6 result below
EXOBASE_ALT_KM = 230.0
ATTENUATION_ALTITUDES_KM = (150.0, 230.0, 320.0)
TABLES = output_dir("tables")


# --- Table 1, SI Tables S1 and S5 -------------------------------------------------------------------------------------
def info(path):
    """Simulation_Parameters.ascii as {key: value string}."""
    out = {}
    for line in (path / "Info" / "Simulation_Parameters.ascii").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out.setdefault(k.strip(), v.strip())
        elif "Injection Width" in line:
            out["Wave Horizontal Injection Width"] = line.split("Width")[1].strip()
    return out


def number(s):
    return float(s.split()[0])


rows = []
for name in RUNS:
    path = run_path(name)
    p = info(path)
    n_phi = int(number(p["Number of Azimuth Cells"]))
    planet_km = number(p["Radius"])
    r0_km = number(p["Lower Radial Boundary of Grid"])
    dphi = 2 * np.pi / n_phi if n_phi > 1 else np.nan  # the 1D radial run has one azimuthal cell
    forced = np.atleast_1d(np.loadtxt(path / "forced_columns.txt", dtype=int))
    dt = number(p["Time Step"])
    omega = number(p["Wave Injection Frequency"])
    start, end = int(number(p["Start Step of Wave Injection"])), int(number(p["End Step of Wave Injection"]))
    rows.append({
        "run": name, "n_phi": n_phi, "n_radial": int(number(p["Number of Radial Cells"])),
        "total_cells": int(number(p["Total Number of Cells"])), "dphi_deg": np.degrees(dphi),
        "cell_width_r0_km": dphi * r0_km, "cell_width_230_km": dphi * (planet_km + EXOBASE_ALT_KM),
        "forced_cells_info": p.get("Wave Horizontal Injection Width", ""),
        "forced_cells": int(forced.size) if n_phi > 1 else 1,
        "source_width_km": forced.size * dphi * r0_km if n_phi > 1 else np.nan,
        "source_width_deg": np.degrees(forced.size * dphi) if n_phi > 1 else np.nan,
        "planet_radius_km": planet_km, "planet_mass_kg": number(p["Mass"]), "r0_km": r0_km, "species": p["Name"],
        "particle_weight": number(p["Particle Weight"]), "time_step_s": dt,
        "total_steps": int(number(p["Number of Total Simulations Steps"])), "forcing_period_s": 2 * np.pi / omega,
        "forcing_amplitude": number(p["Wave Injection Amplitude"]), "forcing_start_step": start,
        "forcing_end_step": end, "forcing_onset_s": start * dt, "forcing_duration_s": (end - start) * dt,
    })
cfg = pd.DataFrame(rows)
cfg.to_csv(TABLES / "table1_s1_s5_run_configuration.csv", index=False, float_format="%.6g")
print(cfg[["run", "n_phi", "total_cells", "dphi_deg", "cell_width_r0_km", "cell_width_230_km", "forced_cells",
           "source_width_km", "particle_weight", "forcing_period_s", "forcing_onset_s", "forcing_duration_s"]]
      .to_string(index=False, float_format="%.4g"), "\n")

# --- Table 2 ----------------------------------------------------------------------------------------------------------
growth_summary = centre_and_edge_growth(cached_growth("S6", **GROWTH_RECIPE), n_last_peaks=2)
temp_s6 = cached_temperature_last_cycle("S6")
temp_1d = cached_temperature_last_cycle("P26")
g_tian = exponential_growth_slope(TIAN_FIG3_ALTITUDES, TIAN_FIG3_GROW)
radial_z, radial_g = radial_growth_reference()
g_1d = exponential_growth_slope(radial_z, radial_g)
s6_heat = group_heating_slopes(temp_s6)
col_1d = int(temp_1d["azimuthal_indices"][0])
heat_1d = heating_slope(temp_1d["altitudes"], temp_1d["temp_last_cycle"][col_1d])
c_ref, h_ref = g_1d["c_at_target"], heat_1d["slope_K_H"]


def table2_row(geometry, columns, g, slope, ci, n):
    return {"geometry": geometry, "columns": columns, "c_150_230": g["c_at_target"],
            "c_vs_radial_pct": 100.0 * (g["c_at_target"] / c_ref - 1.0), "exp_slope_km": g["slope_km"],
            "exp_r2": g["r2"], "dTdz_K_per_H0": slope, "ci95_K_per_H0": ci,
            "dTdz_vs_radial_pct": 100.0 * (slope / h_ref - 1.0), "n_points": n}


table2 = pd.DataFrame([
    table2_row("1D Cartesian (T23)", "-", g_tian, T23_SLOPE_K_H, np.nan, np.nan),
    table2_row("1D radial (P26)", str([col_1d]), g_1d, h_ref, heat_1d["ci_half_K_H"], heat_1d["n"]),
    *[table2_row(f"2D {grp} (S6)", str(growth_summary["columns"][grp]),
                 exponential_growth_slope(growth_summary["altitudes"], growth_summary[grp]),
                 s6_heat[grp]["slope_K_H"], s6_heat[grp]["ci_half_K_H"], s6_heat[grp]["n"]) for grp in ("center", "edge")],
])
table2.to_csv(TABLES / "table2_growth_and_heating_S6.csv", index=False, float_format="%.4f")
print(table2.to_string(index=False, float_format="%.4f"), "\n")

# --- SI Table S3 ------------------------------------------------------------------------------------------------------
s3_rows = []
for name in ("S2", "S3", "S4", "S5", "S6"):
    s3_rows += attenuation_table(cached_lockin_reduction(name), ATTENUATION_ALTITUDES_KM, snr_cut=DEFAULT_SNR_CUT,
                                 max_distance_km=400.0, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED)
with (TABLES / "table_s3_lockin_attenuation_azimean_preforcing.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(s3_rows[0]))
    writer.writeheader()
    writer.writerows(s3_rows)
for r in s3_rows:
    print(f"{r['run']:4} {r['altitude_km']:6.1f} km: L_att {r['L_att_km']:6.1f} +- {r['sigma_L_total_km']:5.1f} km, "
          f"n {r['n_points']:3d}, R^2 {r['r_squared']:.4f}")
s3 = pd.DataFrame(s3_rows)
print()

# --- Table 3 ----------------------------------------------------------------------------------------------------------
PLATEAU_MAX_S_KM = -400.0


def first_crossing(s, a, level):
    """s where a first falls below `level`, scanning outward (increasing s) from the deep interior."""
    i = int(np.where(a < level)[0][0])
    return float(np.interp(level, [a[i], a[i - 1]], [s[i], s[i - 1]]))


red = cached_lockin_reduction("S6")
tr = cached_transport_profiles("S6")
radial, A, s_all = red["radial_cells"], np.abs(red["Z_sym"]), red["s_km"]
period = float(tr["wave_period_s"])
s3_s6 = s3[s3["run"] == "S6"]
rows = []
for target in ATTENUATION_ALTITUDES_KM:
    zi = int(np.argmin(np.abs(radial - target)))
    order = np.argsort(s_all[zi])
    s, a = s_all[zi][order], A[zi][order]
    plateau = float(a[s <= PLATEAU_MAX_S_KM].mean())
    ti = int(np.argmin(np.abs(tr["altitude_km"] - radial[zi])))
    mfp_km = float(tr["mean_free_path_m"][ti]) / 1e3
    r = s3_s6.iloc[int(np.argmin(np.abs(s3_s6["altitude_km"].to_numpy() - radial[zi])))]
    rows.append({
        "target_altitude_km": target, "altitude_km": float(radial[zi]), "interior_plateau": plateau,
        "edge_A_c0": float(r["A_edge_interp"]), "edge_over_plateau": float(r["A_edge_interp"]) / plateau,
        "width_90_10_km": first_crossing(s, a, 0.1 * plateau) - first_crossing(s, a, 0.9 * plateau),
        "mean_free_path_km": mfp_km, "L_att_km": float(r["L_att_km"]), "sigma_L_total_km": float(r["sigma_L_total_km"]),
        "delta_km": np.sqrt(float(tr["nu_vhs_m2s"][ti]) * period / np.pi) / 1e3,
        "random_walk_km": np.sqrt(mfp_km * 1e3 * float(tr["thermal_speed_ms"][ti]) * period) / 1e3,
        "L_att_over_H0": float(r["L_att_km"]) / 40.0, "points_above_3sigma": int(r["n_points"]),
    })
table3 = pd.DataFrame(rows)
table3.to_csv(TABLES / "table3_lateral_structure_S6.csv", index=False, float_format="%.4f")
print(table3.to_string(index=False, float_format="%.3f"), "\n")

# --- Table 4 ----------------------------------------------------------------------------------------------------------
two_d = cfg[cfg["run"] != "P26"].set_index("run")
lam = pd.read_csv(TABLES / "table_lambda_h_averaged.csv").set_index("run")
LAMBDA_H_KM = float(lam.loc["S6", "lambda_h_km"])
s3_230 = s3[s3["target_altitude_km"] == EXOBASE_ALT_KM].set_index("run")
gmax = gmax_table(last_cycle_profiles()).set_index("Simulation")
g_inf = float(fit_inverse_n(gmax["N_phi"], gmax["G_max"])[0][0])
rows = []
for name, c in two_d.iterrows():
    g = float(gmax.loc[name, "G_max"])
    l_att = s3_230["L_att_km"].get(name, np.nan)
    rows.append({
        "run": name, "n_phi": int(c["n_phi"]), "delta0_km": c["cell_width_r0_km"], "delta230_km": c["cell_width_230_km"],
        "cells_per_lambda_h": LAMBDA_H_KM / c["cell_width_r0_km"], "delta0_over_lambda_h": c["cell_width_r0_km"] / LAMBDA_H_KM,
        "lambda_h_averaged_km": lam["lambda_h_km"].get(name, np.nan),
        "lambda_h_excess_vs_primary_S6_pct": 100 * (lam["lambda_h_km"].get(name, np.nan) / LAMBDA_H_KM - 1),
        "lambda_h_excess_vs_S6_fit_pct": lam["excess_vs_S6_percent"].get(name, np.nan),
        "G_max": g, "G_max_vs_G_inf_pct": 100 * (g / g_inf - 1), "G_inf": g_inf, "L_att_230_km": l_att,
        "sigma_L_att_230_km": s3_230["sigma_L_total_km"].get(name, np.nan) if np.isfinite(l_att) else np.nan,
    })
table4 = pd.DataFrame(rows)
table4.to_csv(TABLES / "table4_resolution.csv", index=False, float_format="%.4f")
print(table4.to_string(index=False, float_format="%.2f"))
print(f"\nSaved the tables in {TABLES}")
