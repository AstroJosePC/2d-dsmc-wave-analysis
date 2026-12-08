# Collision model check: VHS (S1–S6) vs hard sphere (S0 = P26)

Prepared 2026-12-07 by Jose Perez Chavez for Dr. Boxe. This folder is self-contained: the two scripts, the data they need, and the outputs they made.

## Finding

The DSMC solver writes the mean free path λ of every output cell. Inverting the hard-sphere relation, σ = 1/(√2 n λ), recovers the cross section the solver actually used in each cell. Fitting σ(T) = σ(273 K) (273 K / T)^(ω − 1/2) against the cell kinetic temperature gives:

| Run | Results folder (ArchiveSims) | Grid | Fitted ω | σ(273 K) [m²] | rms ln residual |
|---|---|---|---|---|---|
| S0 = P26 (`1D_5p`) | `Results_20250326_133319.916` | 1-D radial | **0.50000** | 4.50000e-20 | 7e-15 |
| S1 | `Results_20240719_003802.440` | 128 azimuthal | 0.66960 | 4.5003e-20 | 2.1e-4 |
| S2 | `Results_20240719_025013.785` | 256 | 0.66960 | 4.5003e-20 | 2.0e-4 |
| S3 | `Results_20240719_025200.987` | 384 | 0.66959 | 4.5003e-20 | 2.0e-4 |
| S4 | `Results_20240722_034301.982` | 512 | 0.66929 | 4.5003e-20 | 2.3e-4 |
| S5 | `Results_20240722_040346.456` | 640 | 0.66927 | 4.5003e-20 | 2.3e-4 |
| S6 | `Results_20240722_041906.318` | 1024 | 0.66926 | 4.5003e-20 | 2.3e-4 |

- **S1–S6 fit a viscosity index of 0.669–0.670.** That is VHS atomic O with ω = 0.67 and σ_ref = 4.5×10⁻²⁰ m² at 273 K, to within the cell-averaging error (~2×10⁻⁴).
- **P26 = S0 (`Results_20250326_133319.916`) fits exactly 0.5.** σ is constant at 4.5×10⁻²⁰ m², which is a hard sphere.
- At 270 K the VHS gas has a Chapman–Enskog viscosity 1.18 times the hard-sphere value with the same 4.5×10⁻²⁰ m² (panel c of the figure; column `mu_ratio_vs_HS_270K` of the table).

Two points about provenance:

- **"Collision Type: 1" in the run files does not identify the model.** Line 19 of every `Info/Simulation_Parameters.ascii` (copies are in `data/cell_fields/*/Info/`) reads `Collision Type: 1`, followed by `Species 1: O / Species 2: O / Energy: Thermal`. It is only the index of the O–O collision pair. It is the same in all seven runs, including the hard-sphere S0.
- **The nearest committed solver source is MarsAtmos commit c7420f78 (2024-06-21).** That is the last commit before the July 2024 runs. In it, thermal O has `visc_exp = 0.67` and `ref_xsec = 4.5e-20`, thermal collisions always use the VHS cross section, and there is no hard-sphere option. The repository does not record which commit built the 2024 binaries, so c7420f78 is the nearest one, not a record. The code state of the March 2025 hard-sphere run is not in git; its hard-sphere status rests on its own output (S0 above).

Note for the manuscript: rev6 SI Text S1 and main-text Table 1 call the 2-D runs hard sphere, while SI Text S5 says VHS with ω = 0.67. The numbers above support Text S5 for S1–S6.

## Files

| Path | What it is |
|---|---|
| `outputs/figure_si_collision_xsec_member_N50.pdf`, `.png` | SI figure. (a) recovered σ vs T; (b) departure from each run's nominal law, ×10⁴; (c) viscosity relative to the hard sphere |
| `outputs/table_si_collision_xsec_member_N50.csv`, `.tex` | SI table: fitted ω, σ(273 K), T range, residuals, cell counts and viscosity ratios per run |
| `outputs/compute_collision_xsec.log` | Log of the full-data fit that made the caches |
| `scripts/compute_collision_xsec.py` | Per-cell σ = 1/(√2 n λ) and the log-space least-squares fit for ω, per run. It uses cells with ≥ 50 computational particles |
| `scripts/collision_xsec_si.py` | Builds the table and the figure from the fit caches |
| `scripts/dsmclib/` | Small stand-in for the repository package these scripts import: run lookup, output paths, `squeeze_species`, and the figure style with its fonts (SIL Open Font License, files included) |
| `data/full_data_fits/cache/collision_xsec_S{0..6}_member_N50.npz` | The fit results and per-temperature-bin statistics from the complete run outputs (all cells, all times). These are what the figure and table were drawn from |
| `data/cell_fields/<Results folder>/macro_*.npy` | Per-cell mean free path, number density, kinetic temperature and particle count, for rerunning the fit |
| `data/cell_fields/subsample_manifest.json` | Which columns and times were kept from each run |

**About the per-cell data.** The complete fields are 0.9–4.7 GB per run, so S1–S6 are a subsample: all 75 altitudes, every second of the 1480 outputs, and three azimuth columns (column 0, the forcing-wedge centre, and the column halfway between). S0 is complete (723 outputs × 80 altitudes). S1–S3 are one ensemble member, not the 10-member mean, because averaging n and λ before inverting biases σ. S1–S5 come from the single-run `macro_grids_data.pkl`, and S6 and S0 from the run's `.npy` fields. Values are unchanged float64.

## How to rerun

Python 3 with numpy, scipy and matplotlib. Tested 2026-12-07 with Python 3.12, numpy 2.5, scipy 1.18 and matplotlib 3.11. Run from this folder:

```bash
python scripts/compute_collision_xsec.py   # fit the bundled per-cell data   -> rerun/cache/
python scripts/collision_xsec_si.py        # table + figure from those fits  -> rerun/tables/, rerun/figures/
```

On the bundled subsample this gives ω = 0.50000 for S0 (exact) and 0.6685–0.6690 for S1–S6. The full-data values in the table are 0.6693–0.6696. The ~0.001 difference comes from which cells are included, not from the model.

To redraw the original table and figure from the full-data fits:

```bash
mkdir -p rerun_full && cp -r data/full_data_fits/cache rerun_full/
DSMC_OUTPUT_ROOT=rerun_full python scripts/collision_xsec_si.py   # -> rerun_full/tables/, rerun_full/figures/
```

The table written this way is byte-identical to `outputs/table_si_collision_xsec_member_N50.csv` and `.tex` (checked 2026-12-07). The scripts never overwrite an existing figure or table: a taken name gets a `_v2`, `_v3` … suffix.

The two scripts are copied unchanged from `dsmc_analyzer/refactored/campaigns/s1_s6_azimuthal/`, where they were still uncommitted on 2026-12-07. Only the `dsmclib` stand-in differs from the repository.
