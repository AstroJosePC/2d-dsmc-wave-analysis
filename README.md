# 2d-dsmc-wave-analysis

Analysis code for

> *Finite-Source Acoustic Waves Near a Mars-like Exobase* (JGR Planets), its figures and tables, and the
> Supporting Information Figures S2, S4–S6 and Tables S1, S3, S5.

The simulations (a 2D radial–azimuthal DSMC model of an atomic-oxygen atmosphere, forced at the lower boundary
over a ~1,900 km wide source) are not rerun here. The scripts start from the density and temperature fields the
solver wrote and repeat every analysis step after that.

## Quick start

```bash
mamba env create -f environment.yml
conda activate dsmc-wave-analysis
export PYTHONPATH=$PWD/analysis
# put the run folders in data/ (see data/README.md), then, from the repository root:
python figures/Figure_3_left_right_panel.py     # and the other scripts, in the order of the table below
```

Results are written under `outputs/` (`analysis/` for cached intermediate results, `figures/`, `tables/`). Set
`DSMC_DATA_PATH` or `DSMC_OUTPUT_PATH` to move the data or the outputs elsewhere.

## Layout

* `analysis/optimized_loader.py`: `OptimizedDSMCDataProcessor`, which loads a run folder (parameters, fields,
  forced columns, background profiles).
* `analysis/helper_funcs.py`: the analysis methods (growth, heating, lock-in attenuation, transport, vertical and
  horizontal phase lags) and the reference curves. Expensive results are cached in `outputs/analysis/` and reused.
* `figures/`: one script per figure or group of panels, and `Tables.py`.

## What each script makes

Run the scripts in this order; each needs only the data and the results of the scripts above it.

| Script | Makes |
|---|---|
| `Figure_3_left_right_panel.py` | **Figure 3** (S6 growth at the source centre and edges; heating) |
| `Figure_7_and_S2.py` | **Figure 7** (G_max against N_φ, Eq. 10 fit), `table_figure7_fit.csv`, **SI Figure S2** |
| `Figure_2.py` | **Figure 2** |
| `Figure_4_left_center_panel.py` | **Figure 4a, 4b** |
| `Figure_4_right_panel.py` | **Figure 4c** (lock-in coherent amplitude, S4–S6) |
| `Figure_5_left_center_panel.py` | **Figure 5a, 5b** |
| `Figure_5_right_panel.py` | **Figure 5c**, vertical wavelengths λ_z (`table_vertical_phase_lag_lambda_z_*.csv`) |
| `Figure_6_left_panel.py` | **Figure 6a** |
| `Figure_6_right_panel.py` | **Figure 6b**, per-run averaged-edge λ_h (`table_lambda_h_averaged.csv`) |
| `Figures_S4_S5_S6.py` | **SI Figures S4, S5, S6**; S6 λ_h = 450.4 ± 7.6 km (raw ODR error, x ≤ 300 km) |
| `Tables.py` | **Tables 1–4**, **SI Table S3**, the grid and forcing columns of **SI Tables S1 and S5** |

`Figure_5_right_panel.py --background azimean_preforcing` repeats Figure 5c with the other background (below);
the lags move by at most 0.008 periods and λ_z by at most 1.8 km.

## Two background definitions

Every perturbation is (n − n₀)/n₀, so the result depends on how the background n₀ is defined. Two definitions are
used, each where the paper uses it:

* **`azimean_preforcing`**: the azimuthal mean over the last 17 pre-forcing outputs. Used for growth (Figures 3
  and 7, Tables 2 and 4), lock-in attenuation (Figure 4c, Tables 3 and S3, Figures S5 and S6) and the transport
  profiles.
* **`mad_column0`**: azimuthal column 0 over the pre-forcing window with the smallest median absolute deviation
  (`OptimizedDSMCDataProcessor.get_background_profiles`). Used for Figures 2, 4a, 4b, 5, 6 and S4 and the λ_h
  values.

## Not reproduced here

* Figure 1 and SI Figure S1 (schematics);
* SI Figure S3 and SI Tables S2 and S4 (the independent reanalysis of Text S6, archived separately);
* the ±14 km on λ_h: its ±11 km statistical term (the raw ODR error after a synthetic-test calibration) and its
  ±9 km analysis-choice term come from Text S4;
* the Table 1 entries that are model inputs rather than solver parameters (density, temperature, cross-section,
  the lower-boundary mean free path).

## Citation

See `CITATION.cff`. Data: [10.5281/zenodo.18667491](https://doi.org/10.5281/zenodo.18667491).
