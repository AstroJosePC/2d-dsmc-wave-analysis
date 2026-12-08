# Uncertainty support for the horizontal wavelength (SI Text S4)

Prepared 2026-12-07 by Jose Perez Chavez for Dr. Boxe. This folder backs the synthetic injection-recovery and S6 sensitivity numbers in `phase_lag_reviewer_QA.md` (2026-07-08). It holds the scripts, the saved outputs, and the minimal S6 data the S6 scripts need. All of this work was done in July 2026 and none of it is in git.

## Two caveats before citing

1. **The ~70% 2-D Fourier error is from a different geometry.** `test_2dfft_robustness.py` tests a *vertical* toy field: z = 100–300 km on 100 points, true λ = 50 km, P = 600 s, noise 0.5 of the amplitude, 100 noise realizations. It does not test the 311 km *horizontal* window that the SI sentence describes. The "only ~0.7 wavelength inside the 311 km aperture" reasoning in the QA (§P3, checklist item 12) was never run as its own test.
2. **The analysis-choice (window/construction) term is ±8 km in one place and ±9 km in another.** The QA §5 error-budget table lists "Fit-window / construction systematic" as **±8 km**. The recommended statement in the same section uses **± 9 (syst.)**. The basis for both is the same: the nested-baseline spread 442–459 km for B = 200–311 km, and the left-only vs right-only fits, 443.6 vs 458.7 km.

## Where each number comes from

| QA number | Script | Saved output | Rerun from this folder (2026-12-07) |
|---|---|---|---|
| Mechanism ablation at 350 km, SNR 40, 300 km baseline: xcorr seeds alone +51.0%, production +11.5%, ±0.5 P window −0.1%, oracle seed 0.0%, projection 0.0%, baseline ≤ 150 km −0.1%; clamp effect at 650 km, SNR 5: −2.65% vs −1.53% (§1, §S5, §P13) | `synthetic_phase_lag_ablation.py` | `saved_outputs/synthetic_phase_lag_ablation_full.log` (the 2026-07-08 run the QA quotes), `synthetic_phase_lag_ablation_results.npz` and `.png` (rerun 2026-09-10) | Bias tables and sanity gate identical to the July log; `.npz` identical (all 74 arrays); the redrawn PNG shows the same content, with its size a few pixels off because of a newer matplotlib |
| Nested-baseline fits 565 → 489 → 459 → 448 → 442 km for B ≤ 100 … 300 km; the 442–459 km spread behind the ±8/±9 km term; max lag 0.640 P (§0, §S3, §P3, §5) | `s6_baseline_crosscheck.py` | `saved_outputs/horizontal_phase_lag_figures/s6_baseline_crosscheck.png` (2026-07-01). No log was saved; `saved_outputs/reruns_2026-12-07/s6_baseline_crosscheck.log` is the rerun | Same values as the QA, and the headline 450.4 ± 7.6 km. The redrawn PNG shows the same content; its size differs by 2 px because of a newer matplotlib |
| Synthetic bias at λ = 350 / 460 / 650 km, SNR 5–40, 300 km baseline, 200 realizations per cell (§1) | `synthetic_phase_lag_validation.py` | `saved_outputs/synthetic_phase_lag_validation.png` | Same values as the QA: +7.7% (SNR 5) to +11.5% (SNR 40) at 350 km, under 0.5% at 460 km, −3.3% at 650 km and SNR 5. Log in `saved_outputs/reruns_2026-12-07/synthetic_phase_lag_validation.log` |
| Raw ODR 68% coverage 52% (constant SNR) and 57% (realistic decay); scatter/ODR error 11.3/8.1 = 1.40 at 460 km (§S7, §P8) | `synthetic_method_comparison.py` | `saved_outputs/synthetic_method_comparison_figures/` (`results_scenario_*.npz`, `full_run_log.txt` lines 15 and 33, figures) | Statistics identical to `full_run_log.txt` when replotted from the saved `.npz` |
| Colored-noise stress test: AR(1) ρ = 0.89, 40% shared noise, scatter ×3–10 (§P9 table) | `synthetic_colored_noise_check.py` | No saved file existed. `saved_outputs/reruns_2026-12-07/synthetic_colored_noise_check.log` is the rerun | Table identical to QA §P9 |
| S6 headline 450.4 ± 7.6 km; left 443.6 / right 458.7 km; per-column SNR; noise ACF(1) 0.877–0.894 and adjacent-column correlation 0.425; SNR ≥ 1 refit 447.0 km (−3.4 km); CRLB-weighted refit (§0, §S2, §P9) | `s6_reviewer_facts.py` | `saved_outputs/manuscript_review/s6_reviewer_facts.json` | JSON byte-identical |
| ±0.5 P refinement window 448.9 vs 450.4 km (−1.5 km); signed-seed folding and clamp counts (§S4, §S5, §S10) | `s6_variant_checks.py` | No saved file existed. `saved_outputs/reruns_2026-12-07/s6_variant_checks.log` is the rerun | Values identical to QA |
| Figure S4: λ_h vs maximum fit distance, 100–800 km | `s6_max_distance_sweep.py` | `saved_outputs/horizontal_phase_lag_figures/s6_max_distance_sweep_results.npz` and `s6_max_distance_sweep{,_minimal}.{png,pdf}` | `.npz` identical, every array |
| 2-D FFT error ~70% (§P3; see caveat 1) | `test_2dfft_robustness.py` | `saved_outputs/2dfft_robustness_comparison.png` | 72 ± 23% basic, 79 ± 21% windowed, 71 ± 21% ω-constrained; projection method 0.03% |

The S6 noise numbers are in the JSON under `noise_character`. The left/right difference is 458.748 − 443.580 = 15.17 km in the JSON; the QA differenced the rounded values to get 15.1 km.

Notes on the two scripts added last:

- **Nested-baseline fits.** The B ≤ 300 km fit in `s6_baseline_crosscheck.py` (442.4 km, n = 26) drops the 311 km column. The 450.4 km headline uses all 28 points out to 311 km. That is why QA §0 calls 442 and 450.4 different "constructions".
- **Ablation figure.** `synthetic_phase_lag_ablation.py` also writes a copy of its figure to `figures/figureS4_phase_lag_ablation.png`. In the repository that copy is byte-identical to `synthetic_phase_lag_ablation.png`, so it is not duplicated here. The script calls this figure "Figure S4", but the provenance notes map SI Figure S4 to the x_max sweep (`s6_max_distance_sweep.py`). Check which one the SI uses.
- **Ablation outputs come from two runs.** The script and its `.npz`/`.png` were updated on 2026-09-10, after the QA. The QA quotes the 2026-07-08 log.

## Files

- `phase_lag_reviewer_QA.md`: the referee-style Q&A that produced the numbers.
- `scripts/`: the nine analysis scripts above, plus the helper modules they import, copied from the dsmc_analyzer root:
  - `compare_horizontal_phase_lag_profiles.py`: the production phase-lag/ODR extractor.
  - `optimized_loader.py` and `helper_funcs.py`: data loading and period detection.
  - `s6_bayesian_waveform_retrieval.py` and `_v2.py`: imported by `synthetic_method_comparison.py` for the comparison method.
- `data/Results_20240722_041906.318/`: minimal S6 input (see below).
- `saved_outputs/`: the saved outputs from July and September 2026, copied unchanged, plus rerun logs in `reruns_2026-12-07/` for the scripts that had no saved log.

**S6 data.** The S6 scripts only use the 231.4 km altitude row: the grid cell nearest the 230 km reference altitude. This folder holds S6 cut to that one row. It contains:

- Number density, kinetic temperature and radial velocity for all 1480 outputs × 1024 azimuth columns, unchanged float64.
- The matching single lines of `Info/Radial_Cells.ascii` and `Info/Grid.ascii`, and the unchanged `Info/Simulation_Parameters.ascii`.
- One `growth_peak_data_511azi_macro_grids_data.pkl`, from which the loader reads the forcing-wedge columns.

The loader returns the same time axis, azimuth grid, wedge columns and wave timing as from the full 75-altitude run. The S6 reruns above reproduce the saved results exactly.

**Two edits from the repository files**, each marked `SHARE-COPY PATCH` in the code:

- `compare_horizontal_phase_lag_profiles.py`, `resolve_simulation_path()`: it looks in this folder's `data/` first, so the hard-coded `Z:\ArchiveSims\...` paths resolve here.
- `test_2dfft_robustness.py`: aliases `np.trapz` to `np.trapezoid`, because NumPy 2.4 removed `np.trapz`.

Nothing else was changed.

## How to rerun

Python 3 with numpy, scipy, pandas, matplotlib and seaborn. Tested 2026-12-07 with Python 3.12, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11 and seaborn 0.13. The scripts write to paths relative to the current directory, so run them from an empty working directory. That way nothing in `saved_outputs/` is touched:

```bash
mkdir -p rerun/manuscript_review && cd rerun
python ../scripts/s6_reviewer_facts.py              # -> manuscript_review/s6_reviewer_facts.json
python ../scripts/s6_variant_checks.py              # prints the signed-seed audit and the ±0.2/±0.5 P fits
python ../scripts/s6_max_distance_sweep.py          # -> horizontal_phase_lag_figures/s6_max_distance_sweep*
python ../scripts/s6_baseline_crosscheck.py         # -> horizontal_phase_lag_figures/s6_baseline_crosscheck.png
python ../scripts/synthetic_phase_lag_ablation.py   # -> synthetic_phase_lag_ablation{.png,_results.npz}, figures/figureS4_phase_lag_ablation.png
python ../scripts/synthetic_colored_noise_check.py  # prints the §P9 table
python ../scripts/synthetic_phase_lag_validation.py # -> synthetic_phase_lag_validation.png
python ../scripts/test_2dfft_robustness.py          # -> 2dfft_robustness_comparison.png
```

`synthetic_method_comparison.py` reuses any `results_scenario_*.npz` it finds in `synthetic_method_comparison_figures/`. To redraw its figures and summary from the saved results, copy them in first:

```bash
cp -r ../saved_outputs/synthetic_method_comparison_figures .
python ../scripts/synthetic_method_comparison.py
```

Without the copy it recomputes all nine cells (100 realizations each, with Bayesian sampling), which takes tens of minutes. `s6_max_distance_sweep.py --replot` redraws its figure from `horizontal_phase_lag_figures/s6_max_distance_sweep_results.npz` in the working directory.

## Not in this folder

- **The "independent archival injection protocol"** (Figure S3, Table S2: 500 realizations, Deming regression, moving-block noise, seed 20261001). It is not in Jose's records. SI Text S6 describes it as separate code run on the Zenodo archive.
