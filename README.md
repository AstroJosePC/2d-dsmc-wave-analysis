# 2d-dsmc-wave-analysis

Analysis for **Finite-Source Acoustic Waves Near a Mars-like Exobase in Idealized
DSMC Simulations**, manuscript 2026JE009751. Version **2.0.0** is the approved
resubmission analysis release. It builds on José Pérez Chávez’s
PR #2 snapshot `237b5c7a8f8b462f3f62d68464d1d6db7c7d0d2b`.

## Three evidence streams

| Stream | Code and inputs | What it establishes |
|---|---|---|
| Revised production analysis | `analysis/`, `figures/`; P26 and S1–S6 in the 3.6 GB revised data archive | Retained main diagnostics, production SI S2/S4–S6 and numerical tables |
| QA and provenance | `qa/`, `workflows/audit_*.py`; separately archived QA/collision inputs | Estimator component tests, noise/coverage limitations, collision-law reconstruction and conditional transport checks |
| Independent archival reanalysis | `revision/`; original publicly archived reduced S6 fields and original metadata | SI S3/Tables S2/S4 and Text S6, under that independent recipe; not reproduction or calibration of the revised production pipeline |

No new DSMC simulation or closed energy budget is produced by these workflows.
Historical QA statements are preserved as source evidence, not adopted as journal
comments or current conclusions. Read `qa/README.md` and `provenance/README.md`.

## Install and inputs

Use Python 3.12.14. `requirements.txt` pins the observed verification environment;
`environment.yml` supplies a conda alternative. These are dependency specifications,
not a cross-platform solver lockfile or a guarantee of identical rendered pixels.

```text
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment before running the commands below. Download instructions,
archive hashes and extraction commands are in `data/README.md`. The original
data DOI 10.5281/zenodo.18667492 and software DOI 10.5281/zenodo.18667659 identify
historical versions. The paired revised data version is
https://doi.org/10.5281/zenodo.24961910 (version 2.0.0). The software family DOI in
`CITATION.cff` resolves to the version family; use the version-specific software DOI
shown on the GitHub v2.0.0 release when citing this exact release.

## Reproduce the production figures and tables

Use a **new empty output root for each period policy**, preventing mixed caches:

```text
python workflows/reproduce.py production --data C:/short/production --output C:/short/imposed
python workflows/reproduce.py production --data C:/short/production --output C:/short/fft --mode fft
```

The primary mode reads the imposed period from each run’s parameters
(661.3879270715354 s in S6). The detected FFT-bin period is a sensitivity check,
not evidence for a physical frequency shift. Solver-reference VHS normalization
is primary. Output includes script logs, execution records, intermediate caches,
CSV tables, numerical verification, component figures and publication layouts.
`--no-layout` omits only the final panel composition.

| Manuscript output | Entry point |
|---|---|
| Figure 1; SI S1 | Retained static illustrations in `assets/` |
| Figure 2 | `figures/Figure_2.py` |
| Figure 3; Table 2 | `figures/Figure_3_left_right_panel.py`; `figures/Tables.py` |
| Figure 4; Table 3; SI Table S3 (attenuation) | `Figure_4_left_center_panel.py`, `Figure_4_right_panel.py`, `Tables.py` |
| Figure 5; vertical phase table | `Figure_5_left_center_panel.py`, `Figure_5_right_panel.py` |
| Figure 6; horizontal phase and resolution tables | `Figure_6_left_panel.py`, `Figure_6_right_panel.py`, `Tables.py` |
| Figure 7; Table 4 | `Figure_7_and_S2.py`, `Tables.py` |
| SI Figure S2 | `Figure_S2_verified.py` |
| SI Figures S4–S6 | `Figures_S4_S5_S6.py` |
| SI Figure S3 and Tables S2/S4 | Separate `revision/` workflow below |
| Final panel placement | `workflows/layout_panels.py`, `workflows/compose_figures.py` |

Table 1 and SI S1/S5 run metadata also come from `Tables.py`; Table S5’s
independent-archive interpretation is retained separately. `publication_figures/`
contains assembled exports; illustration assets and the retained independent S3
are labeled as retained rather than regenerated production outputs.

## Reference and uncertainty conventions

Figure 3/Table 2 reduce **raw P26** with the same declared rule as S6: final 17
pre-forcing outputs, nearest native 150/320 km cells, median of the final two
cycle-normalized growth profiles. `c230 = ln G(230 km)` is spline-evaluated, not
the exponential-regression slope. P26 c230=0.845249776; S6 center/edge
c230=0.781431974/0.595617521. Differences are −7.55%/−29.53% in c230 and
−6.18%/−22.09% in G. Equal output count is not equal physical quiet duration:
235.70 s in P26 versus 104.56 s in S6.

Figure 7/SI S2 retain the **historical P26 fifth-cycle** low-MAD/first-above-cell
benchmark, Gmax=5.678792138, separately labeled. All 100 historical growth values
reproduce from raw P26. The untraced 22-point curve is legacy only.

S1–S6 are consistent with VHS (viscosity index 0.67, reference cross-section
4.5e−20 m² at 273 K); P26 is HS. This output-based reconstruction does not
identify the exact production executable/source version. Cross-model differences
do not isolate geometry. Production S4 is `Results_20240722_034301.982`, not the
2025 experimental thick-band run in the older independent archive.

Primary averaged-edge wavelength: 462.729 km, formal regression SE 11.212 km.
Coupled estimate: 450.066 km, SE 7.669 km. Every resolution percentage uses the
primary S6 denominator. These errors are not calibrated overall confidence
intervals under correlated noise. No combined ±14 km confidence interval is
retained. Corrected Fourier tests concern a vertical toy field and withdraw the
intrinsic approximately 70% failure claim. Attenuation errors exclude full grid,
threshold/start-selection and covariance effects. Diffusion lengths are a
conditional continuum comparison, not measured kinetic damping or energy flux.

## QA/provenance and independent commands

```text
python workflows/reproduce.py qa --data C:/short/production --evidence C:/short/evidence --output C:/short/qa
python workflows/reproduce.py independent --evidence C:/short/evidence --output C:/short/independent
```

QA runs the imposed-period S6 checks, phase-only paired
reruns, corrected Fourier audit and collision **subsample** fits. Saved Bayesian
arrays are preserved; a fresh Bayesian-chain run is not claimed. Add `--full-qa` to repeat the long unchanged ablation, bias and colored-noise sweeps; their previously verified results and original scripts are preserved. Full-data
collision caches support a redraw, not a fresh fit of unavailable full raw fields.
The independent command compares the complete retained JSON and all 15 array
outputs and exports SI S3/S2/S4 products. It retains original columns 512–599,
versus revised production 511–598, and does not silently replace one with the other.

`provenance/run_mapping.json`, the input manifests and `verification/expected_tables/`
link inputs, configuration, windows, scripts and retained quantities. Original
simulation inputs are read only. Existing output roots are rejected.

## Release and citation

MIT code and CC-BY-4.0 scientific data retain their existing licenses; bundled
font licenses are included. See `CITATION.cff` and `.zenodo.json`. The immutable
`v2.0.0` Git tag and GitHub release identify the exact release commit. Zenodo
archives this tag through the existing GitHub integration. Use the software DOI
displayed on that release and the paired data DOI above for version-specific
citations. Historical QA/review receipts describe the earlier candidate state;
they are retained as provenance and are not current publication-status statements.
Journal submission is separate from archive publication; acceptance is not claimed.
