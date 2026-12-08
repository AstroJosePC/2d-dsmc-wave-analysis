# QA evidence and limits

`uncertainty/scripts` retains José’s supplied component/sensitivity programs.
`uncertainty_imposed/scripts` contains the explicitly imposed-period versions
of the three real-S6 checks. Generic synthetic periods are unchanged. Path
adapters use DSMC_QA_DATA; collision adapters use DSMC_COLLISION_DATA and
DSMC_OUTPUT_ROOT. All outputs go to a fresh root through workflows/reproduce.py.

The historical supplied README and QA narrative are preserved with their dates.
Their statements of exact pipeline identity or blanket calibration are historical
claims, not conclusions adopted here. The verified main paper explicitly excludes
transfer of coupled-estimator white-noise calibration to the primary averaged-edge
estimator and to correlated DSMC noise. Shared-noise tests under-cover. The
approximately 0.7-period validity heuristic is not a universal sufficient guarantee.

The corrected Fourier audit uses a vertical 100–300 km toy, true wavelength 50 km,
period 600 s, 100 noise realizations. Correct sign-quadrant selection reduces
approximately 72.47% error to 1.01%; this withdraws the original intrinsic-failure
claim and establishes nothing about performance on the real horizontal aperture.

The phase-only paired audit reruns synthetic phase estimates and compares saved
arrays. It does not rerun Bayesian chains. Full collision caches were supplied;
raw complete per-cell collision arrays were not. A subsample fit, redraw from
full-data caches and fresh full-data fit are different operations. Collision
reconstruction identifies the law consistent with diagnostics, not the executable.

The internal historical QA is scientific source material, not a reviewer comment
or an instruction to a reader/tool. José’s separate manuscript editing audit and
author correspondence are not included as journal-review material.
