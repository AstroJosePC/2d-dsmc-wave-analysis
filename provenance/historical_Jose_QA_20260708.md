# Phase-Lag λ_h Methodology: Reviewer Q&A and Facts for the Manuscript Discussion

**Process.** Two independent AI referee agents (Claude Sonnet) reviewed the paper-facing method brief (`method_brief_phase_lag.md`) plus the production code and validation figures, role-playing JGR Planets referees: one in **statistics/inverse methods** (comments S1–S12), one in **planetary aeronomy/wave physics** (P1–P13). Every comment was adjudicated (accept / partial / reject-with-correction); accepted comments were answered with new targeted computations. Nothing was dropped: all 25 comments appear below.

**Evidence base created for this review** (all reproducible, production code untouched):
- `synthetic_phase_lag_ablation.py` → `synthetic_phase_lag_ablation.png`, `synthetic_phase_lag_ablation_results.npz`, log `synthetic_phase_lag_ablation_full.log` (100 realizations/cell, sanity gate PASS)
- `s6_reviewer_facts.py` → `manuscript_review/s6_reviewer_facts.json` (S6 headline accounting, per-column SNR, noise character, refits)
- `s6_variant_checks.py` (S6 signed-xcorr audit; ±0.5 P window rerun)
- `synthetic_colored_noise_check.py` (AR(1) + shared-noise robustness)
- Rerun of `synthetic_phase_lag_validation.py` (baseline table, 200 realizations/cell)
- Internal paired-synthetic method-comparison results (`synthetic_method_comparison_figures/results_scenario_*.npz`, 100 realizations/cell, S6 geometry with realistic amplitude decay) — used for answers, not shown to referees.

---

## 0. Authoritative headline numbers (settles internal inconsistencies first)

Reproduced from the production pipeline on S6 at 231.4 km (detected P = 662.6 s; **prescribed driver period ω = 0.0095 rad/s → P = 661.388 s exactly**, agreement +0.18%):

| Fit | λ_h (km) | σ_ODR (km) | n | red. χ² | intercept (P) |
|---|---|---|---|---|---|
| **Combined L+R (headline)** | **450.4** | 7.6 | 28 | 0.12 | −0.0469 ± 0.0071 |
| Left edge only | 443.6 | 12.6 | 14 | 0.18 | −0.0596 ± 0.0121 |
| Right edge only | 458.7 | 6.0 | 14 | 0.04 | −0.0332 ± 0.0054 |

- Actual max fit distance = **311.1 km** (14 columns × 22.21 km), not 300; max lag = 0.640 P.
- The numbers 442 / 450 / 463.6 quoted in different sidecar scripts are different *constructions* (nested B≤300 refit drops the 311-km column → 442; combined-array fit → 450.4; the 463.6 in an older docstring came from an earlier run/construction and should be discarded). **Manuscript rule: quote ONE construction — the combined L+R ODR fit over all 28 points — everywhere.** Construction spread ≈ ±2% and is part of the systematic budget (§5).

---

## 1. The SNR-bias pattern in `synthetic_phase_lag_validation.png` — mechanism, resolved

**The question (user + both referees):** why does recovered λ sit above the 1:1 line at λ_true = 350 km at *all* SNR, with the bias *growing* with SNR (+7.7% at SNR 5 → +11.5% at SNR 40), while 650 km shows a small negative bias that *shrinks* with SNR?

**Answer — two distinct mechanisms, now isolated by factor ablation** (`synthetic_phase_lag_ablation.py`, 100 realizations/cell, variants run on identical signals):

**(a) Deterministic cross-correlation alias folding (dominant, explains the 350-km long bias and its SNR growth).**
For a quasi-periodic signal, the cross-correlation has near-equal peaks every 1 P; the un-normalized `np.correlate` triangular overlap envelope makes the peak *closest to zero lag* the global maximum. The crossover is at exactly **true lag = 0.5 P** (independent of record length): beyond x = λ/2, the xcorr picks the folded alias (τ − 1 P), and `abs()` maps it to 1 − τ, a *decreasing* branch. The monotonicity clamp then flattens the seed near 0.5 P, and the ±0.2 P constrained RMS window can only recover the true lag if τ ≤ **0.5 + 0.2 = 0.7 P**. The ablation audit figure (panel a) shows the signed raw lag flipping negative at exactly x = λ/2 = 175 km.

Quantitative attribution at λ = 350 km, 300-km baseline, SNR 40:
| Variant | bias |
|---|---|
| xcorr seeds alone (abs + clamp, no RMS) | **+51.0%** |
| full production (±0.2 P RMS window) | **+11.5%** |
| RMS window widened to ±0.5 P | −0.1% |
| RMS seeded with true lag (oracle seed) | 0.0% |
| sin/cos projection reference estimator | 0.0% |
| production, baseline restricted to ≤150 km (inside fold) | −0.1% |

The bias grows with SNR because it is deterministic — noise partially randomizes which alias wins at low SNR, diluting it.

**This also explains the empirically discovered "0.68 P ceiling"** in `s6_baseline_crosscheck.py`: it is the seed value (~0.5 P after clamping) plus the ±0.2 P search width — an estimator property, not wave physics.

**Why λ = 460 km survives despite its fold point (230 km) lying inside the 300-km baseline:** the clamped seed error for the outermost columns is |0.5 − τ_max| = |0.5 − 0.652| ≈ 0.15 P < 0.2 P, so the RMS refiner reaches the true lag. Ablation confirms: xcorr seeds alone at 460 are biased +6 to +13%, but full production is unbiased (−0.01%).

**(b) Noise ratchet (explains the small negative bias at 650 km at low SNR).** The monotonicity clamp rectifies noise-driven lag errors upward only, inflating the slope → λ short. At 650 km / SNR 5: production −2.65%, clamp disabled −1.53%, window ±0.5 P −0.22%. Noise-driven, hence it shrinks with SNR (−0.34% at SNR 40).

**Validity rule for the production configuration (manuscript-ready fact):** with baseline B and the ±0.2 P window, the retrieval is unbiased for **λ ≥ B / 0.7** (expected max lag < 0.7 P). For B = 311 km that is λ ≥ 445 km — satisfied by the S6 measurement (max observed lag 0.640 P), and cross-checked by the SNR≥1 subset fit (B = 267 km → validity λ ≥ 381 km) giving 447.0 ± 7.6 km, and the nested B ≤ 200 km fit (validity λ ≥ 286 km) giving 459 km. λ = 350 km with a 300-km baseline violates the rule (needs λ ≥ 445), which is exactly why that validation cell fails.

---

## 2. Statistics referee (S1–S12): verdicts and facts

**S1 [MAJOR] Un-normalized xcorr favors the wrong alias beyond 0.5 P — ACCEPTED, CONFIRMED.**
Fully confirmed by ablation, including the referee's predicted 0.5 P crossover and the resolution of the "460 km tension" (§1). The referee's suggested test (restrict fit to x < 0.5 λ) was run: bias vanishes.
*Manuscript obligation:* state the λ ≥ B/0.7 validity domain and that the S6 point sits inside it; present the ablation figure (or its numbers) in SI.

**S2 [MAJOR] Validation never tests the far-column SNR regime — ACCEPTED (premise partially corrected).**
Correction: the measured pre-wave noise floor at 231 km is **1.05%** (not 1.7–3.5%; those were an in-model σ estimate and a different normalization). Measured per-column power SNR (`s6_reviewer_facts.json`): ~80–90 at the edge, ~2–4 at 200 km, and **< 1 only for the last two columns per side** (0.4–0.7 at 289–311 km). Answer to the substantive point: an internal paired-synthetic run with the *realistic decaying-amplitude profile* (A₀ = 13%, L_att = 115 km, σ = 1.75% — i.e., noisier than measured) on the exact S6 geometry gives phase-lag bias **−0.05% at λ = 460 km** (n = 100). Dropping the SNR < 1 columns from the S6 fit moves λ_h by only −3.4 km (450.4 → 447.0); a CRLB-per-column-weighted ODR refit is unchanged (450.4).
*Manuscript obligation:* report the per-column SNR profile and the subset/weighting stability check.

**S3 [MAJOR] MAX_DISTANCE chosen circularly via the 0.68 ceiling — PARTIALLY REJECTED (factual correction), residual point ACCEPTED.**
Correction: `MAX_DISTANCE_KM = 300` is the long-standing production constant; the 0.68 P ceiling was *discovered afterwards* by the sidecar crosschecks. No hindsight selection occurred. The residual legitimate point — that the window's validity should be justifiable a priori — is now answered by the λ ≥ B/0.7 rule (§1), which can be applied prospectively (choose B ≤ 0.7 λ_expected) and is satisfied here for any λ ≥ 445 km; stability across B = 200–311 km (459 → 450) demonstrates insensitivity.
*Manuscript obligation:* state the window rule as a design criterion, not a post-hoc observation.

**S4 [MAJOR] Constrained RMS can only polish a wrong seed — ACCEPTED, QUANTIFIED.**
True in general (that is the 350-km failure). For the S6 regime the seed error is ≤ 0.15 P < 0.2 P so the refiner does correct it (§1). Direct S6 test: rerunning the full production retrieval with the window widened to ±0.5 P gives λ_h = **448.9 ± 7.8 km** vs 450.4 ± 7.6 at ±0.2 P — a −1.5 km (0.2σ) shift. The constraint is not suppressing any real correction on S6.
*Manuscript obligation:* one sentence noting the refinement window and its validity condition.

**S5 [MAJOR] Monotonicity ratchet manufactures serial correlation / masks failure — ACCEPTED, QUANTIFIED.**
Synthetics: clamp contributes ≈ −1.1% at 650 km/SNR 5 (production −2.65% vs no-clamp −1.53%) and ~0 at high SNR. On S6, engagement counted directly (signed-xcorr audit, `s6_variant_checks.py`): clamp engages on **3 of 14 (left) and 2 of 14 (right)** columns — exactly the folded outer columns — and the ±0.5 P rerun (S4) proves the net effect on λ_h is −1.5 km. The plateau beyond ~350 km in `s6_max_distance_sweep.png` is indeed the clamp holding folded far-field lags — those distances are outside the production fit and outside the validity rule.
*Manuscript obligation:* disclose the clamp; note its measured effect is ≪ the quoted uncertainty inside the validity domain.

**S6 [MAJOR] Assigned uniform uncertainties; `min_rms` computed but unused — ACCEPTED.**
Facts: refitting with per-column CRLB phase uncertainties (noise/amplitude/sample-count based) leaves λ_h unchanged at 450.4 km — the fit is insensitive to the weighting because the lag profile is highly linear (red. χ² = 0.12). The real casualty of assigned uncertainties is *calibration* of σ_λ (see S7/P8).
*Manuscript obligation:* say uncertainties are assigned resolution floors, not estimated; cite the weighting-insensitivity check.

**S7 [MAJOR] Shared reference column + ratchet ⇒ correlated errors, uncalibrated ±σ — ACCEPTED.**
Empirical calibration (internal paired synthetics, S6 geometry, realistic decay, n = 100): empirical scatter / mean ODR error = 11.3 / 8.1 = **1.40** at λ = 460; 68%-coverage of the raw ODR interval = **57%** (52% in the constant-SNR variant; 37% at 650 km where scatter is large). The raw ODR error bar **underestimates by ~1.4×** in the operating regime.
*Manuscript obligation:* quote the calibrated uncertainty: σ_λ = 1.4 × 7.6 ≈ **11 km** (68%). Note left/right agreement (Δ = 15.1 km ≈ 1.1 σ) as an independent consistency check.

**S8 [MINOR] Period uncertainty not propagated — ACCEPTED, RESOLVED.**
The wave is *driven*: prescribed ω = 0.0095 rad/s → P = 661.388 s exactly (simulation input). The pipeline's detected P = 662.6 s differs by +0.18% → ≤ 0.9 km on λ_h. (A zero-crossing-interval estimate is noisy — 703 ± 44 s from only 4 intervals — and should not be used.)
*Manuscript obligation:* one sentence: forcing period is prescribed; detection agreement 0.2%.

**S9 [MINOR] Jensen bias of 1/slope — ACCEPTED (no action).**
(σ_slope/slope)² ≈ (7.6/450)² ≈ 0.03% ≈ 0.1 km. Negligible; state it as a bounded term.

**S10 [MINOR] `abs()` erases the alias diagnostic — ACCEPTED.**
The signed Pass-1 audit now exists for S6 (`s6_variant_checks.py`): the raw signed seeds flip negative for **4 columns (left, from x ≈ 244 km) and 1 column (right, at x ≈ 222 km)** — the folding signature, appearing exactly at the predicted fold point λ/2 ≈ 225 km. abs() + clamp + the ±0.2 P refiner recover these to the smooth 0.5–0.64 P branch seen in the production profile, and the ±0.5 P rerun confirms the recovered values are the RMS optimum, not a window artifact. On synthetics the signed lag is the smoking-gun diagnostic (ablation fig. panel a).
*Manuscript obligation:* none required beyond the validity rule; recommended future improvement: log signed lags + peak-height ratios in production.

**S11 [MINOR] `lags > 0.001` exclusion could silently drop points — ACCEPTED, VERIFIED CLEAN.**
S6 audit: exactly 1 point excluded per fit (the reference at lag 0) in combined, left, and right fits. No silent data loss.

**S12 [MINOR] L/R pooling without consistency check — ACCEPTED.**
λ_L = 443.6 ± 12.6, λ_R = 458.7 ± 6.0 → Δ = 15.1 km, |Δ|/σ_Δ ≈ 1.1 — statistically consistent; pooling justified. The shared-reference correlation concern is folded into the ×1.4 empirical calibration (S7).
*Manuscript obligation:* report both sides in SI.

---

## 3. Wave-physics referee (P1–P13): verdicts and facts

**P1 [MAJOR] Far-field anchors below the noise floor — PARTIALLY REJECTED (premise), residual ACCEPTED.**
Measured floor is 1.05%, so SNR < 1 applies only to the outermost two columns per side (§S2). The "convergence = leverage artifact" hypothesis is refuted by three independent facts: (i) the SNR≥1 subset fit (max x = 267 km) gives 447.0 ± 7.6; (ii) CRLB-weighted fit unchanged; (iii) realistic-decay synthetics are unbiased at 460 km.

**P2 [MAJOR] Validation SNR regime — ACCEPTED.** Same facts as S2. The realistic-decay synthetic (with σ = 1.75%, *worse* than the measured 1.05%) is the requested test and passes.

**P3 [MAJOR] Plane-wave/single-mode assumption; near-field curvature — ACCEPTED. This is the physically substantive comment.**
Facts: (i) the S6 fitted intercept is **−0.0469 ± 0.0071 P (6.6σ from zero)** — direct evidence the phase profile is *not* a single straight line through the origin; (ii) nested-baseline fits fall monotonically 565 → 489 → 459 → 448 → 442 km as B grows — the signature of near-edge phase curvature (locally longer apparent λ within ~150 km of the edge), not of noise convergence; (iii) internal paired synthetics show a single curved-phase field (λ ≈ 550 km near the edge relaxing to 450 km beyond ~150 km) reproduces this entire phenomenology on both an amplitude-weighted retrieval and the phase-lag/ODR retrieval; (iv) the referee's suggested 2-D FFT was already evaluated (`2dfft_robustness_comparison.png`): with only ~0.7 wavelength inside the 311-km aperture it fails catastrophically (~70% errors) — a phase-fit method is the only viable extractor at this aperture.
*Manuscript obligation (key):* present λ_h = 450 km explicitly as the **baseline-averaged horizontal phase slope 0–311 km from the edge**, state the significant negative intercept as evidence of near-edge curvature, and quantify: near-field (B ≤ 150 km) fits read ~490–565 km; far-field ≥ 200 km stabilizes at 442–459 km.

**P4 [MAJOR] Dispersion-branch consistency — ACCEPTED, COMPUTED.**
With the code's own constants (γ = 5/3, T = 270 K, m = 16 u): c_s = 483.6 m/s; g(230 km) = 3.27 m/s²; isothermal Brunt–Väisälä period = 19.0 min; acoustic cutoff period = 18.6 min. Forcing P = 11.0 min < 18.6 min → **acoustic branch** (ω/ω_a = 1.69). v_h = λ_h/P = 680 m/s = 1.41 c_s ≥ c_s as required for an acoustic mode; implied wave-normal angle ≈ 45° from vertical; implied λ_z (unstratified acoustic) ≈ 455 km. All internally consistent with an obliquely propagating acoustic wave.
*Manuscript obligation:* include this dispersion sanity check (ideally with T(z)-resolved N and ω_a from the actual background profile).

**P5 [MAJOR] Dissipation/complex-k — PARTIALLY ACCEPTED.**
The *extraction* is provably neutral to amplitude decay: per-column z-scoring removes the envelope, and realistic-decay synthetics (L_att = 115 km) are unbiased. Whether kinetic dissipation shifts Re(k) relative to the ideal dispersion relation is a physics question the DSMC answers self-consistently — the measured λ_h *is* the wavelength in the dissipative medium; comparison against an analytic dissipative dispersion relation is flagged as future work, not a validity threat to the measurement itself.
*Manuscript obligation:* one paragraph making that distinction explicit.

**P6 [MINOR] Reference point excluded / free intercept — ACCEPTED.**
The intercept is indeed non-zero (−0.047 ± 0.007 P ≈ −21 km equivalent). Given the demonstrated near-edge curvature (P3), the free intercept is the *correct* choice — forcing the line through the origin would drag the slope toward the near-field value. Fact recorded; framing obligation only.

**P7 [MINOR] 311-vs-300 km and 442/450/463.6 accounting — ACCEPTED, RESOLVED.** See §0.

**P8 [MAJOR] Error-bar calibration; constraint-suppressed residuals — ACCEPTED, QUANTIFIED.**
Red. χ² = 0.12 on S6 confirms residuals are small relative to assigned errors (partly by construction, via the seeded window). Empirical calibration: coverage 52–57%, inflation factor 1.40 (S7). Calibrated statement: **λ_h = 450 ± 11 km (68%, calibrated)**.

**P9 [MINOR] Colored/shot noise vs white-noise validation — ACCEPTED, MEASURED AND TESTED.**
Measured S6 pre-wave noise: temporal ACF(1) = 0.89 (e-fold ≈ 8–9 samples ≈ 55 s), adjacent-column correlation = 0.43 — decisively not white. New synthetic stress test with matched AR(1) (ρ = 0.89) and a 40%-shared common-mode component (`synthetic_colored_noise_check.py`, λ_true = 460, uniform SNR, n = 100):

| noise | SNR | bias % | emp. scatter (km) | mean ODR err (km) | 68% coverage |
|---|---|---|---|---|---|
| white | 5 | −0.8 | 12.5 | 7.9 | 60% |
| white | 20 | 0.0 | 2.5 | 2.7 | 71% |
| AR(1) | 5 | −12.1 | 117 | 16.9 | 52% |
| AR(1) | 20 | −2.2 | 41.5 | 7.6 | 61% |
| AR(1)+shared | 5 | −6.4 | 67 | 12.8 | 20% |
| AR(1)+shared | 20 | −1.8 | 26.9 | 5.9 | 29% |

The referee is right that white-noise validation is optimistic: matched noise correlation inflates scatter ×3–10 at uniform low SNR and destroys nominal coverage. Two mitigating facts keep the S6 result defensible: (i) these stress cells impose the low SNR *uniformly* on all 21 columns, whereas S6's fit is anchored by near-edge columns at SNR 30–90; (ii) the direct empirical bound — left vs right retrievals agree to 15.1 km, implying per-side scatter ≈ 11 km and combined ≈ 8 km — is consistent with the calibrated ±11 km, not with the 27–42 km worst case.
*Manuscript obligation:* state the measured noise correlation, the matched-noise stress result, and the empirical L/R bound; name full-fidelity validation (synthetic waves injected into real pre-wave DSMC noise fields) as future work. Colored noise is the dominant residual uncertainty in the error model.

**P10 [MAJOR] Stationarity / group-arrival transient — ACCEPTED, ANSWERED.**
Internal paired synthetics, scenario with per-column arrival delay + 1-period cosine ramp on the realistic decay field: phase-lag bias **−0.60%** (n = 100) — the transient does not bias this retrieval (windows start ≥ 1 P after onset and Pass-2 windows shift with the local lag). Kinematic check: horizontal energy transport ≈ c_s sin θ ≈ 340 m/s covers 311 km in ~1.4 P, and analysis uses cycles ~4–5.
*Manuscript obligation:* one-line arrival-time argument.

**P11 [MINOR] Trace-wavelength framing — ACCEPTED (wording only).**
λ_h is the horizontal trace wavelength of the phase pattern at fixed altitude — precisely the observable comparable to horizontal spacecraft transects. With v_h = 1.41 c_s and θ ≈ 45°, quoting it as "the" horizontal wavelength of the oblique acoustic mode is standard; the manuscript should say so explicitly.

**P12 [MINOR] Single altitude / single sim; report L/R, altitude, resolution — ACCEPTED.**
L/R: 443.6 ± 12.6 vs 458.7 ± 6.0 (consistent). Altitude profiles and the S2–S6 resolution comparison already exist (`horizontal_wavelength_altitude_profiles.png`, `phase_lag_comparison_all_simulations_averaged*.png`) and should be surfaced in SI.

**P13 [MINOR] Sensitivity of conclusions to a ±10–15% systematic — ACCEPTED (framing), envelope tightened.**
The referee's ±15% envelope was motivated by the 350-km validation failure; that failure is now attributed to a mechanism (alias folding) that is *provably inactive* for the S6 configuration (validity rule satisfied; max lag 0.64 < 0.7 P; subset fits stable). The defensible systematic envelope is the one in §5 (~±4%), not ±15%. The paper should still include the sensitivity sentence using §5's envelope.

---

## 4. Corrected/rejected referee premises (for the record)

1. **S3:** MAX_DISTANCE = 300 km predates the 0.68 P ceiling — no post-hoc window selection occurred (residual design-criterion point accepted and answered).
2. **P1:** the noise floor is 1.05%, not 1.7–3.5%; only the outermost 2 columns/side have SNR < 1.
3. **S8/P-implicit:** the forcing period is prescribed, not estimated — δP/P ≤ 0.2%.
4. **P13:** the ±15% systematic envelope is contradicted by the validity-rule + subset-stability facts; ~±4% is defensible.

---

## 5. Consolidated error budget and the defensible statement of λ_h

| Term | Size | Basis |
|---|---|---|
| ODR statistical (raw) | ±7.6 km (1.7%) | combined fit |
| Calibration inflation ×1.40 | → **±11 km (2.4%)** | empirical coverage 52–57% in matched synthetics |
| Alias-folding bias | ~0 (validity rule λ ≥ B/0.7 satisfied; max lag 0.640 P) | ablation + S6 audit |
| Noise-ratchet / clamp bias | ≲ 0.5% at S6 SNR | ablation (650-km analog: −0.3% at high SNR) |
| Low-SNR far columns | −3.4 km if dropped entirely (−0.8%) | SNR≥1 subset refit |
| Fit-window / construction systematic | ±8 km (±2%) | nested B = 200–311 km spread 442–459; L-only vs R-only 443.6/458.7 |
| Near-edge curvature | definitional, not error: λ_h is the 0–311 km baseline average; near-field reads ~490–565 | nested fits + intercept 6.6σ |
| Period | ≤ 0.9 km | prescribed driver |
| Jensen (1/slope) | ≤ 0.1 km | analytic |
| Colored noise | dominant residual; scatter inflation ×3–10 at uniform low SNR, but S6 L/R agreement bounds actual scatter at ~8–11 km | `synthetic_colored_noise_check.py` + S6 L/R split |

**Recommended statement:** λ_h = **450 ± 11 (stat., calibrated) ± 9 (syst., window/construction) km** at 231 km altitude, defined as the baseline-averaged horizontal trace wavelength over 0–311 km from the wedge edge, with the phase profile showing significant near-edge curvature (locally longer apparent wavelength within ~150 km of the edge).

## 6. Checklist of facts the manuscript discussion must state

1. Validity domain of the extractor: unbiased for λ ≥ B/0.7 (B = 311 km → λ ≥ 445 km); S6 max lag 0.640 P < 0.7 P.
2. The synthetic-validation 350-km failure is the alias-folding mechanism, quantified and mechanistically understood — not an unexplained anomaly (cite ablation).
3. Why bias grows with SNR at 350 km (deterministic folding) and shrinks at 650 km (noise ratchet).
4. Per-column SNR profile (90 → 0.4) and the two stability refits (weighted; SNR≥1 subset).
5. Error bars calibrated by injection-recovery: coverage 52–57% raw → ×1.4 inflation.
6. Non-zero intercept (−0.047 ± 0.007 P) ⇒ near-edge phase curvature; λ_h defined as baseline average; nested-fit trend 565 → 442 km.
7. Left/right consistency (443.6 vs 458.7, 1.1σ).
8. Dispersion sanity: acoustic branch (P = 11 min < cutoff 18.6 min), v_h = 1.41 c_s, θ ≈ 45°, λ_z ≈ 455 km.
9. Noise is temporally correlated (ACF(1) = 0.89) and spatially correlated (0.43); matched colored-noise stress test reported, with the empirical L/R bound (~8–11 km scatter) as the operative calibration. Full-fidelity injection into real pre-wave noise fields = named future work.
9b. Raw signed xcorr seeds on S6 fold at x ≈ 222–244 km (as predicted at λ/2 ≈ 225 km) and are demonstrably recovered: ±0.5 P window rerun shifts λ_h by −1.5 km only.
10. Transient/group-arrival does not bias the retrieval (synthetic transient scenario −0.6%; arrival ≥ 3 cycles before analysis window).
11. Forcing period prescribed (661.4 s); detection agrees to 0.2%.
12. 2-D FFT alternative infeasible at this aperture (~0.7 λ in window; ~70% errors) — motivates the phase-fit approach.
13. Exclusion rule drops exactly the reference point; no silent data loss.
14. Single construction quoted throughout: combined L+R ODR, all 28 points, 450.4 km.

---
*Generated 2026-07-08. Reviewer transcripts summarized in §2–§3; verdicts and all quantitative answers by the lead analysis session.*
