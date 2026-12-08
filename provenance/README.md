# Provenance and retained numbers

run_mapping.json maps run IDs, input files and hashes, configuration, actual
forcing/sampling/normalization windows and manuscript diagnostics. Particle
inventories reconstructed from mean density, volume and weight are not direct
instantaneous particle counts. Production S4 is Results_20240722_034301.982.

radial_reference_register.json records the chosen raw-P26 reference and its
reproduced numerical comparisons. radial_resolution.json preserves the audit
showing all 100 historical P26 values reproduced exactly. The primary matched
final-two-cycle median differs from the separately labeled historical fifth cycle.

transport_convention.json verifies the solver-reference Chapman–Enskog prefactor
by independent quadrature. fft_sign_geometry_audit.json and phase_only_verification.json
record the benchmark correction and phase-only synthetic checks. Earlier step2
verification is historical: use the radial register/current expected Table2 for
the reference substitution rather than its superseded growth percentages.

independent_input_manifest.json and original_download.json identify original
public inputs only. That workflow’s S4 metadata describe the experimental thick
band and do not override the production run ledger. Its period/indexing/estimator
construction is kept distinct from the revised production analysis.

Candidate code identity is supplied in the external review receipt; a commit
cannot contain its own hash. No final release commit or published revised DOI is
claimed in these review files. Existing author-supplied archives remain unchanged.
