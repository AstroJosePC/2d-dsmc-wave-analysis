"""Minimal stand-in for the dsmclib package of the dsmc_analyzer repository (share copy).

Only what compute_collision_xsec.py and collision_xsec_si.py import:
  registry.run(alias).path  -> the bundled run folder under ../../data/cell_fields/
  macro.squeeze_species     -> copied verbatim from dsmclib/macro.py
  paths.output_dir / mirror_legacy_cache -> write under $DSMC_OUTPUT_ROOT (default ../../rerun/)
  graphite                  -> copied verbatim from dsmclib/graphite.py, with its bundled fonts
"""
