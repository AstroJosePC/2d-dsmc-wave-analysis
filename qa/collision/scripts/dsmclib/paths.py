"""Output locations for the share copy (stand-in for dsmclib/paths.py).

Outputs go to $DSMC_OUTPUT_ROOT/<kind>/ (kind = cache, analysis, tables, figures). The default root is
rerun/ at the top of this folder, so a rerun never touches outputs/ or data/. Set DSMC_OUTPUT_ROOT before
Python starts, e.g. DSMC_OUTPUT_ROOT=data/full_data_fits to redraw from the full-data fit results.
"""

import os
import shutil
from pathlib import Path

SHARE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get("DSMC_OUTPUT_ROOT", SHARE_ROOT / "rerun")).expanduser()
if not OUTPUT_ROOT.is_absolute():
    OUTPUT_ROOT = (Path.cwd() / OUTPUT_ROOT).resolve()


def output_dir(campaign: str, kind: str) -> Path:
    """Return (and create) <OUTPUT_ROOT>/<kind>/. The campaign name is ignored in the share copy."""
    path = OUTPUT_ROOT / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def mirror_legacy_cache(path: Path) -> Path:
    """Copy <root>/cache/x to <root>/analysis/x, as the repo version does for legacy runs."""
    path = Path(path)
    dest = path.parent.parent / "analysis" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    return dest
