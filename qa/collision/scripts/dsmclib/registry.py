"""Run lookup for the share copy (stand-in for dsmclib/registry.py, which reads the repo's run ledger).

Maps the registry aliases used by compute_collision_xsec.py to the bundled run folders in
data/cell_fields/. The folder names are the original ArchiveSims result folders.
"""

from dataclasses import dataclass
from pathlib import Path
import os

DATA = Path(os.environ.get("DSMC_COLLISION_DATA", Path(__file__).resolve().parents[2] / "data")) / "cell_fields"

FOLDERS = {
    "1D_5p": "Results_20250326_133319.916",  # S0 = P26, 1-D radial, hard sphere
    "S1": "Results_20240719_003802.440",
    "S2": "Results_20240719_025013.785",
    "S3": "Results_20240719_025200.987",
    "S4": "Results_20240722_034301.982",  # 2024 production S4
    "S5": "Results_20240722_040346.456",
    "S6": "Results_20240722_041906.318",
}


@dataclass
class Run:
    alias: str
    path: Path


def run(alias: str) -> Run:
    path = DATA / FOLDERS[alias]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; expected the bundled run folder for {alias}")
    return Run(alias, path)
