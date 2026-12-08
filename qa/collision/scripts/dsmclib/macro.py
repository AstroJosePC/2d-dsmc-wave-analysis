"""squeeze_species, copied verbatim from dsmc_analyzer/refactored/dsmclib/macro.py."""

import numpy as np


def squeeze_species(array: np.ndarray) -> np.ndarray:
    """Drop a leading single-species axis: (1, time, alt, azi) -> (time, alt, azi)."""
    if array.ndim == 4 and array.shape[0] == 1:
        return array.squeeze(0)
    return array
