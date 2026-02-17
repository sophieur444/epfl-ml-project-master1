# src/preprocessing/brfss.py

"""Contains the pre-processing methods specific to BRFSS datasets."""

import numpy as np


# Extra hard-coded sentinels frequently appearing in BRFSS data
BRFSS_EXTRA_SENTINELS = {555, 5555, 99900, 999000, 999.0, 9999.0}


def is_sentinel(value):
    """
    Check whether 'value' looks like a BRFSS sentinel code
    - using the extra sentinels are 7/8/9 patterns.
    """

    if not np.isfinite(value):
        return False
    if value in BRFSS_EXTRA_SENTINELS:
        return True

    # String pattern check: digits-only made of 7/8/9
    s = str(value).strip()

    # Treat scientific notations
    if "e" in s or "E" in s:
        return False

    s = s.replace("-", "").split(".")[0]
    if len(s) >= 1 and all(char in ("7", "8", "9") for char in s):
        return True

    return False


def sentinels_to_nan(X):
    """Replace BRFSS sentinels and infinity values with NaN."""

    X = np.asarray(X, dtype=float)
    set_ = X.copy()

    # Vectorize sentinel detection across set
    flatten_set = set_.ravel()
    mask = np.fromiter(
        (is_sentinel(value) for value in flatten_set),
        dtype=bool,
        count=flatten_set.size,
    )
    set_.ravel()[mask] = np.nan

    # Change infinity values as NaN
    set_[~np.isfinite(set_)] = np.nan

    return set_


def map_12_to_10(col):
    """Map {1,2}-values (yes/no in BRFSS) to {1,0} for processing."""
    col_ = col.copy()

    col_[np.isfinite(col_) & (col_ == 1)] = 1.0
    col_[np.isfinite(col_) & (col_ == 2)] = 0.0
    return col_
