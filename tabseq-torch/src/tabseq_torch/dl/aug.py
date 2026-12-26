import random

import numpy as np
import pandas as pd

_rng = np.random.default_rng()


def random_slice(df: pd.DataFrame, seed=None, min_len=7, trimmig_len=0):
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = _rng
    l = len(df)
    if l - min_len < 2:
        return df
    if trimmig_len > 0:
        # trimmig_len = how deep in history long sequences are observed
        # max trimmig_len = l -1
        if (start := rng.integers(0, min(trimmig_len, l-min_len))) == 0:
            return df
        return df.iloc[:-start]
    # max start = l - min_len
    start = rng.integers(0, l - min_len + 1)
    end = rng.integers(start + min_len, l+1)  # max = end
    return df.iloc[start:end]
