import random

import numpy as np
import pandas as pd


def random_slice(df: pd.DataFrame, seed=None):
    rng = np.random.default_rng(seed)
    min_len = 3
    end = len(df)
    if end - min_len < 1:
        return pd.DataFrame()
    start = rng.integers(0, end - min_len)
    end = rng.integers(start + min_len, end)  # +1 so the last block is possible
    return df.iloc[start:end]
