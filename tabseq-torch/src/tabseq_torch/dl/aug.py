import random

import numpy as np
import pandas as pd


def random_slice(df: pd.DataFrame, seed=None):
    rng = np.random.default_rng(seed)
    min_len = 3
    start = 0
    end = len(df)
    if random.getrandbits(1):
        start += min_len
    else:
        end -= min_len
    start = rng.integers(start, end)
    end = rng.integers(start, end)  # +1 so the last block is possible
    return df.iloc[start:end]
