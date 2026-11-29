from tabseq_torch.dl.aug import random_slice
import pandas as pd


def test_random_slice():
    df_input = pd.DataFrame({"val": range(10)})
    df_expected = pd.DataFrame({"val": [3, 4, 5, 6, 7]}, index=[3, 4, 5, 6, 7])
    df_res = random_slice(df_input, seed=42)
    return df_res == df_expected
