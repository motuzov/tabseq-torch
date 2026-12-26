from unittest.mock import patch

import pandas as pd
from tabseq_torch.dl.aug import random_slice


@patch("tabseq_torch.dl.aug.np.random.default_rng")
@patch("tabseq_torch.dl.aug.random.getrandbits", return_value=True)
def test_random_slice(mock_getrandbits, mock_default_rng):
    mock_integers = mock_default_rng.return_value.integers
    mock_integers.side_effect = [3, 8]  # start, end

    df_input = pd.DataFrame({"val": range(10)})
    df_expected = pd.DataFrame({"val": [3, 4, 5, 6, 7]}, index=[3, 4, 5, 6, 7])
    df_res = random_slice(df_input, seed=4)

    pd.testing.assert_frame_equal(df_res, df_expected)
