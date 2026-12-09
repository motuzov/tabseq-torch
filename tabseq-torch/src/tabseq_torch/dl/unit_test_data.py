from itertools import combinations
import copy
import numpy as np
import torch

from tabseq_torch.dl import (
    PaddedTabBatch,
    collate_padded_pair_batch_fn,
    ColumnType,
)
from tabseq_torch.dl.tb_dataset import TbDataset
from tabseq_torch.dl.padded_batch import GroupTensors


def create_padded_pair_batch() -> tuple[
    list[tuple[PaddedTabBatch, PaddedTabBatch]], TbDataset
]:
    dataset = TbDataset()
    dataset.update_type_columns(column_type=ColumnType.CAT, columns=["cat"])
    dataset.update_type_columns(column_type=ColumnType.NUM, columns=["num"])
    # set target
    dataset.target_column = "target"
    cats = [
        [3, 2, 1, 1, 3, 2, 2],
        [3, 2, 1, 1, 3, 2, 2, 1],
    ]
    groups: list[GroupTensors] = []
    for i, cat in enumerate(cats):
        g1 = dataset.create_group_data(
            group_items={
                "cat": cat,
                "num": 2 * np.ones(len(cat)),
                "target": 1,
            },
            gid=i,
        )
        g2 = copy.deepcopy(g1)
        g2.column_tensor["num"] = torch.ones(len(cat))
        groups.append(g1)
        groups.append(g2)
    return collate_padded_pair_batch_fn(list(combinations(groups, 2))), dataset
