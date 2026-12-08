from tabseq_torch.nn.cpc import ContrastiveLoss
from tabseq_torch.nn.lstm import Attention, PoolingType, TabLSTM
from tabseq_torch.tab2sec import CatColumnsEncoder, NumColumnsEncoder, Tab2Seq
import torch

import pytest
from tabseq_torch.dl import (
    CatNum,
    ColumnType,
    PaddedTabBatch,
    cat_embedding_params,
    collate_padded_pair_batch_fn,
)
from tabseq_torch.dl.padded_batch import GroupTensors
from tabseq_torch.dl.tb_dataset import TbDataset
from tabseq_torch.tab2sec.cat import CatColumnsEncoder
from tabseq_torch.tab2sec.num import NumColumnsEncoder


@pytest.fixture
def dataset() -> TbDataset:
    dataset = TbDataset()

    dataset.update_type_columns(column_type=ColumnType.CAT, columns=["cat"])
    dataset.update_type_columns(column_type=ColumnType.NUM, columns=["num"])
    # set target
    dataset.target_column = "target"
    return dataset


@pytest.fixture
def catnum() -> CatNum:
    return {
        "cat": 3,
    }


@pytest.fixture
def padded_pair_batch(dataset) -> list[tuple[PaddedTabBatch, PaddedTabBatch]]:
    g1: GroupTensors = dataset.create_group_data(
        group_items={
            "cat": [3, 2, 1, 1, 3, 2, 2],
            "num": [32.0, 66.0, 60.0, 58.0, 64.0, 58.0, 64.0],
            "target": None,
        },
        gid=1,
    )
    g2: GroupTensors = dataset.create_group_data(
        group_items={
            "cat": [3, 2, 1, 1, 3, 2, 2, 1],
            "num": [32.0, 66.0, 60.0, 58.0, 64.0, 58.0, 64.0, 10.0],
            "target": None,
        },
        gid=2,
    )

    return collate_padded_pair_batch_fn([(g1, g2), (g2, g1)])


def test_cpc(catnum: CatNum, padded_pair_batch):

    loss = ContrastiveLoss()

    tab2sec = Tab2Seq(
        encoders=torch.nn.ModuleList(
            [
                CatColumnsEncoder(
                    params=cat_embedding_params(
                        catnum=catnum,
                        col_embedding_dims={"cat": 5},
                    )
                )
            ]
        )
    )

    lstm = TabLSTM(
        input_size=tab2sec.output_size,
        h_size=6,
        num_classes=0,
    )
    batch0 = padded_pair_batch[0]
    enc0 = tab2sec(batch0)
    h1 = lstm(enc0, batch0.lengths).squeeze(-1)
    batch1 = padded_pair_batch[1]
    enc1 = tab2sec(batch1)
    h2 = lstm(enc1, batch1.lengths).squeeze(-1)
