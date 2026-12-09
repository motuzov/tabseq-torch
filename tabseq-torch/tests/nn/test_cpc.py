import numpy as np
import pytest
import torch
from tabseq_torch.dl import (
    CatNum,
    ColumnType,
    PaddedTabBatch,
    cat_embedding_params,
    collate_padded_pair_batch_fn,
)
from tabseq_torch.dl.padded_batch import GroupTensors
from tabseq_torch.dl.tb_dataset import TbDataset
from tabseq_torch.dl.unit_test_data import create_padded_pair_batch
from tabseq_torch.nn.cpc import ContrastiveLoss
from tabseq_torch.nn.lstm import TabLSTM
from tabseq_torch.tab2sec import NumColumnsEncoder, Tab2Seq


@pytest.fixture
def padded_pair_batch_data() -> tuple[
    list[tuple[PaddedTabBatch, PaddedTabBatch]], TbDataset
]:
    return create_padded_pair_batch()


def test_cpc(
    padded_pair_batch_data: tuple[
        list[tuple[PaddedTabBatch, PaddedTabBatch]], TbDataset
    ],
):

    padded_pair_batch, dataset = padded_pair_batch_data
    loss = ContrastiveLoss(reduction="none")

    tab2sec = Tab2Seq(
        encoders=torch.nn.ModuleList([NumColumnsEncoder(num_dim=dataset.num_dim)])
    )

    lstm = TabLSTM(
        input_size=tab2sec.output_size,
        h_size=6,
        num_classes=0,
    )
    batch0 = padded_pair_batch[0]
    enc0 = tab2sec(batch0)
    batch1: PaddedTabBatch = padded_pair_batch[1]
    enc1 = tab2sec(batch1)
    c_loss = loss(u=enc0.squeeze(-1), v=enc1.squeeze(-1), y=batch1.targets)
    expected_c_loss = torch.tensor([7.0000, 4.0000, 8.0000, 11.0000, 1.0000, 8.0000])
    assert torch.allclose(expected_c_loss, 2.0 * c_loss)
    u = lstm(enc0, batch0.lengths).squeeze(-1)
    v = lstm(enc1, batch1.lengths).squeeze(-1)
    # integration with lstm
    c = loss(u=u, v=v, y=batch1.targets)
    assert c.shape[0] == 6
