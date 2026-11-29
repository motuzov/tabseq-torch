from collections import defaultdict
from collections.abc import Hashable
from typing import Annotated


from torch import Tensor, device, long, tensor, cat, chunk
from torch.nn.utils.rnn import pad_sequence

from tabseq_torch.dl.gdata import GroupTensors
from tabseq_torch.dl.tb_dataset import ColumnsByType, ColumnType
from tabseq_torch.dl.types import ColBatch, ColTensor

type Batch = Annotated[Tensor, "2D"]
type PairBatch = Annotated[tuple[Tensor, Tensor], "2D pairs"]


class PaddedTabBatch:
    def __init__(
        self, batch_data: list[GroupTensors] | list[tuple[GroupTensors, GroupTensors]]
    ):
        # save lengths befor padding
        self._lengths: list[int] = []
        column_sequences = defaultdict(list)
        self._batch_by_column: dict[Hashable, Batch | PairBatch] = defaultdict(Tensor)
        self._type_columns: ColumnsByType = defaultdict(list[str])
        targets: list = []
        self._batch_size = len(batch_data)
        first_item = batch_data[0]
        self.is_pair = False
        if isinstance(first_item, GroupTensors):
            self._columns_by_type = first_item.type_columns
        elif isinstance(first_item, tuple[GroupTensors, GroupTensors]):
            self._columns_by_type = first_item[0].type_columns
            self.is_pair = True

        for seq_data in batch_data:
            if self.is_pair:
                # the pair's target is stored in the second item
                seq_data = seq_data[1]
            self._lengths.append(len(seq_data))
            targets.append(seq_data.target)
            for column in seq_data:
                column_sequences[column].append(seq_data[column])
        self._targets: Tensor = tensor(targets, dtype=long)

        for column in column_sequences:
            if self.is_pair:
                self._batch_by_column[column] = cat(
                    *[
                        pad_sequence(
                            sequences=column_sequences[i][column],
                            batch_first=True,
                            padding_value=0,
                        )
                        for i in range(2)
                    ],
                    dim=1,
                )
            else:
                self._batch_by_column[column] = pad_sequence(
                    sequences=column_sequences[column],
                    batch_first=True,
                    padding_value=0,
                )

    def __getitem__(self, column: Hashable) -> Tensor:
        return self._batch_by_column[column]

    def __len__(self):
        return self._batch_size

    def get_columns_iter(self, column_type: ColumnType = ColumnType.CAT):
        return iter(self._columns_by_type[column_type])

    @property
    def targets(self) -> Tensor:
        return self._targets

    @property
    def lengths(self) -> list[int]:
        return self._lengths

    def to(self, device: device):
        self._batch_by_column = {
            column: batches.to(device=device)
            for column, batches in self._batch_by_column.items()
        }
        self._targets = self._targets.to(device=device)


def dummy_collate_fn(samples_from_tb: list[GroupTensors]) -> list[GroupTensors]:
    return samples_from_tb


def collate_padded_batch_fn(samples_from_tb: list[GroupTensors]) -> PaddedTabBatch:
    # batch of padded tensors
    return PaddedTabBatch(samples_from_tb)


def collate_padded_pair_batch_fn(
    samples_from_tb: list[tuple[GroupTensors, GroupTensors]],
) -> tuple[PaddedTabBatch, PaddedTabBatch]:
    # batch of padded tensors
    return PaddedTabBatch([gtensors for gtensors in samples_from_tb])
