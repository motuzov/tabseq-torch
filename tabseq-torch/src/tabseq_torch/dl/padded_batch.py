from collections import defaultdict
from collections.abc import Hashable
from typing import Annotated

from torch import Tensor, device, long, tensor
from torch.nn.utils.rnn import pad_sequence

from tabseq_torch.dl.gdata import GroupTensors
from tabseq_torch.dl.tb_dataset import TypeColumns, ColumnType

type Batch = Annotated[Tensor, "2D"]
type PairBatch = Annotated[tuple[Tensor, Tensor], "2D pairs"]


class PaddedTabBatch:
    """
    Collate a group-wise batch into column-wise padded tensors.
    Each sample in the input batch is one group of table rows. For every
    column, the values from all groups are collected into a list of
    sequences (one sequence per group) and passed to
    ``torch.nn.utils.rnn.pad_sequence``. Groups with fewer rows are padded
    to the length of the longest group in the batch.
    """

    def __init__(self, batch_size: int, type_columns: TypeColumns):
        # save lengths befor padding
        self._batch_size = batch_size
        self._type_columns = type_columns

        self.lengths: Tensor | None = None
        self._lengths: list[int] = []
        self.column_padded_sequences: dict[Hashable, Batch] = defaultdict(Tensor)
        self._targets = []
        self._gids = []
        self.targets: Tensor | None = None
        self._column_sequences = defaultdict(list)

    def add_group_tensors(self, group_tensors: GroupTensors):
        self._lengths.append(len(group_tensors))
        self._gids.append(group_tensors.gid)
        if group_tensors.cpc_is_positive is not None:
            self._targets.append(group_tensors.cpc_is_positive)
        elif group_tensors.target is not None:
            self._targets.append(group_tensors.target)
        for column in group_tensors:
            self._column_sequences[column].append(group_tensors[column])

    def pad_column_sequences(self):
        self.targets = tensor(self._targets, dtype=long)
        self.lengths = tensor(self._lengths)
        for column in self._column_sequences:
            self.column_padded_sequences[column] = pad_sequence(
                sequences=self._column_sequences[column],
                batch_first=True,
                padding_value=0.0,
            )

    def __getitem__(self, column: Hashable) -> Tensor:
        return self.column_padded_sequences[column]

    def __len__(self):
        return self._batch_size

    def get_columns_iter(self, column_type: ColumnType = ColumnType.CAT):
        return iter(self._type_columns[column_type])

    def to(self, device: device):
        """
        Integration with pytorch lighting: transfer_batch_to_device call the method
        Every class derived from L.LightningModule in the lit module of the library must implement transfer_batch_to_device and call this method
        """
        self.column_padded_sequences = {
            column: batches.to(device=device)
            for column, batches in self.column_padded_sequences.items()
        }
        if self.targets is not None:
            self.targets = self.targets.to(device=device)
        self.lengths = self.lengths.to(device=device)


def collate_padded_batch_fn(batch_groups: list[GroupTensors]) -> PaddedTabBatch:
    first_group_tensors = batch_groups[0]
    padded_batch = PaddedTabBatch(
        batch_size=len(batch_groups), type_columns=first_group_tensors.type_columns
    )
    for group_tensors in batch_groups:
        padded_batch.add_group_tensors(group_tensors)
    padded_batch.pad_column_sequences()
    return padded_batch


def collate_padded_pair_batch_fn(
    batch_pair_groups: list[tuple[GroupTensors, GroupTensors]],
) -> tuple[PaddedTabBatch, PaddedTabBatch]:
    type_columns = batch_pair_groups[0][0].type_columns
    batch_size = len(batch_pair_groups)
    pair_padded_batch = (
        PaddedTabBatch(
            batch_size=batch_size,
            type_columns=type_columns,
        ),
        PaddedTabBatch(
            batch_size=batch_size,
            type_columns=type_columns,
        ),
    )

    for pair_group_tensors in batch_pair_groups:
        for i in range(2):
            pair_padded_batch[i].add_group_tensors(pair_group_tensors[i])
    for i in range(2):
        pair_padded_batch[i].pad_column_sequences()

    return pair_padded_batch


def dummy_collate_fn(tb_samples: list[GroupTensors]) -> list[GroupTensors]:
    return tb_samples
