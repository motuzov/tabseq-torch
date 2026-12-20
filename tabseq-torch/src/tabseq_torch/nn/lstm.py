from collections.abc import Sequence
from enum import Enum, auto
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

type Lengths = torch.Tensor | Sequence[int]


def _valid_steps_mask(lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    """[B, T] bool mask, True for real (non-padded) time steps."""
    steps = torch.arange(seq_len, device=lengths.device)
    return steps[None, :] < lengths[:, None]


def _last_step(
    lstm_h_n: torch.Tensor, lengths: torch.Tensor | None, bidirectional: bool
) -> torch.Tensor:
    """
    Final hidden state of each sequence: the forward direction at its last real
    step, and (if bidirectional) the backward direction at step 0.
    """
    if lengths is None:
        last = lstm_h_n[:, -1]
    else:
        last = lstm_h_n[
            torch.arange(lstm_h_n.size(0), device=lstm_h_n.device), lengths - 1
        ]
    if bidirectional:
        h_size = lstm_h_n.size(2) // 2
        # cat(h_last_forward, h_last_revers)
        last = torch.cat((last[:, :h_size], lstm_h_n[:, 0, h_size:]), dim=1)
    return last


class RNNPooling:
    def __init__(self, h_size: int, bidirectional: bool = False):
        self._h_size = h_size
        self._bidirectional = bidirectional

    def __call__(
        self, h_n: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        raise NotImplementedError()

    @property
    def out_featurs(self) -> int:
        return self._h_size * (2 if self._bidirectional else 1)


class AvgPooling(RNNPooling):
    def __init__(self, h_size: int, bidirectional: bool):
        super().__init__(h_size=h_size, bidirectional=bidirectional)

    @property
    def out_featurs(self) -> int:
        # cat(avg_h_n, ho_n)
        return super().out_featurs * 2

    def __call__(self, lstm_h_n: torch.Tensor, lengths: torch.Tensor | None = None):
        h_last = _last_step(lstm_h_n, lengths, self._bidirectional)
        if lengths is None:
            avg_h_n = torch.mean(lstm_h_n, dim=1)
        else:
            mask = _valid_steps_mask(lengths, lstm_h_n.size(1))
            avg_h_n = (lstm_h_n * mask[..., None]).sum(dim=1) / lengths[:, None]
        out = torch.cat((avg_h_n, h_last), dim=1)
        return out


class Hn(RNNPooling):
    def __init__(self, h_size: int, bidirectional: bool):
        super().__init__(h_size=h_size, bidirectional=bidirectional)

    def __call__(self, h_n: torch.Tensor, lengths: torch.Tensor | None = None):
        return _last_step(h_n, lengths, self._bidirectional)


class AttentionPooling(nn.Module):
    """Additive (Bahdanau-style) attention that pools (B, T, D) -> (B, D)."""

    def __init__(self, h_size, bidirectional: bool):
        super().__init__()
        # Linear layer to calculate attention scores
        self._out_featurs = h_size * (2 if bidirectional else 1)
        self.proj = nn.Linear(self._out_featurs, self._out_featurs)
        self.s = nn.Linear(in_features=self._out_featurs, out_features=1)
        self.a: torch.Tensor

    def forward(self, h_n: torch.Tensor, lengths: torch.Tensor | None = None):
        s = self.s(torch.tanh(self.proj(h_n)))
        if lengths is not None:
            mask = _valid_steps_mask(lengths, h_n.size(1))
            s = s.masked_fill(~mask[..., None], float("-inf"))
        s = s.squeeze(-1)
        self.a = F.softmax(s, dim=1)
        # pooled_h_n = torch.sum(self.a * h_n, dim=1)
        pooled_h_n = torch.bmm(self.a.unsqueeze(1), h_n).squeeze(1)  # (B, D)

        return pooled_h_n

    @property
    def out_featurs(self) -> int:
        return self._out_featurs


class Pooling(Protocol):
    @property
    def out_featurs(self) -> int: ...
    def __call__(
        self, h_n: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor: ...


class PoolingType(Enum):
    AVG = auto()
    LAST = auto()
    ATT = auto()


def _create_pooling(
    ca_type: PoolingType, h_size: int, bidirectional: bool
) -> RNNPooling:
    match ca_type:
        case PoolingType.LAST:
            return Hn(h_size=h_size, bidirectional=bidirectional)
        case PoolingType.AVG:
            return AvgPooling(h_size=h_size, bidirectional=bidirectional)


@dataclass(frozen=True)
class LSTMWithPoolingConfig:
    pooling_type: PoolingType = PoolingType.ATT


class LSTMWithPooling(nn.Module):
    def __init__(
        self,
        input_size: int,
        h_size: int,
        pooling_type: PoolingType = PoolingType.AVG,
        bidirectional: bool = False,
        num_layers=1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=h_size,
            batch_first=True,
            num_layers=num_layers,
            bidirectional=bidirectional,
        )
        self.pooling: Pooling
        if pooling_type == PoolingType.ATT:
            self.pooling: Pooling = AttentionPooling(
                h_size=h_size, bidirectional=bidirectional
            )
        else:
            self.pooling: Pooling = _create_pooling(
                pooling_type, h_size=h_size, bidirectional=self.lstm.bidirectional
            )
        self.num_classes = num_classes
        if num_classes > 0:
            self.e2o = nn.Linear(
                in_features=self.ctx_aw.out_featurs, out_features=num_classes
            )

    def forward(self, batch: torch.Tensor, lengths: torch.Tensor | None = None):
        """
        batch: [B, T, input_size] padded sequences.
        lengths: real length of each sequence (e.g. ``PaddedTabBatch.lengths``).
            When given, the LSTM runs on packed sequences and pooling/attention
            ignore padded steps, so a sequence's output does not depend on the
            other sequences in the batch. When omitted, every step is treated
            as real.
        lengths = None for unit tests
        """
        if lengths is None:
            h_n, _ = self.lstm(batch)
        else:
            packed = pack_padded_sequence(
                batch, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_h_n, _ = self.lstm(packed)
            h_n, _ = pad_packed_sequence(
                packed_h_n, batch_first=True, total_length=batch.size(1)
            )
        e = self.ctx_aw(h_n, lengths)
        if self.num_classes > 0:
            return self.e2o(e)
        return e
