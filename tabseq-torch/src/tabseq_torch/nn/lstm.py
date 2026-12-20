from collections.abc import Sequence
from dataclasses import dataclass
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
        dropout: float = 0.1,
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
        self.dropout = nn.Dropout(dropout)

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
        pooled_h = self.pooling(h_n, lengths)
        h = self.dropout(pooled_h)
        return h

    @property
    def h_size(self) -> int:
        return self.pooling.out_featurs


class LSTMAttentionBlock(nn.Module):
    """One LSTM layer followed by multi-head self-attention."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_heads: int = 4,
        bidirectional: bool = False,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.causal = causal
        self.out_size = hidden_size * (2 if bidirectional else 1)

        if self.out_size % num_heads != 0:
            raise ValueError(
                f"LSTM output size ({self.out_size}) must be divisible by num_heads ({num_heads})"
            )
        if causal and bidirectional:
            raise ValueError("A causal block cannot use a bidirectional LSTM.")

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        # Project the input for the residual connection if the sizes differ.
        self.res_proj = (
            nn.Linear(input_size, self.out_size)
            if input_size != self.out_size
            else nn.Identity()
        )
        self.norm1 = nn.LayerNorm(self.out_size)

        self.attn = nn.MultiheadAttention(
            embed_dim=self.out_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(self.out_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        batch: torch.Tensor,  # (B, T, input_size)
        lengths: torch.Tensor = None,  # (B,)
        pad_mask: torch.Tensor = None,  # (B, T), True = pad
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        B, T, _ = batch.shape

        # ---- LSTM (packed so padding doesn't pollute the hidden state) ----
        if lengths is not None:
            packed = pack_padded_sequence(
                batch, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, (h, c) = self.lstm(packed, state)
            lstm_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=T
            )
        else:
            lstm_out, (h, c) = self.lstm(batch, state)

        y = self.norm1(self.res_proj(batch) + self.dropout(lstm_out))

        # ---- Self-attention over the LSTM outputs ----
        attn_mask = None
        if self.causal:
            # True above the diagonal = position j is not visible from position i.
            attn_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=batch.device), diagonal=1
            )

        attn_out, attn_weights = self.attn(
            y,
            y,
            y,
            key_padding_mask=pad_mask,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=True,  # (B, T, T)
        )
        out = self.norm2(y + self.dropout(attn_out))

        # Zero out padded positions so they stay clean for the next block.
        if pad_mask is not None:
            out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        return out, (h, c), attn_weights


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Return a bool mask of shape (B, T) where True marks PADDED positions."""
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)  # (1, T)
    return idx >= lengths.unsqueeze(1)


@dataclass(frozen=True)
class MultiLayerLSTMConfig:
    pooling_type: PoolingType = PoolingType.ATT


class MultiLayerLSTM(nn.Module):
    """
    Stack of LSTM -> Attention blocks.

    Args:
        input_size:    features per timestep of the input.
        h_size:   LSTM hidden size per direction.
        num_layers:    number of LSTM+Attention blocks.
        num_heads:     attention heads per block.
        output_size:   if given, adds attention pooling + a linear head and
                       returns (B, output_size). If None, returns (B, T, D).
        bidirectional: use bidirectional LSTMs.
        dropout:       dropout used inside every block.
        causal:        mask future timesteps in attention (forces unidirectional).
    """

    def __init__(
        self,
        input_size: int,
        h_size: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        output_size: int | None = None,
        bidirectional: bool = False,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_size = input_size
        for _ in range(num_layers):
            block = LSTMAttentionBlock(
                input_size=in_size,
                hidden_size=h_size,
                num_heads=num_heads,
                bidirectional=bidirectional,
                dropout=dropout,
                causal=causal,
            )
            self.blocks.append(block)
            in_size = block.out_size

        self.out_dim = in_size
        self.head = None
        if output_size is not None:
            self.pool = AttentionPooling(self.out_dim)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.out_dim, output_size),
            )

    def forward(
        self,
        batch: torch.Tensor,  # (B, T, input_size)
        lengths: torch.Tensor | None = None,  # (B,) true lengths, optional
        return_attention: bool = False,
    ):
        _, T, _ = batch.shape
        pad_mask = (
            lengths_to_padding_mask(lengths.to(batch.device), T)
            if lengths is not None
            else None
        )

        all_attn: list[torch.Tensor] = []
        final_states = []
        for block in self.blocks:
            h_n, state, attn = block(batch, lengths=lengths, pad_mask=pad_mask)
            all_attn.append(attn)
            final_states.append(state)

        if self.head is None:
            out = h_n  # (B, T, D)
        else:
            pooled_h_n, pool_w = self.pool(h_n, pad_mask)
            all_attn.append(pool_w)
            out = self.head(pooled_h_n)  # (B, output_size)

        if return_attention:
            return out, all_attn, final_states
        return out
