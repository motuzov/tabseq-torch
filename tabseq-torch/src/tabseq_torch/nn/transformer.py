import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

B, T, F_IN, N_CLASSES = 64, 20, 8, 3
KEY = 5  # in the probe task, the label lives at this timestep


class EncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer that keeps its last attention map."""

    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)
        self.last_attn = None  # (B, T+1, T+1), head-averaged

    def forward(self, x, pad_mask=None):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=True)
        self.last_attn = w.detach()
        x = x + self.drop(a)  # skip connection 1
        x = x + self.drop(self.ff(self.norm2(x)))  # skip connection 2
        return x


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sin/cos position encoding, computed for whatever length arrives.

    PE[p, 2i]   = sin(p / 10000^(2i/d))
    PE[p, 2i+1] = cos(p / 10000^(2i/d))

    No max_len and no parameters: only the d/2 frequencies are stored, and
    the table for the current length is rebuilt in forward(). Low dimensions
    oscillate fast (fine position), high dimensions slowly (coarse position).
    """

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        self.register_buffer("div", div, persistent=False)  # (ceil(d/2),)

    def encoding(self, length, device, dtype):
        pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)  # (L, 1)
        angles = pos * self.div.to(dtype)  # (L, ceil(d/2))
        pe = torch.zeros(length, self.d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles[:, : self.d_model // 2])  # handles odd d
        return pe

    def forward(self, x):  # x: (B, L, d)
        return x + self.encoding(x.size(1), x.device, x.dtype).unsqueeze(0)


class Transformer(nn.Module):
    """
    x (B, T, input_size)
      -> Linear to d_model
      -> prepend a learned [CLS] token
      -> + sinusoidal position encoding, any length (optional)
      -> N encoder layers
      -> LayerNorm, take the [CLS] position -> Dropout -> Linear -> logits
    """

    def __init__(
        self,
        input_size,
        d_model,
        nhead,
        num_layers,
        num_classes,
        dim_ff=None,
        dropout=0.1,
        use_pos=True,
    ):
        super().__init__()
        dim_ff = dim_ff or 4 * d_model
        self.input_proj = nn.Linear(input_size, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = SinusoidalPositionalEncoding(d_model) if use_pos else nn.Identity()
        self.in_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x, lengths=None):
        b, t, _ = x.shape
        h = self.input_proj(x)  # (B, T, d)
        h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1)  # (B, T+1, d)
        h = self.pos(h)  # CLS = position 0
        h = self.in_drop(h)

        pad_mask = None
        if lengths is not None:  # True = padding; CLS never padded
            idx = torch.arange(t, device=x.device)
            pad = idx.unsqueeze(0) >= lengths.unsqueeze(1)
            pad_mask = torch.cat(
                [torch.zeros(b, 1, dtype=torch.bool, device=x.device), pad], 1
            )

        for layer in self.layers:
            h = layer(h, pad_mask)

        cls_out = self.norm(h)[:, 0]  # (B, d)
        return self.fc(self.out_drop(cls_out))  # (B, num_classes)

    def cls_attention(self):
        """How much [CLS] attended to each timestep in the last layer: (B, T)."""
        return self.layers[-1].last_attn[:, 0, 1:]
