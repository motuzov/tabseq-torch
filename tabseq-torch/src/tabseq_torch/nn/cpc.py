from torch import Tensor
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss


def contrastive_loss(
    u: Tensor,
    v: Tensor,
    y: Tensor,
    margin: float = 1.0,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> Tensor:
    """Classical contrastive loss (Hadsell, Chopra, LeCun 2006).

    L_uv = 1/2 * Y * d(u, v)^2 + 1/2 * (1 - Y) * max(0, margin - d(u, v))^2

    Args:
        u, v: embeddings ``[n]`` (a single pair) or ``[B, n]`` (a batch of pairs).
        y: 1 for positive pairs (slices of the same entity), 0 for negative;
            scalar for 1D ``u``/``v``, ``[B]`` for batched.
        margin: soft minimal distance ``rho`` between dissimilar embeddings.
        eps: added to the difference before the norm so the gradient of the
            Euclidean distance is finite when ``u == v``.
        reduction: ``"none"`` | ``"mean"`` | ``"sum"``.
    """
    if u.shape != v.shape:
        raise ValueError(f"u and v must have the same shape, got {u.shape} and {v.shape}")
    d = F.pairwise_distance(u, v, p=2.0, eps=eps)  # [] or [B]
    y = y.to(d.dtype)
    loss = 0.5 * (y * d.pow(2) + (1 - y) * F.relu(margin - d).pow(2))
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"unknown reduction: {reduction!r}")


class ContrastiveLoss(_Loss):
    """Module wrapper around :func:`contrastive_loss`; ``forward(u, v, y)``."""

    def __init__(self, margin: float = 1.0, eps: float = 1e-6, reduction: str = "mean") -> None:
        super().__init__(reduction=reduction)
        self.margin = margin
        self.eps = eps

    def forward(self, u: Tensor, v: Tensor, y: Tensor) -> Tensor:
        return contrastive_loss(u, v, y, self.margin, self.eps, self.reduction)

    def extra_repr(self) -> str:
        return f"margin={self.margin}, reduction={self.reduction!r}"


__all__ = ["ContrastiveLoss", "contrastive_loss"]
