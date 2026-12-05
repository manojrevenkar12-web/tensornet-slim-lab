"""The other compressors, each at a parameter or byte budget:
  LowRankLinear   truncated SVD, W ~ A B with rank k
  QuantLinear     symmetric int8 per output channel, or int4 per group of input columns, with a straight-through
                  estimator so healing can train through the rounding
  structured pruning of MLP hidden units and attention head dimensions, which shrinks real matrices"""
from __future__ import annotations

import torch
import torch.nn as nn


class LowRankLinear(nn.Module):
    def __init__(self, lin: nn.Linear, rank: int):
        super().__init__()
        u, s, vh = torch.linalg.svd(lin.weight.detach().float(), full_matrices=False)
        r = max(1, min(rank, s.numel()))
        root = s[:r].sqrt()
        self.a = nn.Parameter((u[:, :r] * root).contiguous())
        self.b = nn.Parameter((root[:, None] * vh[:r]).contiguous())
        self.bias = nn.Parameter(lin.bias.detach().clone()) if lin.bias is not None else None
        self.in_features, self.out_features = lin.in_features, lin.out_features

    @staticmethod
    def rank_for_budget(m: int, n: int, budget: int) -> int:
        return max(1, budget // (m + n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (x @ self.b.T) @ self.a.T
        return y + self.bias if self.bias is not None else y

    def n_params(self) -> int:
        return self.a.numel() + self.b.numel()


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):  # noqa: D102
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):  # noqa: D102
        return g


class QuantLinear(nn.Module):
    """Keeps a float shadow weight for healing; the forward pass always sees the quantised weight."""

    def __init__(self, lin: nn.Linear, bits: int, group: int = 32):
        super().__init__()
        self.bits, self.group = bits, group
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = nn.Parameter(lin.bias.detach().clone()) if lin.bias is not None else None
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def qweight(self) -> torch.Tensor:
        w = self.weight
        qmax = 2 ** (self.bits - 1) - 1
        if self.bits == 8:
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
            return torch.clamp(_RoundSTE.apply(w / scale), -qmax - 1, qmax) * scale
        g = w.reshape(w.shape[0], -1, self.group)
        scale = g.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / qmax
        return (torch.clamp(_RoundSTE.apply(g / scale), -qmax - 1, qmax) * scale).reshape_as(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.qweight().T
        return y + self.bias if self.bias is not None else y

    def storage_bytes(self) -> int:
        n = self.weight.numel()
        scales = self.out_features if self.bits == 8 else n // self.group
        return n * self.bits // 8 + scales * 2 + (self.bias.numel() * 4 if self.bias is not None else 0)


def prune_block(block: nn.Module, keep: float, head_dim: int) -> None:
    """Structured pruning of one block to `keep` of its compressible parameters: MLP hidden units ranked by
    |w_in| * |w_out|, attention head dimensions ranked by the norms of their q, k, v and output columns.
    Attention keeps at least a quarter of each head; the MLP takes the rest of the cut."""
    d = block.fc1.in_features
    hidden = block.fc1.out_features
    n_head = block.n_head
    full_attn, full_mlp = 4 * d * d, 2 * d * hidden
    target = keep * (full_attn + full_mlp)
    hd_keep = max(head_dim // 4, int(round(head_dim * min(1.0, keep))))
    attn = 4 * d * n_head * hd_keep
    h_keep = max(8, int((target - attn) // (2 * d)))
    h_keep = min(h_keep, hidden)
    # MLP
    score = block.fc1.weight.detach().norm(dim=1) * block.fc2.weight.detach().norm(dim=0)
    idx = torch.topk(score, h_keep).indices.sort().values
    fc1, fc2 = nn.Linear(d, h_keep), nn.Linear(h_keep, d)
    fc1.weight.data, fc1.bias.data = block.fc1.weight.data[idx].clone(), block.fc1.bias.data[idx].clone()
    fc2.weight.data, fc2.bias.data = block.fc2.weight.data[:, idx].clone(), block.fc2.bias.data.clone()
    block.fc1, block.fc2 = fc1, fc2
    # attention: the same kept dimensions for q, k and v inside each head
    w, b = block.qkv.weight.data, block.qkv.bias.data
    q, k, v = w.view(3, n_head, head_dim, d)
    po = block.proj.weight.data.view(d, n_head, head_dim)
    keep_idx = []
    for h in range(n_head):
        s = q[h].norm(dim=1) * k[h].norm(dim=1) + v[h].norm(dim=1) * po[:, h].norm(dim=0)
        keep_idx.append(torch.topk(s, hd_keep).indices.sort().values)
    sel = lambda t, i: torch.stack([t[h][keep_idx[h]] for h in range(n_head)])  # noqa: E731
    new_w = torch.stack([sel(q, 0), sel(k, 1), sel(v, 2)]).reshape(3 * n_head * hd_keep, d)
    bq = b.view(3, n_head, head_dim)
    new_b = torch.stack([torch.stack([bq[j][h][keep_idx[h]] for h in range(n_head)]) for j in range(3)]).reshape(-1)
    qkv = nn.Linear(d, 3 * n_head * hd_keep)
    qkv.weight.data, qkv.bias.data = new_w.clone(), new_b.clone()
    proj = nn.Linear(n_head * hd_keep, d)
    proj.weight.data = torch.stack([po[:, h][:, keep_idx[h]] for h in range(n_head)], dim=1).reshape(d, -1).clone()
    proj.bias.data = block.proj.bias.data.clone()
    block.qkv, block.proj = qkv, proj
    block.attn_scale = head_dim ** -0.5  # keep the teacher's attention temperature


def n_params(layer: nn.Module) -> int:
    if hasattr(layer, "n_params"):
        return layer.n_params()
    return layer.weight.numel()
