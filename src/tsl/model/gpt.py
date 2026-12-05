"""A small decoder-only transformer. Every compressible matrix is an nn.Linear named qkv, proj, fc1 or fc2, so the
compressors can swap any of them for a factorised, quantised or pruned layer without touching the model code."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

COMPRESSIBLE = ("qkv", "proj", "fc1", "fc2")


@dataclass
class GPTConfig:
    vocab: int
    d_model: int
    n_layer: int
    n_head: int
    ctx: int
    mlp_mult: int = 4


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        d = c.d_model
        self.n_head = c.n_head
        self.attn_scale: float | None = None  # set by structured pruning to keep the original temperature
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.fc1 = nn.Linear(d, c.mlp_mult * d)
        self.fc2 = nn.Linear(c.mlp_mult * d, d)

    def attn(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        hd = self.qkv.out_features // (3 * self.n_head)
        q, k, v = self.qkv(x).view(b, t, 3, self.n_head, hd).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
        return self.proj(y.transpose(1, 2).reshape(b, t, self.n_head * hd))

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab, c.d_model)
        self.pos = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def compressible(model: GPT) -> list[tuple[str, nn.Module]]:
    return [(f"blocks.{i}.{n}", getattr(b, n)) for i, b in enumerate(model.blocks) for n in COMPRESSIBLE]


def set_layer(model: GPT, name: str, layer: nn.Module) -> None:
    _, i, n = name.split(".")
    setattr(model.blocks[int(i)], n, layer)


def from_cfg(cfg: dict, vocab: int) -> GPT:
    m = cfg["model"]
    return GPT(GPTConfig(vocab=vocab, d_model=m["d_model"], n_layer=m["n_layer"], n_head=m["n_head"], ctx=m["ctx"], mlp_mult=m["mlp_mult"]))
