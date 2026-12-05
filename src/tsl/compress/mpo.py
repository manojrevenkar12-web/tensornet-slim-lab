"""Matrix product operators (tensor trains for matrices), the decomposition behind tensor-network LLM compression.

A weight W of shape (m, n), with m = m1*m2*m3 and n = n1*n2*n3, is reshaped to a 6-way tensor, its axes are paired
(m1 n1)(m2 n2)(m3 n3), and it is split by successive truncated SVDs into three cores
    G1 (m1, n1, chi1)   G2 (chi1, m2, n2, chi2)   G3 (chi2, m3, n3).
The bond dimensions chi1, chi2 set the size. With chi at full rank the cores reproduce W exactly; truncating them
keeps the largest singular values at each cut, i.e. the correlations that matter most between groups of indices.
The layer never rebuilds W: a forward pass contracts the input against the three cores."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def factorize(n: int, k: int = 3) -> list[int]:
    """n as k factors, as balanced as possible."""
    primes, x, p = [], n, 2
    while p * p <= x:
        while x % p == 0:
            primes.append(p)
            x //= p
        p += 1
    if x > 1:
        primes.append(x)
    out = [1] * k
    for q in sorted(primes, reverse=True):
        out[out.index(min(out))] *= q
    return sorted(out)


def tt_svd(w: torch.Tensor, ms: list[int], ns: list[int], chi: tuple[int, int]) -> list[torch.Tensor]:
    (m1, m2, m3), (n1, n2, n3) = ms, ns
    t = w.reshape(m1, m2, m3, n1, n2, n3).permute(0, 3, 1, 4, 2, 5).reshape(m1 * n1, -1)
    u, s, vh = torch.linalg.svd(t, full_matrices=False)
    c1 = min(chi[0], s.numel())
    g1 = u[:, :c1].reshape(m1, n1, c1)
    rest = (torch.diag(s[:c1]) @ vh[:c1]).reshape(c1 * m2 * n2, m3 * n3)
    u, s, vh = torch.linalg.svd(rest, full_matrices=False)
    c2 = min(chi[1], s.numel())
    g2 = u[:, :c2].reshape(c1, m2, n2, c2)
    g3 = (torch.diag(s[:c2]) @ vh[:c2]).reshape(c2, m3, n3)
    return [g1, g2, g3]


def mpo_params(ms: list[int], ns: list[int], chi: tuple[int, int]) -> int:
    return ms[0] * ns[0] * chi[0] + chi[0] * ms[1] * ns[1] * chi[1] + chi[1] * ms[2] * ns[2]


def max_chi(ms: list[int], ns: list[int]) -> tuple[int, int]:
    return (min(ms[0] * ns[0], ms[1] * ns[1] * ms[2] * ns[2]), min(ms[2] * ns[2], ms[0] * ns[0] * ms[1] * ns[1]))


def chi_for_budget(ms: list[int], ns: list[int], budget: int) -> tuple[int, int]:
    """The largest uniform bond dimension (capped at each cut's full rank) whose cores fit the parameter budget."""
    full = max_chi(ms, ns)
    best = (1, 1)
    for c in range(1, max(full) + 1):
        chi = (min(c, full[0]), min(c, full[1]))
        if mpo_params(ms, ns, chi) <= budget:
            best = chi
    return best


class MPOLinear(nn.Module):
    def __init__(self, cores: list[torch.Tensor], ms: list[int], ns: list[int], bias: torch.Tensor | None, bits: int | None = None):
        super().__init__()
        self.ms, self.ns, self.bits = ms, ns, bits
        self.factored = False  # True: contract the input against the cores; False: rebuild W from the cores (same maths)
        self.g1, self.g2, self.g3 = (nn.Parameter(c.contiguous().clone()) for c in cores)
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None
        self.in_features, self.out_features = math.prod(ns), math.prod(ms)

    @classmethod
    def from_linear(cls, lin: nn.Linear, chi: tuple[int, int] | None = None, budget: int | None = None, k: int = 3) -> MPOLinear:
        ms, ns = factorize(lin.out_features, k), factorize(lin.in_features, k)
        if chi is None:
            chi = chi_for_budget(ms, ns, budget)
        cores = tt_svd(lin.weight.detach().float(), ms, ns, chi)
        return cls(cores, ms, ns, lin.bias.detach() if lin.bias is not None else None)

    def cores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.bits is None:
            return self.g1, self.g2, self.g3
        return tuple(_fake_quant(g, self.bits) for g in (self.g1, self.g2, self.g3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.factored:
            y = x @ self.dense().T
            return y + self.bias if self.bias is not None else y
        lead = x.shape[:-1]
        n1, n2, n3 = self.ns
        g1, g2, g3 = self.cores()
        t = x.reshape(-1, n1, n2, n3)
        t = torch.einsum("bjkl,cml->bjkcm", t, g3)
        t = torch.einsum("bjkcm,aqkc->bjamq", t, g2)
        y = torch.einsum("bjamq,pja->bpqm", t, g1).reshape(*lead, self.out_features)
        return y + self.bias if self.bias is not None else y

    def dense(self) -> torch.Tensor:
        (m1, m2, m3), (n1, n2, n3) = self.ms, self.ns
        w = torch.einsum("pja,aqkc,cml->pqmjkl", *self.cores())
        return w.reshape(m1 * m2 * m3, n1 * n2 * n3)

    def n_params(self) -> int:
        return self.g1.numel() + self.g2.numel() + self.g3.numel()

    def storage_bytes(self) -> int:
        n = self.n_params()
        body = n * 4 if self.bits is None else n * self.bits // 8 + 3 * 4 * 2  # one fp16 scale per core slice group
        return body + (self.bias.numel() * 4 if self.bias is not None else 0)


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):  # noqa: D102
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):  # noqa: D102
        return g


def _fake_quant(g: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = g.abs().amax().clamp_min(1e-8) / qmax
    return torch.clamp(_RoundSTE.apply(g / scale), -qmax - 1, qmax) * scale
