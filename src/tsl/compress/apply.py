"""Compress a copy of the teacher with one method at one budget.

Budgets are fractions of the compressible linear parameters (attention and MLP in every block). Quantised methods
are compared on storage bytes instead, since they keep every parameter. `mpo_sensitive` measures each layer's loss
increase at three sizes on calibration windows and spends the budget where it hurts least (greedy knapsack)."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from tsl.compress.layers import LowRankLinear, QuantLinear, n_params, prune_block
from tsl.compress.mpo import MPOLinear
from tsl.model.gpt import GPT, compressible, set_layer

QUANT_BITS = {"int8": 8, "int4": 4}


def set_factored(model: torch.nn.Module, flag: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, MPOLinear):
            mod.factored = flag


def layer_bytes(layer: torch.nn.Module) -> int:
    if hasattr(layer, "storage_bytes"):
        return layer.storage_bytes()
    return sum(p.numel() * 4 for p in layer.parameters())


def footprint(model: GPT) -> dict:
    comp = compressible(model)
    names = {n for n, _ in comp}
    comp_params = sum(n_params(m) for _, m in comp)
    comp_bytes = sum(layer_bytes(m) for _, m in comp)
    other = sum(p.numel() for n, p in model.named_parameters() if not any(n.startswith(x + ".") for x in names))
    return {"compressible_params": int(comp_params), "compressible_bytes": int(comp_bytes),
            "model_bytes": int(comp_bytes + other * 4)}


@torch.no_grad()
def calib_loss(model: GPT, windows: np.ndarray) -> float:
    x = torch.from_numpy(windows[:, :-1])
    y = torch.from_numpy(windows[:, 1:])
    lg = model(x)
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)).item()


def _mpo(lin, frac: float, bits: int | None = None) -> MPOLinear:
    layer = MPOLinear.from_linear(lin, budget=int(frac * lin.weight.numel()))
    layer.bits = bits
    return layer


def allocate(teacher: GPT, frac: float, calib: np.ndarray) -> tuple[dict[str, float], list[dict]]:
    """Per-layer fractions from {frac/2, frac, 2*frac} chosen to minimise the summed loss increase."""
    base = calib_loss(teacher, calib)
    options = sorted({frac / 2, frac, min(1.0, 2 * frac)})
    table = []
    for name, lin in compressible(teacher):
        row = {"layer": name, "full": lin.weight.numel(), "opts": {}}
        for f in options:
            m = copy.deepcopy(teacher)
            layer = _mpo(lin, f)
            set_layer(m, name, layer)
            row["opts"][f] = {"params": layer.n_params(), "delta": calib_loss(m, calib) - base}
        table.append(row)
    budget = frac * sum(r["full"] for r in table)
    choice = {r["layer"]: options[0] for r in table}
    used = sum(r["opts"][options[0]]["params"] for r in table)
    while True:
        best, best_gain = None, 0.0
        for r in table:
            cur = choice[r["layer"]]
            nxt = [f for f in options if f > cur]
            if not nxt:
                continue
            f = nxt[0]
            extra = r["opts"][f]["params"] - r["opts"][cur]["params"]
            gain = (r["opts"][cur]["delta"] - r["opts"][f]["delta"]) / max(extra, 1)
            if used + extra <= budget and gain > best_gain:
                best, best_gain = (r, f, extra), gain
        if best is None:
            break
        r, f, extra = best
        choice[r["layer"]] = f
        used += extra
    sens = [{"layer": r["layer"], "delta_at_frac": r["opts"][frac]["delta"], "chosen": choice[r["layer"]]} for r in table]
    return choice, sens


def compress(teacher: GPT, method: str, frac: float, calib: np.ndarray, cfg: dict) -> tuple[GPT, dict]:
    m = copy.deepcopy(teacher)
    info: dict = {"method": method, "budget": frac}
    if method in ("mpo", "mpo_int8"):
        for name, lin in compressible(teacher):
            set_layer(m, name, _mpo(lin, frac, 8 if method == "mpo_int8" else None))
    elif method == "mpo_sensitive":
        choice, sens = allocate(teacher, frac, calib)
        for name, lin in compressible(teacher):
            set_layer(m, name, _mpo(lin, choice[name]))
        info["sensitivity"] = sens
    elif method == "svd":
        for name, lin in compressible(teacher):
            r = LowRankLinear.rank_for_budget(lin.out_features, lin.in_features, int(frac * lin.weight.numel()))
            set_layer(m, name, LowRankLinear(lin, r))
    elif method == "prune_structured":
        hd = teacher.cfg.d_model // teacher.cfg.n_head
        for b in m.blocks:
            prune_block(b, frac, hd)
    elif method in QUANT_BITS:
        for name, lin in compressible(teacher):
            set_layer(m, name, QuantLinear(lin, QUANT_BITS[method], cfg["compress"]["int4_group"]))
    else:
        raise ValueError(method)
    info.update(footprint(m))
    return m, info
