"""Healing: a short distillation from the dense teacher, the same number of steps and tokens for every method.
Quantised layers train through their rounding with a straight-through estimator."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tsl.train.teacher import batches


def distill(student: torch.nn.Module, teacher: torch.nn.Module, train: np.ndarray, cfg: dict, seed: int) -> list[float]:
    c = cfg["compress"]
    torch.manual_seed(seed)
    gen = batches(train, c["heal_batch"], cfg["model"]["ctx"], np.random.default_rng(seed))
    opt = torch.optim.AdamW(student.parameters(), lr=c["heal_lr"], weight_decay=0.0)
    temp = c["heal_temp"]
    teacher.eval()
    student.train()
    losses = []
    for step in range(c["heal_steps"]):
        x, _ = next(gen)
        with torch.no_grad():
            t = F.log_softmax(teacher(x) / temp, -1)
        s = F.log_softmax(student(x) / temp, -1)
        loss = (t.exp() * (t - s)).sum(-1).mean() * temp * temp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == c["heal_steps"] - 1:
            losses.append(round(loss.item(), 5))
    student.eval()
    return losses
