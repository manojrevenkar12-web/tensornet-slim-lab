"""The evaluation harness. Every result is keyed by the checkpoint hash, the eval-set hash and the harness version,
so a number is only ever compared with numbers from the same windows, and re-running gives the same digits."""
from __future__ import annotations

import hashlib
import io
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from tsl.paths import ARTIFACTS

HARNESS_VERSION = "1"


def model_sha(model: torch.nn.Module) -> str:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


@torch.no_grad()
def logits_on(model: torch.nn.Module, windows: np.ndarray, batch: int = 32) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(windows[i:i + batch, :-1])
        out.append(model(x).float())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model: torch.nn.Module, windows: np.ndarray, bytes_per_token: float, teacher_logits: torch.Tensor | None = None) -> dict:
    torch.manual_seed(0)
    lg = logits_on(model, windows)
    y = torch.from_numpy(windows[:, 1:])
    nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
    acc = (lg.argmax(-1) == y).float().mean().item()
    out = {"loss": nll, "bpb": nll / math.log(2) / bytes_per_token, "top1": acc}
    if teacher_logits is not None:
        lp, lq = F.log_softmax(teacher_logits, -1), F.log_softmax(lg, -1)
        out["kl_to_teacher"] = (lp.exp() * (lp - lq)).sum(-1).mean().item()
        out["agree_top1"] = (teacher_logits.argmax(-1) == lg.argmax(-1)).float().mean().item()
    return {k: round(v, 6) for k, v in out.items()}


class Registry:
    """Append-only JSONL of results. A repeated (checkpoint, eval set, harness) key must reproduce the stored numbers."""

    def __init__(self, path=ARTIFACTS / "eval_registry.jsonl"):
        self.path = path

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]

    def record(self, ckpt: str, evalset: str, metrics: dict, label: str) -> dict:
        key = {"checkpoint": ckpt, "evalset": evalset, "harness": HARNESS_VERSION}
        for r in self._rows():
            if all(r[k] == v for k, v in key.items()):
                same = all(abs(r["metrics"][m] - metrics[m]) < 1e-6 for m in metrics)
                return {**r, "reproduced": same}
        row = {**key, "label": label, "metrics": metrics}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return {**row, "reproduced": None}
