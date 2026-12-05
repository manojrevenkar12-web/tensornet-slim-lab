"""Trains the dense teacher from scratch on the training split. Checkpoints are saved at fixed steps with their hash,
and each is scored on the dev windows, so the eval table compares checkpoints of one run on identical data."""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from tsl.data import tokens
from tsl.evals.harness import Registry, evaluate, model_sha
from tsl.model.gpt import from_cfg
from tsl.paths import ARTIFACTS


def batches(arr: np.ndarray, batch: int, ctx: int, rng: np.random.Generator):
    while True:
        starts = rng.integers(0, len(arr) - ctx - 1, size=batch)
        x = np.stack([arr[s:s + ctx + 1] for s in starts]).astype(np.int64)
        yield torch.from_numpy(x[:, :-1]), torch.from_numpy(x[:, 1:])


def lr_at(step: int, cfg: dict) -> float:
    t = cfg["teacher"]
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    p = (step - t["warmup"]) / max(1, t["steps"] - t["warmup"])
    return t["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train(cfg: dict) -> dict:
    torch.set_num_threads(2)
    man = tokens.prepare(cfg)
    t = cfg["teacher"]
    torch.manual_seed(t["seed"])
    vocab = tokens.load_tokenizer().get_vocab_size()
    model = from_cfg(cfg, vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    arr = tokens.load("train")
    gen = batches(arr, t["batch"], cfg["model"]["ctx"], np.random.default_rng(t["seed"]))
    dev = tokens.load_windows("dev_eval")
    bpt = man["splits"]["dev_eval"]["bytes"] / man["splits"]["dev_eval"]["tokens"]
    reg, curve, ckpts = Registry(), [], []
    t0 = time.time()
    for step in range(1, t["steps"] + 1):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, cfg)
        x, y = next(gen)
        loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            curve.append({"step": step, "train_loss": round(loss.item(), 4)})
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        if step in t["checkpoints_at"]:
            path = ARTIFACTS / f"teacher_{step}.pt"
            torch.save(model.state_dict(), path)
            m = evaluate(model, dev, bpt)
            sha = model_sha(model)
            reg.record(sha, man["splits"]["dev_eval"]["windows_sha"], m, f"teacher@{step}")
            ckpts.append({"step": step, "sha": sha, **m})
    info = {"params": sum(p.numel() for p in model.parameters()), "seconds": time.time() - t0, "curve": curve,
            "checkpoints": ckpts, "tokens_seen": t["steps"] * t["batch"] * cfg["model"]["ctx"], "vocab": vocab}
    (ARTIFACTS / "teacher.json").write_text(json.dumps(info, indent=1))
    return info


def load_teacher(cfg: dict, step: int | None = None):
    vocab = tokens.load_tokenizer().get_vocab_size()
    model = from_cfg(cfg, vocab)
    step = step or cfg["teacher"]["steps"]
    model.load_state_dict(torch.load(ARTIFACTS / f"teacher_{step}.pt"))
    model.eval()
    return model
