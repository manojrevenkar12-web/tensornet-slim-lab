"""Systems measurements that do not depend on the split: parallel strategies against one process, and edge
packaging with ONNX Runtime. Written to reports/systems.json."""
from __future__ import annotations

import numpy as np

from tsl.compress.apply import compress, set_factored
from tsl.data import tokens
from tsl.deploy import onnx_bench
from tsl.parallel.bench import run_all
from tsl.train.teacher import load_teacher


def run(cfg: dict) -> dict:
    par = run_all(cfg)
    teacher = load_teacher(cfg)
    train = tokens.load("train")
    calib = np.stack([train[s:s + cfg["model"]["ctx"] + 1] for s in range(0, 32_000, 1000)]).astype(np.int64)
    models = {"dense": teacher}
    for name, (m, b) in {"mpo_factored@0.25": ("mpo", 0.25), "svd@0.25": ("svd", 0.25), "prune@0.25": ("prune_structured", 0.25)}.items():
        student, _ = compress(teacher, m, b, calib, cfg)
        if m == "mpo":
            set_factored(student, True)
        models[name] = student
    vocab = tokens.load_tokenizer().get_vocab_size()
    return {"parallel": par, "onnx": onnx_bench.run(models, cfg, vocab)}
