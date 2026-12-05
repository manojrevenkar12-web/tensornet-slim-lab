"""Edge packaging: export models to ONNX, run them with ONNX Runtime on CPU, and measure file size and latency.
int8 here is ONNX Runtime's own dynamic quantisation of the dense export, so it uses real int8 kernels."""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import onnxruntime as ort
import torch


def export(model: torch.nn.Module, path: str, seq: int) -> None:
    model.eval()
    x = torch.zeros(1, seq, dtype=torch.long)
    torch.onnx.export(model, (x,), path, input_names=["idx"], output_names=["logits"], opset_version=18, dynamo=False)


def latency(path: str, seq: int, repeats: int, vocab: int) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).integers(0, vocab, size=(1, seq), dtype=np.int64)
    for _ in range(3):
        sess.run(None, {"idx": x})
    lat = []
    for _ in range(repeats):
        t = time.perf_counter()
        sess.run(None, {"idx": x})
        lat.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "mb": os.path.getsize(path) / 1e6}


def torch_latency(model: torch.nn.Module, seq: int, repeats: int) -> float:
    torch.set_num_threads(1)
    x = torch.zeros(1, seq, dtype=torch.long)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        lat = []
        for _ in range(repeats):
            t = time.perf_counter()
            model(x)
            lat.append((time.perf_counter() - t) * 1000)
    torch.set_num_threads(2)
    return float(np.percentile(lat, 50))


def run(models: dict[str, torch.nn.Module], cfg: dict, vocab: int) -> list[dict]:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    d = cfg["deploy"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, m in models.items():
            p = os.path.join(tmp, f"{name}.onnx")
            export(m, p, d["seq"])
            rows.append({"model": name, "runtime": "onnxruntime", **latency(p, d["seq"], d["repeats"], vocab),
                         "torch_p50_ms": torch_latency(m, d["seq"], d["repeats"])})
            if name == "dense":
                q = os.path.join(tmp, "dense_int8.onnx")
                quantize_dynamic(p, q, weight_type=QuantType.QInt8)
                rows.append({"model": "dense_int8_ort", "runtime": "onnxruntime", **latency(q, d["seq"], d["repeats"], vocab),
                             "torch_p50_ms": None})
    return rows
