"""Runs every parallel strategy at each world size and compares it with the single-process reference."""
from __future__ import annotations

import torch

from tsl.parallel.strategies import WORKERS, run, single_reference


def _maxdiff(a, b) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))


def compare(name: str, res: dict, ref: dict) -> dict:
    row = {k: res[k] for k in ("comm_bytes_per_step", "param_bytes_per_rank", "step_ms") if k in res}
    if "optimizer_bytes_per_rank" in res:
        row["optimizer_bytes_per_rank"] = res["optimizer_bytes_per_rank"]
    if "params" in res:
        row["loss_diff"] = max(abs(a - b) for a, b in zip(res["losses"], ref["losses"], strict=True))
        row["param_diff"] = _maxdiff(res["params"], ref["params"])
    else:
        row["loss_diff"] = abs(res["losses"][0] - ref["first_loss"])
        row["grad_diff"] = max(float((g - ref["grads"][k]).abs().max()) for k, g in res["grads"].items())
    for k in ("idle_share", "bubble_theory"):
        if k in res:
            row[k] = res[k]
    return row


def run_all(cfg: dict, names=None) -> dict:
    p = cfg["parallel"]
    ref = single_reference(p)
    rows, port = [], 29600
    for world in p["world_sizes"]:
        for name in names or WORKERS:
            port += 1
            res = run(name, world, p, port)
            row = {"strategy": name, "world": world, **compare(name, res, ref)}
            worst = max(row.get("loss_diff", 0), row.get("param_diff", 0), row.get("grad_diff", 0))
            row["matches_single_process"] = bool(worst <= p["tolerance"])
            rows.append(row)
    ref_bytes = sum(t.numel() * 4 for t in ref["params"])
    return {"rows": rows, "reference_param_bytes": ref_bytes, "steps": p["steps"], "batch": p["batch"],
            "microbatches": p["microbatches"], "tolerance": p["tolerance"]}


if __name__ == "__main__":
    import json

    from tsl.config import load
    torch.set_num_threads(1)
    cfg = load()
    cfg["parallel"]["world_sizes"] = [2]
    print(json.dumps(run_all(cfg), indent=1, default=float))
