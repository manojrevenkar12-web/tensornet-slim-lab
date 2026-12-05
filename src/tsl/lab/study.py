"""The study for one split: the teacher scored on that split's evaluation windows, then every compression method at
every budget, before and after the same healing, for each seed; RL with both verifiers; paired comparisons.

Development split: matplotlib and SQLAlchemy windows, seeds 1-3. Held-out split: eight web/CLI libraries the
teacher never saw, seeds 101-103, run once after the claims in configs/evals.yml were written."""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

from tsl.compress.apply import compress, footprint, set_factored
from tsl.data import tokens
from tsl.deploy.onnx_bench import torch_latency
from tsl.evals.harness import Registry, evaluate, logits_on, model_sha
from tsl.rl import grpo
from tsl.train.heal import distill
from tsl.train.teacher import load_teacher

EVALSET = {"dev": "dev_eval", "heldout": "heldout_eval"}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def plan(cfg: dict) -> list[tuple[str, float]]:
    c = cfg["compress"]
    out = []
    for m in c["methods"]:
        if m in ("int8", "int4"):
            out.append((m, 1.0))
        else:
            out.extend((m, b) for b in c["budgets"])
    out.append(("mpo_int8", 0.5))
    return out


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _sd(v):
    v = [x for x in v if x is not None]
    return float(np.std(v)) if len(v) > 1 else 0.0


def _boot(d: list[float], n: int = 4000) -> dict:
    a = np.asarray(d, float)
    rng = np.random.default_rng(0)
    m = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    return {"mean": float(a.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n": len(a)}


def run_split(split: str, cfg: dict) -> dict:
    torch.set_num_threads(2)
    man = tokens.prepare(cfg)
    es = EVALSET[split]
    win = tokens.load_windows(es)
    bpt = man["splits"][es]["bytes"] / man["splits"][es]["tokens"]
    train = tokens.load("train")
    teacher = load_teacher(cfg)
    reg = Registry()
    t_metrics = evaluate(teacher, win, bpt)
    again = evaluate(teacher, win, bpt)
    rec = reg.record(model_sha(teacher), man["splits"][es]["windows_sha"], t_metrics, f"teacher on {es}")
    t_logits = logits_on(teacher, win)
    t_foot = footprint(teacher)
    t_lat = torch_latency(teacher, cfg["deploy"]["seq"], cfg["deploy"]["repeats"])
    rows, sensitivity = [], None
    seeds = cfg["seeds"][split]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, len(train) - cfg["model"]["ctx"] - 1, cfg["compress"]["calib_windows"])
        calib = np.stack([train[s:s + cfg["model"]["ctx"] + 1] for s in starts]).astype(np.int64)
        for method, budget in plan(cfg):
            t0 = time.perf_counter()
            student, info = compress(teacher, method, budget, calib, cfg)
            if "sensitivity" in info and seed == seeds[0] and budget == min(cfg["compress"]["budgets"]):
                sensitivity = info.pop("sensitivity")
            info.pop("sensitivity", None)
            before = evaluate(student, win, bpt, t_logits)
            heal_curve = distill(student, teacher, train, cfg, seed)
            after = evaluate(student, win, bpt, t_logits)
            lat = None
            if seed == seeds[0]:
                set_factored(student, True)  # deployed form: contract against the cores, never rebuild W
                lat = torch_latency(student, cfg["deploy"]["seq"], cfg["deploy"]["repeats"])
                set_factored(student, False)
            rows.append({"seed": seed, **info, "before": before, "after": after, "heal_curve": heal_curve,
                         "torch_p50_ms": lat, "seconds": time.perf_counter() - t0})
            _log(f"[{split}] seed {seed} {method}@{budget}: bpb {before['bpb']:.3f} -> {after['bpb']:.3f} "
                 f"(teacher {t_metrics['bpb']:.3f}) bytes {info['compressible_bytes'] / t_foot['compressible_bytes']:.2f}")
    rl = rl_block(split, cfg, teacher, win, bpt, seeds[0])
    return aggregate(split, cfg, man, es, t_metrics, again, rec, t_foot, t_lat, rows, sensitivity, rl)


def rl_block(split: str, cfg: dict, teacher, win: np.ndarray, bpt: float, seed: int) -> dict:
    """GRPO with each verifier. Training prompts come from the training split; scoring prompts from this split's
    evaluation windows, so the policy is never optimised on the text it is scored on."""
    tok = tokens.load_tokenizer()
    train_windows = tokens.windows(tokens.load("train"), 512, cfg["model"]["ctx"], seed)
    rl = {}
    for strict in (False, True):
        res = grpo.train(teacher, tok, train_windows, win, cfg, seed, strict)
        pol = res.pop("policy")
        res["bpb_after"] = evaluate(pol, win, bpt)["bpb"]
        rl[res["verifier"]] = res
        _log(f"[{split}] GRPO {res['verifier']}: strict {res['before']['strict_pass']:.2f} -> {res['after']['strict_pass']:.2f}, "
             f"lax {res['before']['lax_pass']:.2f} -> {res['after']['lax_pass']:.2f}, bpb {res['bpb_after']:.3f}")
    return rl


def aggregate(split, cfg, man, es, t_metrics, again, rec, t_foot, t_lat, rows, sensitivity, rl) -> dict:
    methods = {}
    for method, budget in plan(cfg):
        rs = [r for r in rows if r["method"] == method and r["budget"] == budget]
        key = f"{method}@{budget:g}" if method not in ("int8", "int4") else method
        methods[key] = {
            "method": method, "budget": budget,
            "params_frac": rs[0]["compressible_params"] / t_foot["compressible_params"],
            "bytes_frac": rs[0]["compressible_bytes"] / t_foot["compressible_bytes"],
            "model_bytes": rs[0]["model_bytes"],
            "bpb_before": _mean([r["before"]["bpb"] for r in rs]), "bpb_after": _mean([r["after"]["bpb"] for r in rs]),
            "bpb_after_sd": _sd([r["after"]["bpb"] for r in rs]),
            "gap_after": _mean([r["after"]["bpb"] - t_metrics["bpb"] for r in rs]),
            "kl_after": _mean([r["after"]["kl_to_teacher"] for r in rs]),
            "agree_after": _mean([r["after"]["agree_top1"] for r in rs]),
            "top1_after": _mean([r["after"]["top1"] for r in rs]),
            "torch_p50_ms": _mean([r["torch_p50_ms"] for r in rs]),
            "heal_gain": _mean([r["before"]["bpb"] - r["after"]["bpb"] for r in rs]),
        }

    def paired(a: str, b: str, metric: str = "bpb") -> dict:
        (ma, ba), (mb, bb) = a.split("@") if "@" in a else (a, "1"), b.split("@") if "@" in b else (b, "1")
        ra = {r["seed"]: r["after"][metric] for r in rows if r["method"] == ma and r["budget"] == float(ba)}
        rb = {r["seed"]: r["after"][metric] for r in rows if r["method"] == mb and r["budget"] == float(bb)}
        return _boot([rb[s] - ra[s] for s in ra])  # positive: a is better (lower bpb)

    budgets = cfg["compress"]["budgets"]
    pairs = {f"mpo_vs_svd@{b:g}": paired(f"mpo@{b}", f"svd@{b}") for b in budgets}
    pairs.update({f"sensitive_vs_uniform@{b:g}": paired(f"mpo_sensitive@{b}", f"mpo@{b}") for b in budgets})
    pairs.update({f"mpo_vs_prune@{b:g}": paired(f"mpo@{b}", f"prune_structured@{b}") for b in budgets})
    pairs["mpo_int8_vs_int4"] = paired("mpo_int8@0.5", "int4")
    heal = [r["before"]["bpb"] - r["after"]["bpb"] for r in rows]
    return {"split": split, "evalset": es, "seeds": cfg["seeds"][split], "windows": int(cfg["eval"]["windows"]),
            "evalset_sha": man["splits"][es]["windows_sha"], "bytes_per_token": man["splits"][es]["bytes"] / man["splits"][es]["tokens"],
            "teacher": {**t_metrics, **t_foot, "torch_p50_ms": t_lat, "reproduced": again == t_metrics,
                        "registry_reproduced": rec.get("reproduced")},
            "methods": methods, "paired": pairs, "heal_all": _boot(heal), "sensitivity": sensitivity, "rl": rl,
            "runs": [{k: v for k, v in r.items() if k != "heal_curve"} for r in rows]}
