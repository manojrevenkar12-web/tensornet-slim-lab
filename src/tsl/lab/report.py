"""Writes README.md from docs/README.template.md and the console's data. Never edit those two files by hand."""
from __future__ import annotations

import json
import re
import sys

import yaml

from tsl.lab import lock
from tsl.lab.contract import evaluate
from tsl.paths import CONFIG, REPORTS, ROOT, WEB_DATA

LABEL = {"mpo": "MPO (tensor network)", "mpo_sensitive": "MPO, sensitivity-guided", "svd": "Truncated SVD",
         "prune_structured": "Structured pruning", "int8": "int8 (per channel)", "int4": "int4 (groups of 32)",
         "mpo_int8": "MPO + int8 cores"}


def _load(name: str):
    p = REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(v, d: int = 1) -> str:
    return "–" if v is None else f"{100 * v:.{d}f}%"


def num(v, d: int = 3) -> str:
    return "–" if v is None else f"{v:,.{d}f}"


def sgn(v, d: int = 3) -> str:
    return "–" if v is None else f"{v:+.{d}f}"


def _table(head, rows, align=None) -> str:
    align = align or "|---|" + "---:|" * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", align] + ["| " + " | ".join(r) + " |" for r in rows])


def label(key: str, m: dict) -> str:
    base = LABEL[m["method"]]
    return base if m["method"] in ("int8", "int4") else f"{base} @ {pct(m['budget'], 0)}"


def methods_table(s: dict) -> str:
    t = s["teacher"]
    rows = [["**Dense teacher**", "100%", "100%", num(t["bpb"]), num(t["bpb"]), "–", "–", "–", num(t["torch_p50_ms"], 1)]]
    order = sorted(s["methods"].items(), key=lambda kv: (-kv[1]["bytes_frac"], kv[1]["bpb_after"]))
    for k, m in order:
        rows.append([label(k, m), pct(m["params_frac"], 0), pct(m["bytes_frac"], 1), num(m["bpb_before"]),
                     f"{num(m['bpb_after'])} ± {m['bpb_after_sd']:.3f}", sgn(m["gap_after"]), num(m["kl_after"]),
                     pct(m["agree_after"]), num(m["torch_p50_ms"], 1)])
    return _table(["Method", "Parameters kept", "Storage", "Bits/byte, no healing", "Bits/byte after healing (± sd)",
                   "Gap to teacher", "KL to teacher", "Same top-1 as teacher", "CPU latency, ms (1 thread, 128 tokens)"], rows)


def paired_table(s: dict) -> str:
    names = {k: k for k in s["paired"]}
    pretty = {"mpo_vs_svd": "MPO vs truncated SVD", "sensitive_vs_uniform": "Sensitivity-guided vs uniform MPO",
              "mpo_vs_prune": "MPO vs structured pruning", "mpo_int8_vs_int4": "MPO + int8 cores vs int4 (same bytes)"}
    rows = []
    for k in names:
        base, _, b = k.partition("@")
        p = s["paired"][k]
        rows.append([pretty[base] + (f" @ {pct(float(b), 0)}" if b else ""), sgn(p["mean"]), f"{sgn(p['lo'])} to {sgn(p['hi'])}"])
    return _table(["Comparison after healing (same seeds)", "Bits/byte saved by the first", "95% bootstrap interval"], rows)


def sensitivity_table(s: dict) -> str:
    sens = s.get("sensitivity") or []
    rows = sorted(sens, key=lambda r: -r["delta_at_frac"])
    return _table(["Layer", "Loss increase when compressed alone", "Budget given (fraction kept)"],
                  [[r["layer"], sgn(r["delta_at_frac"], 4), pct(r["chosen"], 1)] for r in rows], "|---|---:|---:|")


def rl_table(dev: dict, held: dict | None) -> str:
    rows = []
    for split, s in (("development", dev), ("held-out", held)):
        if not s:
            continue
        for name, r in s["rl"].items():
            rows.append([f"GRPO, {name} verifier ({split} prompts)", f"{pct(r['before']['strict_pass'], 0)} → {pct(r['after']['strict_pass'], 0)}",
                     f"{pct(r['before']['lax_pass'], 0)} → {pct(r['after']['lax_pass'], 0)}",
                         f"{pct(r['before']['trivial'], 0)} → {pct(r['after']['trivial'], 0)}", num(r["bpb_after"])])
    return _table(["Run", "Passes strict verifier", "Passes lax verifier", "Trivial output (whitespace, comments)",
                   "Bits/byte after RL"], rows)


def parallel_table(sysr: dict | None) -> str:
    if not sysr:
        return "_Run `tsl systems`._"
    p = sysr["parallel"]
    rows = []
    for r in p["rows"]:
        diff = max(r.get("loss_diff", 0), r.get("param_diff", 0), r.get("grad_diff", 0))
        extra = ""
        if "idle_share" in r:
            extra = f"idle {pct(r['idle_share'], 0)} (GPipe bound {pct(r['bubble_theory'], 0)})"
        rows.append([r["strategy"], str(r["world"]), "✅" if r["matches_single_process"] else "❌", f"{diff:.1e}",
                     f"{r['comm_bytes_per_step'] / 1e3:,.0f} KB", f"{r['param_bytes_per_rank'] / 1e3:,.0f} KB",
                     f"{r['optimizer_bytes_per_rank'] / 1e3:,.0f} KB" if "optimizer_bytes_per_rank" in r else "–", extra])
    return _table(["Strategy", "Ranks", "Matches one process", "Largest difference", "Traffic per step and rank",
                   "Parameters per rank", "Optimizer state per rank", "Note"], rows, "|---|---:|---|---:|---:|---:|---:|---|")


def onnx_table(sysr: dict | None) -> str:
    if not sysr:
        return "_Run `tsl systems`._"
    rows = [[r["model"], f"{r['mb']:.2f}", f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}", num(r.get("torch_p50_ms"), 1)] for r in sysr["onnx"]]
    return _table(["Model", "ONNX file, MB", "ONNX Runtime p50 ms", "p95 ms", "PyTorch p50 ms"], rows)


def data_table(d: dict | None) -> str:
    if not d:
        return "_Run `tsl data`._"
    st = d["stats"]
    rows = []
    for split, lab in (("train", "Training"), ("dev_eval", "Development evaluation"), ("heldout_eval", "Held-out evaluation")):
        s = st[split]
        rows.append([lab, f"{s['collected']:,}", f"{s['after_filter']:,}", f"{s['after_exact']:,}", f"{s['after_near']:,}",
                     f"{s.get('decontaminated', 0):,}", f"{s['final_docs']:,}", f"{s['final_mb']:.1f}",
                     f"{d['splits'][split]['tokens']:,}"])
    return _table(["Split", "Files", "After filters", "After exact dedup", "After near-dedup", "Removed as held-out copies",
                   "Kept", "MB", "Tokens"], rows)


def teacher_table(t: dict | None) -> str:
    if not t:
        return "_Run `tsl teacher`._"
    rows = [[str(c["step"]), f"`{c['sha']}`", num(c["loss"]), num(c["bpb"]), pct(c["top1"])] for c in t["checkpoints"]]
    return _table(["Checkpoint (step)", "Hash", "Loss", "Bits/byte", "Top-1"], rows)


def claims_md(claims) -> str:
    f = lambda v: "–" if v is None else (f"{v:,.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    return _table(["", "Claim", "Measured", "Against"], [["✅" if c["passed"] else "❌", c["claim"], f(c["value"]), f(c["against"])]
                                                        for c in claims], "|---|---|---:|---:|")


def dev_vs_heldout(dev: dict, held: dict) -> str:
    rows = [["Dense teacher", num(dev["teacher"]["bpb"]), num(held["teacher"]["bpb"])]]
    for k, m in dev["methods"].items():
        rows.append([label(k, m), num(m["bpb_after"]), num(held["methods"][k]["bpb_after"])])
    return _table(["Model (bits/byte after healing)", "Development libraries", "Held-out libraries"], rows, "|---|---:|---:|")


def build() -> dict:
    dev = _load("dev")
    if dev is None:
        raise SystemExit("run `tsl dev` first")
    held, sysr, data, teacher = _load("heldout"), _load("systems"), _load("data"), _load("teacher")
    primary = held or dev
    claims = evaluate(primary, yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8"))) if (CONFIG / "evals.yml").exists() else []
    web = {"primary": "heldout" if held else "dev", "dev": dev, "heldout": held, "systems": sysr, "data": data,
           "teacher": {k: v for k, v in (teacher or {}).items()}, "claims": claims}
    m, t, p = primary["methods"], primary["teacher"], primary["paired"]
    vars_ = {
        "primary": ("the held-out libraries (requests, httpx, pydantic, starlette, click, jinja2, rich, urllib3), never trained on"
                    if held else "the development libraries (matplotlib, SQLAlchemy); held-out not run yet"),
        "methods_table": methods_table(primary), "paired_table": paired_table(primary), "sensitivity_table": sensitivity_table(dev),
        "rl_table": rl_table(dev, held), "parallel_table": parallel_table(sysr), "onnx_table": onnx_table(sysr),
        "data_table": data_table(data), "teacher_table": teacher_table(teacher), "claims": claims_md(claims),
        "claims_held": f"{sum(c['passed'] for c in claims)} of {len(claims)}",
        "dev_vs_heldout": dev_vs_heldout(dev, held) if held else "_Held-out not run yet._",
        "seeds": ", ".join(map(str, primary["seeds"])), "windows": str(primary["windows"]),
        "teacher_bpb": num(t["bpb"]), "teacher_params": f"{(teacher or {}).get('params', 0) / 1e6:.2f}M",
        "teacher_tokens": f"{(teacher or {}).get('tokens_seen', 0) / 1e6:.1f}M",
        "teacher_minutes": f"{(teacher or {}).get('seconds', 0) / 60:.0f}",
    }
    for k, v in m.items():
        slug = k.replace("@", "_").replace(".", "")
        vars_[f"{slug}_bpb"] = num(v["bpb_after"])
        vars_[f"{slug}_before"] = num(v["bpb_before"])
        vars_[f"{slug}_gap"] = sgn(v["gap_after"])
        vars_[f"{slug}_ms"] = num(v["torch_p50_ms"], 1)
        vars_[f"{slug}_bytes"] = pct(v["bytes_frac"], 1)
    for k, v in p.items():
        slug = k.replace("@", "_").replace(".", "")
        vars_[f"p_{slug}"] = sgn(v["mean"])
        vars_[f"p_{slug}_ci"] = f"{sgn(v['lo'])} to {sgn(v['hi'])}"
    vars_["heal_mean"] = num(primary["heal_all"]["mean"])
    for prefix, split in (("rl", primary), ("devrl", dev)):
        for name, r in split["rl"].items():
            vars_[f"{prefix}_{name}_bpb"] = num(r["bpb_after"])
            for when in ("before", "after"):
                for mk in ("strict_pass", "lax_pass", "trivial"):
                    vars_[f"{prefix}_{name}_{when}_{mk}"] = pct(r[when][mk], 0)
    if sysr:
        rows = sysr["parallel"]["rows"]
        vars_["par_ok"] = f"{sum(r['matches_single_process'] for r in rows)} of {len(rows)}"
        vars_["par_worst"] = f"{max(max(r.get('loss_diff', 0), r.get('param_diff', 0), r.get('grad_diff', 0)) for r in rows):.1e}"
    text = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(vars_))
    if missing:
        raise SystemExit(f"README template needs: {missing}")
    text = re.sub(r"\{\{(\w+)\}\}", lambda x: vars_[x.group(1)], text)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "report.json").write_text(json.dumps(web, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    return web


def render() -> None:
    w = build()
    print(f"README.md and web/public/data/report.json from {w['primary']} results", file=sys.stderr)


def check() -> int:
    problems = lock.check()
    for p in problems:
        print(f"LOCK: {p}")
    held = _load("heldout")
    if (CONFIG / "evals.yml").exists():
        claims = evaluate(held or _load("dev"), yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8")))
        for c in claims:
            print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['id']}: {c['value']} vs {c['against']}")
        print(f"{sum(c['passed'] for c in claims)} of {len(claims)} claims hold on {'held-out' if held else 'dev'}")
    return 1 if problems else 0
