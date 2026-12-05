"""Checks a report against configs/evals.yml: each check reads a number by dotted path and compares it with a
fixed value or with another number from the report, optionally as a ratio."""
from __future__ import annotations

OPS = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b, "le": lambda a, b: a <= b}


def get(report: dict, path: str):
    """Follows a dotted path. Keys may themselves contain dots (e.g. "svd@0.5"), so the longest matching key wins."""
    parts, cur = path.split("."), report
    i = 0
    while i < len(parts):
        if isinstance(cur, list):
            cur, i = cur[int(parts[i])], i + 1
            continue
        for j in range(len(parts), i, -1):
            key = ".".join(parts[i:j])
            if key in cur:
                cur, i = cur[key], j
                break
        else:
            raise KeyError(path)
    return cur


def evaluate(report: dict, contract: dict) -> list[dict]:
    out = []
    for c in contract["checks"]:
        a = get(report, c["metric"])
        if "ratio_to" in c:
            base = get(report, c["ratio_to"])
            a = a / base if base else None
        b = get(report, c["compare"]) if "compare" in c else c["value"]
        ok = a is not None and b is not None and bool(OPS[c["op"]](a, b))
        out.append({"id": c["id"], "owner": c["owner"], "claim": c["claim"], "value": a, "against": b, "passed": ok})
    return out
