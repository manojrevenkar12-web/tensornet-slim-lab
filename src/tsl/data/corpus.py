"""The corpus: real Python source collected from installed libraries, filtered, deduplicated and decontaminated.

Steps, each counted in the report:
  collect   every .py file under the named sources
  filter    size bounds, very long lines (minified or generated), non-ASCII share
  exact     identical files after whitespace normalisation (sha256)
  near      MinHash + LSH over 5-token shingles; one file kept per near-duplicate cluster
  decontam  training files that are near-duplicates of any evaluation file are removed (vendored copies)"""
from __future__ import annotations

import hashlib
import os
import re
import sysconfig
import zlib
from dataclasses import dataclass, field

import numpy as np

_TOK = re.compile(r"\w+")
_PRIME = 4294967311  # first prime above 2**32: a * x + b stays below 2**64 for 31-bit a and 32-bit x


@dataclass
class Doc:
    source: str
    path: str
    text: str
    sha: str = ""
    sig: np.ndarray | None = field(default=None, repr=False)


def source_dirs(name: str, cfg: dict) -> list[str]:
    paths = sysconfig.get_paths()
    if name == "stdlib":
        return [paths["stdlib"]]
    for base in (paths["purelib"], os.path.expanduser("~/.local/lib/python3.13/site-packages")):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return [p]
    raise FileNotFoundError(f"source {name!r} is not installed")


def collect(name: str, cfg: dict) -> list[Doc]:
    out = []
    skip = set(cfg["corpus"]["stdlib_exclude"]) if name == "stdlib" else set()
    for root in source_dirs(name, cfg):
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in skip and not x.startswith("."))
            for f in sorted(files):
                if f.endswith(".py"):
                    p = os.path.join(d, f)
                    try:
                        text = open(p, encoding="utf-8").read()
                    except (UnicodeDecodeError, OSError):
                        continue
                    out.append(Doc(name, os.path.relpath(p, root), text))
    return out


def keep(doc: Doc, c: dict) -> bool:
    n = len(doc.text.encode("utf-8"))
    if n < c["min_bytes"] or n > c["max_bytes"]:
        return False
    if max((len(line) for line in doc.text.splitlines()), default=0) > c["max_line_chars"]:
        return False
    return sum(ch > "\x7f" for ch in doc.text) / max(len(doc.text), 1) <= c["max_non_ascii"]


def normalise(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def minhash(text: str, perm: int, shingle: int, seed: int = 0) -> np.ndarray:
    toks = _TOK.findall(text)
    if len(toks) < shingle:
        toks = toks + [""] * (shingle - len(toks))
    sh = {zlib.crc32(" ".join(toks[i:i + shingle]).encode()) for i in range(len(toks) - shingle + 1)}
    x = np.fromiter(sh, dtype=np.uint64)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**31, size=perm, dtype=np.uint64)
    b = rng.integers(0, 2**31, size=perm, dtype=np.uint64)
    return ((a[:, None] * x[None, :] + b[:, None]) % np.uint64(_PRIME)).min(axis=1)


def _lsh_pairs(docs: list[Doc], bands: int) -> set[tuple[int, int]]:
    rows = len(docs[0].sig) // bands
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i, d in enumerate(docs):
            buckets.setdefault(d.sig[band * rows:(band + 1) * rows].tobytes(), []).append(i)
        for ids in buckets.values():
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    pairs.add((ids[a], ids[b]))
    return pairs


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def build(cfg: dict) -> tuple[dict[str, list[Doc]], dict]:
    c = cfg["corpus"]
    mh = c["minhash"]
    splits = {"train": c["train"], "dev_eval": c["dev_eval"], "heldout_eval": c["heldout_eval"]}
    stats: dict = {}
    out: dict[str, list[Doc]] = {}
    for split, names in splits.items():
        docs = [d for n in names for d in collect(n, cfg)]
        s = {"collected": len(docs)}
        docs = [d for d in docs if keep(d, c)]
        s["after_filter"] = len(docs)
        seen, uniq = set(), []
        for d in docs:
            d.sha = hashlib.sha256(normalise(d.text).encode()).hexdigest()
            if d.sha not in seen:
                seen.add(d.sha)
                uniq.append(d)
        s["after_exact"] = len(uniq)
        for d in uniq:
            d.sig = minhash(d.text, mh["perm"], mh["shingle"])
        drop = set()
        for i, j in sorted(_lsh_pairs(uniq, mh["bands"])):
            if i not in drop and j not in drop and jaccard(uniq[i].sig, uniq[j].sig) >= mh["threshold"]:
                drop.add(j)
        uniq = [d for k, d in enumerate(uniq) if k not in drop]
        s["after_near"] = len(uniq)
        out[split] = uniq
        stats[split] = s
    evals = out["dev_eval"] + out["heldout_eval"]
    allx = out["train"] + evals
    pairs = _lsh_pairs(allx, mh["bands"])
    n_train = len(out["train"])
    contaminated = {i for i, j in pairs if i < n_train <= j and jaccard(allx[i].sig, allx[j].sig) >= mh["threshold"]}
    contaminated |= {j for i, j in pairs if j < n_train <= i and jaccard(allx[i].sig, allx[j].sig) >= mh["threshold"]}
    examples = sorted({out["train"][i].source + "/" + out["train"][i].path for i in contaminated})[:8]
    out["train"] = [d for k, d in enumerate(out["train"]) if k not in contaminated]
    stats["train"]["decontaminated"] = len(contaminated)
    stats["train"]["decontaminated_examples"] = examples
    cap = int(c["train_max_mb"] * 1e6)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(out["train"]))
    kept, total = [], 0
    for k in order:
        n = len(out["train"][k].text)
        if total + n > cap:
            continue
        kept.append(out["train"][k])
        total += n
    out["train"] = sorted(kept, key=lambda d: (d.source, d.path))
    for split, docs in out.items():
        stats[split]["final_docs"] = len(docs)
        stats[split]["final_mb"] = round(sum(len(d.text) for d in docs) / 1e6, 2)
    return out, stats
