"""A byte-level BPE tokenizer trained on the training split only, token arrays for every split, and the fixed
evaluation windows every checkpoint is scored on. Every artifact carries a sha256 so results can be compared."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from tsl.data.corpus import build
from tsl.paths import ARTIFACTS

SEP = "<|file|>"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def train_tokenizer(texts: list[str], vocab: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[SEP], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def encode(tok: Tokenizer, texts: list[str]) -> np.ndarray:
    sep = tok.token_to_id(SEP)
    out: list[int] = []
    for enc in tok.encode_batch(texts):
        out.extend(enc.ids)
        out.append(sep)
    return np.asarray(out, dtype=np.uint16)


def windows(arr: np.ndarray, n: int, ctx: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(len(arr) - ctx - 1, size=n, replace=False))
    return np.stack([arr[s:s + ctx + 1] for s in starts]).astype(np.int64)


def prepare(cfg: dict, force: bool = False) -> dict:
    """Builds (or loads) the tokenizer, token arrays and eval windows. Returns the manifest."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    man_path = ARTIFACTS / "data_manifest.json"
    if man_path.exists() and not force:
        return json.loads(man_path.read_text())
    docs, stats = build(cfg)
    rng = np.random.default_rng(0)
    train_texts = [d.text for d in docs["train"]]
    budget, sample = int(cfg["tokenizer"]["sample_mb"] * 1e6), []
    for i in rng.permutation(len(train_texts)):
        if sum(map(len, sample)) > budget:
            break
        sample.append(train_texts[i])
    tok = train_tokenizer(sample, int(cfg["tokenizer"]["vocab"]))
    tok.save(str(ARTIFACTS / "tokenizer.json"))
    man = {"stats": stats, "tokenizer": sha_bytes((ARTIFACTS / "tokenizer.json").read_bytes()), "splits": {}}
    ctx = int(cfg["model"]["ctx"])
    for split, ds in docs.items():
        arr = encode(tok, [d.text for d in ds])
        np.save(ARTIFACTS / f"{split}.npy", arr)
        info = {"tokens": int(len(arr)), "bytes": int(sum(len(d.text.encode()) for d in ds)), "sha": sha_bytes(arr.tobytes())}
        if split != "train":
            w = windows(arr, int(cfg["eval"]["windows"]), ctx, int(cfg["eval"]["window_seed"]))
            np.save(ARTIFACTS / f"{split}_windows.npy", w)
            info["windows_sha"] = sha_bytes(w.tobytes())
        man["splits"][split] = info
    man_path.write_text(json.dumps(man, indent=1))
    return man


def load_tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(ARTIFACTS / "tokenizer.json"))


def load(split: str) -> np.ndarray:
    return np.load(ARTIFACTS / f"{split}.npy")


def load_windows(split: str) -> np.ndarray:
    return np.load(ARTIFACTS / f"{split}_windows.npy")
