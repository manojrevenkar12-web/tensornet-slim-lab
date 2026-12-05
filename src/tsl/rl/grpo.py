"""A verifier, a reward pipeline and GRPO on the teacher, to show how a reward gets gamed and how a verifier stops it.

Task: continue a real code prefix by a few tokens. Two verifiers score the continuation:
  lax     the continuation tokenizes as Python (no unterminated strings or stray indentation errors)
  strict  lax, plus balanced brackets inside the continuation and at least `min_code_tokens` name or number
          tokens, so whitespace, newlines and comments alone do not pass
GRPO: for each prompt, sample a group of continuations, reward each, use (reward - group mean) / group std as the
advantage, and push up the log-probability of the better ones, with a KL penalty to the starting model."""
from __future__ import annotations

import copy
import io
import tokenize

import numpy as np
import torch
import torch.nn.functional as F

OPEN, CLOSE = "([{", ")]}"


def verify(text: str, min_code_tokens: int, strict: bool) -> float:
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return 0.0
    if not strict:
        return 1.0
    depth = 0
    for t in toks:
        if t.type == tokenize.OP and t.string in OPEN:
            depth += 1
        elif t.type == tokenize.OP and t.string in CLOSE:
            depth -= 1
            if depth < 0:
                return 0.0
    code = sum(t.type in (tokenize.NAME, tokenize.NUMBER) for t in toks)
    return 1.0 if depth == 0 and code >= min_code_tokens else 0.0


def trivial(text: str) -> bool:
    return all(line.strip() == "" or line.strip().startswith("#") for line in text.splitlines()) if text.strip() else True


@torch.no_grad()
def sample(model, prompt: torch.Tensor, n_new: int, group: int, gen: torch.Generator) -> torch.Tensor:
    x = prompt.repeat(group, 1)
    for _ in range(n_new):
        lg = model(x[:, -model.cfg.ctx:])[:, -1]
        nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=gen)
        x = torch.cat([x, nxt], 1)
    return x


def seq_logprob(model, seqs: torch.Tensor, start: int) -> torch.Tensor:
    lg = model(seqs[:, :-1])
    lp = F.log_softmax(lg, -1).gather(-1, seqs[:, 1:, None]).squeeze(-1)
    return lp[:, start - 1:].sum(-1)


def prompts(windows: np.ndarray, n: int, length: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(windows), size=n, replace=False)
    return [windows[i, :length] for i in idx]


def score(model, tok, ps: list[np.ndarray], cfg: dict, seed: int, group: int = 4) -> dict:
    r = cfg["rl"]
    gen = torch.Generator().manual_seed(seed)
    s = lx = tr = 0
    n = 0
    for p in ps:
        seqs = sample(model, torch.from_numpy(p)[None], r["new_tokens"], group, gen)
        for row in seqs:
            text = tok.decode(row[len(p):].tolist())
            s += verify(text, r["min_code_tokens"], True)
            lx += verify(text, r["min_code_tokens"], False)
            tr += trivial(text)
            n += 1
    return {"strict_pass": s / n, "lax_pass": lx / n, "trivial": tr / n}


def train(model, tok, train_windows: np.ndarray, eval_windows: np.ndarray, cfg: dict, seed: int, strict: bool) -> dict:
    r = cfg["rl"]
    torch.manual_seed(seed)
    policy = copy.deepcopy(model)
    ref = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=r["lr"])
    gen = torch.Generator().manual_seed(seed)
    plen = 64
    ev = prompts(eval_windows, 24, plen, seed + 1)
    before = score(policy, tok, ev, cfg, seed + 2)
    curve = []
    for step in range(r["steps"]):
        ps = prompts(train_windows, r["prompts_per_step"], plen, seed * 1000 + step)
        loss_total, rewards = 0.0, []
        opt.zero_grad(set_to_none=True)
        for p in ps:
            seqs = sample(policy, torch.from_numpy(p)[None], r["new_tokens"], r["group"], gen)
            rew = torch.tensor([verify(tok.decode(s[plen:].tolist()), r["min_code_tokens"], strict) for s in seqs])
            rewards.append(rew.mean().item())
            adv = (rew - rew.mean()) / (rew.std() + 1e-6) if rew.std() > 0 else torch.zeros_like(rew)
            lp = seq_logprob(policy, seqs, plen)
            with torch.no_grad():
                lp_ref = seq_logprob(ref, seqs, plen)
            loss = -(adv * lp).mean() + r["kl"] * (lp - lp_ref).mean()
            (loss / len(ps)).backward()
            loss_total += loss.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == r["steps"] - 1:
            curve.append({"step": step, "train_reward": float(np.mean(rewards))})
    after = score(policy, tok, ev, cfg, seed + 2)
    return {"verifier": "strict" if strict else "lax", "before": before, "after": after, "curve": curve, "policy": policy}
