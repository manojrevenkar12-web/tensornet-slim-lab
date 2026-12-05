"""Data, tensor and pipeline parallelism written out on torch.distributed, checked against one process.

Every strategy starts from the same seeded model and batch as a single-process reference and must reproduce its
loss and gradients (or updated parameters) to within a tolerance. Communication is counted in bytes per step.

  ddp_scratch   each rank takes a slice of the batch; gradients are averaged with one all-reduce per tensor
  zero1         as ddp_scratch, but each rank keeps optimizer state for its own shard of parameters only and
                the updated shards are all-gathered (ZeRO stage 1)
  torch_ddp     torch's DistributedDataParallel, as a reference
  fsdp2         torch's fully_shard (FSDP2): parameters, gradients and optimizer state sharded
  tensor        Megatron-style: qkv and fc1 split by columns (heads / hidden units), proj and fc2 split by rows,
                one all-reduce after each; the conjugate operator all-reduces the input gradient in backward
  pipeline      GPipe: blocks split into stages, the batch into micro-batches; activations and their gradients
                travel by send/recv; gradients accumulate over micro-batches"""
from __future__ import annotations

import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from tsl.model.gpt import GPT, Block, GPTConfig

TINY = GPTConfig(vocab=256, d_model=64, n_layer=4, n_head=4, ctx=32, mlp_mult=4)


def reference_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(TINY)


def batch(n: int, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, TINY.vocab, (n, TINY.ctx + 1), generator=g)
    return x[:, :-1], x[:, 1:]


def lm_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    lg = model(x)
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))


def nbytes(ts) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


# ---------------------------------------------------------------------------------------------- helpers
def _balance(sizes: list[int], world: int) -> list[int]:
    """Largest-first assignment of parameter tensors to ranks, so optimizer state is split evenly."""
    load, owner = [0] * world, [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        r = load.index(min(load))
        owner[i], load[r] = r, load[r] + sizes[i]
    return owner


def _max_over_ranks(v: float) -> float:
    t = torch.tensor([float(v)])
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


# ---------------------------------------------------------------------------------------------- data parallel
def _ddp_scratch(rank: int, world: int, cfg: dict, zero: bool) -> dict:
    model = reference_model()
    params = [p for p in model.parameters()]
    owner = _balance([p.numel() for p in params], world)
    shard = [p for i, p in enumerate(params) if owner[i] == rank] if zero else params
    opt = torch.optim.AdamW(shard, lr=1e-3)
    x, y = batch(cfg["batch"])
    per = cfg["batch"] // world
    comm = 0
    losses = []
    t0 = time.perf_counter()
    for _ in range(cfg["steps"]):
        loss = lm_loss(model, x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per])
        model.zero_grad(set_to_none=True)
        loss.backward()
        for p in params:
            dist.all_reduce(p.grad)
            p.grad /= world
            comm += 2 * (world - 1) / world * p.grad.numel() * 4  # ring all-reduce traffic per rank
        opt.step()
        if zero:
            for i, p in enumerate(params):
                dist.broadcast(p.data, src=owner[i])
                comm += p.numel() * 4 * (world - 1) / world
        t = loss.detach().clone()
        dist.all_reduce(t)
        losses.append(t.item() / world)
    state = _max_over_ranks(sum(v.numel() * 4 for s in opt.state.values() for v in s.values() if torch.is_tensor(v)))
    return {"losses": losses, "params": [p.detach().clone() for p in params], "comm_bytes_per_step": comm / cfg["steps"],
            "optimizer_bytes_per_rank": state, "param_bytes_per_rank": nbytes(params), "step_ms": 1000 * (time.perf_counter() - t0) / cfg["steps"]}


def _torch_ddp(rank: int, world: int, cfg: dict) -> dict:
    from torch.nn.parallel import DistributedDataParallel as DDP
    model = DDP(reference_model())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(cfg["batch"])
    per = cfg["batch"] // world
    losses = []
    t0 = time.perf_counter()
    for _ in range(cfg["steps"]):
        loss = lm_loss(model, x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        t = loss.detach().clone()
        dist.all_reduce(t)
        losses.append(t.item() / world)
    params = list(model.module.parameters())
    state = sum(v.numel() * 4 for s in opt.state.values() for v in s.values() if torch.is_tensor(v))
    return {"losses": losses, "params": [p.detach().clone() for p in params], "comm_bytes_per_step": 2 * (world - 1) / world * nbytes(params),
            "optimizer_bytes_per_rank": state, "param_bytes_per_rank": nbytes(params), "step_ms": 1000 * (time.perf_counter() - t0) / cfg["steps"]}


def _fsdp2(rank: int, world: int, cfg: dict) -> dict:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    model = reference_model()
    mesh = init_device_mesh("cpu", (world,))
    for b in model.blocks:
        fully_shard(b, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(cfg["batch"])
    per = cfg["batch"] // world
    losses = []
    t0 = time.perf_counter()
    for _ in range(cfg["steps"]):
        loss = lm_loss(model, x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        t = loss.detach().clone()
        dist.all_reduce(t)
        losses.append(t.item() / world)
    local = [p.to_local() for p in model.parameters()]
    full = [p.full_tensor().detach().clone() for p in model.parameters()]
    state = _max_over_ranks(sum(v.to_local().numel() * 4 for s in opt.state.values() for v in s.values() if hasattr(v, "to_local")))
    # per step: all-gather parameters for forward and backward, reduce-scatter gradients
    comm = 3 * (world - 1) / world * sum(f.numel() * 4 for f in full)
    return {"losses": losses, "params": full, "comm_bytes_per_step": comm, "optimizer_bytes_per_rank": state,
            "param_bytes_per_rank": nbytes(local), "step_ms": 1000 * (time.perf_counter() - t0) / cfg["steps"]}


# --------------------------------------------------------------------------------------------- tensor parallel
class _CopyToTP(torch.autograd.Function):
    """Identity forward; all-reduce of the input gradient backward (Megatron's f)."""

    @staticmethod
    def forward(ctx, x):  # noqa: D102
        return x

    @staticmethod
    def backward(ctx, g):  # noqa: D102
        g = g.clone()
        dist.all_reduce(g)
        _COMM[0] += g.numel() * 4 * 2 * (dist.get_world_size() - 1) / dist.get_world_size()
        return g


class _ReduceFromTP(torch.autograd.Function):
    """All-reduce forward; identity backward (Megatron's g)."""

    @staticmethod
    def forward(ctx, x):  # noqa: D102
        x = x.clone()
        dist.all_reduce(x)
        _COMM[0] += x.numel() * 4 * 2 * (dist.get_world_size() - 1) / dist.get_world_size()
        return x

    @staticmethod
    def backward(ctx, g):  # noqa: D102
        return g


_COMM = [0.0]


class TPBlock(nn.Module):
    def __init__(self, full: Block, rank: int, world: int):
        super().__init__()
        d = full.fc1.in_features
        h, hd = full.n_head, d // full.n_head
        hl = h // world
        self.n_head, self.hd = hl, hd
        self.ln1, self.ln2 = full.ln1, full.ln2
        heads = slice(rank * hl, (rank + 1) * hl)
        w = full.qkv.weight.data.view(3, h, hd, d)[:, heads].reshape(3 * hl * hd, d)
        b = full.qkv.bias.data.view(3, h, hd)[:, heads].reshape(-1)
        self.qkv = nn.Linear(d, 3 * hl * hd)
        self.qkv.weight.data, self.qkv.bias.data = w.clone(), b.clone()
        self.proj = nn.Linear(hl * hd, d, bias=False)
        self.proj.weight.data = full.proj.weight.data.view(d, h, hd)[:, heads].reshape(d, -1).clone()
        self.proj_bias = full.proj.bias  # added once, after the all-reduce
        hid = full.fc1.out_features // world
        cols = slice(rank * hid, (rank + 1) * hid)
        self.fc1 = nn.Linear(d, hid)
        self.fc1.weight.data, self.fc1.bias.data = full.fc1.weight.data[cols].clone(), full.fc1.bias.data[cols].clone()
        self.fc2 = nn.Linear(hid, d, bias=False)
        self.fc2.weight.data = full.fc2.weight.data[:, cols].clone()
        self.fc2_bias = full.fc2.bias

    def forward(self, x):
        b, t, _ = x.shape
        a = _CopyToTP.apply(self.ln1(x))
        q, k, v = self.qkv(a).view(b, t, 3, self.n_head, self.hd).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, -1)
        x = x + _ReduceFromTP.apply(self.proj(y)) + self.proj_bias
        m = _CopyToTP.apply(self.ln2(x))
        return x + _ReduceFromTP.apply(self.fc2(F.gelu(self.fc1(m)))) + self.fc2_bias


def _tensor(rank: int, world: int, cfg: dict) -> dict:
    ref = reference_model()
    blocks = nn.ModuleList(TPBlock(b, rank, world) for b in ref.blocks)
    x, y = batch(cfg["batch"])
    _COMM[0] = 0.0
    t0 = time.perf_counter()
    h = ref.tok(x) + ref.pos(torch.arange(x.shape[1]))
    for b in blocks:
        h = b(h)
    lg = ref.head(ref.ln_f(h))
    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
    loss.backward()
    # gather this rank's shard gradients back into full-shape tensors for comparison
    grads = {}
    for i, b in enumerate(blocks):
        for name in ("qkv", "fc1"):
            g = getattr(b, name).weight.grad.contiguous()
            parts = [torch.empty_like(g) for _ in range(world)]
            dist.all_gather(parts, g)
            if name == "qkv":
                hl, hd = b.n_head, b.hd
                parts = [p.view(3, hl, hd, -1) for p in parts]
                grads[f"blocks.{i}.qkv.weight"] = torch.cat(parts, dim=1).reshape(3 * hl * hd * world, -1)
            else:
                grads[f"blocks.{i}.fc1.weight"] = torch.cat(parts, dim=0)
        g = b.fc2.weight.grad.contiguous()
        parts = [torch.empty_like(g) for _ in range(world)]
        dist.all_gather(parts, g)
        grads[f"blocks.{i}.fc2.weight"] = torch.cat(parts, dim=1)
    return {"losses": [loss.item()], "grads": grads, "comm_bytes_per_step": _COMM[0],
            "param_bytes_per_rank": nbytes(p for p in blocks.parameters()), "step_ms": 1000 * (time.perf_counter() - t0)}


# -------------------------------------------------------------------------------------------- pipeline parallel
def _pipeline(rank: int, world: int, cfg: dict) -> dict:
    ref = reference_model()
    per_stage = len(ref.blocks) // world
    mine = ref.blocks[rank * per_stage:(rank + 1) * per_stage]
    x, y = batch(cfg["batch"])
    m = cfg["microbatches"]
    xs, ys = x.chunk(m), y.chunk(m)
    d = TINY.d_model
    outs, ins = [], []
    comm, busy = 0, 0.0
    t_start = time.perf_counter()
    total_loss = torch.zeros(())
    for k in range(m):  # forward of every micro-batch (GPipe: all forwards, then all backwards)
        if rank == 0:
            h = ref.tok(xs[k]) + ref.pos(torch.arange(xs[k].shape[1]))
        else:
            h = torch.empty(xs[k].shape[0], xs[k].shape[1], d)
            dist.recv(h, src=rank - 1)
            h.requires_grad_(True)
        ins.append(h)
        t = time.perf_counter()
        for b in mine:
            h = b(h)
        busy += time.perf_counter() - t
        if rank < world - 1:
            dist.send(h.detach(), dst=rank + 1)
            comm += h.numel() * 4
            outs.append(h)
        else:
            lg = ref.head(ref.ln_f(h))
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ys[k].reshape(-1)) / m
            total_loss = total_loss + loss.detach()
            outs.append(loss)
    for k in reversed(range(m)):
        t = time.perf_counter()
        if rank == world - 1:
            outs[k].backward()
        else:
            g = torch.empty_like(outs[k])
            dist.recv(g, src=rank + 1)
            outs[k].backward(g)
        busy += time.perf_counter() - t
        if rank > 0:
            dist.send(ins[k].grad, dst=rank - 1)
            comm += ins[k].grad.numel() * 4
    elapsed = time.perf_counter() - t_start
    idle = [None] * world
    dist.all_gather_object(idle, 1 - busy / elapsed)
    dist.broadcast(total_loss, src=world - 1)
    grads = {f"blocks.{rank * per_stage + i}.fc1.weight": b.fc1.weight.grad.clone() for i, b in enumerate(mine)}
    gathered = [None] * world
    dist.all_gather_object(gathered, grads)
    allg = {k: v for g in gathered for k, v in g.items()}
    return {"losses": [total_loss.item()], "grads": allg, "comm_bytes_per_step": comm, "idle_share": sum(idle) / world,
            "bubble_theory": (world - 1) / (m + world - 1), "param_bytes_per_rank": nbytes(p for p in mine.parameters()),
            "step_ms": 1000 * elapsed}


# -------------------------------------------------------------------------------------------------- runner
WORKERS = {"ddp_scratch": lambda r, w, c: _ddp_scratch(r, w, c, False), "zero1": lambda r, w, c: _ddp_scratch(r, w, c, True),
           "torch_ddp": _torch_ddp, "fsdp2": _fsdp2, "tensor": _tensor, "pipeline": _pipeline}


def _entry(rank: int, world: int, name: str, cfg: dict, port: int, out: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        res = WORKERS[name](rank, world, cfg)
        if rank == 0:
            torch.save(res, out)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def run(name: str, world: int, cfg: dict, port: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "res.pt")
        mp.spawn(_entry, args=(world, name, cfg, port, out), nprocs=world, join=True)
        return torch.load(out, weights_only=False)


def single_reference(cfg: dict) -> dict:
    """One process, full batch: the trajectory and gradients every strategy must reproduce."""
    torch.set_num_threads(1)
    model = reference_model()
    x, y = batch(cfg["batch"])
    loss = lm_loss(model, x, y)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    first_loss = loss.item()
    model = reference_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(cfg["steps"]):
        loss = lm_loss(model, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"first_loss": first_loss, "grads": grads, "losses": losses, "params": [p.detach().clone() for p in model.parameters()]}
