import torch

from tsl.compress.layers import LowRankLinear, QuantLinear, prune_block
from tsl.model.gpt import Block, GPTConfig


def test_low_rank_hits_its_budget():
    lin = torch.nn.Linear(192, 768)
    r = LowRankLinear.rank_for_budget(768, 192, 192 * 768 // 2)
    layer = LowRankLinear(lin, r)
    assert layer.n_params() <= 192 * 768 // 2


def test_quantised_layers_are_close_and_small():
    torch.manual_seed(0)
    lin = torch.nn.Linear(192, 192)
    x = torch.randn(8, 192)
    for bits, tol, frac in ((8, 0.01, 0.27), (4, 0.06, 0.16)):
        q = QuantLinear(lin, bits)
        assert (q(x) - lin(x)).abs().mean() < tol
        assert q.storage_bytes() <= frac * lin.weight.numel() * 4 + lin.bias.numel() * 4


def test_straight_through_estimator_passes_gradients():
    q = QuantLinear(torch.nn.Linear(64, 64), 4)
    q(torch.randn(2, 64)).sum().backward()
    assert q.weight.grad.abs().sum() > 0


def test_structured_pruning_shrinks_real_matrices_and_still_runs():
    torch.manual_seed(0)
    c = GPTConfig(vocab=64, d_model=64, n_layer=1, n_head=4, ctx=16)
    b = Block(c)
    full = sum(getattr(b, n).weight.numel() for n in ("qkv", "proj", "fc1", "fc2"))
    prune_block(b, 0.5, 16)
    kept = sum(getattr(b, n).weight.numel() for n in ("qkv", "proj", "fc1", "fc2"))
    assert 0.4 * full <= kept <= 0.55 * full
    assert b(torch.randn(2, 16, 64)).shape == (2, 16, 64)
