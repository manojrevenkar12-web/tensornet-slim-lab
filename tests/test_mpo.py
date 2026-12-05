import torch

from tsl.compress.mpo import MPOLinear, factorize, max_chi, mpo_params


def test_factorize_is_exact_and_balanced():
    for n in (192, 576, 768, 64, 256):
        f = factorize(n)
        assert len(f) == 3 and f[0] * f[1] * f[2] == n and max(f) / min(f) <= 4


def test_full_bond_dimension_reproduces_the_matrix():
    torch.manual_seed(0)
    lin = torch.nn.Linear(192, 576)
    ms, ns = factorize(576), factorize(192)
    layer = MPOLinear.from_linear(lin, chi=max_chi(ms, ns))
    x = torch.randn(4, 192)
    assert torch.allclose(layer(x), lin(x), atol=1e-4)


def test_budget_respected_and_factored_path_matches_dense_path():
    torch.manual_seed(0)
    lin = torch.nn.Linear(768, 192)
    layer = MPOLinear.from_linear(lin, budget=lin.weight.numel() // 4)
    assert layer.n_params() <= lin.weight.numel() // 4
    assert layer.n_params() == mpo_params(layer.ms, layer.ns, (layer.g1.shape[-1], layer.g3.shape[0]))
    x = torch.randn(2, 5, 768)
    dense = layer(x)
    layer.factored = True
    assert torch.allclose(layer(x), dense, atol=1e-4)


def test_gradients_reach_the_cores():
    lin = torch.nn.Linear(64, 64)
    layer = MPOLinear.from_linear(lin, budget=2000)
    layer(torch.randn(3, 64)).sum().backward()
    assert all(g.grad is not None and g.grad.abs().sum() > 0 for g in (layer.g1, layer.g2, layer.g3))
