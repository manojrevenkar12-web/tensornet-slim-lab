import numpy as np

from tsl.evals.harness import Registry, evaluate, model_sha
from tsl.parallel.strategies import reference_model
from tsl.rl.grpo import trivial, verify


def test_evaluation_is_deterministic_and_registry_checks_it(tmp_path):
    m = reference_model()
    w = np.random.default_rng(0).integers(0, 256, size=(8, 33))
    a, b = evaluate(m, w, 3.0), evaluate(m, w, 3.0)
    assert a == b
    reg = Registry(tmp_path / "r.jsonl")
    reg.record(model_sha(m), "w", a, "x")
    assert reg.record(model_sha(m), "w", b, "x")["reproduced"] is True


def test_verifiers_tell_code_from_padding():
    assert verify("\n\n# just a comment\n", 3, strict=False) == 1.0
    assert verify("\n\n# just a comment\n", 3, strict=True) == 0.0
    assert verify("x = foo(1, y)\n", 3, strict=True) == 1.0
    assert verify("x = foo(1\n", 3, strict=True) == 0.0
    assert trivial("\n  # hi\n") and not trivial("x = 1")
