import pytest

from tsl.parallel.bench import compare
from tsl.parallel.strategies import run, single_reference

CFG = {"steps": 2, "batch": 8, "microbatches": 4, "tolerance": 1e-4}


@pytest.mark.parametrize("name,port", [("ddp_scratch", 29701), ("zero1", 29702), ("tensor", 29703), ("pipeline", 29704)])
def test_strategy_matches_one_process(name, port):
    ref = single_reference(CFG)
    row = compare(name, run(name, 2, CFG, port), ref)
    assert max(row.get("loss_diff", 0), row.get("param_diff", 0), row.get("grad_diff", 0)) <= CFG["tolerance"]
