import json

import pytest
import yaml

from tsl.lab.contract import evaluate
from tsl.paths import CONFIG, REPORTS


def test_every_claim_resolves_on_the_dev_report():
    p = REPORTS / "dev.json"
    if not p.exists() or not (CONFIG / "evals.yml").exists():
        pytest.skip("no dev report yet")
    claims = evaluate(json.loads(p.read_text()), yaml.safe_load((CONFIG / "evals.yml").read_text()))
    assert claims and all(c["value"] is not None for c in claims)
