import yaml

from tsl.paths import CONFIG


def load() -> dict:
    return yaml.safe_load((CONFIG / "lab.yml").read_text(encoding="utf-8"))
