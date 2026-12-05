from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"  # tokenizer, token arrays, checkpoints: rebuilt by `tsl data` / `tsl teacher`, not committed
WEB_DATA = ROOT / "web" / "public" / "data"
