from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("UFC_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = Path(os.environ.get("UFC_MODEL_DIR", ROOT / "models"))
REPORT_DIR = Path(os.environ.get("UFC_REPORT_DIR", ROOT / "reports"))

UFCSTATS_BASE = "http://ufcstats.com"
REQUEST_DELAY_SECONDS = 1.5
REQUEST_TIMEOUT_SECONDS = 30

# Illustrative dashboard EV stake in USD; independent of paper-ledger stakes.
DASHBOARD_EV_STAKE = 100.0

for directory in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
