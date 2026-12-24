"""Where everything lives in this repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official"         # the paper author's code
RESULTS = ROOT / "results"           # tables and data.json
MODELS = RESULTS / "models"          # one folder per trained copy
RAW = RESULTS / "raw"                # one CSV per test condition
FIGURES = RESULTS / "figures"
