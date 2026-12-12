"""Project paths shared by command-line and server entry points."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "models" / "detector"
RESULTS = ROOT / "results"
