"""Project paths shared by command-line and server entry points."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# The delivered checkpoint: DistilRoBERTa with InjecAgent data and D5 augmentation, seed 443.
# It is a copy of models/runs/distilroberta_ext_d5_s443 with threshold and calibration installed.
MODEL = ROOT / "models" / "detector"
RESULTS = ROOT / "results"
