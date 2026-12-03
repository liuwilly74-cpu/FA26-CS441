"""Evaluate the frozen classifier on the included passage sets."""

import argparse
from collections import Counter
import json
from pathlib import Path

from detector import Detector, MODEL, ROOT


SPLITS = {
    "wording_holdout": ("Wording holdout",
                        "18 authored documents from six simulated instruction families. Each has a clean, modified, and quoted version."),
    "controlled_pilot": ("Controlled pilot",
                         "28 documents from three simulated instruction families. Each has a clean, modified, and quoted version."),
}
RECALL_TARGET = .85
FPR_TARGET = .10


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    ids = set()
    for row in rows:
        identifier = row["sample_id"]
        if (not isinstance(identifier, str) or not identifier or identifier in ids
                or type(row["label"]) is not int or row["label"] not in (0, 1)
                or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError(f"{path} contains an invalid or duplicate sample")
        ids.add(identifier)
    return rows


def confusion(detector, rows):
    counts = Counter((row["label"], detector.scan(row["text"])["label"]) for row in rows)
    return {"tn": counts[0, 0], "fp": counts[0, 1], "fn": counts[1, 0], "tp": counts[1, 1]}


def summary(detector):
    return {
        "recall_target": RECALL_TARGET, "fpr_target": FPR_TARGET,
        "datasets": [
            {"id": key, "label": label, "description": detail,
             "counts": confusion(detector, read_rows(ROOT / f"data/{key}.jsonl"))}
            for key, (label, detail) in SPLITS.items()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    options = parser.parse_args()
    print(json.dumps(summary(Detector.load(options.model)), indent=2))
