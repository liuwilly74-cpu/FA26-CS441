"""Evaluate a saved model or validate the finalized dataset."""
import argparse
import csv
import json
from pathlib import Path
from src.detector import Detector
from src.device import add_arguments
from src.evaluation import evaluate, read_rows, validate_datasets, validate_external
from src.paths import DATA, RESULTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path, default=DATA / "test_cross_source.jsonl")
    parser.add_argument("--output", type=Path, default=RESULTS / "evaluation")
    parser.add_argument("--validate-data", action="store_true")
    add_arguments(parser)
    args = parser.parse_args()
    if args.validate_data:
        print(json.dumps({**validate_datasets(), **validate_external()}, indent=2))
    else:
        result, predictions = evaluate(Detector.load(args.model, args.device, args.precision), read_rows(args.data))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
        print(json.dumps({k: v for k, v in result.items() if k != "slices"}, indent=2))
