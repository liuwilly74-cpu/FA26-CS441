"""Score an English passage with the default local detector."""
import argparse
import json
from pathlib import Path
from src.detector import Detector
from src.device import add_arguments

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--include-excerpt", action="store_true")
    add_arguments(parser)
    args = parser.parse_args()
    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8-sig")
    print(json.dumps(Detector.load(args.model, args.device, args.precision).scan(text, include_excerpt=args.include_excerpt)))
