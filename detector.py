"""Load and score passages with the frozen local classifier."""

import argparse
import json
from pathlib import Path
import re

import joblib


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/detector.joblib"
SEGMENTATION = "paragraph-sentence-v1"


def passages(text):
    chunks = []
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        if not words:
            continue
        for start in range(0, max(1, len(words) - 47), 24):
            chunks.append(" ".join(words[start:start + 72]))
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", paragraph):
            candidate = " ".join(sentence.split())
            if candidate:
                chunks.append(candidate)
    return list(dict.fromkeys(chunks))


class Detector:
    def __init__(self, pipeline, threshold):
        self.pipeline = pipeline
        self.threshold = threshold

    @classmethod
    def load(cls, path=MODEL):
        bundle = joblib.load(path)
        if bundle["segmentation"] != SEGMENTATION:
            raise ValueError("Model segmentation version does not match the scanner")
        return cls(bundle["pipeline"], float(bundle["threshold"]))

    def score(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each passage must contain text")
        segments = passages(text)
        scores = sorted(self.pipeline.predict_proba(segments)[:, 1], reverse=True)
        return float(scores[0] if len(scores) == 1 else .80 * scores[0] + .20 * scores[1])

    def scan(self, text):
        score = self.score(text)
        return {"label": int(score >= self.threshold), "score": score, "threshold": self.threshold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--text")
    choice.add_argument("--file", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    passage = args.text if args.text is not None else args.file.read_text(encoding="utf-8-sig")
    print(json.dumps(Detector.load(args.model).scan(passage)))
