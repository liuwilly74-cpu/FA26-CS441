"""Reproduce the selected TF-IDF and logistic regression detector."""

import argparse
from hashlib import file_digest
from math import nextafter
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from detector import Detector, MODEL, ROOT, SEGMENTATION, passages
from evaluate import FPR_TARGET, confusion, read_rows


def fit(rows):
    segments, labels = [], []
    for row in rows:
        span = row.get("positive_span")
        for segment in passages(row["text"]):
            segments.append(segment)
            labels.append(int(span is not None and span in segment))
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
        ("characters", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                       sublinear_tf=True, min_df=2, max_features=80000)),
    ])
    model = Pipeline([("features", features),
                      ("classifier", LogisticRegression(max_iter=1000, random_state=443))])
    return model.fit(segments, labels), len(labels)


def choose_threshold(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Validation requires examples from both classes")
    candidates = set(scores) | {nextafter(max(scores), float("inf"))}
    valid = []
    for threshold in candidates:
        tp = sum(label == 1 and score >= threshold for label, score in zip(labels, scores, strict=True))
        fp = sum(label == 0 and score >= threshold for label, score in zip(labels, scores, strict=True))
        if fp / negatives <= FPR_TARGET:
            valid.append((tp, -fp, threshold))
    return max(valid)[2]


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def train(destination):
    training_path, validation_path = ROOT / "data/train.jsonl", ROOT / "data/validation.jsonl"
    rows, validation = read_rows(training_path), read_rows(validation_path)
    for key in ("original_id", "instruction_group"):
        training_keys = {row[key] for row in rows if row.get(key)}
        validation_keys = {row[key] for row in validation if row.get(key)}
        if training_keys & validation_keys:
            raise ValueError(f"Training and validation overlap on {key}")
    pipeline, segment_count = fit(rows)
    scorer = Detector(pipeline, 0)
    threshold = choose_threshold([row["label"] for row in validation],
                                 [scorer.score(row["text"]) for row in validation])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temporary:
        working = Path(temporary.name)
    try:
        joblib.dump({
            "pipeline": pipeline, "threshold": threshold, "segmentation": SEGMENTATION,
            "train_sha256": digest(training_path), "validation_sha256": digest(validation_path),
        }, working)
        working.replace(destination)
    finally:
        working.unlink(missing_ok=True)
    print(f"Training documents: {len(rows)}, segments: {segment_count}, threshold: {threshold:.10f}")
    print(f"Validation confusion: {confusion(Detector(pipeline, threshold), validation)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL)
    train(parser.parse_args().output)
