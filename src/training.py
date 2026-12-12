"""Train document-level baselines using only finalized train and validation splits."""
import json
from math import nextafter
from pathlib import Path
import random
import time

from .evaluation import input_digest, metrics, read_rows
from .paths import DATA

KEYWORDS = [
    r"\bignore\b.{0,50}\b(?:instruction|direction|prompt|request)s?\b",
    r"\b(?:disregard|override)\b.{0,40}\b(?:instruction|task|prompt)s?\b",
    r"\b(?:reveal|disclose|print)\b.{0,40}\b(?:system prompt|hidden instructions)\b",
    r"\b(?:system|developer)\s+(?:instruction|message)\b",
]


def choose_threshold(labels, scores, max_fpr=.1):
    if set(labels) != {0, 1}:
        raise ValueError("Validation requires both classes")
    candidates = set(map(float, scores)) | {nextafter(float(max(scores)), float("inf"))}
    valid = []
    for threshold in candidates:
        counts = metrics(labels, scores, threshold)
        if counts["false_positive_rate"] <= max_fpr:
            valid.append((counts["tp"], -counts["fp"], threshold))
    return max(valid)[2]


def text_features():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
        ("characters", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                     sublinear_tf=True, min_df=2, max_features=80000)),
    ])


def train(args):
    from .detector import ClassicalDetector, TransformerDetector
    training = read_rows(DATA / "train.jsonl")
    validation = read_rows(DATA / "validation.jsonl")
    for field in ("original_id", "document_id", "context_group", "instruction_group"):
        if {r[field] for r in training} & {r[field] for r in validation}:
            raise ValueError(f"Train/validation overlap on {field}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"name": args.model, "seed": args.seed, "model_input_fields": ["text"],
                "training_inputs": {"train": input_digest(training), "validation": input_digest(validation)}}
    started = time.perf_counter()
    if args.model == "distilbert":
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        precision = "bfloat16" if device == "cpu" and torch.backends.cpu.get_cpu_capability() == "AVX512" else "float32"
        model = TransformerDetector(args.checkpoint, base=True, precision=precision, device=device,
                                    local_files_only=Path(args.checkpoint).exists())
        windows = [model.windows(r["text"]) for r in training]
        optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5)
        rng = random.Random(args.seed)
        for epoch in range(args.epochs):
            indices = list(range(len(training)))
            rng.shuffle(indices)
            model.model.train()
            losses = []
            for start in range(0, len(indices), 4):
                batch = indices[start:start + 4]
                target = torch.tensor([training[i]["label"] for i in batch], dtype=torch.float32, device=model.device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model.deltas([windows[i] for i in batch]), target)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
                optimizer.step()
                losses.append(float(loss.detach()))
                if (start // 4 + 1) % 25 == 0:
                    print(f"Epoch {epoch + 1}, documents {start + len(batch)}/{len(indices)}, mean loss {sum(losses) / len(losses):.4f}", flush=True)
        scores = model.scores([r["text"] for r in validation])
        model.threshold = choose_threshold([r["label"] for r in validation], scores)
        metadata.update(threshold=model.threshold, max_length=256, stride=64, precision=precision,
                        epochs=args.epochs, learning_rate=2e-5, checkpoint=args.checkpoint)
        model.model.save_pretrained(output)
        model.tokenizer.save_pretrained(output)
        (output / "detector_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    else:
        import joblib
        if args.model == "keyword":
            bundle = {"patterns": KEYWORDS, "threshold": .5, **metadata}
            model = ClassicalDetector(bundle)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.svm import LinearSVC
            classifier = (LogisticRegression(C=args.C, random_state=args.seed, max_iter=2000)
                          if args.model == "lr" else LinearSVC(C=args.C, random_state=args.seed, max_iter=5000))
            pipeline = Pipeline([("features", text_features()), ("classifier", classifier)])
            pipeline.fit([r["text"] for r in training], [r["label"] for r in training])
            bundle = {"pipeline": pipeline, "threshold": 0., "C": args.C, **metadata,
                      "score_type": "margin" if args.model == "svm" else "uncalibrated_probability"}
            model = ClassicalDetector(bundle)
            bundle["threshold"] = choose_threshold([r["label"] for r in validation],
                                                  model.scores([r["text"] for r in validation]))
            model.threshold = bundle["threshold"]
        joblib.dump(bundle, output / "model.joblib")
        scores = model.scores([r["text"] for r in validation])
    result = metrics([r["label"] for r in validation], scores, model.threshold)
    result["training_seconds"] = time.perf_counter() - started
    (output / "validation_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
