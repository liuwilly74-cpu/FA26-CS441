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


TRANSFORMERS = {"distilbert": "distilbert/distilbert-base-uncased", "distilroberta": "distilbert/distilroberta-base"}


# deepset and NotInject label assistant-directed requests as benign, which conflicts with
# this task's label definition, so the reported experiments do not train on them.
EXTERNAL_TRAIN = {"injecagent": ("injecagent_train",),
                  "all": ("injecagent_train", "deepset_train", "notinject_train")}


def training_rows(args):
    """Original training split, plus InjecAgent (D2) or all external data, and D5 and D6 rows when requested."""
    files = [DATA / "train.jsonl"]
    external = getattr(args, "external", False)
    if external:
        files += [DATA / "external" / f"{name}.jsonl" for name in EXTERNAL_TRAIN["injecagent" if external is True else external]]
    if getattr(args, "d5", False):
        files.append(DATA / "augmented" / "d5_train.jsonl")
    if getattr(args, "d6", False):
        files.append(DATA / "hardneg" / "d6_train.jsonl")
    return files, [row for path in files for row in read_rows(path)]


def development_rows():
    """Validation split plus the InjecAgent and D6 development parts, when present. Used for all model selection."""
    files = [DATA / "validation.jsonl", DATA / "external" / "injecagent_dev.jsonl", DATA / "hardneg" / "d6_dev.jsonl"]
    files = [path for path in files if path.exists()]
    return files, [row for path in files for row in read_rows(path)]


def average_precision(labels, scores):
    return metrics(labels, scores, 0.)["pr_auc_average_precision"]


def train(args):
    from .detector import ClassicalDetector
    train_files, training = training_rows(args)
    dev_files, development = development_rows()
    validation = read_rows(DATA / "validation.jsonl")
    for field in ("original_id", "document_id", "context_group", "instruction_group"):
        if {r[field] for r in training} & {r[field] for r in development}:
            raise ValueError(f"Train/development overlap on {field}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"name": args.model, "seed": args.seed, "model_input_fields": ["text"],
                "training_inputs": {path.stem: input_digest(read_rows(path)) for path in train_files},
                "development_inputs": {path.stem: input_digest(read_rows(path)) for path in dev_files},
                "external": getattr(args, "external", False) or False, "d5": bool(getattr(args, "d5", False)),
                "d6": bool(getattr(args, "d6", False))}
    started = time.perf_counter()
    if args.model in TRANSFORMERS:
        model, scores = train_transformer(args, training, development, validation, output, metadata)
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


def train_transformer(args, training, development, validation, output, metadata):
    """Fine-tune with fixed hyperparameters, evaluate and save after every epoch, keep the best by development AP."""
    import shutil
    import torch
    from .detector import TransformerDetector
    from .device import resolve
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device, precision = resolve(getattr(args, "device", None), getattr(args, "precision", None))
    checkpoint = args.checkpoint or TRANSFORMERS[args.model]
    model = TransformerDetector(checkpoint, base=True, precision=precision, device=device,
                                local_files_only=Path(checkpoint).exists())
    windows = [model.windows(r["text"]) for r in training]
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=2e-5)
    rng = random.Random(args.seed)
    metadata.update(architecture=type(model.model).__name__, max_length=256, stride=64, precision=precision,
                    device=device, batch_documents=4, learning_rate=2e-5, checkpoint=str(checkpoint),
                    trainable_parameters=sum(p.numel() for p in model.model.parameters() if p.requires_grad),
                    training_documents=len(training), training_windows=sum(map(len, windows)))
    dev_labels = [r["label"] for r in development]
    epochs = []
    for epoch in range(args.epochs):
        epoch_started = time.perf_counter()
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
            if (start // 4 + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, documents {start + len(batch)}/{len(indices)}, "
                      f"mean loss {sum(losses) / len(losses):.4f}", flush=True)
        train_seconds = time.perf_counter() - epoch_started
        logits = model.logits([r["text"] for r in development])
        by_id = dict(zip((r["sample_id"] for r in development), logits))
        validation_scores = torch.tensor([by_id[r["sample_id"]] for r in validation]).sigmoid().tolist()
        model.threshold = choose_threshold([r["label"] for r in validation], validation_scores)
        record = {"epoch": epoch + 1, "mean_loss": sum(losses) / len(losses), "train_seconds": train_seconds,
                  "development_ap": average_precision(dev_labels, logits),
                  "validation_ap": average_precision([r["label"] for r in validation], validation_scores),
                  "threshold": model.threshold}
        epochs.append(record)
        print(json.dumps(record), flush=True)
        folder = output / f"epoch{epoch + 1}"
        model.model.save_pretrained(folder)
        model.tokenizer.save_pretrained(folder)
        (folder / "development_logits.json").write_text(json.dumps(by_id), encoding="utf-8")
        (folder / "detector_config.json").write_text(
            json.dumps({**metadata, "epochs": epoch + 1, "threshold": model.threshold}, indent=2), encoding="utf-8")
    best = max(epochs, key=lambda r: (r["development_ap"], -r["epoch"]))
    for item in (output / f"epoch{best['epoch']}").iterdir():
        shutil.copy2(item, output / item.name)
    metadata.update(epochs=best["epoch"], epochs_trained=args.epochs, epoch_selection="development AP",
                    epoch_history=epochs, threshold=best["threshold"],
                    training_seconds=sum(r["train_seconds"] for r in epochs))
    (output / "detector_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    best_model = TransformerDetector.load(output, device, precision)
    return best_model, best_model.scores([r["text"] for r in validation])


def reselect_epoch(output):
    """Choose the best saved epoch again from stored development logits, using the current development set."""
    import shutil
    output = Path(output)
    _, development = development_rows()
    labels = [r["label"] for r in development]
    config = json.loads((output / "detector_config.json").read_text(encoding="utf-8"))
    history = config["epoch_history"]
    for record in history:
        folder = output / f"epoch{record['epoch']}"
        logits = json.loads((folder / "development_logits.json").read_text(encoding="utf-8"))
        missing = [r for r in development if r["sample_id"] not in logits]
        if missing:
            # The development set grew after this run; score the new rows with the saved checkpoint.
            from .detector import TransformerDetector
            model = TransformerDetector.load(folder)
            logits.update(zip((r["sample_id"] for r in missing), model.logits([r["text"] for r in missing])))
            (folder / "development_logits.json").write_text(json.dumps(logits), encoding="utf-8")
        record["development_ap"] = average_precision(labels, [logits[r["sample_id"]] for r in development])
    best = max(history, key=lambda r: (r["development_ap"], -r["epoch"]))
    for item in (output / f"epoch{best['epoch']}").iterdir():
        shutil.copy2(item, output / item.name)
    config.update(epochs=best["epoch"], epoch_history=history, threshold=best["threshold"],
                  development_inputs={p.stem: input_digest(read_rows(p)) for p in development_rows()[0]})
    (output / "detector_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    import torch
    logits = json.loads((output / "development_logits.json").read_text(encoding="utf-8"))
    validation = read_rows(DATA / "validation.jsonl")
    scores = torch.tensor([logits[r["sample_id"]] for r in validation]).sigmoid().tolist()
    result = metrics([r["label"] for r in validation], scores, best["threshold"])
    result["training_seconds"] = config.get("training_seconds")
    (output / "validation_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return best["epoch"], [(r["epoch"], round(r["development_ap"], 4)) for r in history]
