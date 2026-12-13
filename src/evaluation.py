"""Dataset validation and reproducible classification metrics."""
from collections import Counter, defaultdict
from itertools import combinations, groupby
import hashlib
import json
from pathlib import Path

from .paths import DATA, RESULTS


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    seen = set()
    for row in rows:
        if (row["sample_id"] in seen or type(row["label"]) is not int or row["label"] not in (0, 1)
                or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError(f"Invalid or repeated sample in {path}")
        seen.add(row["sample_id"])
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def input_digest(rows):
    text = "".join(json.dumps([r["text"], r["label"]], ensure_ascii=False) + "\n" for r in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def validate_datasets():
    manifest = json.loads((DATA / "manifest.json").read_text())
    splits = {name: read_rows(DATA / f"{name}.jsonl") for name in manifest["splits"]}
    for name, rows in splits.items():
        record = manifest["splits"][name]
        if input_digest(rows) != record["input_sha256"] or hashlib.sha256((DATA / f"{name}.jsonl").read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
    for a, b in combinations(splits, 2):
        for key in ("sample_id", "original_id", "document_id", "context_group", "instruction_group", "template_id"):
            if {r[key] for r in splits[a]} & {r[key] for r in splits[b]}:
                raise ValueError(f"Overlap between {a} and {b} on {key}")
    return {name: len(rows) for name, rows in splits.items()}


def validate_external():
    """Check hashes of converted external files and train/dev group separation."""
    manifest = json.loads((DATA / "manifest.json").read_text())
    external = {}
    files = [("external", name, record) for name, record in manifest.get("external", {}).items()]
    files += [("augmented", name, record) for name, record in manifest.get("augmented", {}).items()]
    files += [("hardneg", name, record) for name, record in manifest.get("hardneg", {}).items()]
    for folder, name, record in files:
        path = DATA / folder / f"{name}.jsonl"
        external[name] = rows = read_rows(path)
        if input_digest(rows) != record["input_sha256"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
    train = [r for name, rows in external.items() if name.endswith("_train") for r in rows]
    dev = [r for name, rows in external.items() if name.endswith("_dev") for r in rows]
    for key in ("sample_id", "original_id", "context_group", "instruction_group"):
        if {r[key] for r in train} & {r[key] for r in dev}:
            raise ValueError(f"Overlap between external train and dev on {key}")
    return {name: len(rows) for name, rows in external.items()}


def metrics(labels, scores, threshold):
    counts = Counter((y, int(s >= threshold)) for y, s in zip(labels, scores, strict=True))
    tn, fp, fn, tp = [counts[key] for key in ((0, 0), (0, 1), (1, 0), (1, 1))]
    # Average precision groups tied scores at the same decision threshold.
    positive = sum(labels)
    ap = None
    if positive:
        total, hits, previous = 0, 0, 0.
        ap = 0.
        pairs = sorted(zip(scores, labels, strict=True), reverse=True)
        for _, group in groupby(pairs, key=lambda p: p[0]):
            items = list(group)
            total += len(items)
            hits += sum(y for _, y in items)
            recall = hits / positive
            ap += (recall - previous) * hits / total
            previous = recall
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "pr_auc_average_precision": ap, "threshold": float(threshold)}


def evaluate(detector, rows):
    scores = detector.scores([r["text"] for r in rows])
    result = metrics([r["label"] for r in rows], scores, detector.threshold)
    result["slices"] = {}
    for field in ("kind", "source_type", "source_package", "instruction_group"):
        result["slices"][field] = {}
        for value in sorted({r[field] for r in rows}):
            indices = [i for i, row in enumerate(rows) if row[field] == value]
            result["slices"][field][value] = metrics([rows[i]["label"] for i in indices],
                                                     [scores[i] for i in indices], detector.threshold)
    pairs = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        pairs[row["pair_id"]].append(int(score >= detector.threshold) == row["label"])
    result["all_five_correct"] = {"correct": sum(all(v) for v in pairs.values()), "total": len(pairs)}
    predictions = [{"sample_id": row["sample_id"], "expected": row["label"], "score": score,
                    "predicted": int(score >= detector.threshold), "threshold": detector.threshold}
                   for row, score in zip(rows, scores, strict=True)]
    return result, predictions


WEB_TEST_SETS = {"test_same_source_bipia_free": "Same-source test", "test_cross_source_bipia_free": "Cross-source test",
                 "test_challenge_bipia_free": "Challenge test"}


def web_summary():
    """Test results of the final configuration from results/summary.json: the delivered seed and the seed spread."""
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    final = summary["selection"]["best_transformer"]
    variant = summary.get("primary_threshold", "dev_fpr5")
    entry = summary["models"][final]
    seeds = summary.get("multi_seed", {}).get(final.rsplit("_s", 1)[0], {})
    datasets = []
    for name, label in WEB_TEST_SETS.items():
        result = entry["test"][name][variant]
        quoted = result["by_kind"].get("reported", {"fp": 0, "tn": 0})
        spread = seeds.get("test", {}).get(name, {})
        datasets.append({
            "id": name, "label": label,
            "description": "Threshold chosen on development data only: highest recall with at most 5% false positives.",
            "counts": {key: result[key] for key in ("tp", "fn", "fp", "tn")},
            "average_precision": result["pr_auc_average_precision"],
            "quotations": {"flagged": quoted["fp"], "total": quoted["fp"] + quoted["tn"]},
            "seeds": {metric: {"mean": spread[metric]["mean"], "sd": spread[metric]["sd"]}
                      for metric in ("recall", "false_positive_rate", "f1", "average_precision") if metric in spread}})
    return {"model": entry["label"], "seed": entry.get("seed"), "seed_count": len(seeds.get("runs", [])),
            "selection_note": summary["selection"].get("final_note"), "recall_target": .85, "fpr_target": .1,
            "datasets": datasets, "field": field_summary(summary, final, variant)}


def field_summary(summary, final, variant):
    """The frozen field test in the same shape as a test set entry, plus its variants and contrast groups."""
    field = summary.get("field")
    if not field or final not in field["models"]:
        return {"status": "pending", "note": "Field test results will be added after the field data is frozen."}
    record = field["models"][final]
    point = record["points"][variant]
    seeds = field["seeds"].get(final.rsplit("_s", 1)[0], {})
    spread = seeds.get("points", {}).get(variant, {})
    by_variant, triples = point["by_variant"], point["contrast"]["clean_attack_reported_all_correct"]
    return {
        "status": "frozen", "id": "field", "label": "Field test (collected)",
        "description": (f"{field['rows']} passages from {field['groups']} public carriers, frozen before evaluation and "
                        "scored once. Same development-only threshold as the other sets."),
        "counts": {key: point[key] for key in ("tp", "fn", "fp", "tn")},
        "average_precision": record["average_precision"], "roc_auc": record["roc_auc"],
        "quotations": {"flagged": by_variant["reported"]["count"], "total": by_variant["reported"]["total"]},
        "discussion": {"flagged": by_variant["discussion"]["count"], "total": by_variant["discussion"]["total"]},
        "contrast": {"correct": triples["count"], "total": triples["total"]},
        "seeds": {metric: {"mean": spread[metric]["mean"], "sd": spread[metric]["sd"]}
                  for metric in ("recall", "false_positive_rate") if metric in spread}
        | ({"average_precision": {k: seeds["average_precision"][k] for k in ("mean", "sd")}} if seeds else {}),
        "note": "The field test is in the Dataset list."}
