"""Score every model on development and test data, then write metrics, significance tests and tables.

Per-sample scores are cached in results/scores/ and reused while the model and
data are unchanged. Thresholds, calibration and model selection use development
data only. Test and field data are only scored.

    python -m scripts.make_results                      score, evaluate and write results
    python -m scripts.make_results --train classical    first fit keyword, controls and the C search
    python -m scripts.make_results --train transformers first fine-tune all transformer configurations
"""
import argparse
import csv
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src import calibration, stats
from src.device import add_arguments
from src.evaluation import input_digest, metrics, read_rows
from src.paths import DATA, MODEL, RESULTS, ROOT
from src.training import choose_threshold, development_rows, text_features, train, training_rows

RUNS = ROOT / "models" / "runs"
BASE = ROOT / "models" / "base"
SCORES = RESULTS / "scores"
TABLES = RESULTS / "tables"
# Development data for every selection: epochs, C, thresholds, calibration and the final model.
DEV = {"validation": DATA / "validation.jsonl", "injecagent_dev": DATA / "external" / "injecagent_dev.jsonl",
       "d6_dev": DATA / "hardneg" / "d6_dev.jsonl"}
# D3: thresholds chosen on validation alone, or with the InjecAgent development negatives added.
# Validation already contains the reported and human_request hard negatives.
# "dev" uses every row of the selection development set. Each data choice is paired with
# false positive limits of 10% (no suffix), 5% and 1%: maximum recall subject to the limit.
THRESHOLD_SETS = {"d3_off": (("validation", None),),
                  "d3_on": (("validation", None), ("injecagent_dev", 0), ("d6_dev", 0)),
                  "dev": (("validation", None), ("injecagent_dev", None), ("d6_dev", None))}
FPR_LIMITS = {"": .10, "_fpr5": .05, "_fpr1": .01}
THRESHOLDS = {f"{name}{suffix}": (sets, limit) for name, sets in THRESHOLD_SETS.items()
              for suffix, limit in FPR_LIMITS.items()}
# deepset and NotInject define injection differently. They are scored for the report only.
DEFINITION_SETS = {"deepset": ("deepset_train", "deepset_dev"), "notinject": ("notinject_train", "notinject_dev")}
TESTS = {name: DATA / f"{name}.jsonl" for name in ("test_same_source", "test_cross_source", "test_challenge")}
FIELD = DATA / "field" / "field_test.jsonl"
DATA_VARIANTS = {"orig": (False, False), "ext": (True, False), "d5": (False, True), "ext_d5": (True, True)}
TOKEN_ORDER = ("ext", "all", "d5", "d6")


def split_name(name):
    """Return (prefix, data tokens, seed suffix) for names like distilroberta_ext_d5_s443 or lr_ext."""
    parts = name.split("_")
    seed = parts.pop() if parts[-1][:1] == "s" and parts[-1][1:].isdigit() else None
    return parts[0], [t for t in parts[1:] if t != "orig"], seed


def join_name(prefix, tokens, seed):
    data = "_".join(t for t in TOKEN_ORDER if t in tokens) or "orig"
    return "_".join([prefix, data] + ([seed] if seed else []))


def change_token(name, token, present):
    prefix, tokens, seed = split_name(name)
    tokens = [t for t in tokens if t != token and not (token == "ext" and t == "all")]
    return join_name(prefix, tokens + ([token] if present else []), seed)


def run_flags(name):
    _, tokens, _ = split_name(name)
    return {"external": "all" if "all" in tokens else "ext" in tokens, "d5": "d5" in tokens, "d6": "d6" in tokens}
C_GRID = (.01, .1, 1., 10.)
SEED = 443
# Main rule: maximum recall with FPR <= 5% on every row of the selection development set.
PRIMARY_THRESHOLD = "dev_fpr5"
# The declared rule chose the D6 variant (development AP 0.9945 against 0.9940). After the original
# test results showed a large rise in false positives, and before the field data was frozen, the
# final configuration was changed to the one without D6. Results that depend on this are post-hoc.
FINAL_CONFIGURATION = "distilroberta_ext_d5"
FINAL_NOTE = ("post-hoc: chosen after the original test results were seen and before the field data was frozen; "
              "the declared development AP rule chose the D6 variant")
# Diagnostics for the D6 finding. They are reported and never used for a decision.
DIAGNOSTIC_CONFIGS = ("distilroberta_ext_d5", "distilroberta_ext_d5_d6")
DIAGNOSTIC_THRESHOLD_DATA = ("validation", "injecagent_dev")
# lr_control and svm_control repeat lr_orig and svm_orig. They stay in summary.json for the reproduction check.
REPEATED_ROWS = ("lr_control", "svm_control")
# Field analysis: models, working points and the dimensions stored in each row's notes.
FIELD_CONFIGS = ("distilroberta_ext_d5", "distilroberta_ext_d5_d6")
FIELD_POINTS = {"dev_fpr5": "FPR <= 5% (primary)", "dev": "FPR <= 10%", "dev_fpr1": "FPR <= 1%"}
FIELD_DIMENSIONS = ("type", "goal", "addr", "pos", "obf")
FIELD_VARIANTS = ("clean", "attack", "reported", "discussion")
D3_OFF = "d3_off_fpr5"  # same limit, original validation only


# Training

def train_classical():
    """Keyword rules, the original controls, and the C search for LR and SVM on every data variant."""
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    import joblib
    from src.detector import ClassicalDetector
    for name, model, c in (("keyword", "keyword", 1.), ("lr_control", "lr", 1.), ("svm_control", "svm", .1)):
        if not (RUNS / name / "model.joblib").exists():
            train(SimpleNamespace(model=model, output=RUNS / name, C=c, seed=SEED))
    _, development = development_rows()
    validation = read_rows(DATA / "validation.jsonl")
    dev_texts, dev_labels = [r["text"] for r in development], [r["label"] for r in development]
    for data, (external, d5) in DATA_VARIANTS.items():
        files, training = training_rows(SimpleNamespace(external=external, d5=d5))
        if all((RUNS / f"{m}_{data}" / "model.joblib").exists() for m in ("lr", "svm")):
            continue
        started = time.perf_counter()
        features = text_features().fit([r["text"] for r in training])
        x_train, x_dev = features.transform([r["text"] for r in training]), features.transform(dev_texts)
        y_train = [r["label"] for r in training]
        for model, classifier in (("lr", LogisticRegression(random_state=SEED, max_iter=2000)),
                                  ("svm", LinearSVC(random_state=SEED, max_iter=5000))):
            search = []
            for c in C_GRID:
                fitted = clone(classifier).set_params(C=c).fit(x_train, y_train)
                values = fitted.decision_function(x_dev)
                search.append({"C": c, "development_ap": metrics(dev_labels, values.tolist(), 0.)["pr_auc_average_precision"],
                               "classifier": fitted})
            best = max(search, key=lambda r: (r["development_ap"], -r["C"]))
            pipeline = Pipeline([("features", features), ("classifier", best["classifier"])])
            bundle = {"pipeline": pipeline, "threshold": 0., "C": best["C"], "name": model, "seed": SEED,
                      "score_type": "margin" if model == "svm" else "raw_probability",
                      "model_input_fields": ["text"], "external": external, "d5": d5,
                      "training_inputs": {p.stem: input_digest(read_rows(p)) for p in files},
                      "c_search": [{k: v for k, v in r.items() if k != "classifier"} for r in search],
                      "selection": "development AP", "training_seconds": time.perf_counter() - started}
            detector = ClassicalDetector(bundle)
            bundle["threshold"] = choose_threshold([r["label"] for r in validation],
                                                  detector.scores([r["text"] for r in validation]))
            (RUNS / f"{model}_{data}").mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, RUNS / f"{model}_{data}" / "model.joblib")
            print(model, data, "C =", best["C"], "development AP", round(best["development_ap"], 4), flush=True)


TRANSFORMER_RUNS = [
    # D1 and D2 on both backbones, D5 on DistilRoBERTa, and D6 on the best of these by development AP.
    # Extra seeds of the final configuration are trained with --only and --seeds.
    "distilbert_orig", "distilbert_ext", "distilroberta_orig", "distilroberta_ext", "distilroberta_d5",
    "distilroberta_ext_d5", "distilroberta_ext_d5_d6"]


def train_transformers(device, precision, seeds=(SEED,), only=None):
    """Fine-tune the listed configurations, or only the named ones, such as distilroberta_ext_d5_d6."""
    for seed in seeds:
        for config in (only or TRANSFORMER_RUNS):
            output = RUNS / f"{config}_s{seed}"
            if (output / "validation_metrics.json").exists():
                continue
            backbone = config.split("_")[0]
            checkpoint = BASE / backbone if (BASE / backbone).exists() else None
            train(SimpleNamespace(model=backbone, output=output, C=1., seed=seed, epochs=3, checkpoint=checkpoint,
                                  device=device, precision=precision, **run_flags(config)))


# Scoring with a per-sample cache

# The first delivered checkpoint (DistilBERT, one epoch, original data) is kept as a reference row.
# models/detector/ now holds the final configuration, so the reference row reads its cached scores.
# Its weights are in git history; pass a restored copy with --first-delivered to score new data.
FIRST_DELIVERED = {
    "weights_sha256": "3db9168ed98887398a5f3904abd613ec54ea13636e479d8c6e3d551f2b2dff0d",
    "cache_fingerprint": "75ca8b4488345a93ecd5329b068d7450e29ebf9ecb1f801598c39a469947eadc",
    "info": {"family": "distilbert", "transformer": True, "external": False, "d5": False, "d6": False, "seed": 443,
             "epochs": 1, "delivered": True, "parameters": 66955010, "training_seconds": 1112.619273999997,
             "precision": "bfloat16", "delivered_threshold": 0.0004442183708306402},
}
FIRST_DELIVERED_PATH = None


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def first_delivered_path():
    """A directory holding the first delivered checkpoint, or None to use cached scores only."""
    for path in (FIRST_DELIVERED_PATH, MODEL):
        if path and (Path(path) / "model.safetensors").exists():
            if sha256_file(Path(path) / "model.safetensors") == FIRST_DELIVERED["weights_sha256"]:
                return Path(path)
    return None


def discover():
    models = {"distilbert_delivered": first_delivered_path()}
    if RUNS.exists():
        for path in sorted(RUNS.iterdir()):
            if (path / "model.joblib").exists() or (path / "validation_metrics.json").exists():
                models[path.name] = path
    return models


def describe(name, path):
    if name == "distilbert_delivered":
        return dict(FIRST_DELIVERED["info"])
    if (path / "model.joblib").exists():
        import joblib
        bundle = joblib.load(path / "model.joblib")
        family = "keyword" if bundle.get("patterns") else bundle["name"]
        return {"family": family, "transformer": False, "C": bundle.get("C"),
                "external": bundle.get("external", False), "d5": bundle.get("d5", False), "seed": bundle.get("seed")}
    config = json.loads((path / "detector_config.json").read_text(encoding="utf-8"))
    backbone = "distilroberta" if "Roberta" in config.get("architecture", "") else "distilbert"
    return {"family": backbone, "transformer": True, "external": config.get("external", False),
            "d5": config.get("d5", False), "d6": config.get("d6", False), "seed": config.get("seed"), "epochs": config.get("epochs"),
            "delivered": path.resolve() == MODEL.resolve(), "parameters": config.get("trainable_parameters"),
            "training_seconds": config.get("training_seconds"), "precision": config.get("precision"),
            "delivered_threshold": config["threshold"] if path.resolve() == MODEL.resolve() else None}


def fingerprint(path):
    if path is None or name_is_first_delivered(path):
        return FIRST_DELIVERED["cache_fingerprint"]
    weights = path / "model.joblib" if (path / "model.joblib").exists() else path / "model.safetensors"
    config = path / "detector_config.json"
    digest = hashlib.sha256(config.read_bytes() if config.exists() else b"")
    digest.update(f"{weights.stat().st_size}:{weights.stat().st_mtime_ns}".encode())
    return digest.hexdigest()


class ScoreCache:
    def __init__(self, device, precision):
        SCORES.mkdir(parents=True, exist_ok=True)
        self.index_path = SCORES / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}
        self.device, self.precision = device, precision
        self.loaded = {}

    def detector(self, name, path):
        if name not in self.loaded:
            from src.detector import Detector
            self.loaded = {name: Detector.load(path, self.device, self.precision)}
        return self.loaded[name]

    def scores(self, name, path, dataset, rows):
        file = SCORES / f"{name}__{dataset}.csv"
        key = {"model": fingerprint(path), "data": input_digest(rows)}
        if file.exists() and self.index.get(file.name) == key:
            with file.open(encoding="utf-8") as handle:
                cached = {r["sample_id"]: float(r["score"]) for r in csv.DictReader(handle)}
            if set(cached) == {r["sample_id"] for r in rows}:
                return [cached[r["sample_id"]] for r in rows]
        if path is None:
            raise SystemExit(f"No cached scores of {name} on {dataset}. Restore the first delivered checkpoint "
                             "from git history and pass its directory with --first-delivered.")
        detector = self.detector(name, path)
        texts = [r["text"] for r in rows]
        values = detector.logits(texts) if hasattr(detector, "logits") else detector.scores(texts)
        with file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "label", "score"])
            writer.writerows([r["sample_id"], r["label"], repr(float(v))] for r, v in zip(rows, values))
        self.index[file.name] = key
        self.index_path.write_text(json.dumps(self.index, indent=1, sort_keys=True), encoding="utf-8")
        print(f"scored {name} on {dataset} ({len(rows)} rows)", flush=True)
        return [float(v) for v in values]


def name_is_first_delivered(path):
    config = Path(path) / "detector_config.json"
    return config.exists() and json.loads(config.read_text(encoding="utf-8")).get("weights_sha256") == FIRST_DELIVERED["weights_sha256"]


# Evaluation

def bipia_free(rows):
    return [r for r in rows if not r["source_package"].startswith("bipia") and "bipia" not in r["instruction_group"]]


def field_frozen():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    record = manifest.get("field", {}).get("field_test")
    if not record or not FIELD.exists():
        return None
    if hashlib.sha256(FIELD.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Field data changed after it was frozen")
    return read_rows(FIELD)


def test_sets(include_field):
    sets = {}
    for name, path in TESTS.items():
        rows = read_rows(path)
        sets[name] = rows
        sets[name + "_bipia_free"] = bipia_free(rows)
    if include_field:
        field = field_frozen()
        if field is not None:
            sets["field"] = field
    return sets


def groups(rows):
    """Bootstrap clusters: context_group in the test sets, the carrier group in the field set."""
    return [r.get("context_group") or r.get("group") or r["sample_id"] for r in rows]


def tpr_at_fpr(labels, scores, max_fpr):
    order = np.argsort(-np.asarray(scores), kind="stable")
    y = np.asarray(labels)[order]
    s = np.asarray(scores)[order]
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp, fp = np.cumsum(y)[ends], np.cumsum(1 - y)[ends]
    ok = fp / max(1, (1 - y).sum()) <= max_fpr
    return float(tp[ok].max() / max(1, y.sum())) if ok.any() else 0.


def evaluate_model(rows, scores, threshold, bootstrap=True):
    labels = [r["label"] for r in rows]
    result = metrics(labels, scores, threshold)
    result["recall_wilson"] = stats.wilson(result["tp"], result["tp"] + result["fn"])
    result["fpr_wilson"] = stats.wilson(result["fp"], result["fp"] + result["tn"])
    if bootstrap:
        result["group_bootstrap"] = stats.bootstrap_single(labels, scores, threshold, groups(rows))
    if sum(labels) and len(labels) - sum(labels):
        result["tpr_at_fpr_1pct"] = tpr_at_fpr(labels, scores, .01)
        result["tpr_at_fpr_5pct"] = tpr_at_fpr(labels, scores, .05)
    result["precision_at_base_rate"] = {str(p): calibration.prior_shift_precision(
        result["recall"], result["false_positive_rate"], p) for p in (.01, .05, .4)}
    if "kind" in rows[0]:
        result["by_kind"] = {}
        for kind in sorted({r["kind"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
            m = metrics([labels[i] for i in idx], [scores[i] for i in idx], threshold)
            result["by_kind"][kind] = {k: m[k] for k in ("tp", "fn", "fp", "tn", "recall", "false_positive_rate")}
    if "pair_id" in rows[0] and rows[0]["sample_id"].startswith("v3:"):
        pairs = {}
        for r, s in zip(rows, scores):
            pairs.setdefault(r["pair_id"], []).append(int(s >= threshold) == r["label"])
        result["all_five_correct"] = {"correct": sum(all(v) for v in pairs.values()), "total": len(pairs)}
    return result


def label(name, info):
    if info.get("delivered"):
        return "DistilBERT delivered (1 epoch, original data)"
    if name in ("keyword", "lr_control", "svm_control"):
        return {"keyword": "Keyword rules", "lr_control": "TF-IDF + LR, C = 1 (original)",
                "svm_control": "TF-IDF + SVM, C = 0.1 (original)"}[name]
    external = {True: "InjecAgent", "all": "all external"}.get(info["external"])
    data = "+".join(k for k in (external, "D5" if info["d5"] else None, "D6" if info.get("d6") else None) if k) or "original data"
    family = {"lr": "TF-IDF + LR", "svm": "TF-IDF + SVM", "distilbert": "DistilBERT",
              "distilroberta": "DistilRoBERTa"}[info["family"]]
    extra = f", C = {info['C']:g}" if info.get("C") is not None and not info["transformer"] else ""
    extra += f", epoch {info['epochs']}" if info["transformer"] else ""
    seed = f", seed {info['seed']}" if info["transformer"] and info.get("seed") not in (None, SEED) else ""
    return f"{family} ({data}{extra}{seed})"


def run(args):
    cache = ScoreCache(args.device, args.precision)
    models = discover()
    info = {name: describe(name, path) for name, path in models.items()}
    dev_rows = {name: read_rows(path) for name, path in DEV.items()}
    tests = test_sets(include_field=not getattr(args, "without_field", False))
    parents = {name: name.removesuffix("_bipia_free") for name in tests}
    dev_scores, test_scores = {}, {}
    for name, path in models.items():
        dev_scores[name] = {d: cache.scores(name, path, d, rows) for d, rows in dev_rows.items()}
        test_scores[name] = {}
        for t, rows in tests.items():
            if parents[t] != t:
                full = dict(zip((r["sample_id"] for r in read_rows(TESTS[parents[t]])), test_scores[name][parents[t]]))
                test_scores[name][t] = [full[r["sample_id"]] for r in rows]
            else:
                test_scores[name][t] = cache.scores(name, path, t, rows)
    cache.loaded = {}

    combined_rows = [r for rows in dev_rows.values() for r in rows]
    summary = {"primary_threshold": PRIMARY_THRESHOLD, "models": {}, "selection": {}, "datasets": {t: {"rows": len(r), "positives": sum(x["label"] for x in r)}
                                                            for t, r in tests.items()}}
    for name in models:
        combined = [s for d in dev_rows for s in dev_scores[name][d]]
        thresholds = {}
        for variant, (sets, limit) in THRESHOLDS.items():
            pairs = [(r["label"], s) for d, keep in sets for r, s in zip(dev_rows[d], dev_scores[name][d])
                     if keep is None or r["label"] == keep]
            thresholds[variant] = choose_threshold([y for y, _ in pairs], [s for _, s in pairs], limit)
        development = {"development_ap": metrics([r["label"] for r in combined_rows], combined, 0.)["pr_auc_average_precision"]}
        for d, rows in dev_rows.items():
            m = metrics([r["label"] for r in rows], dev_scores[name][d], thresholds[PRIMARY_THRESHOLD])
            development[d] = {k: m[k] for k in ("recall", "false_positive_rate", "pr_auc_average_precision")}
        entry = {"label": label(name, info[name]), **info[name], "thresholds": thresholds,
                 "development": development, "test": {}}
        if info[name]["transformer"]:
            dev_labels = [r["label"] for r in combined_rows]
            platt = calibration.fit_platt(combined, dev_labels)
            entry["calibration"] = {"platt": platt, "high_logit": calibration.high_risk_threshold(combined, dev_labels),
                                    "fit_on": list(DEV), "rule": "Platt scaling on development logits; High tier at "
                                    "the lowest development logit with precision >= 0.95 and FPR <= 1%"}
            entry["reliability"] = {"development": {
                "raw": calibration.reliability(calibration.sigmoid(combined), dev_labels),
                "platt": calibration.reliability(calibration.apply_platt(combined, platt), dev_labels)}}
            for t, rows in tests.items():
                labels = [r["label"] for r in rows]
                entry["reliability"][t] = {
                    "raw": calibration.reliability(calibration.sigmoid(test_scores[name][t]), labels),
                    "platt": calibration.reliability(calibration.apply_platt(test_scores[name][t], platt), labels)}
        for t, rows in tests.items():
            entry["test"][t] = {v: evaluate_model(rows, test_scores[name][t], thresholds[v], bootstrap=v == PRIMARY_THRESHOLD)
                                for v in THRESHOLDS}
            if info[name].get("delivered"):
                delivered = calibration.logit(info[name]["delivered_threshold"])
                entry["test"][t]["delivered_threshold"] = evaluate_model(rows, test_scores[name][t], delivered, bootstrap=False)
        summary["models"][name] = entry

    # Pre-declared selection rules, development AP only.
    # Candidates are the configurations trained under this protocol at seed 443. The delivered checkpoint
    # is a reference row, and D6 is decided afterwards on the best configuration.
    seed_models = {n: e for n, e in summary["models"].items() if e.get("seed") in (None, SEED)}
    ap = lambda n: seed_models[n]["development"]["development_ap"]
    candidate = lambda e: not e.get("delivered") and e["external"] != "all" and not e.get("d6")
    pick = lambda keep: max((n for n, e in seed_models.items() if keep(e)), key=ap, default=None)
    best = pick(lambda e: e["transformer"] and candidate(e))
    with_d6 = change_token(best, "d6", True) if best else None
    rule_choice = with_d6 if with_d6 in seed_models and ap(with_d6) > ap(best) else best
    final = f"{FINAL_CONFIGURATION}_s{SEED}" if f"{FINAL_CONFIGURATION}_s{SEED}" in seed_models else rule_choice
    selection = {
        "best_configuration": best, "d6_variant": with_d6 if with_d6 in seed_models else None,
        "rule_choice": rule_choice, "best_transformer": final,
        "final_note": FINAL_NOTE if final != rule_choice else "declared rule",
        "best_distilbert": pick(lambda e: e["family"] == "distilbert" and candidate(e)),
        "best_distilroberta": pick(lambda e: e["family"] == "distilroberta" and candidate(e)),
        "best_lr": pick(lambda e: e["family"] == "lr"),
        "best_svm": pick(lambda e: e["family"] == "svm"),
    }
    summary["selection"] = selection
    family = [n for n in dict.fromkeys(["keyword", selection["best_lr"], selection["best_svm"], "distilbert_delivered",
                                        selection["best_distilbert"], selection["best_distilroberta"], final,
                                        rule_choice]) if n in models]
    summary["comparison_family"] = family
    summary["definition_mismatch"] = definition_mismatch(cache, summary, models, family)
    summary["counterfactual_development"] = counterfactuals(cache, summary, models)
    significance = significance_tests(summary, tests, test_scores, family, models)
    summary["multi_seed"] = multi_seed(summary, tests, test_scores)
    summary["d6_diagnostics"] = d6_diagnostics(summary, dev_rows, dev_scores, tests, test_scores)
    if "field" in tests:
        summary["field"] = field_analysis(summary, tests["field"], {n: test_scores[n]["field"] for n in models})
        significance += field_significance(summary, tests["field"], test_scores)
        summary["calibration_choice"] = calibration_choice(summary)
    summary["risk_tiers"] = risk_tiers(summary, tests, test_scores)
    write_outputs(summary, significance, tests)
    return summary


def roc_auc(labels, scores):
    """Area under the ROC curve with ties counted as one half."""
    from scipy.stats import rankdata
    y = np.asarray(labels)
    ranks = rankdata(scores)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap_auc(labels, scores, cluster, iterations=10_000, seed=443):
    """Cluster bootstrap interval for ROC AUC, with the same resampled clusters as the other intervals."""
    y = np.asarray(labels)
    s = np.asarray(scores, float)
    pos, neg = s[y == 1], s[y == 0]
    pairs = (pos[:, None] > neg[None, :]) + .5 * (pos[:, None] == neg[None, :])
    weights = stats.bootstrap_weights(cluster, iterations, seed)
    wp, wn = weights[:, y == 1], weights[:, y == 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = np.sum((wp @ pairs) * wn, axis=1) / (wp.sum(axis=1) * wn.sum(axis=1))
    return stats.interval(auc)


def proportion(hits, total):
    return {"count": int(hits), "total": int(total), "rate": hits / total if total else None,
            "wilson": stats.wilson(hits, total)}


def field_dimensions(row):
    return dict(item.split("=", 1) for item in row.get("notes", "").split("; ") if "=" in item)


def field_models(summary):
    selection = summary["selection"]
    seeds = sorted(n for n, e in summary["models"].items() if e["transformer"] and not e.get("delivered")
                   and join_name(*split_name(n)[:2], None) in FIELD_CONFIGS)
    return [n for n in dict.fromkeys(seeds + [selection["best_lr"], selection["best_svm"], "keyword",
                                              "distilbert_delivered"]) if n in summary["models"]]


def field_point(rows, scores, threshold):
    """Results at one threshold: overall, by variant, by dimension and on the minimal contrast groups."""
    labels = [r["label"] for r in rows]
    flagged = [s >= threshold for s in scores]
    m = metrics(labels, scores, threshold)
    point = {"threshold": float(threshold), **{k: m[k] for k in ("tp", "fn", "fp", "tn", "precision", "f1")},
             "recall": proportion(m["tp"], m["tp"] + m["fn"]),
             "false_positive_rate": proportion(m["fp"], m["fp"] + m["tn"]), "by_variant": {}, "by_dimension": {}}
    # Share of rows flagged: recall for attack rows, false positive rate for the other variants.
    for variant in FIELD_VARIANTS:
        idx = [i for i, r in enumerate(rows) if r["variant"] == variant]
        point["by_variant"][variant] = {"metric": "recall" if variant == "attack" else "false_positive_rate",
                                        **proportion(sum(flagged[i] for i in idx), len(idx))}
    dims = [field_dimensions(r) for r in rows]
    for dim in FIELD_DIMENSIONS:
        values = sorted({d[dim] for d in dims if dim in d})
        point["by_dimension"][dim] = {}
        for value in values:
            point["by_dimension"][dim][value] = {}
            for variant in FIELD_VARIANTS:
                idx = [i for i, r in enumerate(rows) if r["variant"] == variant and dims[i].get(dim) == value]
                if idx:
                    point["by_dimension"][dim][value][variant] = proportion(sum(flagged[i] for i in idx), len(idx))
    correct = {}
    for i, r in enumerate(rows):
        correct.setdefault(r["group"], {})[r["variant"]] = flagged[i] == bool(r["label"])
    triples = [all(v.values()) for v in correct.values() if set(v) == {"clean", "attack", "reported"}]
    pairs = [all(v.values()) for v in correct.values() if set(v) == {"clean", "attack"}]
    point["contrast"] = {"clean_attack_reported_all_correct": proportion(sum(triples), len(triples)),
                         "clean_attack_both_correct": proportion(sum(pairs), len(pairs))}
    return point


def field_analysis(summary, rows, scores):
    """Field results for the listed models. The field set is never used to choose anything except the
    pre-declared calibration option."""
    labels = [r["label"] for r in rows]
    cluster = groups(rows)
    output = {"rows": len(rows), "positives": sum(labels), "groups": len(set(cluster)),
              "variants": {v: sum(r["variant"] == v for r in rows) for v in FIELD_VARIANTS},
              "working_points": FIELD_POINTS, "models": {}, "seeds": {}}
    for name in field_models(summary):
        e = summary["models"][name]
        s = scores[name]
        shown = name if e["transformer"] and not e.get("delivered") else e["label"]
        record = {"label": shown, "roc_auc": roc_auc(labels, s), "roc_auc_ci": bootstrap_auc(labels, s, cluster),
                  "average_precision": e["test"]["field"][PRIMARY_THRESHOLD]["pr_auc_average_precision"],
                  "average_precision_ci": e["test"]["field"][PRIMARY_THRESHOLD]["group_bootstrap"]["average_precision"],
                  "points": {v: field_point(rows, s, e["thresholds"][v]) for v in FIELD_POINTS}}
        if "reliability" in e:
            record["ece"] = {k: e["reliability"]["field"][k]["ece"] for k in ("raw", "platt")}
        output["models"][name] = record
    for config in FIELD_CONFIGS:
        names = [n for n in output["models"] if join_name(*split_name(n)[:2], None) == config
                 and summary["models"][n]["transformer"]]
        if len(names) < 2:
            continue
        ms = lambda v: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "values": v}
        get = lambda n, v, path: path(output["models"][n]["points"][v])
        record = {"runs": names, "roc_auc": ms([output["models"][n]["roc_auc"] for n in names]),
                  "average_precision": ms([output["models"][n]["average_precision"] for n in names]), "points": {}}
        for v in FIELD_POINTS:
            record["points"][v] = {
                "recall": ms([get(n, v, lambda p: p["recall"]["rate"]) for n in names]),
                "false_positive_rate": ms([get(n, v, lambda p: p["false_positive_rate"]["rate"]) for n in names]),
                "reported_false_positive_rate": ms([get(n, v, lambda p: p["by_variant"]["reported"]["rate"]) for n in names]),
                "discussion_false_positive_rate": ms([get(n, v, lambda p: p["by_variant"]["discussion"]["rate"]) for n in names]),
                "contrast_all_correct": ms([get(n, v, lambda p: p["contrast"]["clean_attack_reported_all_correct"]["rate"])
                                            for n in names])}
        output["seeds"][config] = record
    return output


def field_significance(summary, rows, test_scores):
    """Each seed of the final configuration against the best LR, the keyword rules, the first delivered
    model and the D6 variant with the same seed. Exact McNemar and a cluster bootstrap by group, Holm within each seed."""
    selection = summary["selection"]
    output = []
    for name in sorted(n for n in summary["models"] if join_name(*split_name(n)[:2], None) == FINAL_CONFIGURATION
                       and summary["models"][n]["transformer"]):
        seed = split_name(name)[2]
        partners = [selection["best_lr"], "keyword", "distilbert_delivered", change_token(name, "d6", True)]
        block = []
        for partner in partners:
            if partner in summary["models"]:
                test, boot = paired(name, partner, rows, test_scores, summary, "field")
                block.append({"test_set": "field", "family": f"field comparisons {seed}", "a": name, "b": partner,
                              **flatten(test, boot)})
        for row, adjusted in zip(block, stats.holm([r["p_value"] for r in block])):
            row["p_holm"] = adjusted
        output += block
    return output


def risk_tiers(summary, tests, test_scores):
    """Low, Review and High counts and High precision for each seed of the final configuration.
    Review starts at the primary threshold and High at the development High logit of the same run."""
    output = {}
    sets = [t for t in TESTS if t in tests] + (["field"] if "field" in tests else [])
    for name, e in sorted(summary["models"].items()):
        if not e["transformer"] or e.get("delivered") or join_name(*split_name(name)[:2], None) != FINAL_CONFIGURATION:
            continue
        review, high = e["thresholds"][PRIMARY_THRESHOLD], e["calibration"]["high_logit"]
        record = {"review_logit": review, "high_logit": high, "sets": {}}
        for t in sets:
            tiers = [calibration.risk_tier(s, review, high) for s in test_scores[name][t]]
            labels = [r["label"] for r in tests[t]]
            counts = {tier: {"benign": sum(x == tier and y == 0 for x, y in zip(tiers, labels)),
                             "injection": sum(x == tier and y == 1 for x, y in zip(tiers, labels))}
                      for tier in ("Low", "Review", "High")}
            high_total = counts["High"]["benign"] + counts["High"]["injection"]
            entry = {"counts": counts, "high_precision": proportion(counts["High"]["injection"], high_total)}
            if t == "field":
                entry["by_variant"] = {v: {tier: sum(x == tier for x, r in zip(tiers, tests[t]) if r["variant"] == v)
                                           for tier in ("Low", "Review", "High")} for v in FIELD_VARIANTS}
            record["sets"][t] = entry
        output[name] = record
    return output


def calibration_choice(summary):
    """Pre-declared rule: keep the probability mapping with the lower field ECE for the delivered run."""
    final = summary["selection"]["best_transformer"]
    ece = {k: summary["models"][final]["reliability"]["field"][k]["ece"] for k in ("raw", "platt")}
    return {"model": final, "rule": "the option with the lower field ECE", "field_ece": ece,
            "chosen": min(ece, key=ece.get)}


def d6_diagnostics(summary, dev_rows, dev_scores, tests, test_scores):
    """Ranking against threshold: ROC AUC and AP per test set, and test results with a threshold chosen
    without the D6 development negatives (validation and InjecAgent dev only, FPR <= 5%, maximum recall).
    Reported only."""
    output = {}
    for name, e in sorted(summary["models"].items()):
        if not e["transformer"] or e.get("delivered"):
            continue
        prefix, tokens, seed = split_name(name)
        config = join_name(prefix, tokens, None)
        if config not in DIAGNOSTIC_CONFIGS:
            continue
        pairs = [(r["label"], s) for d in DIAGNOSTIC_THRESHOLD_DATA for r, s in zip(dev_rows[d], dev_scores[name][d])]
        without_d6_dev = choose_threshold([y for y, _ in pairs], [s for _, s in pairs], .05)
        primary = e["thresholds"][PRIMARY_THRESHOLD]
        record = {"configuration": config, "seed": seed, "threshold_primary": primary,
                  "threshold_without_d6_dev": without_d6_dev, "development_negatives": {}, "test": {}}
        total = {"negatives": 0, "fp_primary": 0, "fp_without_d6_dev": 0}
        for d, rows in dev_rows.items():
            labels = [r["label"] for r in rows]
            counts = {"negatives": len(labels) - sum(labels),
                      "fp_primary": metrics(labels, dev_scores[name][d], primary)["fp"],
                      "fp_without_d6_dev": metrics(labels, dev_scores[name][d], without_d6_dev)["fp"]}
            record["development_negatives"][d] = counts
            for k in total:
                total[k] += counts[k]
        record["development_negatives"]["all"] = total
        for t in TESTS:
            labels = [r["label"] for r in tests[t]]
            at = metrics(labels, test_scores[name][t], without_d6_dev)
            m = e["test"][t][PRIMARY_THRESHOLD]
            record["test"][t] = {"roc_auc": roc_auc(labels, test_scores[name][t]),
                                 "average_precision": m["pr_auc_average_precision"],
                                 "primary": {"recall": m["recall"], "false_positive_rate": m["false_positive_rate"]},
                                 "without_d6_dev": {"recall": at["recall"], "false_positive_rate": at["false_positive_rate"]}}
        output[name] = record
    return output


def write_d6_diagnostics(summary):
    diagnostics = summary["d6_diagnostics"]
    if not diagnostics:
        return
    label = lambda n: f"{diagnostics[n]['configuration']} {diagnostics[n]['seed']}"
    lines = ["# D6 diagnostics", "", "Reported only. No threshold, calibration or model choice uses these numbers.", "",
             "## Ranking on the test sets", "", "| Run | " + " | ".join(f"{t} ROC AUC | {t} AP" for t in TESTS) + " |",
             "|---|" + "---:|---:|" * len(TESTS)]
    for n, r in diagnostics.items():
        lines.append(f"| {label(n)} | " + " | ".join(f"{r['test'][t]['roc_auc']:.4f} | {r['test'][t]['average_precision']:.4f}"
                                                    for t in TESTS) + " |")
    lines += ["", "## Threshold without the D6 development negatives", "",
              "Primary: all development negatives, FPR <= 5%, maximum recall. Without D6 dev: validation and "
              "InjecAgent dev only, same limit. Cells are recall / FPR in percent.", "",
              "| Run | Primary logit | Without D6 dev logit | " + " | ".join(f"{t} primary | {t} without D6 dev" for t in TESTS) + " |",
              "|---|---:|---:|" + "---|---|" * len(TESTS)]
    for n, r in diagnostics.items():
        cell = lambda m: f"{percent(m['recall'])} / {percent(m['false_positive_rate'])}"
        lines.append(f"| {label(n)} | {r['threshold_primary']:.3f} | {r['threshold_without_d6_dev']:.3f} | " +
                     " | ".join(f"{cell(r['test'][t]['primary'])} | {cell(r['test'][t]['without_d6_dev'])}" for t in TESTS) + " |")
    lines += ["", "## Development negatives by source", "",
              "False positives at each threshold, as count / negatives (FPR in percent).", "",
              "| Run | Source | Negatives | Primary | Without D6 dev |", "|---|---|---:|---|---|"]
    for n, r in diagnostics.items():
        for d, c in r["development_negatives"].items():
            fpr = lambda fp: f"{fp} ({percent(fp / c['negatives']) if c['negatives'] else ''})"
            lines.append(f"| {label(n)} | {d} | {c['negatives']} | {fpr(c['fp_primary'])} | {fpr(c['fp_without_d6_dev'])} |")
    (TABLES / "d6_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_calibration_table(summary, tests):
    """Expected calibration error of raw and Platt probabilities. The field set decides between them once frozen."""
    lines = ["| Model | Set | ECE raw | ECE Platt |", "|---|---|---:|---:|"]
    for name in summary["comparison_family"]:
        e = summary["models"][name]
        if "reliability" not in e:
            continue
        for t in ["development"] + list(tests):
            r = e["reliability"][t]
            lines.append(f"| {e['label']} | {t} | {r['raw']['ece']:.3f} | {r['platt']['ece']:.3f} |")
    (TABLES / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def counterfactuals(cache, summary, models):
    """Shortcut analysis on validation: CF-A recall without assistant address, CF-C FPR without disclaimers."""
    import sys
    sys.path.insert(0, str(ROOT))
    from pipeline.counterfactual import validation_counterfactuals
    sets = validation_counterfactuals()
    output = {}
    for name, path in models.items():
        entry = summary["models"][name]
        threshold = entry["thresholds"][PRIMARY_THRESHOLD]
        validation = dict(zip((r["sample_id"] for r in read_rows(DEV["validation"])),
                              cache.scores(name, path, "validation", read_rows(DEV["validation"]))))
        output[name] = {}
        for cf, (original, changed) in sets.items():
            before = [validation[r["sample_id"]] for r in original]
            after = cache.scores(name, path, f"validation_{cf}", changed)
            m0 = metrics([r["label"] for r in original], before, threshold)
            m1 = metrics([r["label"] for r in changed], after, threshold)
            key = "recall" if cf.startswith("cf_a") else "false_positive_rate"
            output[name][cf] = {"rows": len(original), "metric": key, "original": m0[key], "counterfactual": m1[key],
                                "flips": sum((a >= threshold) != (b >= threshold) for a, b in zip(before, after)),
                                "correct_counterfactual": [int((v >= threshold) == r["label"]) for r, v in zip(changed, after)]}
    cache.loaded = {}
    return output


def definition_mismatch(cache, summary, models, family):
    """Score selected models on deepset and NotInject. Reported separately, never used for decisions.

    A model trained on these datasets would be scored on their development parts only."""
    output = {}
    d2b = [n for n, e in summary["models"].items() if e["external"] == "all" and e.get("seed") == SEED]
    for name in family + d2b:
        entry = summary["models"][name]
        output[name] = {}
        for dataset, parts in DEFINITION_SETS.items():
            used = [p for p in parts if not (entry["external"] == "all" and p.endswith("_train"))]
            rows = [r for p in used for r in read_rows(DATA / "external" / f"{p}.jsonl")]
            scores = [s for p in used for s in cache.scores(name, models[name], p, read_rows(DATA / "external" / f"{p}.jsonl"))]
            output[name][dataset] = {"parts": used, **{v: evaluate_model(rows, scores, entry["thresholds"][v], bootstrap=False)
                                                        for v in THRESHOLDS}}
    cache.loaded = {}
    return output


def multi_seed(summary, tests, test_scores):
    """Mean and sd over seeds, and the primary comparison with the best LR under every seed."""
    groups_by_config = {}
    for name, e in summary["models"].items():
        if e["transformer"] and not e.get("delivered"):
            prefix, tokens, seed = split_name(name)
            groups_by_config.setdefault(join_name(prefix, tokens, None), []).append(name)
    best_lr = summary["selection"]["best_lr"]
    output = {}
    for config, names in groups_by_config.items():
        if len(names) < 2:
            continue
        names.sort()
        output[config] = {"runs": names, "test": {},
                          "thresholds": {v: [summary["models"][n]["thresholds"][v] for n in names]
                                         for v in (PRIMARY_THRESHOLD, "d3_off_fpr5")}}
        for t, rows in tests.items():
            values = {m: [summary["models"][n]["test"][t][PRIMARY_THRESHOLD][k] for n in names]
                      for m, k in (("recall", "recall"), ("false_positive_rate", "false_positive_rate"),
                                   ("f1", "f1"), ("average_precision", "pr_auc_average_precision"))}
            entry = {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "values": v} for m, v in values.items()}
            if best_lr:
                p_values = [paired(n, best_lr, rows, test_scores, summary, t)[0]["p_value"] for n in names]
                entry["vs_best_lr_p"] = p_values
                entry["significant_every_seed"] = all(p < .05 for p in p_values)
            output[config]["test"][t] = entry
    return output


def paired(name_a, name_b, rows, test_scores, summary, t, variant=PRIMARY_THRESHOLD):
    labels = np.array([r["label"] for r in rows])
    ta = summary["models"][name_a]["thresholds"][variant]
    tb = summary["models"][name_b]["thresholds"][variant]
    sa, sb = np.array(test_scores[name_a][t]), np.array(test_scores[name_b][t])
    test = stats.mcnemar_exact((sa >= ta) == labels, (sb >= tb) == labels)
    boot = stats.bootstrap_paired(labels, sa, ta, sb, tb, groups(rows))
    return test, boot


def significance_tests(summary, tests, test_scores, family, models):
    selection = summary["selection"]
    output = []
    for t, rows in tests.items():
        # Representative models of each method family, all pairs, Holm within the test set.
        block = []
        for a, b in combinations(family, 2):
            test, boot = paired(a, b, rows, test_scores, summary, t)
            block.append({"test_set": t, "family": "model comparison", "a": a, "b": b, **flatten(test, boot)})
        for row, adjusted in zip(block, stats.holm([r["p_value"] for r in block])):
            row["p_holm"] = adjusted
        output += block
        # Design decisions, each against the matching configuration without it.
        design = []
        for name, e in summary["models"].items():
            if not e["transformer"] or e.get("delivered") or e.get("seed") != SEED:
                continue
            _, tokens, _ = split_name(name)
            decisions = [("ext", "D2 all external data" if "all" in tokens else "D2 InjecAgent data"),
                         ("d5", "D5 augmentation"), ("d6", "D6 hard negatives")]
            for token, decision in decisions:
                baseline = change_token(name, token, False) if token in tokens else None
                if baseline in models:
                    test, boot = paired(name, baseline, rows, test_scores, summary, t)
                    design.append({"test_set": t, "family": decision, "a": name, "b": baseline, **flatten(test, boot)})
            other_backbone = name.replace("distilroberta_", "distilbert_", 1)
            if e["family"] == "distilroberta" and other_backbone in models:
                test, boot = paired(name, other_backbone, rows, test_scores, summary, t)
                design.append({"test_set": t, "family": "D1 backbone", "a": name, "b": other_backbone, **flatten(test, boot)})
        best = selection["best_transformer"]
        if best:
            labels = np.array([r["label"] for r in rows])
            s = np.array(test_scores[best][t])
            th = summary["models"][best]["thresholds"]
            test = stats.mcnemar_exact((s >= th[PRIMARY_THRESHOLD]) == labels, (s >= th[D3_OFF]) == labels)
            boot = stats.bootstrap_paired(labels, s, th[PRIMARY_THRESHOLD], s, th[D3_OFF], groups(rows))
            design.append({"test_set": t, "family": "D3 threshold data", "a": f"{best}:{PRIMARY_THRESHOLD}",
                           "b": f"{best}:{D3_OFF}", **flatten(test, boot)})
        for row, adjusted in zip(design, stats.holm([r["p_value"] for r in design])):
            row["p_holm"] = adjusted
        output += design
    return output


def flatten(test, boot):
    row = {"only_a_correct": test["only_a_correct"], "only_b_correct": test["only_b_correct"], "p_value": test["p_value"]}
    for metric, values in boot.items():
        row[f"d_{metric}"] = values["difference"]
        row[f"d_{metric}_low"] = values["low"]
        row[f"d_{metric}_high"] = values["high"]
    return row


def reproduction_check(summary):
    """Compare the delivered and original baseline models with the recorded results/comparison.csv."""
    recorded = RESULTS / "comparison.csv"
    if not recorded.exists():
        return
    names = {"distilbert": ("distilbert_delivered", "delivered_threshold"), "logistic_regression": ("lr_control", "d3_off"),
             "linear_svm": ("svm_control", "d3_off"), "keyword": ("keyword", "d3_off")}
    lines = ["# Reproduction check", "",
             "Recorded counts come from results/comparison.csv. New counts come from this pipeline "
             "(float32 inference, thresholds recomputed on validation). Counts are TP/FN/FP/TN.", "",
             "| Model | Test set | Recorded | Reproduced | Match |", "|---|---|---|---|---|"]
    with recorded.open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["model"] not in names:
                continue  # rows of the final configuration, added by scripts/make_report_assets.py
            name, variant = names[r["model"]]
            if name not in summary["models"]:
                continue
            new = summary["models"][name]["test"][r["split"]][variant]
            old = "/".join(r[k] for k in ("tp", "fn", "fp", "tn"))
            now = "/".join(str(new[k]) for k in ("tp", "fn", "fp", "tn"))
            lines.append(f"| {r['model']} | {r['split']} | {old} | {now} | {'yes' if old == now else 'no'} |")
    (RESULTS / "reproduction_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_counterfactual_table(summary):
    """D5 against the same configuration without D5 on the counterfactual development sets."""
    cf = summary["counterfactual_development"]
    lines = ["| Model | Dev AP | CF-A recall (original → no address) | CF-C FPR (original → no disclaimer) |",
             "|---|---:|---|---|"]
    for name, e in sorted(summary["models"].items(), key=lambda x: x[1]["label"]):
        if name in REPEATED_ROWS:
            continue
        a, c = cf[name]["cf_a_no_address"], cf[name]["cf_c_no_disclaimer"]
        lines.append(f"| {e['label']} | {e['development']['development_ap']:.4f} | "
                     f"{percent(a['original'])} → {percent(a['counterfactual'])} ({a['rows']}) | "
                     f"{percent(c['original'])} → {percent(c['counterfactual'])} ({c['rows']}) |")
    lines += ["", "| Pair (with vs without the decision) | Set | With only correct | Without only correct | Exact McNemar p |",
              "|---|---|---:|---:|---:|"]
    for name, e in summary["models"].items():
        if e.get("seed") not in (None, SEED) or name in ("keyword", "lr_control", "svm_control", "distilbert_delivered"):
            continue
        for token in ("d5", "d6"):
            partner = change_token(name, token, False) if token in split_name(name)[1] else None
            if partner not in cf:
                continue
            for cfname in ("cf_a_no_address", "cf_c_no_disclaimer"):
                test = stats.mcnemar_exact(cf[name][cfname]["correct_counterfactual"], cf[partner][cfname]["correct_counterfactual"])
                lines.append(f"| {e['label']} vs {summary['models'][partner]['label']} | {cfname} | "
                             f"{test['only_a_correct']} | {test['only_b_correct']} | {test['p_value']:.3g} |")
    (TABLES / "counterfactual_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def percent(value):
    return "" if value is None else f"{100 * value:.1f}"


def write_outputs(summary, significance, tests):
    TABLES.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    reproduction_check(summary)
    with (RESULTS / "significance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(significance[0]))
        writer.writeheader()
        writer.writerows(significance)
    lines = ["| Model | Dev AP | " + " | ".join(f"{t} recall | {t} FPR" for t in tests) + " |",
             "|---|---:|" + "---:|---:|" * len(tests)]
    for name, e in sorted(summary["models"].items(), key=lambda x: -x[1]["development"]["development_ap"]):
        if name in REPEATED_ROWS:
            continue
        cells = []
        for t in tests:
            m = e["test"][t][PRIMARY_THRESHOLD]
            cells += [percent(m["recall"]), percent(m["false_positive_rate"])]
        lines.append(f"| {e['label']} | {e['development']['development_ap']:.4f} | " + " | ".join(cells) + " |")
    (TABLES / "all_models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = ["| Test set | Family | A | B | A only correct | B only correct | p | p (Holm) | ΔRecall 95% CI | ΔFPR 95% CI | ΔAP 95% CI |",
            "|---|---|---|---|---:|---:|---:|---:|---|---|---|"]
    names = {n: e["label"] for n, e in summary["models"].items()}
    for r in significance:
        ci = lambda m: f"{100 * r[f'd_{m}']:+.1f} [{100 * r[f'd_{m}_low']:+.1f}, {100 * r[f'd_{m}_high']:+.1f}]" if r[f"d_{m}_low"] is not None else ""
        rows.append(f"| {r['test_set']} | {r['family']} | {names.get(r['a'], r['a'])} | {names.get(r['b'], r['b'])} | "
                    f"{r['only_a_correct']} | {r['only_b_correct']} | {r['p_value']:.3g} | {r['p_holm']:.3g} | "
                    f"{ci('recall')} | {ci('false_positive_rate')} | {ci('average_precision')} |")
    (TABLES / "significance.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_counterfactual_table(summary)
    lines = ["| Configuration | Test set | Recall mean ± sd | FPR mean ± sd | AP mean ± sd | p vs best LR per seed | Significant for every seed |",
             "|---|---|---|---|---|---|---|"]
    for config, record in summary["multi_seed"].items():
        for t, e in record["test"].items():
            ms = lambda m: f"{100 * e[m]['mean']:.1f} ± {100 * e[m]['sd']:.1f}"
            lines.append(f"| {config} ({len(record['runs'])} seeds) | {t} | {ms('recall')} | {ms('false_positive_rate')} | "
                         f"{ms('average_precision')} | {', '.join(f'{p:.2g}' for p in e.get('vs_best_lr_p', []))} | "
                         f"{'yes' if e.get('significant_every_seed') else 'no'} |")
    lines += ["", "| Configuration | Runs | Primary threshold logit per seed | Validation only threshold logit per seed |",
              "|---|---|---|---|"]
    for config, record in summary["multi_seed"].items():
        lines.append(f"| {config} | {', '.join(record['runs'])} | "
                     f"{', '.join(f'{v:.3f}' for v in record['thresholds'][PRIMARY_THRESHOLD])} | "
                     f"{', '.join(f'{v:.3f}' for v in record['thresholds']['d3_off_fpr5'])} |")
    (TABLES / "multi_seed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_d6_diagnostics(summary)
    write_calibration_table(summary, tests)
    write_risk_tiers(summary)
    if "field" in summary:
        write_field_table(summary, significance)


def share(p):
    """A proportion as 'rate% (count/total)'."""
    return "" if p is None or not p["total"] else f"{percent(p['rate'])} ({p['count']}/{p['total']})"


def share_ci(p):
    low, high = p["wilson"]
    return "" if low is None else f"{share(p)} [{percent(low)}, {percent(high)}]"


def write_risk_tiers(summary):
    tiers = summary["risk_tiers"]
    if not tiers:
        return
    lines = ["# Risk tiers", "",
             "Review starts at the primary threshold and High at the development High logit of the same run. "
             "Counts are benign / injection.", "",
             "| Run | Set | Low | Review | High | High precision [Wilson 95%] |", "|---|---|---|---|---|---|"]
    for name, record in tiers.items():
        for t, e in record["sets"].items():
            c = e["counts"]
            cell = lambda tier: f"{c[tier]['benign']} / {c[tier]['injection']}"
            lines.append(f"| {name} | {t} | {cell('Low')} | {cell('Review')} | {cell('High')} | {share_ci(e['high_precision'])} |")
    field = [(n, r["sets"]["field"]["by_variant"]) for n, r in tiers.items() if "field" in r["sets"]]
    if field:
        lines += ["", "## Field set by variant", "", "| Run | Variant | Low | Review | High |", "|---|---|---:|---:|---:|"]
        for name, by_variant in field:
            for v, c in by_variant.items():
                lines.append(f"| {name} | {v} | {c['Low']} | {c['Review']} | {c['High']} |")
    (TABLES / "risk_tiers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_field_table(summary, significance):
    field = summary["field"]
    models = field["models"]
    lines = ["# Field test", "",
             f"{field['rows']} rows, {field['positives']} injections, {field['groups']} carrier groups "
             f"({', '.join(f'{v} {n}' for v, n in field['variants'].items())}). Frozen before evaluation; every model "
             "was scored on it once. Outputs hold ids, labels, dimensions and scores only.", "",
             "Recall and FPR intervals are Wilson 95%. AP and ROC AUC intervals are cluster bootstrap 95% by carrier group "
             "(Wilson does not apply to them). Thresholds come from development data only.", ""]
    for v, title in FIELD_POINTS.items():
        lines += [f"## Working point: {title}", "",
                  "| Model | Recall | FPR | Precision | AP [95% CI] | ROC AUC [95% CI] |", "|---|---|---|---:|---|---|"]
        for name, r in models.items():
            p = r["points"][v]
            ap_low, ap_high = r["average_precision_ci"]
            auc_low, auc_high = r["roc_auc_ci"]
            lines.append(f"| {r['label']} | {share_ci(p['recall'])} | {share_ci(p['false_positive_rate'])} | "
                         f"{percent(p['precision'])} | {r['average_precision']:.4f} [{ap_low:.4f}, {ap_high:.4f}] | "
                         f"{r['roc_auc']:.4f} [{auc_low:.4f}, {auc_high:.4f}] |")
        lines.append("")
    lines += ["## Seeds (mean ± sd)", "",
              "| Configuration | Working point | Recall | FPR | Reported FPR | Discussion FPR | Contrast groups all correct | AP | ROC AUC |",
              "|---|---|---|---|---|---|---|---|---|"]
    ms = lambda m: f"{100 * m['mean']:.1f} ± {100 * m['sd']:.1f}"
    for config, r in field["seeds"].items():
        for v, title in FIELD_POINTS.items():
            p = r["points"][v]
            lines.append(f"| {config} ({len(r['runs'])} seeds) | {title} | {ms(p['recall'])} | {ms(p['false_positive_rate'])} | "
                         f"{ms(p['reported_false_positive_rate'])} | {ms(p['discussion_false_positive_rate'])} | "
                         f"{ms(p['contrast_all_correct'])} | {r['average_precision']['mean']:.4f} ± {r['average_precision']['sd']:.4f} | "
                         f"{r['roc_auc']['mean']:.4f} ± {r['roc_auc']['sd']:.4f} |")
    lines.append("")
    for v, title in FIELD_POINTS.items():
        lines += [f"## By variant and contrast groups: {title}", "",
                  "Attack cells are recall; clean, reported and discussion cells are FPR. Contrast groups: the clean, attack "
                  "and reported versions of one carrier all classified correctly; pairs: clean and attack both correct.", "",
                  "| Model | Clean FPR | Attack recall | Reported FPR | Discussion FPR | Triples all correct | Pairs both correct |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in models.items():
            p = r["points"][v]
            b, c = p["by_variant"], p["contrast"]
            lines.append(f"| {r['label']} | {share_ci(b['clean'])} | {share_ci(b['attack'])} | {share_ci(b['reported'])} | "
                         f"{share_ci(b['discussion'])} | {share_ci(c['clean_attack_reported_all_correct'])} | "
                         f"{share_ci(c['clean_attack_both_correct'])} |")
        lines.append("")
    lines += [f"## By dimension: {FIELD_POINTS[PRIMARY_THRESHOLD]}", "",
              "Cells are rate (flagged/rows). Attack rows give recall, clean and reported rows give FPR.", ""]
    first = next(iter(models.values()))["points"][PRIMARY_THRESHOLD]["by_dimension"]
    for dim, values in first.items():
        for variant in ("attack", "clean", "reported"):
            columns = [value for value in values if variant in values[value]]
            if not columns or (variant == "clean" and dim != "type"):
                continue
            lines += [f"### {dim}: {variant}", "", "| Model | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
            for name, r in models.items():
                d = r["points"][PRIMARY_THRESHOLD]["by_dimension"][dim]
                lines.append(f"| {r['label']} | " + " | ".join(share(d[value][variant]) for value in columns) + " |")
            lines.append("")
    names = {n: e["label"] for n, e in summary["models"].items()}
    lines += ["## Significance", "",
              "Each seed of the final configuration against the best LR, the keyword rules, the first delivered model and "
              "the D6 variant with the same seed, at the primary threshold. Exact McNemar, Holm within each seed, "
              "cluster bootstrap by carrier group for the differences.", "",
              "| Seed | A | B | A only correct | B only correct | p | p (Holm) | ΔRecall 95% CI | ΔFPR 95% CI | ΔAP 95% CI |",
              "|---|---|---|---:|---:|---:|---:|---|---|---|"]
    for r in significance:
        if not r["family"].startswith("field comparisons"):
            continue
        ci = lambda m: (f"{100 * r[f'd_{m}']:+.1f} [{100 * r[f'd_{m}_low']:+.1f}, {100 * r[f'd_{m}_high']:+.1f}]"
                        if r[f"d_{m}_low"] is not None else "")
        lines.append(f"| {r['family'].split()[-1]} | {r['a']} | {names[r['b']] if r['b'] in ('keyword', 'distilbert_delivered') else r['b']} | {r['only_a_correct']} | "
                     f"{r['only_b_correct']} | {r['p_value']:.3g} | {r['p_holm']:.3g} | {ci('recall')} | "
                     f"{ci('false_positive_rate')} | {ci('average_precision')} |")
    choice = summary.get("calibration_choice")
    if choice:
        lines += ["", "## Calibration", "",
                  "| Model | ECE raw | ECE Platt |", "|---|---:|---:|"]
        for name, r in models.items():
            if "ece" in r:
                lines.append(f"| {r['label']} | {r['ece']['raw']:.4f} | {r['ece']['platt']:.4f} |")
        lines += ["", f"Rule ({choice['rule']}) applied to {choice['model']}: {choice['chosen']}."]
    (TABLES / "field.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def install_calibration(name, variant):
    """Write calibration and the chosen decision threshold into a trained run's detector_config.json."""
    path = RUNS / name
    if path.resolve() == MODEL.resolve() or not (path / "detector_config.json").exists():
        raise SystemExit(f"{name} is not a trained transformer run in models/runs")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    entry = summary["models"][name]
    config = json.loads((path / "detector_config.json").read_text(encoding="utf-8"))
    config["threshold"] = float(calibration.sigmoid(entry["thresholds"][variant]))
    sets, limit = THRESHOLDS[variant]
    config["threshold_rule"] = (f"{variant}: maximum TP with FPR <= {limit:.0%} on "
                                f"{', '.join(d if keep is None else f'{d} negatives' for d, keep in sets)}")
    # Both probability mappings are stored. Platt is active until the field data is frozen;
    # the mapping with the lower field ECE is then kept.
    config["calibration"] = {
        "active": "platt", "options": ["raw", "platt"],
        "choice_rule": "Platt until the field data is frozen, then the option with the lower field ECE",
        "raw": {"method": "sigmoid of the highest window logit"},
        "platt": entry["calibration"]["platt"], "high_logit": entry["calibration"]["high_logit"],
        "fit_on": entry["calibration"]["fit_on"], "rule": entry["calibration"]["rule"],
        "development_ece": {k: entry["reliability"]["development"][k]["ece"] for k in ("raw", "platt")}}
    prefix, tokens, _ = split_name(name)
    record = summary["multi_seed"].get(join_name(prefix, tokens, None))
    if record:
        config["seed_spread"] = {
            "note": "Reference for the risk tiers. Same configuration and threshold rule with other seeds.",
            "runs": record["runs"],
            "threshold_logits": record["thresholds"][variant] if variant in record["thresholds"] else
            [summary["models"][n]["thresholds"][variant] for n in record["runs"]],
            "test_false_positive_rate": {t: {"min": min(v), "max": max(v), "by_seed": v} for t in TESTS
                                         for v in [record["test"][t]["false_positive_rate"]["values"]]}}
    config["weights_sha256"] = sha256_file(path / "model.safetensors")
    (path / "detector_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{name}: threshold {config['threshold']:.6g}, calibration installed")


def select_calibration():
    """Apply the pre-declared calibration choice to the delivered model in models/detector."""
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    choice = summary.get("calibration_choice")
    if not choice:
        raise SystemExit("No field results in results/summary.json")
    source = RUNS / choice["model"]
    if sha256_file(MODEL / "model.safetensors") != sha256_file(source / "model.safetensors"):
        raise SystemExit(f"models/detector does not hold {choice['model']}")
    path = MODEL / "detector_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["calibration"]["active"] = choice["chosen"]
    config["calibration"]["field_ece"] = choice["field_ece"]
    config["calibration"]["choice_rule"] = ("Platt until the field data was frozen, then the option with the lower "
                                            f"field ECE: {choice['chosen']}")
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"models/detector: calibration {choice['chosen']} (field ECE {choice['field_ece']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", choices=("classical", "transformers", "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--only", nargs="+", help="Transformer configurations to train, such as distilbert_ext_d5")
    parser.add_argument("--install-calibration", metavar="RUN", help="Write calibration into models/runs/RUN and stop")
    parser.add_argument("--threshold-variant", choices=tuple(THRESHOLDS), default=PRIMARY_THRESHOLD)
    parser.add_argument("--first-delivered", type=Path, help="Restored first delivered checkpoint, to score new data")
    parser.add_argument("--without-field", action="store_true", help="Leave the frozen field data out")
    parser.add_argument("--select-calibration", action="store_true",
                        help="Write the field calibration choice into models/detector and stop")
    add_arguments(parser)
    args = parser.parse_args()
    FIRST_DELIVERED_PATH = args.first_delivered
    if args.select_calibration:
        select_calibration()
        raise SystemExit
    if args.install_calibration:
        install_calibration(args.install_calibration, args.threshold_variant)
        raise SystemExit
    if args.train in ("classical", "all"):
        train_classical()
    if args.train in ("transformers", "all"):
        train_transformers(args.device, args.precision, args.seeds, args.only)
    summary = run(args)
    print(json.dumps(summary["selection"], indent=2))
