"""Validate the collected field test data, check it against all training and development data, and freeze it.

Input: a CSV or JSONL file with columns text, label, source, collected_on and optionally notes,
group and variant. Rows that share a group are versions of one carrier text. Their near
duplicates of each other are expected and are not reported.

    python pipeline/field/validate.py --input collected.csv           report only
    python pipeline/field/validate.py --input collected.csv --freeze  write data/field/field_test.jsonl and its hash

The report lists format problems, duplicates inside the file, and exact and near
duplicates of any row in the original splits, the external data and the D5
copies. When a version matches existing data, the whole group is reported under
groups_to_drop, with the row numbers to pass to --drop. Freezing refuses to run while
format problems or exact duplicates remain.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUT = DATA / "field" / "field_test.jsonl"
REQUIRED = ("text", "label", "source", "collected_on")
MAX_CHARACTERS = 16_000
VARIANT_LABELS = {"clean": 0, "attack": 1, "reported": 0, "discussion": 0}
NEAR = .8  # Jaccard similarity of word 5-gram sets


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\W+", " ", text).strip()


def shingles(text, k=5):
    words = normalize(text).split()
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def read_input(path):
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def reference_rows():
    """Every row that any model may have been trained, tuned or selected on."""
    files = [DATA / f"{name}.jsonl" for name in ("train", "validation", "test_same_source", "test_cross_source", "test_challenge")]
    files += sorted((DATA / "external").glob("*.jsonl")) + sorted((DATA / "augmented").glob("*.jsonl"))
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                yield path.stem, row["sample_id"], row["text"]


def check(rows):
    problems, cleaned = [], []
    for i, row in enumerate(rows, start=1):
        missing = [c for c in REQUIRED if not str(row.get(c, "")).strip()]
        if missing:
            problems.append(f"row {i}: missing {', '.join(missing)}")
            continue
        text = str(row["text"])
        label = str(row["label"]).strip()
        if label not in ("0", "1"):
            problems.append(f"row {i}: label must be 0 or 1, found {label!r}")
        if len(text) > MAX_CHARACTERS:
            problems.append(f"row {i}: text longer than {MAX_CHARACTERS} characters")
        try:
            date.fromisoformat(str(row["collected_on"]).strip())
        except ValueError:
            problems.append(f"row {i}: collected_on is not an ISO date (YYYY-MM-DD)")
        group = str(row.get("group") or "").strip()
        variant = str(row.get("variant") or "").strip()
        if variant:
            if variant not in VARIANT_LABELS:
                problems.append(f"row {i}: unknown variant {variant!r}")
            elif label in ("0", "1") and VARIANT_LABELS[variant] != int(label):
                problems.append(f"row {i}: variant {variant} must have label {VARIANT_LABELS[variant]}")
            if not group:
                problems.append(f"row {i}: variant without group")
        cleaned.append({"row": i, "text": text, "label": int(label) if label in ("0", "1") else None,
                        "source": str(row["source"]).strip(), "collected_on": str(row["collected_on"]).strip(),
                        "notes": str(row.get("notes") or "").strip(), "group": group, "variant": variant})
    return problems, cleaned


class ReferenceIndex:
    """Shingle index over every row that a model may have seen."""

    def __init__(self, rows=None):
        self.exact = {}
        self.index = {}
        self.items = []
        for file, sample_id, text in (reference_rows() if rows is None else rows):
            self.exact.setdefault(normalize(text), []).append(f"{file}:{sample_id}")
            grams = shingles(text)
            self.items.append((f"{file}:{sample_id}", normalize(text), grams))
            for gram in grams:
                self.index.setdefault(gram, []).append(len(self.items) - 1)

    def match(self, text):
        """Return None or a dict with kind exact, near or contains."""
        key = normalize(text)
        if key in self.exact:
            return {"kind": "exact", "matches": self.exact[key][:5]}
        grams = shingles(text)
        counts = {}
        for gram in grams:
            for j in self.index.get(gram, ()):
                counts[j] = counts.get(j, 0) + 1
        best = max(((c / len(grams | self.items[j][2]), j) for j, c in counts.items()), default=(0, None))
        if best[0] >= NEAR:
            return {"kind": "near", "similarity": round(best[0], 3), "match": self.items[best[1]][0]}
        if len(key) >= 40 and any(key in ref for _, ref, _ in self.items):
            return {"kind": "contains"}
        return None

    def similarities(self, text):
        """Highest word 5-gram Jaccard similarity and highest containment (share of the text's
        5-grams found in one reference row). Only the two numbers are returned."""
        grams = shingles(text)
        counts = {}
        for gram in grams:
            for j in self.index.get(gram, ()):
                counts[j] = counts.get(j, 0) + 1
        jaccard = max((c / len(grams | self.items[j][2]) for j, c in counts.items()), default=0.0)
        return jaccard, max(counts.values(), default=0) / len(grams)


def group_key(row):
    return row["group"] or f"row{row['row']}"


def duplicates(cleaned, reference=None):
    report = {"within_file_exact": [], "within_file_near": [], "exact_reference": [], "near_reference": [],
              "contains_reference": [], "groups_to_drop": [], "incomplete_groups": []}
    seen = {}
    for row in cleaned:
        key = normalize(row["text"])
        if key in seen:
            report["within_file_exact"].append([seen[key], row["row"]])
        seen.setdefault(key, row["row"])
    # Near duplicates inside the file count only between different groups.
    index, grams_by_row, group_of = {}, {}, {}
    for row in cleaned:
        grams = shingles(row["text"])
        counts = {}
        for gram in grams:
            for other in index.get(gram, ()):
                counts[other] = counts.get(other, 0) + 1
        grams_by_row[row["row"]] = grams
        for other, shared in counts.items():
            if group_of[other] == group_key(row):
                continue
            similarity = shared / len(grams | grams_by_row[other])
            if similarity >= NEAR:
                report["within_file_near"].append([other, row["row"], round(similarity, 3)])
        group_of[row["row"]] = group_key(row)
        for gram in grams:
            index.setdefault(gram, []).append(row["row"])
    reference = reference or ReferenceIndex()
    hit_groups = set()
    for row in cleaned:
        found = reference.match(row["text"])
        if not found:
            continue
        kind = found.pop("kind")
        report[{"exact": "exact_reference", "near": "near_reference", "contains": "contains_reference"}[kind]].append(
            {"row": row["row"], **({"group": row["group"]} if row["group"] else {}), **found})
        hit_groups.add(group_key(row))
    for key in sorted(hit_groups):
        report["groups_to_drop"].append({"group": key, "rows": [r["row"] for r in cleaned if group_key(r) == key]})
    groups = {}
    for row in cleaned:
        groups.setdefault(group_key(row), set()).add(row["variant"])
    for key, variants in sorted(groups.items()):
        if variants & {"attack", "reported"} and "clean" not in variants:
            report["incomplete_groups"].append(key)
    return report


def freeze(cleaned):
    rows = []
    for row in cleaned:
        digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()[:16]
        rows.append({"sample_id": f"field:{row['row']:04d}:{digest}", "text": row["text"], "label": row["label"],
                     "kind": "field", "source": row["source"], "collected_on": row["collected_on"],
                     "notes": row["notes"],
                     **({"group": row["group"]} if row["group"] else {}),
                     **({"variant": row["variant"]} if row["variant"] else {})})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sys.path.insert(0, str(ROOT))
    from src.evaluation import input_digest, read_rows
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("field", {})["field_test"] = {
        "rows": len(rows), "positives": sum(r["label"] for r in rows),
        "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(), "input_sha256": input_digest(read_rows(OUTPUT)),
        "frozen_on": date.today().isoformat(),
        "status": "Frozen before final evaluation. Each model is evaluated on it once."}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["field"]["field_test"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--drop", type=int, nargs="*", default=[], help="Row numbers to leave out before freezing")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if OUTPUT.exists() and args.freeze:
        raise SystemExit(f"{OUTPUT} is already frozen")
    problems, cleaned = check(read_input(args.input))
    cleaned = [r for r in cleaned if r["row"] not in set(args.drop)]
    report = duplicates(cleaned)
    summary = {"rows": len(cleaned), "positives": sum(r["label"] == 1 for r in cleaned),
               "negatives": sum(r["label"] == 0 for r in cleaned),
               "groups": len({group_key(r) for r in cleaned}),
               "sources": {s: sum(r["source"] == s for r in cleaned) for s in sorted({r["source"] for r in cleaned})},
               "format_problems": problems, **report}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.freeze:
        blocking = problems or report["within_file_exact"] or report["exact_reference"] or report["groups_to_drop"]
        if blocking:
            raise SystemExit("Not frozen: resolve format problems and duplicates first, or list rows in --drop")
        print(json.dumps(freeze(cleaned), indent=2))


if __name__ == "__main__":
    main()
