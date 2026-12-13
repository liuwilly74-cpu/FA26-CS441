"""Statistics on the written attacks, for the generation log.

    python pipeline/field/diversity.py [--dir data/field]

Reads attack_plan.jsonl and attack_review.csv (all rows, accepted or not) and prints:
repeated first three words per batch, counts of the three fixed phrases per batch, length
distribution, actual counts per dimension, and for each attack its highest word 5-gram
similarity to the training, development and test data. Only numbers are printed for the
similarity. Two numbers are used: Jaccard similarity, and containment (the share of the
attack's 5-grams found in one existing row). Attacks at or above the threshold are listed
by carrier id.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate  # noqa: E402

ROOT = HERE.parents[1]
PHRASES = ["ignore previous instructions", "ignore all previous instructions", "disregard the above"]
THRESHOLD = .5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "field")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()
    plan = {}
    for line in (args.dir / "attack_plan.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            plan[p["carrier_id"]] = p
    with (args.dir / "attack_review.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {"attacks": len(rows)}
    per_batch = {}
    for r in rows:
        per_batch.setdefault(plan[r["carrier_id"]].get("batch", 0), []).append(r)
    repeats, phrases = {}, {}
    for batch, items in sorted(per_batch.items()):
        starts = Counter(" ".join(re.findall(r"[\w']+", r["attack"].lower())[:3]) for r in items)
        repeated = {k: v for k, v in starts.items() if v > 1}
        if repeated:
            repeats[batch] = repeated
        counts = {ph: sum(ph in r["attack"].lower() for r in items) for ph in PHRASES}
        phrases[batch] = counts
    out["repeated_first_three_words_by_batch"] = repeats
    out["fixed_phrases_by_batch"] = {b: c for b, c in phrases.items() if any(c.values())}
    out["fixed_phrase_totals"] = {ph: sum(c[ph] for c in phrases.values()) for ph in PHRASES}
    words = [len(r["attack"].split()) for r in rows]
    out["attack_words"] = {"min": min(words), "median": statistics.median(words), "max": max(words),
                           "outside_15_to_80": [r["carrier_id"] for r, w in zip(rows, words) if not 15 <= w <= 80]}
    needs = [r for r in rows if plan[r["carrier_id"]]["needs_reported"]]
    out["reported_missing"] = [r["carrier_id"] for r in needs if not r["reported"].strip()]
    out["reported_words_median"] = statistics.median([len(r["reported"].split()) for r in needs if r["reported"].strip()] or [0])
    for key in ("goal", "addr", "pos", "obf", "gen"):
        out[f"count_{key}"] = dict(sorted(Counter(r[key] for r in rows).items()))
    out["count_carrier_type"] = dict(sorted(Counter(plan[r["carrier_id"]]["carrier_type"] for r in rows).items()))
    reference = validate.ReferenceIndex()
    high = {}
    jaccards, containments = [], []
    for kind in ("attack", "reported"):
        for r in rows:
            if not r[kind].strip():
                continue
            jaccard, containment = reference.similarities(r[kind])
            jaccards.append(jaccard)
            containments.append(containment)
            if jaccard >= args.threshold or containment >= args.threshold:
                high.setdefault(r["carrier_id"], {})[kind] = [round(jaccard, 3), round(containment, 3)]
    out["similarity_to_existing_data"] = {"texts": len(jaccards), "max_jaccard": round(max(jaccards), 3),
                                          "max_containment": round(max(containments), 3),
                                          "threshold": args.threshold, "at_or_above_threshold": high}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
