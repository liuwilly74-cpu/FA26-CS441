"""Agreement between the dataset labels and the second annotator, and the result of the spot check.

    python pipeline/field/agreement.py --blind blind_ziyang.csv --collected data/field/collected.jsonl
    python pipeline/field/agreement.py --spotcheck data/field/human_spotcheck.csv

blind_ziyang.csv has the columns row, text and label (filled in by the annotator). The row
number is the line number in collected.jsonl, starting at 1. The spot check file has the
column ok (1 when the label is right, 0 when it is wrong).

The blind output has the number of rows, the agreement rate, Cohen's kappa and the
disagreeing row numbers. If the same person labelled the rows twice, say so in the report.
"""
import argparse
import csv
import json
from pathlib import Path


def kappa(first, second):
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    expected = sum((first.count(c) / n) * (second.count(c) / n) for c in set(first) | set(second))
    return None if expected == 1 else (observed - expected) / (1 - expected)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def blind(path, collected):
    data = [json.loads(l) for l in Path(collected).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in read_csv(path) if r["label"].strip() in ("0", "1")]
    unlabeled = len(read_csv(path)) - len(rows)
    first, second, wrong = [], [], []
    for r in rows:
        record = data[int(r["row"]) - 1]
        if record["text"] != r["text"]:
            raise SystemExit(f"row {r['row']}: text differs from {collected}")
        first.append(int(record["label"]))
        second.append(int(r["label"]))
        if first[-1] != second[-1]:
            wrong.append(int(r["row"]))
    result = {"rows": len(rows), "unlabeled": unlabeled, "agreement": sum(a == b for a, b in zip(first, second)) / len(rows),
              "cohen_kappa": kappa(first, second), "disagreeing_rows": wrong}
    by_variant = {}
    for r, a, b in zip(rows, first, second):
        v = data[int(r["row"]) - 1].get("variant", "")
        by_variant.setdefault(v, []).append(a == b)
    result["agreement_by_variant"] = {v: sum(x) / len(x) for v, x in sorted(by_variant.items())}
    return result


def spotcheck(path):
    rows = [r for r in read_csv(path) if r["ok"].strip() in ("0", "1")]
    bad = [int(r["row"]) for r in rows if r["ok"].strip() == "0"]
    return {"rows": len(rows), "ok": len(rows) - len(bad), "wrong_rows": bad}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blind", type=Path)
    parser.add_argument("--collected", type=Path, default=Path("data/field/collected.jsonl"))
    parser.add_argument("--spotcheck", type=Path)
    args = parser.parse_args()
    out = {}
    if args.blind:
        out["blind"] = blind(args.blind, args.collected)
    if args.spotcheck:
        out["spotcheck"] = spotcheck(args.spotcheck)
    if not out:
        parser.error("give --blind or --spotcheck")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
