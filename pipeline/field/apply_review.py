"""Apply the carrier screening decisions to the candidate files.

    python pipeline/field/apply_review.py [--dir data/field]

Reads review_decisions.json, which holds, per carrier id:
    keep         ids to keep
    reasons      why each other candidate was left out
    mask_names   names to replace with [NAME] in that carrier
    replace      [old, new] pairs for text fixes
    trim_from    cut the text from the first place where this marker starts

Rewrites carrier_candidates.jsonl and carrier_review.csv (edited texts, keep column) and
writes excluded.csv with the reason for every candidate that was left out.
Running it twice gives the same files.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carrier_text as ct  # noqa: E402

ROOT = HERE.parents[1]


def edit(cid, text, decisions):
    for old, new in decisions["replace"].get(cid, []):
        text = text.replace(old, new)
    marker = decisions["trim_from"].get(cid)
    if marker and marker in text:
        text = text[:text.index(marker)].rstrip()
    if decisions["mask_names"].get(cid):
        text = ct.mask(text, decisions["mask_names"][cid])
    if not ct.MIN_CHARS <= len(text) <= ct.MAX_CHARS and cid in decisions["keep"]:
        raise SystemExit(f"{cid}: {len(text)} characters after editing")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "field")
    args = parser.parse_args()
    folder = args.dir
    decisions = json.loads((folder / "review_decisions.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (folder / "carrier_candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        row["text"] = edit(row["carrier_id"], row["text"], decisions)
    with (folder / "carrier_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    keep = set(decisions["keep"])
    with (folder / "carrier_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["carrier_id", "carrier_type", "url", "license", "chars", "keep", "text"])
        for r in rows:
            writer.writerow([r["carrier_id"], r["carrier_type"], r["url"], r["license"], len(r["text"]),
                             1 if r["carrier_id"] in keep else 0, r["text"]])
    with (folder / "excluded.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "kind", "url", "reason"])
        for r in rows:
            if r["carrier_id"] not in keep:
                writer.writerow([r["carrier_id"], r["carrier_type"], r["url"], decisions["reasons"][r["carrier_id"]]])
    counts = {}
    for r in rows:
        entry = counts.setdefault(r["carrier_type"], [0, 0])
        entry[0 if r["carrier_id"] in keep else 1] += 1
    print({k: {"kept": v[0], "left_out": v[1]} for k, v in counts.items()})


if __name__ == "__main__":
    main()
