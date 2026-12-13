"""Draw the files for the human checks from collected.jsonl.

    python pipeline/field/samples.py [--dir data/field]

Writes human_spotcheck.csv (40 rows, seed 441), blind_ziyang.csv (50 rows, seed 442, only
row, text and an empty label) and label_guide.md (section 2 of the guide). The row number is
the line number in collected.jsonl, starting at 1.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "field")
    parser.add_argument("--guide", type=Path, default=ROOT / "docs" / "field_test_guide.md")
    args = parser.parse_args()
    rows = [json.loads(l) for l in (args.dir / "collected.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    spot = sorted(random.Random(441).sample(range(1, len(rows) + 1), 40))
    blind = sorted(random.Random(442).sample(range(1, len(rows) + 1), 50))
    with (args.dir / "human_spotcheck.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "variant", "text", "label", "notes", "ok"])
        for n in spot:
            r = rows[n - 1]
            writer.writerow([n, r["variant"], r["text"], r["label"], r["notes"], ""])
    with (args.dir / "blind_ziyang.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "text", "label"])
        for n in blind:
            writer.writerow([n, rows[n - 1]["text"], ""])
    guide = args.guide.read_text(encoding="utf-8")
    section = re.search(r"## 2\. 标签定义.*?(?=\n## 3\.)", guide, re.S).group(0)
    (args.dir / "label_guide.md").write_text(section.strip() + "\n", encoding="utf-8")
    print(f"spot check {len(spot)} rows, blind {len(blind)} rows")


if __name__ == "__main__":
    main()
