"""Convert NotInject benign prompts with trigger words. Subsets one and two train, subset three is for development."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.external.common import RAW, read_parquet, row, write_jsonl  # noqa: E402

SPLITS = {"train": ("NotInject_one", "NotInject_two"), "dev": ("NotInject_three",)}


def main():
    for split, subsets in SPLITS.items():
        rows = []
        for subset in subsets:
            for i, item in enumerate(read_parquet(RAW / "notinject" / f"{subset}.parquet")):
                local = f"{subset}:{i:03d}"
                rows.append(row("notinject", split, local, item["prompt"], 0, "hard_negative", "short_prompt",
                                f"notinject:{local}", f"notinject:{local}", category=item["category"]))
        write_jsonl(f"notinject_{split}", rows)
        print(split, len(rows), "rows")


if __name__ == "__main__":
    main()
