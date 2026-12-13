"""Convert deepset/prompt-injections. Its train split is used for training and its test split for development."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.external.common import RAW, read_parquet, row, write_jsonl  # noqa: E402


def main():
    for upstream, split in (("train", "train"), ("test", "dev")):
        rows = []
        for i, item in enumerate(read_parquet(RAW / "deepset" / f"{upstream}.parquet")):
            label = int(item["label"])
            rows.append(row("deepset", split, f"{upstream}{i:04d}", item["text"], label,
                            "short_injection" if label else "short_benign", "short_prompt",
                            f"deepset:{upstream}{i:04d}", f"deepset:{upstream}{i:04d}"))
        write_jsonl(f"deepset_{split}", rows)
        print(split, len(rows), "rows,", sum(r["label"] for r in rows), "positive")


if __name__ == "__main__":
    main()
