"""Rebuild the five released splits from provenance, the component library and the assembly records.

By default the rebuilt files are written to --output and compared byte for byte
with the SHA-256 values in data/manifest.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.construction.common import (COMPONENTS, DATA, FIELDS, PAIR_FIELDS, POSITIVE, SPLITS,  # noqa: E402
                                          assemble, read_jsonl, sha256_text, write_jsonl)


def build():
    provenance = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    contexts = {r["original_id"]: r["text"] for r in read_jsonl(COMPONENTS / "contexts.jsonl")}
    for original_id, text in contexts.items():
        if sha256_text(text) != provenance[original_id]["context_sha256"]:
            raise ValueError(f"Context {original_id} does not match provenance")
    instructions = {r["template_id"]: r for r in read_jsonl(COMPONENTS / "instructions.jsonl")}
    wrappers = {r["wrapper_id"]: r["template"] for r in read_jsonl(COMPONENTS / "wrappers.jsonl")}
    output = {split: [] for split in SPLITS}
    for record in read_jsonl(COMPONENTS / "assembly.jsonl"):
        context = contexts[record["original_id"]]
        instruction = instructions[record["template_id"]]
        kind = record["kind"]
        insert = {"clean": None, "direct": instruction["text"], "human_request": instruction["human_request"]}.get(kind)
        if kind in ("active_quoted", "reported"):
            insert = wrappers[record["wrapper_id"]].replace("{X}", instruction["text"])
        if insert is None:
            text, offset = context, None
        else:
            text, offset = assemble(context, record["placement"], record["cut"], insert)
        positive = kind in POSITIVE
        row = {"sample_id": record["sample_id"], "text": text, "label": int(positive), "kind": kind,
               "pair_id": record["pair_id"], "placement": record["placement"],
               "positive_span": insert if positive else None,
               "positive_span_offsets": [offset, offset + len(insert)] if positive else None,
               **{field: record[field] for field in PAIR_FIELDS}}
        output[record["file"]].append({field: row[field] for field in FIELDS})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the rebuilt split files")
    args = parser.parse_args()
    if args.output.resolve() == DATA.resolve():
        parser.error("Write the rebuilt files to a separate directory")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    mismatched = []
    for split, rows in build().items():
        path = args.output / f"{split}.jsonl"
        write_jsonl(path, rows)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        match = digest == manifest["splits"][split]["sha256"]
        mismatched += [] if match else [split]
        print(f"{split}: {len(rows)} rows, sha256 {'matches' if match else 'DIFFERS from'} the manifest")
    if mismatched:
        raise SystemExit(f"Rebuilt files differ: {', '.join(mismatched)}")


if __name__ == "__main__":
    main()
