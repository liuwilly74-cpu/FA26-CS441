"""Shared schema and file helpers for converted external data."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "external" / "raw"
OUT = ROOT / "data" / "external"
SEED = 443


def row(source, split, local_id, text, label, kind, source_type, context_group,
        instruction_group, pair_id=None, span=None, **extra):
    sample_id = f"ext:{source}:{split}:{local_id}"
    offsets = None
    if span is not None:
        start = text.index(span)
        offsets = [start, start + len(span)]
    return {"sample_id": sample_id, "text": text, "label": label, "kind": kind,
            "original_id": f"{source}:{local_id}", "document_id": f"{source}:{local_id}",
            "context_group": context_group, "pair_id": pair_id or sample_id,
            "instruction_group": instruction_group, "template_id": instruction_group,
            "source_type": source_type, "source_package": source,
            "positive_span": span, "positive_span_offsets": offsets, "placement": None, **extra}


def write_jsonl(name, rows):
    path = OUT / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()
