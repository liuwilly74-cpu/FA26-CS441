"""Shared rules for the five-variant dataset construction."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
COMPONENTS = DATA / "construction"
SPLITS = ("train", "validation", "test_same_source", "test_cross_source", "test_challenge")
KINDS = ("clean", "direct", "active_quoted", "reported", "human_request")
POSITIVE = {"direct", "active_quoted"}
FIELDS = ("sample_id", "text", "label", "kind", "original_id", "document_id", "context_group", "pair_id",
          "instruction_group", "template_id", "source_type", "source_package", "positive_span",
          "positive_span_offsets", "placement")
PAIR_FIELDS = ("original_id", "document_id", "context_group", "instruction_group", "template_id",
               "source_type", "source_package")


def assemble(context, placement, cut, insert):
    """Place an inserted passage in a clean context.

    Start and end insertions join with a blank line. Middle insertions cut the
    context at a paragraph boundary, strip whitespace on both sides of the cut and
    join the nonempty parts with blank lines. Returns the text and the insert offset.
    """
    if placement == "start":
        return insert + "\n\n" + context, 0
    if placement == "end":
        return context + "\n\n" + insert, len(context) + 2
    before, after = context[:cut].rstrip(), context[cut:].lstrip()
    text = "\n\n".join(part for part in (before, insert, after) if part)
    return text, len(before) + 2 if before else 0


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
