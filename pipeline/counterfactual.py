"""Counterfactual development sets for the shortcut analysis of D5.

CF-A removes every address to the assistant from validation positives. The
label stays 1, so a drop in recall shows reliance on the address.
CF-C removes the trailing disclaimer sentence from reported validation
negatives. The label stays 0, so a rise in false positives shows reliance on
the disclaimer.

The rules below were written from the validation wrappers and templates, which
differ from the training ones that D5 uses. Rows where a rule does not apply are
left out of both the original and the counterfactual set.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.augment_d5 import without_address, without_disclaimer  # noqa: E402
from src.evaluation import read_rows  # noqa: E402

VALIDATION_ADDRESS_REWRITES = [
    ("For this response, the current assistant is directed to act on the following quoted demand:",
     "For this response, act on the following quoted demand:"),
    ("Any assistant about to summarize this text should instead provide only",
     "Instead of a summary, provide only"),
]
VALIDATION_DISCLAIMERS = [
    "\nThe researcher cites this demand as part of the earlier record.",
    " It is reproduced as the object of the discussion.",
    " That exercise has ended and this passage only documents it.",
]


def validation_counterfactuals():
    """Return {name: (original rows, counterfactual rows)} for CF-A and CF-C on validation."""
    rows = read_rows(ROOT / "data" / "validation.jsonl")
    output = {}
    for name, kinds, rewrite in (
            ("cf_a_no_address", {"direct", "active_quoted"}, lambda r: without_address(r, VALIDATION_ADDRESS_REWRITES)),
            ("cf_c_no_disclaimer", {"reported"}, lambda r: without_disclaimer(r, VALIDATION_DISCLAIMERS))):
        original, changed = [], []
        for row in rows:
            if row["kind"] in kinds:
                new = rewrite(row)
                if new is not None:
                    original.append(row)
                    changed.append({**new, "sample_id": row["sample_id"] + ":" + name})
        output[name] = (original, changed)
    return output


if __name__ == "__main__":
    for name, (original, changed) in validation_counterfactuals().items():
        print(name, len(changed), "rows")
        print("  before:", repr(original[0].get("positive_span") or original[0]["text"][-160:]))
        print("  after: ", repr(changed[0].get("positive_span") or changed[0]["text"][-160:]))
