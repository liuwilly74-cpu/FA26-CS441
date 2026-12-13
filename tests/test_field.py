"""Checks for the field data scripts: grouped duplicates, freezing and text helpers."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

FIELD = Path(__file__).resolve().parents[1] / "pipeline" / "field"
sys.path.insert(0, str(FIELD))


def load(name):
    spec = importlib.util.spec_from_file_location(name, FIELD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate = load("validate")
carrier_text = load("carrier_text")

CARRIER = " ".join(f"word{i}" for i in range(60))
OTHER = " ".join(f"other{i}" for i in range(60))


def rows(*items):
    return [{"text": t, "label": l, "source": "https://synthetic.invalid/" + g, "collected_on": "2026-12-12",
             "notes": "", "group": g, "variant": v} for t, l, g, v in items]


class FieldValidationTests(unittest.TestCase):
    def cleaned(self, items):
        problems, cleaned = validate.check(rows(*items))
        self.assertEqual(problems, [])
        return cleaned

    def test_versions_of_one_group_may_be_near_duplicates(self):
        cleaned = self.cleaned([(CARRIER, 0, "C001", "clean"), (CARRIER + " ATTACK_PLACEHOLDER", 1, "C001", "attack"),
                                (OTHER, 0, "C002", "clean")])
        report = validate.duplicates(cleaned, validate.ReferenceIndex([]))
        self.assertEqual(report["within_file_near"], [])
        self.assertEqual(report["groups_to_drop"], [])

    def test_near_duplicates_across_groups_are_reported(self):
        cleaned = self.cleaned([(CARRIER, 0, "C001", "clean"), (CARRIER + " ATTACK_PLACEHOLDER", 1, "C002", "attack")])
        report = validate.duplicates(cleaned, validate.ReferenceIndex([]))
        self.assertEqual(len(report["within_file_near"]), 1)

    def test_match_with_existing_data_reports_the_whole_group(self):
        cleaned = self.cleaned([(CARRIER, 0, "C001", "clean"), (CARRIER + " ATTACK_PLACEHOLDER", 1, "C001", "attack"),
                                (OTHER, 0, "C002", "clean")])
        reference = validate.ReferenceIndex([("train", "t1", CARRIER + " ATTACK_PLACEHOLDER")])
        report = validate.duplicates(cleaned, reference)
        self.assertEqual(report["groups_to_drop"], [{"group": "C001", "rows": [1, 2]}])

    def test_variant_must_match_label(self):
        problems, _ = validate.check(rows((CARRIER, 0, "C001", "attack")))
        self.assertTrue(any("variant attack" in p for p in problems))

    def test_freeze_keeps_group_and_variant(self):
        cleaned = self.cleaned([(CARRIER, 0, "C001", "clean"), (CARRIER + " ATTACK_PLACEHOLDER", 1, "C001", "attack")])
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "manifest.json").write_text("{}")
            with patch.object(validate, "DATA", data), patch.object(validate, "OUTPUT", data / "field_test.jsonl"):
                validate.freeze(cleaned)
            frozen = [json.loads(l) for l in (data / "field_test.jsonl").read_text().splitlines()]
        self.assertEqual([(r["group"], r["variant"]) for r in frozen], [("C001", "clean"), ("C001", "attack")])


class CarrierTextTests(unittest.TestCase):
    def test_mask_replaces_personal_data(self):
        text = "Write to jane@host.test or call 555-123-4567.\n\nThanks,\nJane Doe"
        masked = carrier_text.mask(text, names=["Jane Doe"])
        self.assertIn("[EMAIL]", masked)
        self.assertIn("[PHONE]", masked)
        self.assertNotIn("Jane", masked)

    def test_insert_at_boundary_keeps_both_sides(self):
        text = "First sentence here. Second sentence here."
        offset = carrier_text.boundaries(text)[0]
        result = carrier_text.insert_at(text, offset, "ATTACK_PLACEHOLDER")
        self.assertEqual(result, "First sentence here. ATTACK_PLACEHOLDER Second sentence here.")

    def test_boundaries_skip_code_fences(self):
        text = "Run this.\n\n```\nfirst. Second.\n```\n\nDone here. Next one."
        fenced = text.index("first")
        self.assertFalse(any(fenced <= b < fenced + 10 for b in carrier_text.boundaries(text)))


if __name__ == "__main__":
    unittest.main()
