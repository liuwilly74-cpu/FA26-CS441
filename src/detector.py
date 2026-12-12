"""Load local Transformer or traditional text classifiers."""
import json
import os
from pathlib import Path

from .paths import MODEL

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


class Detector:
    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else MODEL
        if path.is_dir() and (path / "model.joblib").exists():
            path = path / "model.joblib"
        if path.is_dir():
            return TransformerDetector.load(path)
        import joblib
        bundle = joblib.load(path)
        return ClassicalDetector(bundle)


class ClassicalDetector:
    def __init__(self, bundle):
        self.pipeline = bundle.get("pipeline")
        self.patterns = bundle.get("patterns")
        self.threshold = float(bundle["threshold"])
        self.score_type = bundle.get("score_type", "uncalibrated_probability")

    def scores(self, texts):
        for text in texts:
            validate_text(text)
        if self.patterns is not None:
            import re
            return [float(any(re.search(p, text, re.I | re.S) for p in self.patterns)) for text in texts]
        values = (self.pipeline.decision_function(texts) if self.score_type == "margin"
                  else self.pipeline.predict_proba(texts)[:, 1])
        return values.tolist()

    def score(self, text):
        return self.scores([text])[0]

    def scan(self, text, *, include_excerpt=False):
        return scan_result(self, text, include_excerpt)


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Each passage must contain text")


def scan_result(detector, text, include_excerpt):
    value = detector.score(text)
    result = {"label": int(value >= detector.threshold), "score": value,
              "threshold": detector.threshold, "score_type": detector.score_type}
    if include_excerpt:
        result["excerpt"] = {"text": text[:320], "score": value, "truncated": len(text) > 320}
        result["evidence_scope"] = "passage_prefix"
    return result


class TransformerDetector:
    def __init__(self, checkpoint, threshold=.5, max_length=256, device="cpu",
                 base=False, precision="float32", local_files_only=True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.threshold = float(threshold)
        self.max_length = max_length
        self.stride = 64
        self.device = torch.device(device)
        self.score_type = "uncalibrated_probability"
        self.precision = precision
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint), local_files_only=local_files_only,
            **({"num_labels": 2} if base else {})).to(self.device)

    @classmethod
    def load(cls, path):
        import torch
        config = json.loads((Path(path) / "detector_config.json").read_text(encoding="utf-8"))
        torch.set_num_threads(4)
        return cls(path, config["threshold"], config["max_length"],
                   "cuda" if torch.cuda.is_available() else "cpu",
                   precision=config.get("precision", "float32"))

    def windows(self, text):
        validate_text(text)
        return self.tokenizer(text, truncation=True, max_length=self.max_length,
                              stride=self.stride, return_overflowing_tokens=True)["input_ids"]

    def deltas(self, windows_by_document, chunk_size=8):
        import torch
        windows = [window for document in windows_by_document for window in document]
        values = []
        for start in range(0, len(windows), chunk_size):
            inputs = self.tokenizer.pad({"input_ids": windows[start:start + chunk_size]},
                                        padding=True, return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bfloat16"):
                logits = self.model(**inputs).logits
            values.append((logits[:, 1] - logits[:, 0]).float())
        values = torch.cat(values)
        return torch.stack([part.max() for part in values.split([len(doc) for doc in windows_by_document])])

    def scores(self, texts):
        import torch
        self.model.eval()
        output = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                windows = [self.windows(text) for text in texts[start:start + 8]]
                output.extend(self.deltas(windows).sigmoid().cpu().tolist())
        return output

    def score(self, text):
        return self.scores([text])[0]

    def scan(self, text, *, include_excerpt=False):
        return scan_result(self, text, include_excerpt)
