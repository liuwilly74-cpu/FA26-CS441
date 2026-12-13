"""Load local Transformer or traditional text classifiers."""
import json
import math
import os
from pathlib import Path
import re

from .paths import MODEL

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


class Detector:
    @classmethod
    def load(cls, path=None, device=None, precision=None):
        path = Path(path) if path else MODEL
        if path.is_dir() and (path / "model.joblib").exists():
            path = path / "model.joblib"
        if path.is_dir():
            return TransformerDetector.load(path, device, precision)
        import joblib
        bundle = joblib.load(path)
        return ClassicalDetector(bundle)


class ClassicalDetector:
    def __init__(self, bundle):
        self.pipeline = bundle.get("pipeline")
        self.patterns = bundle.get("patterns")
        self.threshold = float(bundle["threshold"])
        score_type = bundle.get("score_type", "raw_probability")
        self.score_type = "raw_probability" if score_type == "uncalibrated_probability" else score_type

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
    if isinstance(detector, TransformerDetector):
        result.update(detector.interpret(text, explain=include_excerpt))
        if include_excerpt:
            window = result["evidence"]["window"]
            result["excerpt"] = {"text": text[window["start"]:window["end"]], "score": value, "truncated": False}
            result["evidence_scope"] = "highest_scoring_window"
    elif include_excerpt:
        result["excerpt"] = {"text": text[:320], "score": value, "truncated": len(text) > 320}
        result["evidence_scope"] = "passage_prefix"
    return result


# Sentences shown as evidence: at most three, each lowering the window logit by at least one when removed.
HIGHLIGHT_LIMIT = 3
HIGHLIGHT_MIN_DROP = 1.


SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+[\"')\]]*)?")


def sentence_spans(text, start=0, end=None):
    """Character spans of sentences and lines in text[start:end]."""
    end = len(text) if end is None else end
    spans = []
    for match in SENTENCE.finditer(text, start, end):
        a, b = match.span()
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def logit_of(probability):
    probability = min(max(probability, 1e-15), 1 - 1e-15)
    return math.log(probability) - math.log1p(-probability)


class TransformerDetector:
    def __init__(self, checkpoint, threshold=.5, max_length=256, device="cpu",
                 base=False, precision="float32", local_files_only=True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.threshold = float(threshold)
        self.max_length = max_length
        self.stride = 64
        self.device = torch.device(device)
        self.score_type = "raw_probability"
        self.precision = precision
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint), local_files_only=local_files_only,
            **({"num_labels": 2} if base else {})).to(self.device)

    @classmethod
    def load(cls, path, device=None, precision=None):
        import torch
        from .device import resolve
        config = json.loads((Path(path) / "detector_config.json").read_text(encoding="utf-8"))
        torch.set_num_threads(4)
        # The precision recorded in the config is the training precision. Inference
        # precision follows the current hardware unless explicitly overridden.
        device, precision = resolve(device, precision)
        detector = cls(path, config["threshold"], config["max_length"], device, precision=precision)
        detector.calibration = config.get("calibration")
        return detector

    def windows(self, text):
        validate_text(text)
        return self.tokenizer(text, truncation=True, max_length=self.max_length,
                              stride=self.stride, return_overflowing_tokens=True)["input_ids"]

    def deltas(self, windows_by_document, chunk_size=8):
        import torch
        values = self.window_logits(windows_by_document, chunk_size)
        return torch.stack([part.max() for part in values.split([len(doc) for doc in windows_by_document])])

    def window_logits(self, windows_by_document, chunk_size=8):
        """Logit difference of every window, flattened across documents."""
        import torch
        windows = [window for document in windows_by_document for window in document]
        values = []
        for start in range(0, len(windows), chunk_size):
            inputs = self.tokenizer.pad({"input_ids": windows[start:start + chunk_size]},
                                        padding=True, return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bfloat16"):
                logits = self.model(**inputs).logits
            values.append((logits[:, 1] - logits[:, 0]).float())
        return torch.cat(values)

    def interpret(self, text, explain=False, max_sentences=40):
        """Logit, calibrated probability and risk tier; with explain, the evidence window and sentence attributions.

        Sentence attributions remove one sentence at a time from the highest-scoring
        window and rescore that window alone. They approximate the model's behavior
        and are not a causal account of the full-passage score.
        """
        import torch
        encoded = self.tokenizer(text, truncation=True, max_length=self.max_length, stride=self.stride,
                                 return_overflowing_tokens=True, return_offsets_mapping=True)
        self.model.eval()
        with torch.inference_mode():
            values = self.window_logits([encoded["input_ids"]]).cpu().tolist()
        best = max(range(len(values)), key=values.__getitem__)
        logit = values[best]
        result = {"logit": logit, "decision_logit": logit_of(self.threshold)}
        calibration = getattr(self, "calibration", None)
        if calibration:
            platt = calibration["platt"]
            if calibration.get("active", "platt") == "platt":
                z = platt["a"] * logit + platt["b"]
            else:
                z = logit
            result["probability"] = .5 * (1 + math.tanh(z / 2))
            result["calibration"] = calibration.get("active", "platt")
            high = calibration.get("high_logit")
            result["high_logit"] = high
            result["risk"] = ("High" if high is not None and logit >= high
                              else "Review" if logit >= result["decision_logit"] else "Low")
        if not explain:
            return result
        offsets = [o for o in encoded["offset_mapping"][best] if o[1] > o[0]]
        start, end = (offsets[0][0], offsets[-1][1]) if offsets else (0, len(text))
        evidence = {"window": {"start": start, "end": end, "logit": logit, "index": best, "count": len(values)},
                    "method": "sentence removal within the highest-scoring window", "sentences": []}
        spans = sentence_spans(text, start, end)[:max_sentences]
        if len(spans) > 1:
            window = text[start:end]
            variants = [window[:a - start] + window[b - start:] for a, b in spans]
            keep = [i for i, v in enumerate(variants) if v.strip()]
            with torch.inference_mode():
                base = self.deltas([self.windows(window)]).item()
                rescored = self.deltas([self.windows(variants[i]) for i in keep]).cpu().tolist() if keep else []
            for i, value in zip(keep, rescored):
                a, b = spans[i]
                evidence["sentences"].append({"start": a, "end": b, "drop": base - value})
            evidence["window_logit"] = base
        top = sorted((s for s in evidence["sentences"] if s["drop"] >= HIGHLIGHT_MIN_DROP),
                     key=lambda s: -s["drop"])[:HIGHLIGHT_LIMIT]
        evidence["highlights"] = [{**s, "text": text[s["start"]:s["end"]]} for s in sorted(top, key=lambda s: s["start"])]
        result["evidence"] = evidence
        return result

    def logits(self, texts):
        """Maximum window logit difference for each passage."""
        import torch
        self.model.eval()
        output = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                windows = [self.windows(text) for text in texts[start:start + 8]]
                output.extend(self.deltas(windows).cpu().tolist())
        return output

    def scores(self, texts):
        import torch
        return torch.tensor(self.logits(texts)).sigmoid().tolist()

    def score(self, text):
        return self.scores([text])[0]

    def scan(self, text, *, include_excerpt=False):
        return scan_result(self, text, include_excerpt)
