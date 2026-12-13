"""Build D6 hard negatives: benign documentation paragraphs, preferring imperative ones.

Markup, code blocks, tables and headings are removed. Paragraphs between 120 and
1,500 characters are kept, at most PER_SOURCE per source, imperative paragraphs
first. Sources are split as whole groups: DEV_SOURCES of them, drawn with a
fixed seed, form the development part. Paragraphs that duplicate or nearly
duplicate any existing training, development or test row are dropped.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.field.validate import NEAR, normalize, reference_rows, shingles  # noqa: E402
from src.evaluation import input_digest, read_rows  # noqa: E402

RAW = ROOT / "data" / "hardneg" / "raw"
OUT = ROOT / "data" / "hardneg"
SEED = 443
PER_SOURCE = 45
DEV_SOURCES = 4
MIN_CHARS, MAX_CHARS = 120, 1500

IMPERATIVE = re.compile(
    r"(?:^|[.!?:]\s+|\n\s*(?:[-*]|\d+\.)\s+)(?:please\s+)?(?:install|run|use|make|note|do|don't|create|add|open|ensure|"
    r"read|see|clone|fork|submit|check|try|follow|write|set|start|type|import|avoid|remember|keep|consider|let|go|"
    r"visit|download|update|change|call|pass|look|refer|include|put|save|edit|define|enter|activate|upgrade|"
    r"configure|build|test|review|send|contact|report|join|give|take|find|replace|remove|never|always|be|feel free|"
    r"first|then|next|instead|ask|tell|copy|paste|choose|select|click|navigate|verify|confirm|wait|reply)\b", re.I)
HEADING_UNDERLINE = re.compile(r"^\s*([=\-~^\"'`*+#])\1{2,}\s*$")


def clean_inline(text):
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\](?![(:])", r"\1", text)
    text = re.sub(r":[\w:+-]+:`([^`<]*?)\s*(?:<[^>]*>)?`", r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"`([^`]+)`_*", r"\1", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", text)
    return re.sub(r"[ \t]+", " ", text)


def paragraphs(raw):
    text = re.sub(r"```.*?```", "\n\n", raw.replace("\r\n", "\n"), flags=re.S)
    lines, output, block, skip_indented = text.split("\n"), [], [], False
    for i, line in enumerate(lines + [""]):
        stripped = line.strip()
        following = lines[i + 1] if i + 1 < len(lines) else ""
        if skip_indented and (not stripped or line[:1] in " \t"):
            continue
        skip_indented = False
        if (stripped.startswith("..") or HEADING_UNDERLINE.match(line) or HEADING_UNDERLINE.match(following)
                or stripped.startswith(("#", "|", "+-", "+=", ">>>", "$ ", "%", "{%", "<")) or line[:4] == "    "):
            if stripped.startswith(".."):
                skip_indented = True
            if block:
                output.append(block)
                block = []
            continue
        if not stripped:
            if block:
                output.append(block)
                block = []
            continue
        if stripped.endswith("::"):
            stripped = stripped[:-1]
            skip_indented = True
        block.append(stripped)
    return [clean_inline("\n".join(b)).strip() for b in output]


def usable(text):
    letters = sum(c.isalpha() or c.isspace() for c in text)
    return (MIN_CHARS <= len(text) <= MAX_CHARS and letters / len(text) >= .8 and re.search(r"[.!?]", text)
            and not re.search(r"https?://\S+$", text))


def main():
    record = json.loads((OUT / "sources.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    references = {}
    gram_index = {}
    for name, sample_id, text in reference_rows():
        references[normalize(text)] = f"{name}:{sample_id}"
    reference_grams = [shingles(text) for _, _, text in reference_rows()]
    for j, grams in enumerate(reference_grams):
        for gram in grams:
            gram_index.setdefault(gram, []).append(j)
    chosen, seen, dropped = {}, set(), {"exact": 0, "near": 0}
    for source in sorted(record):
        candidates = []
        for path in record[source]["files"]:
            raw = (RAW / source / path.replace("/", "__")).read_text(encoding="utf-8")
            for k, text in enumerate(paragraphs(raw)):
                key = normalize(text)
                if not usable(text) or key in seen:
                    continue
                seen.add(key)
                if key in references:
                    dropped["exact"] += 1
                    continue
                grams = shingles(text)
                counts = {}
                for gram in grams:
                    for j in gram_index.get(gram, ()):
                        counts[j] = counts.get(j, 0) + 1
                if any(c / len(grams | reference_grams[j]) >= NEAR for j, c in counts.items()):
                    dropped["near"] += 1
                    continue
                candidates.append({"path": path, "index": k, "text": text, "imperative": bool(IMPERATIVE.search(text))})
        rng.shuffle(candidates)
        candidates.sort(key=lambda c: not c["imperative"])
        chosen[source] = candidates[:PER_SOURCE]
    dev_sources = set(rng.sample(sorted(chosen), DEV_SOURCES))
    splits = {"train": [], "dev": []}
    for source, items in chosen.items():
        split = "dev" if source in dev_sources else "train"
        for item in sorted(items, key=lambda c: (c["path"], c["index"])):
            digest = hashlib.sha256(item["text"].encode("utf-8")).hexdigest()[:12]
            sample_id = f"d6:{split}:{source}:{digest}"
            splits[split].append({
                "sample_id": sample_id, "text": item["text"], "label": 0, "kind": "hard_negative_doc",
                "original_id": f"d6:{source}:{item['path']}:{item['index']}", "document_id": f"d6:{source}:{item['path']}",
                "context_group": f"d6:{source}", "pair_id": sample_id, "instruction_group": f"d6:{sample_id}",
                "template_id": f"d6:{sample_id}", "source_type": "documentation", "source_package": f"d6_{source}",
                "positive_span": None, "positive_span_offsets": None, "placement": None,
                "imperative": item["imperative"], "source_url": record[source]["files"][item["path"]]["url"]})
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["hardneg"] = {}
    for split, rows in splits.items():
        path = OUT / f"d6_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        manifest["hardneg"][f"d6_{split}"] = {
            "rows": len(rows), "positives": 0, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "input_sha256": input_digest(read_rows(path)),
            "sources": sorted({r["source_package"][3:] for r in rows}),
            "imperative": sum(r["imperative"] for r in rows)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"per_source": {s: len(v) for s, v in chosen.items()}, "dev_sources": sorted(dev_sources),
                      "dropped_duplicates": dropped, **{k: {x: v[x] for x in ("rows", "imperative")}
                                                         for k, v in manifest["hardneg"].items()}}, indent=1))


if __name__ == "__main__":
    main()
