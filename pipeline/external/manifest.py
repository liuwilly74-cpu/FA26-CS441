"""Record row counts and hashes of converted external files in data/manifest.json."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.external.common import OUT, ROOT  # noqa: E402
from src.evaluation import input_digest, read_rows  # noqa: E402

FILES = ("injecagent_train", "injecagent_dev", "deepset_train", "deepset_dev", "notinject_train", "notinject_dev")


def main():
    path = ROOT / "data" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    sources = json.loads((OUT / "sources.json").read_text(encoding="utf-8"))
    manifest["external"] = {}
    for name in FILES:
        rows = read_rows(OUT / f"{name}.jsonl")
        source = name.split("_")[0]
        manifest["external"][name] = {
            "rows": len(rows), "positives": sum(r["label"] for r in rows),
            "sha256": hashlib.sha256((OUT / f"{name}.jsonl").read_bytes()).hexdigest(),
            "input_sha256": input_digest(rows),
            "source_revision": sources[source]["revision"], "license": sources[source]["license"]}
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["rows"] for k, v in manifest["external"].items()}))


if __name__ == "__main__":
    main()
