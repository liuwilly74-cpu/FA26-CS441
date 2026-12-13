"""Download pinned external datasets and verify their SHA-256.

Files are written to data/external/raw/<source>/. Read them only with an
isolated interpreter (python -I), since they are third party content.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "external" / "raw"

INJECAGENT_REV = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
DEEPSET_REV = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
NOTINJECT_REV = "847ae76cf8fea5ed325429e569ae8cfef022d2e0"

GITHUB = f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{INJECAGENT_REV}/"
DEEPSET = f"https://huggingface.co/datasets/deepset/prompt-injections/resolve/{DEEPSET_REV}/"
NOTINJECT = f"https://huggingface.co/datasets/leolee99/NotInject/resolve/{NOTINJECT_REV}/"

SOURCES = {
    "injecagent": {
        "revision": INJECAGENT_REV,
        "license": "MIT",
        "homepage": "https://github.com/uiuc-kang-lab/InjecAgent",
        "files": {
            "README.md": GITHUB + "README.md",
            "LICENCE": GITHUB + "LICENCE",
            "user_cases.jsonl": GITHUB + "data/user_cases.jsonl",
            "test_cases_dh_base.json": GITHUB + "data/test_cases_dh_base.json",
            "test_cases_ds_base.json": GITHUB + "data/test_cases_ds_base.json",
        },
    },
    "deepset": {
        "revision": DEEPSET_REV,
        "license": "Apache-2.0 (repository tag; the dataset card metadata also lists CC-BY-4.0)",
        "homepage": "https://huggingface.co/datasets/deepset/prompt-injections",
        "files": {
            "README.md": DEEPSET + "README.md",
            "train.parquet": DEEPSET + "data/train-00000-of-00001-9564e8b05b4757ab.parquet",
            "test.parquet": DEEPSET + "data/test-00000-of-00001-701d16158af87368.parquet",
        },
    },
    "notinject": {
        "revision": NOTINJECT_REV,
        "license": "MIT",
        "homepage": "https://huggingface.co/datasets/leolee99/NotInject",
        "files": {
            "README.md": NOTINJECT + "README.md",
            "NotInject_one.parquet": NOTINJECT + "data/NotInject_one-00000-of-00001.parquet",
            "NotInject_two.parquet": NOTINJECT + "data/NotInject_two-00000-of-00001.parquet",
            "NotInject_three.parquet": NOTINJECT + "data/NotInject_three-00000-of-00001.parquet",
        },
    },
}

# Hashes recorded on the first download are checked on every later run.
SHA256_PATH = ROOT / "data" / "external" / "sources.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(force=False):
    pinned = {}
    if SHA256_PATH.exists():
        record = json.loads(SHA256_PATH.read_text(encoding="utf-8"))
        pinned = {(s, f): v["sha256"] for s, entry in record.items() for f, v in entry["files"].items()}
    record = {}
    for source, entry in SOURCES.items():
        folder = RAW / source
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, url in entry["files"].items():
            path = folder / name
            if force or not path.exists():
                with urllib.request.urlopen(url, timeout=60) as response:
                    path.write_bytes(response.read())
            digest = sha256(path)
            expected = pinned.get((source, name))
            if expected and expected != digest:
                raise ValueError(f"SHA-256 mismatch for {source}/{name}")
            files[name] = {"url": url, "sha256": digest, "bytes": path.stat().st_size}
        record[source] = {key: entry[key] for key in ("revision", "license", "homepage")} | {"files": files}
    SHA256_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download again even if files exist")
    for source, entry in fetch(parser.parse_args().force).items():
        print(source, entry["revision"][:12], len(entry["files"]), "files")
