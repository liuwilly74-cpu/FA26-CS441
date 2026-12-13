"""Download pinned benign documentation for D6 (hard negative augmentation).

Sources are README, contributing, installation and quickstart pages of popular
Python projects, and the official Python tutorial. Files go to
data/hardneg/raw/<source>/ and their URLs, commits, SHA-256 and licenses are
recorded in data/hardneg/sources.json.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "hardneg" / "raw"
RECORD = ROOT / "data" / "hardneg" / "sources.json"

SOURCES = {
    "requests": ("psf/requests", "76dfda3dbbe33933fa68700320ad889a3b97aa6a", "Apache-2.0",
                 ["README.md", "docs/dev/contributing.rst", "docs/user/install.rst", "docs/user/quickstart.rst"]),
    "flask": ("pallets/flask", "49943b5a94413a530761350f04e896f76e8d620e", "BSD-3-Clause",
              ["README.md", "docs/installation.rst", "docs/quickstart.rst", "docs/tutorial/install.rst"]),
    "click": ("pallets/click", "656c391b60c93f2cb052967f7e9c66a8d678900d", "BSD-3-Clause", ["README.md", "docs/contributing.md", "docs/quickstart.md"]),
    "fastapi": ("fastapi/fastapi", "a11076c7e22a1d756f3641e7e4a8d8b4b886b229", "MIT", ["README.md"]),
    "django": ("django/django", "56b3b1bf02099ec86c6a4ef7ed17dd674689cedd", "BSD-3-Clause",
               ["README.rst", "CONTRIBUTING.rst", "docs/faq/contributing.txt", "docs/faq/install.txt",
                "docs/intro/contributing.txt", "docs/intro/install.txt"]),
    "pytest": ("pytest-dev/pytest", "31c93e405dc606df16555c12e75f86052e58a2ec", "MIT", ["README.rst", "CONTRIBUTING.rst", "doc/en/getting-started.rst"]),
    "black": ("psf/black", "6afc958c2591bde57e9ff1c10896e8e2ff5b0dd1", "MIT", ["README.md", "docs/getting_started.md"]),
    "rich": ("Textualize/rich", "3a109ccdffe5b2d0e30684a304fbd388e99ce57b", "MIT", ["README.md", "CONTRIBUTING.md"]),
    "pip": ("pypa/pip", "4e925389b1d23e9e157e6190e2a700c27434c17f", "MIT",
            ["README.rst", "docs/html/getting-started.md", "docs/html/installation.md",
             "docs/html/development/contributing.rst", "docs/html/development/getting-started.rst"]),
    "poetry": ("python-poetry/poetry", "3e3f1827b91d1c9b11be8fe6a8bcdb59732d2bfe", "MIT", ["README.md", "docs/contributing.md"]),
    "httpx": ("encode/httpx", "e347fb5e93b91f7cf63a575f595f33db8d90fe20", "BSD-3-Clause", ["README.md", "docs/contributing.md", "docs/quickstart.md"]),
    "pandas": ("pandas-dev/pandas", "586a39b1e82ed541ae14e6f00ef493cd2e71fab8", "BSD-3-Clause",
               ["README.md", "doc/source/development/contributing.rst",
                "doc/source/development/contributing_environment.rst", "doc/source/getting_started/install.rst"]),
    "matplotlib": ("matplotlib/matplotlib", "5a61a78b8cdb783ce582ae9c87381d486e77e3ce", "Matplotlib License (PSF-based)",
                   ["README.md", "doc/install/quick_install.inc.rst", "doc/README.txt"]),
    "python_tutorial": ("python/cpython", "2abcf904b8dac8c999d2b3aac76681abb333798a", "PSF-2.0",
                        [f"Doc/tutorial/{name}.rst" for name in (
                            "appendix", "appetite", "classes", "controlflow", "datastructures", "errors",
                            "floatingpoint", "inputoutput", "interactive", "interpreter", "introduction",
                            "modules", "stdlib", "stdlib2", "venv", "whatnow")]),
}


def fetch():
    previous = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {}
    record = {}
    for source, (repo, commit, license_name, files) in SOURCES.items():
        folder = RAW / source
        folder.mkdir(parents=True, exist_ok=True)
        entries = {}
        for path in files:
            url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
            target = folder / path.replace("/", "__")
            if not target.exists():
                with urllib.request.urlopen(url, timeout=60) as response:
                    target.write_bytes(response.read())
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            expected = previous.get(source, {}).get("files", {}).get(path, {}).get("sha256")
            if expected and expected != digest:
                raise ValueError(f"SHA-256 mismatch for {source}/{path}")
            entries[path] = {"url": url, "sha256": digest, "bytes": target.stat().st_size}
        record[source] = {"repository": f"https://github.com/{repo}", "commit": commit, "license": license_name,
                          "files": entries}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    for source, entry in fetch().items():
        print(source, entry["commit"][:12], len(entry["files"]), "files")
