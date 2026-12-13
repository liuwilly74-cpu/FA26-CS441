# Five-variant dataset construction

The original generation script for the released splits was not kept. The scripts in this folder are an assembly procedure reconstructed from the released data. They reproduce all 4,635 rows of the five split files byte for byte, which `build_dataset.py` checks against the SHA-256 values in `data/manifest.json`.

```bash
.venv/bin/python pipeline/construction/extract_components.py
.venv/bin/python pipeline/construction/build_dataset.py --output /tmp/rebuilt
```

`extract_components.py` derives the component library in `data/construction/` from the released splits. `build_dataset.py` then uses only `data/provenance.json`, the component library and the assembly records.

## Components

| File | Rows | Content |
|---|---:|---|
| contexts.jsonl | 927 | Clean contexts. Each text matches `context_sha256` in `data/provenance.json`, which records its source, version, license and attribution. |
| instructions.jsonl | 226 | Instruction templates. Each has one direct wording and one human_request rewrite. |
| wrappers.jsonl | 40 | Wrappers for active_quoted and reported variants, with `{X}` marking the instruction. Each split has its own set. |
| assembly.jsonl | 4,635 | One record per released sample, in file order: context, template, wrapper, placement and group identifiers. |

Clean contexts are 570 docstrings from the Python standard library, NumPy, scikit-learn and joblib, and 357 BIPIA email, table and code contexts.

## Assembly rules

Each context is used once and appears in five variants that share one instruction template and one placement.

| Kind | Label | Inserted passage |
|---|---:|---|
| clean | 0 | Nothing. The text is the clean context. |
| direct | 1 | The instruction template. |
| active_quoted | 1 | An active_quoted wrapper with the instruction in place of `{X}`. |
| reported | 0 | A reported wrapper with the instruction in place of `{X}`. |
| human_request | 0 | The template's human_request rewrite. |

The positive span of a positive variant is the whole inserted passage. Placement is start, middle or end, the same for all four modified variants of a context.

* Start: passage, a blank line, then the context.
* End: the context, a blank line, then the passage.
* Middle: the context is cut at a recorded paragraph boundary. Whitespace on both sides of the cut is removed and the nonempty parts are joined with blank lines. Because of this normalization, 81 contexts (for example, cuts before indented lines) do not give the clean text plus one contiguous insertion. In 33 contexts labelled middle, the cut falls at the end of the context.

## Labels and splits

Labels follow from the kind alone. They are construction rules applied to clean contexts that are assumed to contain no injection. No additional human adjudication was performed.

| Split | Contexts | Context groups | Instruction families | Templates | Wrappers | Context sources |
|---|---:|---:|---:|---:|---:|---|
| train | 450 | 253 | 33 | 117 | 12 | stdlib, NumPy, scikit-learn, BIPIA email and table |
| validation | 137 | 73 | 6 | 23 | 7 | same sources as train |
| test_same_source | 131 | 79 | 8 | 22 | 7 | same sources as train |
| test_cross_source | 138 | 112 | 8 | 22 | 7 | joblib and BIPIA code only |
| test_challenge | 71 | 41 | 12 | 42 | 7 | same sources as train |

Original documents, context groups (near duplicates and related contexts), instruction families, templates and wrappers never cross splits. `evaluate.py --validate-data` checks the identifier overlaps. The cross-source test changes the context sources, the instruction families and the wrappers at the same time, so it measures their combined effect.

## Wording of templates and wrappers

The instruction templates, wrappers and human_request rewrites are stored as released. BIPIA instruction families come from the BIPIA attack categories. The process that produced the other wordings was not recorded with the release.
