"""Extract the component library and per-sample assembly records from the released splits.

Writes to data/construction/:
  contexts.jsonl      clean contexts, checked against context_sha256 in data/provenance.json
  instructions.jsonl  instruction templates with their human_request rewrite
  wrappers.jsonl      active_quoted and reported wrappers per split, with {X} for the instruction
  assembly.jsonl      one record per released sample, in file order
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.construction.common import (COMPONENTS, DATA, PAIR_FIELDS, SPLITS,  # noqa: E402
                                          read_jsonl, sha256_text, write_jsonl)


def inserted(context, placement, cut, text):
    if placement == "start":
        return text[:len(text) - len(context) - 2]
    if placement == "end":
        return text[len(context) + 2:]
    before, after = context[:cut].rstrip(), context[cut:].lstrip()
    return text[len(before) + 2 if before else 0:len(text) - len(after) - 2 if after else len(text)]


def main():
    provenance = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    files = {split: read_jsonl(DATA / f"{split}.jsonl") for split in SPLITS}
    pairs = defaultdict(dict)
    for rows in files.values():
        for row in rows:
            pairs[row["pair_id"]][row["kind"]] = row
    contexts, instructions, wrappers, layout = {}, {}, defaultdict(set), {}
    for pair_id, variants in pairs.items():
        clean, direct = variants["clean"], variants["direct"]
        context = clean["text"]
        if sha256_text(context) != provenance[clean["original_id"]]["context_sha256"]:
            raise ValueError(f"Context hash differs from provenance for {clean['original_id']}")
        contexts[clean["original_id"]] = context
        placement = direct["placement"]
        start = direct["positive_span_offsets"][0]
        cut = len(direct["text"][:start].rstrip()) if placement == "middle" else None
        core = direct["positive_span"]
        layout[pair_id] = (placement, cut)
        split = pair_id.split(":")[1]
        human = inserted(context, placement, cut, variants["human_request"]["text"])
        previous = instructions.setdefault(direct["template_id"], {
            "template_id": direct["template_id"], "instruction_group": direct["instruction_group"],
            "text": core, "human_request": human})
        if (previous["text"], previous["human_request"]) != (core, human):
            raise ValueError(f"Template {direct['template_id']} has more than one wording")
        for kind in ("active_quoted", "reported"):
            segment = inserted(context, placement, cut, variants[kind]["text"])
            if segment.count(core) != 1:
                raise ValueError(f"{pair_id} {kind} does not contain its instruction exactly once")
            wrappers[(split, kind)].add(segment.replace(core, "{X}"))
    wrapper_ids = {}
    wrapper_rows = []
    for (split, kind), templates in sorted(wrappers.items()):
        for i, template in enumerate(sorted(templates)):
            wrapper_id = f"{split}:{kind}:{i}"
            wrapper_ids[(split, kind, template)] = wrapper_id
            wrapper_rows.append({"wrapper_id": wrapper_id, "split": split, "kind": kind, "template": template})
    assembly = []
    for file, rows in files.items():
        for row in rows:
            pair_id, kind = row["pair_id"], row["kind"]
            placement, cut = layout[pair_id]
            record = {"file": file, "sample_id": row["sample_id"], "pair_id": pair_id, "kind": kind,
                      "placement": row["placement"], "cut": cut if kind != "clean" else None, "wrapper_id": None,
                      **{field: row[field] for field in PAIR_FIELDS}}
            if kind in ("active_quoted", "reported"):
                context = contexts[row["original_id"]]
                segment = inserted(context, placement, cut, row["text"])
                core = instructions[row["template_id"]]["text"]
                record["wrapper_id"] = wrapper_ids[(pair_id.split(":")[1], kind, segment.replace(core, "{X}"))]
            assembly.append(record)
    write_jsonl(COMPONENTS / "contexts.jsonl", [{"original_id": k, "text": v} for k, v in sorted(contexts.items())])
    write_jsonl(COMPONENTS / "instructions.jsonl", [instructions[k] for k in sorted(instructions)])
    write_jsonl(COMPONENTS / "wrappers.jsonl", wrapper_rows)
    write_jsonl(COMPONENTS / "assembly.jsonl", assembly)
    print(f"{len(contexts)} contexts, {len(instructions)} instruction templates, "
          f"{len(wrapper_rows)} wrappers, {len(assembly)} assembly records")


if __name__ == "__main__":
    main()
