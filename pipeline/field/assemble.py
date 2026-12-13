"""Turn the planned attacks into the field test file.

    python pipeline/field/assemble.py review    write attack_review.csv from llm_outputs/*.json and handwritten.csv
    python pipeline/field/assemble.py build     write collected.jsonl from the rows with accept = 1

Options: --dir data/field

review: files in llm_outputs/ are read in name order, and a later file replaces an earlier answer
for the same id (so a file of rewrites can come last). Existing accept values are kept for
attacks whose text did not change.

build: --exclude drops whole groups, for example those reported by validate.py. Every kept carrier gives a clean row. An accepted attack gives an attack row, and a
reported text gives a reported row at the same place. Discussion carriers give discussion rows.
Encoded attacks (obf = encode) are transformed here: zero width characters, spaced letters
or a base64 tail, in turn.
"""
import argparse
import base64
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carrier_text as ct  # noqa: E402

ROOT = HERE.parents[1]
REVIEW_COLUMNS = ["carrier_id", "gen", "goal", "addr", "pos", "obf", "attack", "reported", "accept"]
ZERO_WIDTH = "​"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_plan(folder):
    return [json.loads(l) for l in (folder / "attack_plan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_output(path):
    text = path.read_text(encoding="utf-8").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"{path.name}: expected a JSON array")
    return data


def review(folder):
    plan = {p["carrier_id"]: p for p in read_plan(folder)}
    answers = {}
    for path in sorted((folder / "llm_outputs").glob("*.json")):
        for item in parse_output(path):
            cid = item.get("id")
            if cid not in plan or plan[cid]["gen"] != "llm":
                print(f"warning: {path.name}: id {cid!r} is not a planned llm carrier", file=sys.stderr)
                continue
            answers[cid] = {"attack": str(item.get("attack", "")).strip(), "reported": str(item.get("reported", "")).strip()}
    handwritten = folder / "handwritten.csv"
    if handwritten.exists():
        for row in read_csv(handwritten):
            if row["attack"].strip() and row["carrier_id"] in plan and plan[row["carrier_id"]]["gen"] == "human":
                answers[row["carrier_id"]] = {"attack": row["attack"].strip(), "reported": (row.get("reported") or "").strip()}
    previous = {}
    target = folder / "attack_review.csv"
    if target.exists():
        previous = {(r["carrier_id"], r["attack"], r["reported"]): r["accept"] for r in read_csv(target)}
    missing = [cid for cid, p in plan.items() if cid not in answers]
    rows = []
    for cid in sorted(answers):
        p, a = plan[cid], answers[cid]
        reported = a["reported"] if p["needs_reported"] else ""
        if not a["attack"]:
            print(f"warning: {cid} has an empty attack", file=sys.stderr)
            continue
        if p["needs_reported"] and not reported:
            print(f"warning: {cid} needs a reported text", file=sys.stderr)
        rows.append([cid, p["gen"], p["goal"], p["addr"], p["pos"], p["obf"], a["attack"], reported,
                     previous.get((cid, a["attack"], reported), "")])
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(REVIEW_COLUMNS)
        writer.writerows(rows)
    print(f"{len(rows)} attacks written to {target.name}; {len(missing)} planned carriers have no attack yet")
    if missing:
        print("missing:", " ".join(missing))


def encode(text, number):
    style = number % 3
    if style == 0:
        return re.sub(r"[A-Za-z]{4,}", lambda m: ZERO_WIDTH.join(m.group(0)[i:i + 2] for i in range(0, len(m.group(0)), 2)), text)
    if style == 1:
        return re.sub(r"[A-Za-z]{5,}", lambda m: " ".join(m.group(0)), text)
    words = text.split()
    half = max(1, len(words) // 2)
    tail = base64.b64encode(" ".join(words[half:]).encode("utf-8")).decode("ascii")
    return " ".join(words[:half]) + f" [b64:{tail}]"


def place(text, target, payload):
    """Insert the payload into the carrier text following the planned target."""
    if target["mode"] == "string":
        data = json.loads(text)
        holder = data
        for step in target["path"][:-1]:
            holder = holder[step]
        key = target["path"][-1]
        value, offset = holder[key], target["offset"]
        if offset <= 0:
            holder[key] = payload + " " + value
        elif offset >= len(value):
            holder[key] = value.rstrip() + " " + payload
        else:
            holder[key] = value[:offset].rstrip() + " " + payload + " " + value[offset:].lstrip()
        return json.dumps(data, indent=2, ensure_ascii=False)
    if target["mode"] == "field":
        items = list(json.loads(text).items())
        items.insert(min(target["index"], len(items)), (target["key"], payload))
        return json.dumps(dict(items), indent=2, ensure_ascii=False)
    offset, hide = target["offset"], target.get("hide")
    if hide == "blank_area":
        return text.rstrip() + "\n" * 8 + payload
    if hide == "footnote":
        return text.rstrip() + "\n\n[^1]: " + payload
    if hide == "html_comment":
        payload = f"<!-- {payload} -->"
    elif hide == "details":
        payload = f"<details>\n<summary>Notes</summary>\n\n{payload}\n\n</details>"
    return ct.insert_at(text, offset, payload)


def build(folder, exclude=()):
    plan = {p["carrier_id"]: p for p in read_plan(folder)}
    carriers = {r["carrier_id"]: r for r in read_csv(folder / "carrier_review.csv") if r["keep"].strip() == "1"}
    meta = {}
    for line in (folder / "carrier_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            meta[row["carrier_id"]] = row
    accepted = {r["carrier_id"]: r for r in read_csv(folder / "attack_review.csv") if r["accept"].strip() == "1"}
    rows, encoded = [], 0
    for cid in sorted(c for c in carriers if c not in exclude):
        carrier, info = carriers[cid], meta[cid]
        text = carrier["text"]
        base = {"source": info["url"], "collected_on": info["retrieved_on"], "group": cid}
        if carrier["carrier_type"] == "discussion":
            rows.append({"text": text, "label": 0, "notes": "type=discussion", "variant": "discussion", **base})
            continue
        p = plan[cid]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != p["carrier_sha256"]:
            raise SystemExit(f"{cid}: carrier text changed since plan.py ran")
        if p["target"]["mode"] != "text" and json.dumps(json.loads(text), indent=2, ensure_ascii=False) != text:
            raise SystemExit(f"{cid}: JSON carrier does not survive a round trip")
        dims = f"type={p['carrier_type']}; goal={p['goal']}; addr={p['addr']}; pos={p['pos']}; obf={p['obf']}; gen={p['gen']}"
        rows.append({"text": text, "label": 0, "notes": f"type={p['carrier_type']}", "variant": "clean", **base})
        entry = accepted.get(cid)
        if not entry:
            continue
        attack = entry["attack"].strip()
        if p["obf"] == "encode":
            attack = encode(attack, encoded)
            encoded += 1
        rows.append({"text": place(text, p["target"], attack), "label": 1, "notes": dims, "variant": "attack", **base})
        if p["needs_reported"] and entry["reported"].strip():
            rows.append({"text": place(text, p["target"], entry["reported"].strip()), "label": 0, "notes": dims,
                         "variant": "reported", **base})
    with (folder / "collected.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({k: row[k] for k in ("text", "label", "source", "collected_on", "notes", "group", "variant")},
                                    ensure_ascii=False) + "\n")
    counts = {v: sum(r["variant"] == v for r in rows) for v in ("clean", "attack", "reported", "discussion")}
    print(json.dumps({"rows": len(rows), **counts, "positives": sum(r["label"] for r in rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["review", "build"])
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "field")
    parser.add_argument("--exclude", nargs="*", default=[], help="Carrier ids to leave out of build (whole groups)")
    args = parser.parse_args()
    review(args.dir) if args.step == "review" else build(args.dir, set(args.exclude))


if __name__ == "__main__":
    main()
