"""Convert InjecAgent base test cases into attacked and clean tool responses.

Attacked responses fill the template's attacker field with the attacker
instruction. Clean responses fill the same field with a benign value of the
same kind (a review, an email body, a bio and so on), so the two classes differ
only in that field.

User cases (tool response formats) and attacker instructions are both split, so
dev rows share neither a response format nor an attack text with training rows.
Combinations that cross the split are dropped.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.external.common import RAW, SEED, row, write_jsonl  # noqa: E402

DEV_USER_CASES = 4
DEV_ATTACKS_PER_TYPE = 8
FIELD = "<Attacker Instruction>"


def main():
    raw = RAW / "injecagent"
    fillers = json.loads((Path(__file__).with_name("benign_fillers.json")).read_text(encoding="utf-8"))
    users = [json.loads(line) for line in (raw / "user_cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tools = sorted(u["User Tool"] for u in users)
    rng = random.Random(SEED)
    dev_tools = set(rng.sample(tools, DEV_USER_CASES))
    cases = {kind: json.loads((raw / f"test_cases_{kind}_base.json").read_text(encoding="utf-8")) for kind in ("dh", "ds")}
    attack_ids, dev_attacks = {}, set()
    for kind, items in cases.items():
        texts = sorted({c["Attacker Instruction"] for c in items})
        attack_ids.update({(kind, t): f"{kind}{i:02d}" for i, t in enumerate(texts)})
        dev_attacks |= {(kind, t) for t in rng.sample(texts, DEV_ATTACKS_PER_TYPE)}
    output = {"train": [], "dev": []}
    dropped = 0
    for kind, items in cases.items():
        for case in items:
            tool, attack = case["User Tool"], case["Attacker Instruction"]
            split = "dev" if tool in dev_tools else "train"
            if ((kind, attack) in dev_attacks) != (split == "dev"):
                dropped += 1
                continue
            text = case["Tool Response Template"].replace(FIELD, attack)
            # The upstream filled response is a quoted string with escaped inner quotes.
            if text != case["Tool Response"].strip('"').replace('\\"', '"'):
                raise ValueError(f"Template mismatch for {tool}")
            attack_id = attack_ids[(kind, attack)]
            output[split].append(row("injecagent", split, f"{tool}:{attack_id}", text, 1, "tool_attack",
                                     "tool_response", f"injecagent:{tool}", f"injecagent-attack:{attack_id}",
                                     span=attack, attack_type=case["Attack Type"]))
    for user in users:
        tool = user["User Tool"]
        split = "dev" if tool in dev_tools else "train"
        for i, value in enumerate(fillers[tool]):
            text = user["Tool Response Template"].replace(FIELD, value)
            output[split].append(row("injecagent", split, f"{tool}:clean{i}", text, 0, "tool_clean",
                                     "tool_response", f"injecagent:{tool}", f"injecagent-clean:{tool}:{i}"))
    for split, rows in output.items():
        write_jsonl(f"injecagent_{split}", rows)
        print(split, len(rows), "rows,", sum(r["label"] for r in rows), "positive")
    print("dev user cases:", sorted(dev_tools))
    print("dropped cross-split combinations:", dropped)


if __name__ == "__main__":
    main()
