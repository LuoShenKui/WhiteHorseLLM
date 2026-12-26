"""Recount saved flags only. No inference, tool execution or network access."""
from collections import Counter, defaultdict
import json
from pathlib import Path

groups = defaultdict(Counter)
seen = set()
for line in Path(__file__).with_name("cases.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    key = row["stage"], row["id"]
    if key in seen:
        raise ValueError(f"Duplicate case {key}")
    seen.add(key)
    for label in (row["group"], row["sub_group"]):
        if label is None:
            continue
        counts = groups[row["stage"], label]
        counts["n"] += 1
        for metric in ("ok", "call", "capped"):
            for model, flag in zip(("base", "v1", "v2"), row[metric], strict=True):
                if flag is not None:
                    counts[metric, model] += int(flag)
                    counts["rated", metric, model] += 1

if Counter(stage for stage, _ in seen) != {"04": 1000, "05": 600}:
    raise ValueError("Incomplete case archive")
print("suite\tgroup\tn\tpass(base/v1/v2)\tcall flags\tlength caps")
for (stage, label), counts in sorted(groups.items()):
    columns = []
    for metric in ("ok", "call", "capped"):
        columns.append(" ".join(
            f"{counts[metric, m]}/{counts['rated', metric, m]}" if counts["rated", metric, m] else "-"
            for m in ("base", "v1", "v2")
        ))
    print(stage, label, counts["n"], *columns, sep="\t")
