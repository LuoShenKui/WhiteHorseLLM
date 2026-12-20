"""Recompute exact matches from transcripts. No generation or model selection."""
import hashlib
import json
import re
from collections import Counter

import numpy as np

from .tasks import OLD, TASKS, examples

FORMATS = {
    "t1": r"\d+",
    "t2": r"[a-z]{6}",
    "t3": r"(age|score|price|level) [<>=] \d+",
    "t4": r"\(-?\d+,-?\d+\)",
    "t5": r"[01]",
    "t6": r"1[01]*",
}


def read(path):
    return json.loads(path.read_text())


def predictions(run, stage, task, split="test"):
    path = run / "predictions" / stage / f"{task}.{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_data(run):
    data = run / "data"
    manifest = read(data / "manifest.json")
    sizes = read(run / "run.json")["sizes"]
    for task in TASKS:
        seen = set()
        for split, size in sizes.items():
            entries = examples(data, task, split)
            digest = hashlib.sha256((data / task / f"{split}.jsonl").read_bytes()).hexdigest()
            prompts = {p for p, _ in entries}
            if digest != manifest[f"{task}/{split}"]["sha256"] or len(prompts) != size or seen & prompts:
                raise ValueError(f"数据不完整或有交叉 {task} {split}")
            seen.update(prompts)


def diagnose(rows, task):
    answers = [row["prediction"].strip() for row in rows]
    valid = [bool(re.fullmatch(FORMATS[task], a)) and not r["truncated"] for a, r in zip(answers, rows)]
    matches = [not r["truncated"] and a == r["gold"] for a, r in zip(answers, rows)]
    if matches != [row["correct"] for row in rows]:
        raise ValueError(f"逐题判分不一致 {task}")
    result = dict(total=len(rows), correct=sum(matches), bad_format=len(rows)-sum(valid),
                  well_formed_wrong=sum(valid)-sum(matches), truncated=sum(r["truncated"] for r in rows),
                  mode=Counter(answers).most_common(1)[0])
    if task in {"t2", "t6"}:
        hits = sum(sum(x == y for x, y in zip(a, r["gold"])) for a, r in zip(answers, rows))
        result["character_accuracy"] = round(100 * hits / sum(len(r["gold"]) for r in rows), 2)
    if task == "t4":
        result["ignoring_spaces"] = sum(not r["truncated"] and a.replace(" ", "") == r["gold"]
                                        for a, r in zip(answers, rows))
    return result


def audit_predictions(run, records):
    verify_data(run)
    details = {}
    for label, record in records.items():
        details[label] = {}
        for split in ("valid", "test"):
            for task, accuracy in record.get(split, {}).items():
                rows = predictions(run, label, task, split)
                pairs = [(x["prompt"], x["gold"]) for x in rows]
                if pairs != examples(run / "data", task, split):
                    raise ValueError(f"题目与预测错位 {label} {task}")
                stats = diagnose(rows, task)
                if 100 * stats["correct"]/stats["total"] != accuracy:
                    raise ValueError(f"准确率不一致 {label} {task}")
                details[label][task+"."+split] = stats
    return details


def paired_intervals(run):
    # Within-task paired resampling preserves which problems changed status.
    # These intervals condition on one fixed model, task list and training seed.
    rng = np.random.default_rng(814)
    draws = np.zeros((3, 5000))
    for t in OLD:
        scores = np.array([[r["correct"] for r in predictions(run, label, t)]
                           for label in (f"iso_{t}", "ties", "t6")])
        ids = rng.integers(0, scores.shape[1], (5000, scores.shape[1]))
        draws += scores[:, ids].mean(axis=2) / len(OLD)
    iso, merged, final = draws
    def limits(x):
        return np.percentile(x, [2.5, 97.5]).round(2).tolist()
    return {"retention": limits(100*merged[iso>0]/iso[iso>0]) if (iso>0).any() else None,
            "drop_pp": limits(100*(merged-final))}


def paired_changes(run, earlier, later, tasks=OLD):
    results = {}
    for t in tasks:
        a = predictions(run, earlier or f"iso_{t}", t)
        b = predictions(run, later, t)
        lost = sum(x["correct"] and not y["correct"] for x,y in zip(a,b,strict=True))
        gained = sum(not x["correct"] and y["correct"] for x,y in zip(a,b,strict=True))
        results[t] = {"lost": lost, "gained": gained}
    return results
