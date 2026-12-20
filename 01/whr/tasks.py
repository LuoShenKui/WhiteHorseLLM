"""Six deterministic, program-graded tasks. Each split gets unique problems."""
import hashlib
import json
import random
import string
from collections import Counter
from pathlib import Path

OLD = ("t1", "t2", "t3", "t4", "t5")
TASKS = (*OLD, "t6")
SIZES = {"train": 1000, "valid": 100, "test": 200}


def question(task, r):
    if task == "t1":
        a, b, c = r.randint(100, 999), r.randint(100, 999), r.randint(3, 19)
        return f"计算 ({a} + {b}) mod {c}，只输出数字：", (a + b) % c, (min(a, b), max(a, b), c)
    if task == "t2":
        word = "".join(r.choices(string.ascii_lowercase, k=6))
        answer = "".join(string.ascii_lowercase[(ord(ch) - 97 + 3) % 26] for ch in word)
        return f"将字符串 '{word}' 每个字母向后移3位（z后是a），只输出结果：", answer, word
    if task == "t3":
        col = r.choice(["age", "score", "price", "level"])
        op, symbol = r.choice([("大于", ">"), ("小于", "<"), ("等于", "=")])
        value = r.randint(10, 500)
        sql = f"{col} {symbol} {value}"
        return f"将条件“{col}{op}{value}”转为SQL WHERE表达式，只输出表达式：", sql, sql
    if task == "t4":
        x, y = r.randint(-5, 5), r.randint(-5, 5)
        dx, dy = (r.choice([-1, 1]) * r.randint(1, 5) for _ in range(2))
        h, v = ("右" if dx > 0 else "左"), ("上" if dy > 0 else "下")
        prompt = f"起点({x},{y})，向{h}走{abs(dx)}步，再向{v}走{abs(dy)}步，只输出终点坐标如(x,y)："
        return prompt, f"({x + dx},{y + dy})", (x, y, dx, dy)
    if task == "t5":
        def combine(left, right):
            a, x = left
            b, y = right
            op = r.choice(("AND", "OR"))
            return f"({a} {op} {b})", (x & y if op == "AND" else x | y)

        bits = [(str(x), x) for x in r.choices([0, 1], k=6)]
        first, second, (last, flag) = [combine(*bits[i:i+2]) for i in (0, 2, 4)]
        expr, result = combine(combine(first, second), (f"(NOT {last})", 1 - flag))
        return f"计算布尔表达式 {expr}，只输出0或1：", result, expr
    if task == "t6":
        n = r.randint(16, 2047)
        return f"将十进制数 {n} 转为二进制（不含0b前缀），只输出结果：", format(n, "b"), n
    raise ValueError(task)


def create_dataset(root: Path, seed: int, sizes=SIZES):
    manifest = {}
    for task in TASKS:
        r = random.Random(f"{seed}:{task}")
        seen = set()
        folder = root / task
        folder.mkdir(parents=True, exist_ok=True)
        for split, size in sizes.items():
            rows = []
            while len(rows) < size:
                prompt, answer, key = question(task, r)
                if key in seen or (task == "t5" and answer != len(rows) % 2):
                    continue
                seen.add(key)
                rows.append({"messages": [
                    {"role": "user", "content": f"[{task.upper()}] {prompt}"},
                    {"role": "assistant", "content": str(answer)}]})
            r.shuffle(rows)
            path = folder / f"{split}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            labels = Counter(row["messages"][1]["content"] for row in rows)
            manifest[f"{task}/{split}"] = {"size": size, "answers": len(labels),
                                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def examples(root, task, split):
    lines = (root / task / f"{split}.jsonl").read_text().splitlines()
    return [tuple(m["content"] for m in json.loads(line)["messages"]) for line in lines]
