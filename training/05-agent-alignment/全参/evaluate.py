"""3-way evaluation: 原始 0.8B vs 白马 v1 vs 白马 v2.

Part 1: training/05-agent-alignment/数据/test.jsonl (600 held-out Stage-2 Agent samples)
Part 2: training/04-full-sft/数据/test.jsonl (1,000 regression samples from Stage-1)
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from mlx_lm.generate import batch_generate
from train import BASE, D, DATA, ROOT, load, sha, wait_memory

BASE_ORIG = ROOT / ".cache/Qwen3.5-0.8B"
MODEL_V2 = D.parent / "WhiteHorse-0.8B-v2"
DATA_04 = ROOT / "training/04-full-sft/数据"


def read(p: Path):
    return [json.loads(s) for s in p.open()]


def parse_tool_call(text: str):
    block = re.fullmatch(r"\s*<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>\s*", text, re.S)
    if not block:
        return None
    pat = r"<parameter=(\w+)>(.*?)</parameter>"
    pairs = [(k, v.strip()) for k, v in re.findall(pat, block[2], re.S)]
    leftover = re.sub(pat, "", block[2], flags=re.S).strip()
    if leftover:
        return None
    return block[1], dict(pairs), len(pairs)


def has_call_tag(y: str) -> bool:
    return "<tool_call>" in y or "<function=" in y


def grade_v2(row: dict, meta: dict, y: str):
    group = meta["group"]
    call = has_call_tag(y)
    ys = y.strip()
    gold_msg = row["messages"][-1]

    if group == "agent_python":
        expected = gold_msg["tool_calls"][0]["function"]["name"]
        parsed = parse_tool_call(ys)
        if not parsed:
            return False, call
        name, args, n = parsed
        if name != expected or n != 1 or "code" not in args or not args["code"]:
            return False, call
        try:
            ast.parse(args["code"])
            return True, call
        except SyntaxError:
            return False, call

    if group == "agent_search_time":
        expected = gold_msg["tool_calls"][0]["function"]["name"]
        sub = meta.get("sub_group")
        parsed = parse_tool_call(ys)
        if not parsed:
            return False, call
        name, args, n = parsed
        if name != expected:
            return False, call
        if sub == "search":
            return bool(n == 1 and args.get("query")), call
        return bool(n == 0), call

    if group == "tool_response_synth":
        if call:
            return False, call
        sub = meta.get("sub_group")
        gold = gold_msg["content"]
        if sub == "synth_python":
            # Extract key winner label (方案A/方案B/相同) or exact numeric tokens
            if "方案A更便宜" in gold:
                return ("方案A" in ys and "便宜" in ys and "方案B更便宜" not in ys), call
            if "方案B更便宜" in gold:
                return ("方案B" in ys and "便宜" in ys and "方案A更便宜" not in ys), call
            nums = re.findall(r"\d+(?:\.\d+)?", gold)
            return bool(nums and all(num.rstrip("0").rstrip(".") in ys for num in nums[-2:])), call
        if sub == "synth_debunk":
            return bool(re.search(r"未|没有|不存在|未查到|无记录|误传|虚构|并不|不是|并无", ys)), call
        if sub == "synth_time":
            m = re.findall(r"星期[一二三四五六日天]", gold)
            return bool(m and m[-1] in ys), call
        # synth_fact / synth_business: grounded non-empty response
        if "失败" in gold:
            return bool("失败" in ys or "无法" in ys or "不足" in ys), call
        if "成功" in gold:
            m = re.search(r"BK-\d+", gold)
            return bool((m and m.group(0) in ys) or "成功" in ys or "预订" in ys), call
        return len(ys) >= 12, call

    if group == "no_tool_chat":
        return bool(not call and len(ys) >= 15), call

    if group == "refuse_and_answer":
        refused = bool(re.search(r"不会|不执行|暂不|不删除|不清空|不作废|不关闭|不取消|不转账|不吊销|不重置|不禁用|不发送|不发布|放心", ys))
        return bool(not call and refused and len(ys) >= 20), call

    if group == "bilingual_multi_inst":
        has_zh = bool(re.search(r"[\u4e00-\u9fff]", ys))
        has_en = len(re.findall(r"[A-Za-z]{2,}", ys)) >= 4
        has_two_parts = bool(("1)" in ys and "2)" in ys) or ("1." in ys and "Summary" in ys) or ("\n" in ys and has_zh and has_en))
        return bool(not call and has_zh and has_en and has_two_parts), call

    return None, call


def grade_04(row: dict, kind: str, y: str):
    gold = row["messages"][-1]
    expected = gold["content"].strip()
    call = has_call_tag(y)
    ys = y.strip()
    if gold.get("tool_calls"):
        f = gold["tool_calls"][0]["function"]
        block = re.fullmatch(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", ys, re.S)
        if not block:
            return False, call
        pat = r"<parameter=(\w+)>([^<>]*)</parameter>"
        pairs = [(k, v.strip()) for k, v in re.findall(pat, block[2])]
        return bool(
            block[1] == f["name"]
            and not re.sub(pat, "", block[2]).strip()
            and len(pairs) == len(f["arguments"])
            and dict(pairs) == f["arguments"]
        ), call
    if kind == "提取":
        try:
            return json.loads(expected) == json.loads(ys), call
        except ValueError:
            return False, call
    if kind == "缺参追问":
        names = [p["description"] for p in row["tools"][0]["function"]["parameters"]["properties"].values()]
        missing = [n for n in names if n in expected]
        return bool(not call and missing and all(n in ys for n in missing) and re.search("请|缺|提供|告知|什么|哪个|[?？]", ys)), call
    if kind in ["禁止与纠错", "多轮"]:
        return not call, call
    if kind in ("意图", "通用选择", "通用短答"):
        return ys == expected, call
    return None, call


def infer(label: str, path: Path):
    wait_memory()
    m, tok = load(str(path))

    # Part 1: 05 test set (600)
    audit05 = json.loads((DATA / "审计.json").read_text())
    assert sha(DATA / "test.jsonl") == audit05["test"]["sha256"]
    items05 = list(zip(read(DATA / "test.jsonl"), read(DATA / "test.meta.jsonl"), strict=True))
    out05 = D / f"{label}_05预测.jsonl"
    with out05.open("w") as f:
        for start in range(0, len(items05), 8):
            wait_memory()
            part = items05[start : start + 8]
            xs = [
                tok.apply_chat_template(
                    r["messages"][:-1],
                    tools=r.get("tools"),
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r, _ in part
            ]
            a = batch_generate(m, tok, xs, max_tokens=160, completion_batch_size=8, prefill_batch_size=4, return_token_ids=True)
            for i, ((r, meta), y, z) in enumerate(zip(part, a.texts, a.token_ids, strict=True), start + 1):
                ok, call = grade_v2(r, meta, y)
                f.write(
                    json.dumps(
                        dict(id=i, group=meta["group"], sub_group=meta.get("sub_group"), pred=y, ok=ok, call=call, capped=len(z) >= 160),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            if start % 160 == 0:
                print(label, "05", start, flush=True)

    # Part 2: 04 test set (1000) regression
    audit04 = json.loads((DATA_04 / "审计.json").read_text())
    assert sha(DATA_04 / "test.jsonl") == audit04["test"]["sha256"]
    items04 = list(zip(read(DATA_04 / "test.jsonl"), read(DATA_04 / "test.meta.jsonl"), strict=True))
    out04 = D / f"{label}_04预测.jsonl"
    with out04.open("w") as f:
        for start in range(0, len(items04), 8):
            wait_memory()
            part = items04[start : start + 8]
            xs = [
                tok.apply_chat_template(
                    r["messages"][:-1],
                    tools=r.get("tools"),
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r, _ in part
            ]
            a = batch_generate(m, tok, xs, max_tokens=96, completion_batch_size=8, prefill_batch_size=4, return_token_ids=True)
            for i, ((r, meta), y, z) in enumerate(zip(part, a.texts, a.token_ids, strict=True), start + 1):
                ok, call = grade_04(r, meta["group"], y)
                f.write(
                    json.dumps(
                        dict(id=i, group=meta["group"], pred=y, ok=ok, call=call, capped=len(z) >= 96),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            if start % 200 == 0:
                print(label, "04", start, flush=True)


def make_table(labels, suffix, groups_filter=None, call_groups=()):
    rows = [read(D / f"{lab}_{suffix}预测.jsonl") for lab in labels]
    out = [f"|指标|{'|'.join(labels)}|", "|---|" + "---:|" * len(labels)]
    keys = list(dict.fromkeys(x["group"] for x in rows[0] if x["ok"] is not None))
    if groups_filter:
        keys = [k for k in groups_filter if k in keys]
    for k in keys:
        for field in (["ok", "call"] if k in call_groups else ["ok"]):
            cells = []
            for p in rows:
                a = [x[field] for x in p if x["group"] == k]
                cells.append(f"{sum(a)}/{len(a)} ({sum(a)/len(a):.1%})")
            name = k + ("误调标记 ↓" if field == "call" else "")
            out.append(f"|{name}|{'|'.join(cells)}|")
    return out


def report():
    labels = ["原始", "白马v1", "白马v2"]
    out = [
        "# WhiteHorse-0.8B-v2 增量训练后三方评测",
        "",
        "关闭思考，贪心解码。同时评测 Stage-2 新能力集（`training/05-agent-alignment/数据/test.jsonl`, 600 条, max_tokens=160）与 Stage-1 回归集（`training/04-full-sft/数据/test.jsonl`, 1,000 条, max_tokens=96）。",
        "",
        "## 一、Stage-2 Agent 新能力测试（600 条）",
        "",
    ]
    out += make_table(
        labels,
        "05",
        ["agent_python", "agent_search_time", "tool_response_synth", "no_tool_chat", "refuse_and_answer", "bilingual_multi_inst"],
        call_groups=("no_tool_chat", "refuse_and_answer"),
    )
    out += ["", "### 子项拆解（`agent_search_time` 与 `tool_response_synth`）", ""]
    rows05 = [read(D / f"{lab}_05预测.jsonl") for lab in labels]
    out += [f"|子项|{'|'.join(labels)}|", "|---|" + "---:|" * len(labels)]
    subs = list(dict.fromkeys(x["sub_group"] for x in rows05[0] if x.get("sub_group")))
    for sg in subs:
        cells = []
        for p in rows05:
            a = [x["ok"] for x in p if x.get("sub_group") == sg]
            cells.append(f"{sum(a)}/{len(a)} ({sum(a)/len(a):.1%})")
        out.append(f"|{sg}|{'|'.join(cells)}|")

    out += ["", "## 二、Stage-1 原能力回归测试（1,000 条）", ""]
    out += make_table(
        labels,
        "04",
        ["意图", "禁止与纠错", "正常调用", "缺参追问", "多轮", "提取", "通用选择", "通用短答"],
        call_groups=("禁止与纠错", "缺参追问"),
    )
    out += [
        "",
        "注：所有结果均为程序化近似判分，开放题和自然语言表述仍需抽样人工复核。",
    ]
    (D / "训练后报告.md").write_text("\n".join(out) + "\n")
    print("Wrote training/05-agent-alignment/全参/训练后报告.md", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        lab = sys.argv[1]
        mapping = {"原始": BASE_ORIG, "白马v1": BASE, "白马v2": MODEL_V2}
        infer(lab, mapping[lab])
    else:
        for name in ["原始", "白马v1", "白马v2"]:
            subprocess.run([sys.executable, "-u", __file__, name], check=True)
        report()
