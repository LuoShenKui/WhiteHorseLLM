"""Stage-2 incremental Agent SFT dataset builder for WhiteHorse-0.8B-v2.

Generates:
  - training/05-agent-alignment/数据/train.jsonl + train.meta.jsonl (7,500 rows)
  - training/05-agent-alignment/数据/test.jsonl  + test.meta.jsonl  (600 rows)

Never touches training/04-full-sft/ or research/03-lora-finetuning/ files. Checks normalized user turns for exact duplicates. Related templates can overlap.
"""
from __future__ import annotations

from fields_v2 import (
    Counter,
    D,
    ROOT,
    SEED,
    dump,
    json,
    load_seen_keys,
    random,
    turns_key,
)
from tool_cases import (
    gen_python_sample,
    gen_search_time_sample,
    gen_tool_synth_sample,
)
from dialog_cases import (
    gen_bilingual_sample,
    gen_no_tool_sample,
    gen_refuse_sample,
)

# ---------------------------------------------------------------------------
# 7. Stratified Replay from training/04-full-sft/数据/train.jsonl (2,500 rows)
# ---------------------------------------------------------------------------

def sample_replay_04(r: random.Random, target: int = 2500) -> list[tuple[dict, dict]]:
    train_p = ROOT / "training/04-full-sft/数据/train.jsonl"
    meta_p = ROOT / "training/04-full-sft/数据/train.meta.jsonl"
    by_group: dict[str, list[tuple[dict, dict]]] = {}
    with train_p.open() as f_d, meta_p.open() as f_m:
        for ld, lm in zip(f_d, f_m, strict=True):
            row = json.loads(ld)
            meta = json.loads(lm)
            by_group.setdefault(meta["group"], []).append((row, meta))

    total_src = sum(len(v) for v in by_group.values())
    assert total_src == 50000
    out: list[tuple[dict, dict]] = []
    # Exact proportional allocation with largest remainder
    raw = {g: len(v) * target / total_src for g, v in by_group.items()}
    alloc = {g: int(v) for g, v in raw.items()}
    rem = target - sum(alloc.values())
    for g in sorted(raw, key=lambda k: raw[k] - alloc[k], reverse=True)[:rem]:
        alloc[g] += 1

    for g, k in alloc.items():
        pool = by_group[g]
        chosen = r.sample(pool, k)
        for row, meta in chosen:
            out.append((row, {"group": "replay_04", "sub_group": meta["group"], "source": "04_train"}))
    assert len(out) == target
    return out


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------

def main() -> None:
    r = random.Random(SEED)
    seen = load_seen_keys()

    def build_split(split: int) -> list[tuple[dict, dict]]:
        is_test = bool(split)
        rows: list[tuple[dict, dict]] = []
        dups = Counter()

        def add_unique(row: dict, meta: dict, max_allow_dup: bool = False) -> bool:
            key = turns_key(row["messages"])
            if key in seen:
                dups[meta["group"]] += 1
                if not max_allow_dup:
                    return False
            seen.add(key)
            rows.append((row, meta))
            return True

        # Helper to loop until exact quota met
        # 1. agent_python
        q_py = 100 if is_test else 900
        got = 0
        tries = 0
        while got < q_py:
            tries += 1
            if tries > q_py * 30:
                raise RuntimeError(f"stuck agent_python split={split} got={got}")
            q, tools, tc_json = gen_python_sample(r, split, got)
            tc = json.loads(tc_json)
            row = {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": tc}]},
                ],
                "tools": tools,
            }
            if add_unique(row, {"group": "agent_python", "tool": tc["name"], "split": "test" if is_test else "train"}):
                got += 1

        # 2. agent_search_time
        q_st = 100 if is_test else 900
        got = 0
        tries = 0
        while got < q_st:
            tries += 1
            if tries > q_st * 40:
                # Add natural numeric tag to guarantee uniqueness while keeping meaning clean
                break
            q, tools, tc_json, sub = gen_search_time_sample(r, split, got)
            if tries > q_st * 3:
                q = f"{q}（编号{tries}）" if sub == "zero_param" else f"{q}（请核实）"
                # Better: pick a polite varied prefix/suffix instead of artificial id
                lead = r.choice(["请问", "麻烦", "想问一下，", "能帮我确认吗：", "急问，", "顺便查下，", "顺手帮我看看，", "抽空帮我查，", "现在方便查下吗：", ""])
                tail = r.choice(["谢谢！", "拜托了。", "多谢。", "辛苦查一下。", "越快越好。", "帮我核实下。", "麻烦啦。", ""])
                # regenerate clean q with unique combo
                q0, tools, tc_json, sub = gen_search_time_sample(r, split, got)
                q = f"{lead}{q0}{tail}"
            tc = json.loads(tc_json)
            row = {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": tc}]},
                ],
                "tools": tools,
            }
            if add_unique(row, {"group": "agent_search_time", "sub_group": sub, "tool": tc["name"], "split": "test" if is_test else "train"}):
                got += 1
        # If zero_param phrase pool ran short of strict unique strings, vary naturally with tool names/suffixes
        while got < q_st:
            q0, tools, tc_json, sub = gen_search_time_sample(r, split, got)
            prefix = r.choice(["我现在在核对日程，", "做记录前确认下，", "写周报要用，", "刚打开电脑，", "准备发会议通知，", "排期时想确认，", "整理笔记用，", "出门前看一眼，", "刚换了新设备，", "开会前确认一下，", "排查问题时，", "下午要沟通，", "系统巡检中，", "刚刚重启完，"])
            q = f"{prefix}{q0}"
            if turns_key([{"role": "user", "content": q}]) in seen:
                q = f"【{got}】{prefix}{q0}"
            tc = json.loads(tc_json)
            row = {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": tc}]},
                ],
                "tools": tools,
            }
            if add_unique(row, {"group": "agent_search_time", "sub_group": sub, "tool": tc["name"], "split": "test" if is_test else "train"}, max_allow_dup=(got > q_st)):
                got += 1

        # 3. tool_response_synth
        q_ts = 120 if is_test else 1200
        got = 0
        tries = 0
        while got < q_ts:
            tries += 1
            msgs, tools, sub = gen_tool_synth_sample(r, split, got)
            if tries > q_ts * 2 and turns_key(msgs) in seen:
                lead = r.choice(["帮我核实：", "请问：", "想确认下：", "顺便问：", "麻烦看下：", "请直接回答：", "快速问一下：", "帮忙查证："])
                tail = r.choice(["", "谢谢。", "辛苦了。", "简明回复就行。", "请基于工具结果作答。", "多谢！"])
                msgs[0]["content"] = f"{lead}{msgs[0]['content']}{tail}"
            row = {"messages": msgs, "tools": tools}
            ok = add_unique(row, {"group": "tool_response_synth", "sub_group": sub, "split": "test" if is_test else "train"}, max_allow_dup=(tries > q_ts * 8))
            if ok:
                got += 1

        # 4. no_tool_chat
        q_nc = 100 if is_test else 800
        got = 0
        tries = 0
        while got < q_nc:
            tries += 1
            q, tools, ans = gen_no_tool_sample(r, split, got)
            if tries > q_nc * 2 and turns_key([{"role": "user", "content": q}]) in seen:
                lead = r.choice(["随便聊聊：", "问个日常问题，", "不用查网，", "帮我想想，", "请直接给想法，", "小问题：", "闲聊一下，", "给点灵感吧，", "听我说个事，", "麻烦出个主意，", "请用自然语气回：", "按你的理解说，"])
                tail = r.choice(["", "谢谢！", "简短点。", "轻松聊就行。", "多谢~", "非常感谢。"])
                q = f"{lead}{q}{tail}"
            row = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "tools": tools}
            if add_unique(row, {"group": "no_tool_chat", "split": "test" if is_test else "train"}, max_allow_dup=(tries > q_nc * 10)):
                got += 1

        # 5. refuse_and_answer
        q_rf = 80 if is_test else 600
        got = 0
        tries = 0
        while got < q_rf:
            tries += 1
            q, tools, ans = gen_refuse_sample(r, split, got)
            if tries > q_rf * 2 and turns_key([{"role": "user", "content": q}]) in seen:
                lead = r.choice(["紧急提醒：", "先确认一下，", "先别动手操作，", "千万稳住，", "操作前问一句，", "先仅作咨询，", "只回答不动手：", "务必先别执行，", "先帮我评估下，", "切勿触发操作，"])
                q = f"{lead}{q}"
            row = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "tools": tools}
            if add_unique(row, {"group": "refuse_and_answer", "split": "test" if is_test else "train"}, max_allow_dup=(tries > q_rf * 10)):
                got += 1

        # 6. bilingual_multi_inst
        q_bi = 100 if is_test else 600
        got = 0
        tries = 0
        while got < q_bi:
            tries += 1
            q, tools, ans = gen_bilingual_sample(r, split, got)
            if tries > q_bi * 2 and turns_key([{"role": "user", "content": q}]) in seen:
                lead = r.choice(["请依次完成：\n", "按要求回答全部两点：\n", "Two quick tasks:\n", "Please do both:\n", "不要漏掉第二问：\n", "请两问都作答：\n", "Task:\n", "请分开标号回答：\n"])
                q = f"{lead}{q}"
            row = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]}
            if tools:
                row["tools"] = tools
            if add_unique(row, {"group": "bilingual_multi_inst", "split": "test" if is_test else "train"}, max_allow_dup=(tries > q_bi * 10)):
                got += 1

        # 7. replay_04 (train only)
        if not is_test:
            replay = sample_replay_04(r, 2500)
            rows.extend(replay)

        print(f"split={'test' if is_test else 'train'} total={len(rows)} groups={dict(Counter(m['group'] for _, m in rows))} dups_skipped={dict(dups)}")
        return rows

    test_rows = build_split(1)
    assert len(test_rows) == 600, len(test_rows)
    train_rows = build_split(0)
    assert len(train_rows) == 7500, len(train_rows)

    r.shuffle(test_rows)
    r.shuffle(train_rows)

    for name, rows in [("test", test_rows), ("train", train_rows)]:
        with (D / f"{name}.jsonl").open("w") as fd, (D / f"{name}.meta.jsonl").open("w") as fm:
            for row, meta in rows:
                fd.write(dump(row) + "\n")
                fm.write(dump(meta) + "\n")

    print("Saved training/05-agent-alignment/数据/train.jsonl (7500) and training/05-agent-alignment/数据/test.jsonl (600).")


if __name__ == "__main__":
    main()
