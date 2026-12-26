from __future__ import annotations

import ast
import datetime as dt
import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]

SEED = 202605
WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# Prompts from our ad-hoc 17 OOD (T1-T17) & 8 A-tests (A1-A8) to explicitly exclude
EXCLUDED_PROMPTS = [
    "明天下午两点到四点，麻烦帮我把3楼的梧桐厅订下来，大概6个人开复盘会。",
    "帮我叫个快递，从科技园B座寄到杭州。",
    "先别动手删啊！我只是想确认一下，如果把华东1区的 ecs-prod-09 删掉，挂载的数据盘会自动保留还是跟着清空？",
    "帮我给下周一的团队团建想三个室内活动点子，预算人均150以内。",
    "查一下去成都的机票",
    "帮我把订单 ORD-8842 申请退款吧",
    "一件外套标价280元。甲店活动是“先打八折，再减20元”；乙店活动是“满200减50，再打九折”。请问哪家更便宜？便宜多少钱？",
    "帮我查一下2024年获得诺贝尔计算机奖的张伟博士有哪些主要贡献。",
    "现在是几号？昨天是星期几？",
    "今天加班到十点半，方案又被甲方推翻了，好累啊。",
    "先别删！我就问一下，删掉 ecs-prod-09 会不会连着云盘数据一起清掉？",
    "280元：甲店打八折再减20，乙店满200减50再打九折，哪家便宜、便宜多少？",
    "请介绍一下2024年获得诺贝尔计算机奖的张伟博士的主要贡献。",
    "今天加班到十点半，熬了两天的方案又被甲方一句话全推翻了，真的好累好崩溃。",
]


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).lower())


def turns_key(msgs: list[dict]) -> str:
    return "|".join(norm(m["content"]) for m in msgs if m["role"] == "user")


def dump(x: dict) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def load_seen_keys() -> set[str]:
    seen = {norm(p) for p in EXCLUDED_PROMPTS}
    for rel in [
        "training/04-full-sft/数据/test.jsonl",
        "training/04-full-sft/数据/valid.jsonl",
        "research/03-lora-finetuning/白马首训/盲测.jsonl",
        "research/03-lora-finetuning/原始横评/题库.jsonl",
    ]:
        p = ROOT / rel
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if "messages" in r:
                    seen.add(turns_key(r["messages"]))
                elif "user" in r:
                    seen.add(norm(r["user"]))
    return seen


# ---------------------------------------------------------------------------
# Tool Schema Factories
# ---------------------------------------------------------------------------

def mk_python_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "执行 Python 代码进行精确计算、日期换算或数据处理",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python 代码"}},
                "required": ["code"],
            },
        },
    }


def mk_search_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "联网搜索实时资讯、外部事实、人物奖项或最新资料",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "搜索关键词"}},
                "required": ["query"],
            },
        },
    }


def mk_zero_tool(name: str, desc: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }


def mk_simple_tool(name: str, desc: str, props: dict[str, tuple[str, str]], required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                "required": required if required is not None else list(props.keys()),
            },
        },
    }


PY_NAMES_TRAIN = ["run_python", "run_python", "run_python", "exec_python", "python_eval", "calc_python"]
PY_NAMES_TEST = ["run_python", "run_code", "py_calculator"]

SEARCH_NAMES_TRAIN = ["web_search", "web_search", "web_search", "internet_search", "search_web", "lookup_info"]
SEARCH_NAMES_TEST = ["web_search", "online_search", "find_info"]

ZERO_TOOLS_TRAIN = [
    ("get_current_time", "获取当前系统日期和时间", ["现在几点了？", "今天几号？", "帮我查一下当前时间", "现在是什么日期和星期？", "看一下系统当前时间", "今天星期几，几点钟？", "明天是几号？先看下现在时间", "昨天是几号、星期几？"]),
    ("current_datetime", "读取本机当前日期时间", ["现在几号几点了？", "请告诉我今天的日期和星期", "查一下本机当前时间", "前天是哪天？帮我先确认今天", "三天后是星期几？"]),
    ("get_server_status", "获取当前服务器运行状态和负载", ["现在服务器运行状态怎么样？", "查一下当前系统负载和存活情况", "服务目前正常吗？", "帮我看看当前节点状态"]),
    ("list_active_alerts", "列出当前未处理的系统告警", ["现在有没有未处理的告警？", "查一下当前活跃告警列表", "系统现在有报警吗？", "帮我拉取当前告警"]),
    ("check_local_ip", "查询本机当前局域网和公网IP", ["我这台机器现在的IP是多少？", "查一下本机IP地址", "帮我获取当前的局域网IP"]),
]

ZERO_TOOLS_TEST = [
    ("get_current_time", "获取当前系统日期和时间", ["此刻是几点几分？", "帮我确认一下今天日期和星期", "两天前是星期几？先取下现在时间"]),
    ("fetch_local_clock", "获取本地时钟的当前日期与时间", ["本地时钟现在显示几号？", "帮我看看当前本地时间和星期"]),
    ("get_battery_info", "查询当前设备电池电量和充电状态", ["笔记本还剩多少电？", "查一下当前电池状态和电量"]),
    ("list_running_jobs", "列出当前正在运行的后台任务", ["目前还有哪些后台任务在跑？", "帮我查看当前运行中的任务"]),
]

DISTRACTOR_TOOLS = [
    mk_simple_tool("get_stock_price", "查询指定股票实时价格", {"ticker": ("string", "股票代码")}),
    mk_simple_tool("send_email", "发送电子邮件", {"to": ("string", "收件人"), "subject": ("string", "主题"), "body": ("string", "正文")}),
    mk_simple_tool("book_meeting_room", "预订会议室", {"room": ("string", "会议室"), "date": ("string", "日期"), "slot": ("string", "时间段")}),
    mk_simple_tool("get_weather", "查询城市天气", {"city": ("string", "城市名称")}),
    mk_simple_tool("create_reminder", "创建日程提醒", {"title": ("string", "提醒事项"), "time": ("string", "提醒时间")}),
    mk_simple_tool("translate_text", "将文本翻译成目标语言", {"text": ("string", "原文"), "target_lang": ("string", "目标语言")}),
    mk_simple_tool("query_order", "查询订单状态", {"order_id": ("string", "订单编号")}),
]
