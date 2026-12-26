"""Offline request preview. Outputs are untrusted text only."""
import argparse
import json
import os
import re
from pathlib import Path

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "执行 Python 代码进行精确数学计算、获取当前日期时间（如 datetime.date.today() / datetime.now()）、日期换算（配合 timedelta）或数据处理，返回标准输出",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "要执行的 Python 代码"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "使用互联网搜索引擎查询实时资讯、未知事实、人物奖项或最新资料",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "搜索关键词"}},
                "required": ["query"],
            },
        },
    },
]


def preview(text):
    match = re.fullmatch(
        r"<tool_call>\s*<function=(run_python|web_search)>\s*"
        r"<parameter=(code|query)>([^<>]+)</parameter>\s*</function>\s*</tool_call>",
        text.strip(),
    )
    if not match:
        return {"text": text}
    name, field, value = match.groups()
    if field != {"run_python": "code", "web_search": "query"}[name] or not value.strip():
        return {"text": text}
    return {"proposed": name, "arguments": {field: value.strip()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--query")
    args = parser.parse_args()
    if args.self_test:
        payload = "raise SystemExit(42)"
        call = f"<tool_call><function=run_python><parameter=code>{payload}</parameter></function></tool_call>"
        assert preview(call) == {"proposed": "run_python", "arguments": {"code": payload}}
        for bad in (call + call, call.replace("code", "query"), call[:-1], "extra" + call):
            assert preview(bad) == {"text": bad}
        print("Preview checks passed")
        return
    if not args.model or not args.query:
        parser.error("supply --model LOCAL_DIRECTORY and --query TEXT")
    path = args.model.resolve()
    if not (path / "model.safetensors").is_file() or any(path.rglob("*.py")):
        parser.error("expected local safetensors directory without Python modules")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from mlx_lm import generate, load
    model, tokenizer = load(str(path), tokenizer_config={"trust_remote_code": False},
                            trust_remote_code=False)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.query}], tools=AGENT_TOOLS,
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    result = generate(model, tokenizer, prompt=prompt, max_tokens=160, verbose=False)
    print(json.dumps(preview(result), ensure_ascii=True))


if __name__ == "__main__":
    main()
