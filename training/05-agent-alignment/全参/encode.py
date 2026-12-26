"""Tokenize and audit training/05-agent-alignment/数据/{test,train}.jsonl using the Qwen3.5-0.8B chat template."""
from pathlib import Path
import hashlib
import json
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "training/05-agent-alignment/数据"
TOK_DIR = ROOT / ".cache/Qwen3.5-0.8B"
MAX_LEN = 768


def sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), trust_remote_code=False, local_files_only=True)
    audit: dict = {}

    for key in ("test", "train"):
        src = D / f"{key}.jsonl"
        out = D / f"{key}.tokens"
        tmp = out.with_suffix(".tmp")

        count = 0
        total_tokens = 0
        total_targets = 0
        max_len = 0
        max_tgt = 0
        over_limit = []

        with src.open() as fs, tmp.open("w") as dest:
            for i, line in enumerate(fs):
                r = json.loads(line)
                tools = r.get("tools")
                msgs = r["messages"]
                enc = lambda ms, gen: tok.apply_chat_template(
                    ms,
                    tools=tools,
                    return_dict=False,
                    tokenize=True,
                    enable_thinking=False,
                    add_generation_prompt=gen,
                )
                full = list(enc(msgs, False))
                prompt = list(enc(msgs[:-1], True))

                if full[: len(prompt)] != prompt:
                    raise AssertionError(
                        f"Prefix mismatch in {key} row {i}: "
                        f"len(prompt)={len(prompt)}, len(full)={len(full)}, "
                        f"prompt[-5:]={prompt[-5:]}, full[len(prompt)-5:len(prompt)+5]={full[max(0,len(prompt)-5):len(prompt)+5]}"
                    )
                if full[-2] != tok.eos_token_id:
                    raise AssertionError(
                        f"EOS mismatch in {key} row {i}: full[-4:]={full[-4:]}, eos={tok.eos_token_id}"
                    )

                seq = full[:-1]
                seq_len = len(seq)
                tgt_len = seq_len - len(prompt)
                if tgt_len <= 0:
                    raise AssertionError(f"Empty target in {key} row {i}")
                if seq_len > MAX_LEN:
                    over_limit.append((i, seq_len))

                total_tokens += seq_len
                total_targets += tgt_len
                if seq_len > max_len:
                    max_len = seq_len
                if tgt_len > max_tgt:
                    max_tgt = tgt_len

                dest.write(json.dumps([len(prompt), seq], separators=(",", ":")) + "\n")
                count += 1
                if i % 2000 == 0:
                    print(key, i, flush=True)

        if over_limit:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{key} has {len(over_limit)} rows > {MAX_LEN} tokens: {over_limit[:10]}")

        tmp.replace(out)
        audit[key] = {
            "count": count,
            "sha256": sha256(src),
            "tokens_sha256": sha256(out),
            "total_tokens": total_tokens,
            "total_targets": total_targets,
            "max_len": max_len,
            "max_target_len": max_tgt,
            "avg_len": round(total_tokens / count, 1),
        }
        print(f"OK {key}: {audit[key]}", flush=True)

    (D / "审计.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print("Wrote training/05-agent-alignment/数据/审计.json", flush=True)


if __name__ == "__main__":
    main()
