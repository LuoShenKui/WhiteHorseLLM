# 训练记录与复现 · Training guide

[发布范围与哈希 / Release and hashes](RELEASE.md) · [安全 / Safety](SECURITY.md)

## 环境与输入 · Environment and inputs

04、05 的记录环境为 Apple Silicon Mac mini M4、16 GB 统一内存、Python 3.11、MLX。脚本使用 macOS 内存压力信号，依赖仓库根目录的 .venv。关闭占用大量内存的程序，按阶段串行运行。不要使用 python -O，历史代码依赖断言检查数据及模型摘要。

Run stages sequentially from the repository root on an Apple Silicon Mac. The launchers read macOS memory pressure and append to 全参/任务.log. Keep Python assertions enabled. Use a fresh workspace for a new run. Review package sources, hashes, licenses and input files before use. The commands below assume an audited offline wheel directory with all dependencies.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links /path/to/reviewed-wheels -r requirements.txt
mkdir -p .cache
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

1. [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) revision `2fc06364715b967f1860aea9cf38778875588b17`. Place reviewed files in `.cache/Qwen3.5-0.8B/`. Use config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, model.safetensors.index.json and model.safetensors-00001-of-00001.safetensors. Verify the original shard against the release table.
2. [OpenCSG Fineweb-Edu-Chinese-V2.2](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.2) revision `b9efc64de6d05719b8b25acfdd007f4684e8a36a`, file `sft/1.jsonl`, SHA-256 `07f98de195c9318db7e074ead7c10e19f11e4af8ed133e7d8706b87eb98d4319`. Stage 04 used 1,200 filtered examples and 48,800 locally generated examples. Individual external records have not all been manually verified.

## 04 · 原始底座 → v1

下列命令会在本地写入数据。最后一行才会开始训练、导出并评测。源文件须自行准备并审核，扫描脚本检查文件格式、大小和摘要。The last command starts training, export and evaluation. Stop on any failed check.

```bash
set -e
p=.venv/bin/python
s=training/04-full-sft
"$p" "$s/数据/scan.py" < /path/to/reviewed/sft/1.jsonl
"$p" "$s/数据/filter_text.py"
"$p" "$s/数据/build.py"
"$p" "$s/数据/audit.py"
"$p" "$s/全参/encode.py"
zsh "$s/全参/一键训练.command"
```

## 05 · v1 → v2

保留 04 的数据、审计与 WhiteHorse-0.8B 导出目录。05 要求 v1 文件与历史 SHA-256 完全一致。重新训练可能因环境或数值差异产生不同摘要，此时训练器会停止。请记录新分支的来源并独立评测，不要将历史分数归给新模型。

Keep the generated 04 dataset, audit and v1 export. The stage 05 trainer checks the exact historical v1 digest. A fresh run can differ at the byte level and stop at this check. A different base requires separate provenance and evaluation. This release alone cannot guarantee a bit-identical rerun.

```bash
set -e
p=.venv/bin/python
s=training/05-agent-alignment
"$p" "$s/数据/build_v2.py"
"$p" "$s/全参/encode.py"
zsh "$s/全参/一键训练.command"
```

每阶段在全参目录写入进度、恢复点和完成标记，导出到该阶段目录下的 WhiteHorse-0.8B 或 WhiteHorse-0.8B-v2。已完成目录会跳过训练。比较数据请使用 evaluation 下的审计摘要，训练记录中的 train 字段对应编码后的 token 文件。

Progress, checkpoints and completion markers live under 全参. Existing completion markers skip training. Compare JSONL hashes with evaluation audits. The train field in run records identifies encoded tokens.
