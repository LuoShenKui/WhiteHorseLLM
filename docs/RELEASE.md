# WhiteHorseLLM v0.1 · Research preview

[中文首页](../README.md) · [English overview](../README_EN.md) · [Safety](SECURITY.md)

## 发布范围

v0.1 是仓库材料的版本号。v1、v2 指两次语言主干微调的本地模型。01 保留三轮研究档案，02 保留结项报告，03 记录 LoRA 失败案例，04、05 提供数据生成、训练、导出和评测代码。历史报告中的路径按当时目录记录。

**成绩来自自有案例，不是大范围测试，仅供参考。** [04 报告](../evaluation/04.md)记录首次训练后的结果，[05 报告](../evaluation/05.md)记录三方同题对照。[评测说明](../evaluation/README.md)给出未评分项、模板重叠和旧题回退。程序未验证真实外部工具执行成功率。

本次不分发模型、量化文件、恢复点、适配器、外部语料或完整训练集。已发布的自建问题和判分记录将来应作为回归案例使用，新的泛化结论需要另备盲测。发布整理只重建数据、核对记录和验证离线示例，未重新训练。

## Release scope

v0.1 identifies this research archive. v1 and v2 identify local training outputs. Stages 01–03 document earlier experiments, including a report-only archive for stage 02 and a failed LoRA pilot. Stages 04–05 include generators, trainers, exporters and evaluators.

**Results are from in-house cases, for reference only. No broad benchmark or end-to-end tool execution study was conducted.** Public cases should be used for regression checks. Future generalization claims require fresh held-out cases. Packaging did not retrain the models. Weights, quantized files, checkpoints, adapters, external corpora and complete training sets are excluded.

## 本地训练记录 · Local run provenance

| Run | Examples | Steps | Seed | Audit | Completion |
|---|---:|---:|---:|---|---|
| 04 → v1 | 50,000 | 16,620 | 421 | [04](../evaluation/04-audit.json) | [04](../evaluation/04-run.json) |
| 05 → v2 | 7,500 | 3,255 | 521 | [05](../evaluation/05-audit.json) | [05](../evaluation/05-run.json) |

本地 BF16 权重与原始底座逐张量比对，303 个语言张量中有 619,539,524 个标量的位表示改变。可训练参数数目和实际改变的标量数目不同。下列摘要用于识别历史文件，不提供下载。

Local BF16 comparison against the base found bit changes in 619,539,524 scalars across 303 language tensors. The trainable parameter count includes values that remained unchanged. SHA-256 fingerprints identify the local files only.

| File | SHA-256 |
|---|---|
| Original shard | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| v1 BF16 | `d50936c03c9751806cffd45d2b74605dbc54f23a6edd33ee484ab71714c754f7` |
| v2 BF16 | `db6062993ffa3b2471fd8e894be0e690c18aa3c2839081f4156c24c6f3f3476b` |
