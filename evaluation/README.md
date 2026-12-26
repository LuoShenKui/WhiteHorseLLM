# 如何读这些分数 · Reading the scores

**自有案例，不是大范围测试，仅供参考。 In-house cases only, for reference. No broad benchmark was conducted.**

[04 初测](04.md)与 [05 三方比较](05.md)中的 1,000 条回归案例来自同一套题。05 另有 600 条专项题。子项已计入父项。部分开放题只留样，不计正确率。不要把两份报告或各行分数相加。

[逐题记录](cases.jsonl)每行用 stage 和 id 标识题目。ok、call、capped 依次记录是否通过、出现调用标记、触及长度上限，每个数组按原始、v1、v2 排列。null 代表未判分。运行 `python3 evaluation/summary.py` 只重算统计，不重新推理或独立验证标签。

[评分器](../training/05-agent-alignment/全参/evaluate.py)对正常调用核对函数名、参数和格式。缺参追问检查字段、提示词及是否未调用。禁止类只看调用标记。部分自然语言题仅查长度或关键词。Python 项 100/100 只要求工具、字段和代码语法通过。额外抽象语法树比对与参考代码相符，未执行生成代码。

05 测试用户上下文经规范化未发现与训练集完全重复。将连续数字替换为统一占位符后，Python 有 87/100、工具结果合成有 39/120 与 05 训练问法重合。4 条误调都含不自然的“禁止事情是这样的”拼接，无法据此估计真实误调率。

## 旧题检查 · General regression probe

03 的同一批 100 道问题各测短答和选择。关闭思考，贪心解码，上限 96 token，去首尾空白后严格匹配。该检查单列，不属于 1,600 条专项和回归案例。

| 模型 / Model | 短答 / Short | 选择 / Choice | 合计 / Total |
|---|---:|---:|---:|
| Base | 63 | 71 | 134/200 |
| v1 | 62 | 71 | 133/200 |
| v2 BF16 | 63 | 75 | 138/200 |
| v2 MLX 8-bit | 65 | 75 | 140/200 |
| v2 MLX 4-bit | 57 | 72 | 129/200 |

Base to v2 BF16 gained 20 and lost 16 exact matches across two formats of 100 questions. Quantized variants ran this probe only. These small differences cannot establish a precision ranking.

The 1,000 stage 04 cases are reused in stage 05 alongside 600 additional cases. Subgroups overlap their parents. Each flag array in cases.jsonl uses base, v1, v2 order. Null means unscored. The summary recounts saved flags without inference. Call markers indicate generated text only. Missing-field and open-ended checks use heuristics. The Python metric checks tool selection, fields and syntax. No generated program was executed in this review. After masking digits, 87/100 Python prompts and 39/120 synthesis prompts matched training patterns. All four unwanted calls shared an awkward phrase. Real-world error rates remain unknown.
