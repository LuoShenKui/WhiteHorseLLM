# WhiteHorseLLM · White Horse

[中文](README.md) · [Release notes](docs/RELEASE.md) · [Training](docs/TRAINING.md) · [Security](docs/SECURITY.md)

WhiteHorseLLM is a continual learning research project named after Gongsun Long’s *White Horse Dialogue*. We ask two questions about small models. Does a new skill survive a change in wording? Which previously correct answers become wrong?

**Research preview v0.1** covers stages 01–05. WhiteHorse-0.8B v2 builds on Qwen3.5-0.8B for Chinese intent recognition, extraction and tool-use decisions. This repository contains code, reports and scoring records. Weights and adapters are withheld. Production use has not been validated.

## A regression worth checking

Consider “Don’t cancel it yet. I only want to know whether I’d get a refund.” The order should remain intact. On 100 cancellation, prohibition and correction cases, v1 emitted no tool-call markers. v2 emitted four. Applications need independent authorization and confirmation checks.

**These results come from our own cases. They are for reference only and do not constitute a broad benchmark.** Counts use matched inputs. Some checks rely on keywords, format or syntax.

| In-house cases | Base 0.8B | v1 | v2 |
|---|---:|---:|---:|
| Intent | 125/160 | 160/160 | 160/160 |
| Extraction | 44/120 | 104/120 | 105/120 |
| Function, arguments and format match | 110/160 | 158/160 | 158/160 |
| Missing-field clarification heuristic | 0/100 | 100/100 | 100/100 |
| Unwanted call markers, lower is better | 76/100 | 0/100 | 4/100 |
| Time questions after a tool response | 10/20 | 2/20 | 13/20 |

[Three-way results](evaluation/05.md) · [Scoring and template overlap](evaluation/README.md). Exact matches on older general questions rose from 134/200 to 138/200, with 16 previously correct responses lost. These observations cannot establish zero forgetting, autonomous learning or reliability in the wild.

## Research history

| Stage | Finding or method |
|---|---|
| [01 Continual learning](research/01-continual-learning/README.md) | Fixed-budget replay scored 92.10% on original prompts across ten tasks and 32.55% on paraphrases. |
| [02 Rule induction · report](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Position mappings transferred on spaced letters. Joined letters, digits and Chinese characters remained difficult. |
| [03 LoRA pilot](research/03-lora-finetuning/白马首训/报告.md) | All 60 complete requests triggered clarification. We retired this branch. |
| [04 Full language fine-tuning](training/04-full-sft/) | 50,000 examples over 16,620 steps from the original Qwen3.5-0.8B produced v1. |
| [05 Tool use and dialogue](training/05-agent-alignment/) | 5,000 new examples plus 2,500 replay examples over 3,255 steps from v1 produced v2. |

Stages 04 and 05 each trained 752,393,024 language parameters directly. Vision and multi-token prediction stayed frozen. Neither stage used the stage 03 adapter.

## Run without weights

From the repository root with Python 3.11, recount saved decisions and test the text-only preview. Both commands run offline with the standard library. Neither starts training or dispatches tools.

```bash
python3 evaluation/summary.py
python3 examples/agent_demo.py --self-test
```

Original project code uses [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream models and external data.
