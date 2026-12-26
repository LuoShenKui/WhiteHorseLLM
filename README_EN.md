# WhiteHorseLLM · White Horse

[**Download on Hugging Face · QYQAI/WhiteHorse-0.8B**](https://huggingface.co/QYQAI/WhiteHorse-0.8B) · [中文](README.md) · [Release notes](docs/RELEASE.md) · [Training](docs/TRAINING.md) · [Security](docs/SECURITY.md)

WhiteHorseLLM is a continual learning research project named after Gongsun Long’s *White Horse Dialogue*. We ask two questions about small models. Does a new skill survive a change in wording? Which previously correct answers become wrong?

**Research preview v0.1** covers stages 01–05. WhiteHorse-0.8B v2 builds on Qwen3.5-0.8B for Chinese intent recognition, extraction and tool-use decisions. This repository contains code, reports and scoring records. The full BF16 checkpoint is available on Hugging Face. Production use has not been validated.

## Continual learning experiments and lessons

**Fixed-budget replay improved retention, but rewording still exposed failures.** We assess acquisition, retention and transfer separately. Each verdict applies to the goal in that row. These in-house cases are for reference only.

| Experiment | Direction and method | Observed result | Lesson | Verdict |
|---|---|---|---|---|
| [01·1A](research/01-continual-learning/runs/20261220-093522/whr_mve_report.md) | Merge five independent LoRA updates with TIES at fixed model size. | The backbone stayed at 494,032,768 parameters. No adapters were needed at inference. | Check model size and retention independently. | **Passed** |
| [01·1B](research/01-continual-learning/runs/20261220-093522/whr_mve_report.md) | Target 95% retention of mean isolated performance after merging. | Mean accuracy fell from 61.2% to 42.7%, retaining 69.77%. | Only three tasks passed in isolation. Verify acquisition before attributing losses to merging. | **Failed** |
| [01·1C](research/01-continual-learning/runs/20261220-093522/whr_mve_report.md) | Learn base conversion after merging and retest five older tasks. | Old scores gained 4.60 points, but the new task reached only 11.5%. | Retention alone cannot establish learning when acquisition fails. | **Failed** |
| [01·2A](research/01-continual-learning/runs/round2/报告.md) | Switch to a learnable date task without replay. | Dates reached 600/600. Tagged coordinate accuracy fell from 89.33% to 77.17%. | Inspect each old task for losses hidden by the mean. | **Partial progress** |
| [01·2B](research/01-continual-learning/runs/round2/报告.md) | Compare ground-truth replay with added KL distillation using the same checkpoint, 250 cases and 125 steps. | KL added 0.50 points with a 95% interval of −0.5 to +1.6. | We kept ground-truth replay because the extra gain was uncertain. | **Inconclusive** |
| [01·3A](research/01-continual-learning/runs/round3/报告.md) | Replace 20% of date examples with replay while holding both runs at 300 steps. | Both reached 100% on dates. Old exact matches rose from 87.44% to 93.39%. | The benefit persisted without the extra 75 steps. | **Progress** |
| [01·3B](research/01-continual-learning/runs/round3/报告.md) | Learn ten tasks, replaying 120 old examples twice per update. Compare against isolation, merging and replay. | Original-prompt content scores were 92.10% vs 62.15%. Replay lost 3.06 points from initial acquisition at task ten. | Keep the fixed pool. One alert cannot establish its limit, and the pipelines differed in several ways. | **Progress** |
| [01·3C](research/01-continual-learning/docs/第三轮结论.md) | Rephrase instructions on 2,000 cases while keeping inputs and answers fixed. | Replay fell from 92.10% to 32.55% on content. Paired balance problems fell from 69% to 0% with both directions correct. | Include unfamiliar wording and opposing rules in retention tests. | **Failed** |
| [05 Follow-up](evaluation/05.md) | Continue v1 with 5,000 new examples and 2,500 replay examples. Retest matched cases. | Tool-response synthesis rose from 27/120 to 113/120. Unwanted call markers rose from 0/100 to 4/100. | Track critical behaviors separately. Without a control trained only on new data, the effect of replay remains unclear. | **Partial progress** |
| [07-A](research/07-learned-updates/) | Train a small network F to update weights. | 75.52% after reversal vs 75.00% for SGD. XOR scored 49.71%. | Transfer was limited to similar rules. | **Partial progress** |
| [07-B](research/07-learned-updates/) | Compare occasional noise with real change. | On the same disputed cases, F corrected 71.45% under change and wrongly altered 26.12% under noise. | Count both repairs and damage. | **Partial progress** |
| [07-C](research/07-learned-updates/) | Clear temporary memory at random in training. | The extra loss after a reset fell from 2.04 to 0.10 points. | Keep the readout weights. | **Progress** |
| [07-D](research/07-learned-updates/) | Learn four tasks and reverse one. | With overlapping features, the loss on the other three grew from 0.66 to 7.76 points. | Shared features exposed interference. | **Failed** |
| [07-E](research/07-learned-updates/) | Delay one assessment. | The revised task gained 29.82 points. The four-task mean gained only 0.87. | Other tasks absorbed the loss. | **Failed overall** |

[07-A to 07-E report in Chinese](research/07-learned-updates/) · [PDF](research/07-learned-updates/docs/WhiteHorse-07-report.pdf) · [Results](research/07-learned-updates/results.csv)

Stage 07 used small networks in a separate study. We paused this approach after the four-task mean fell short of SGD. The next question is whether the model overwrote an old rule or temporarily lost access to it.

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

## Experiments and lessons learned

Each row links to its report. Test sets and scoring vary across experiments. Compare scores within each experiment.

| Experiment | Method | Key result | Lesson |
|---|---|---|---|
| [01.1 Merging](research/01-continual-learning/runs/20261220-093522/whr_mve_report.md) | Train five LoRAs separately, merge dense updates with TIES and compare sequential LoRA. | Mean score fell from 61.2% in isolation to 42.7% merged. Sequential LoRA scored 57.3%. | Check acquisition before measuring merge loss. A fixed parameter count offers no guarantee of retention. |
| [01.2 Distillation](research/01-continual-learning/runs/round2/报告.md) | Replay the same 250 cases for 125 steps from the same checkpoint, with or without teacher KL. | KL added 0.50 percentage points, with a 95% interval of −0.5 to +1.6. | The gain was uncertain. We kept ground-truth replay to avoid teacher inference. |
| [01.3 Step budget](research/01-continual-learning/runs/round3/报告.md) | Train on dates for 300 steps, replacing 20% of new examples with replay in one arm. | Both scored 100% on dates. Old exact matches rose from 87.44% to 93.39% with replay. | Replay helped at equal steps. Track new and old exposures separately. |
| [01.3 Ten tasks](research/01-continual-learning/runs/round3/报告.md) | Train each pipeline for 3,000 steps and rephrase the same 2,000 cases. | Replay and isolation plus merging scored 92.10% and 62.15% on content, falling to 32.55% and 20.60% on paraphrases. | Test retention and rewording separately. Training order also differed, limiting attribution to TIES. |
| [02 Baseline](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Freeze 0.5B and compare correct examples, mismatched examples and explicit rules. | Only 1, 0 and 3 correct out of 1,620 per condition. | Even explicit rules were hard. Test reading, copying and execution before drawing conclusions about induction. |
| [02 Difficulty ladder](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Evaluate 0.5B and 4B on matched L0–L5 cases with and without spaces. | Spacing raised explicit swaps on 0.5B from 30/240 to 126/240. Example-based swaps stayed at 0/240. | Spacing helped execution. Inferring the rule needs a separate probe. |
| [02 Induction](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Hold out entire position mappings, tune 0.5B using LoRA with two seeds and compare stock 4B. | Both runs scored 480/480 on spaced letters. Stock 4B scored 111/120 on three-letter reversal. | The small model met a narrow target. These cross-generation results cannot rank general capability. |
| [02 Transfer](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Rephrase prompts with fixed examples, then vary symbols and rule families. | At least 93.12% across three new templates. Required reorders scored 0/16 each on joined letters, digits and Chinese characters. | Test wording, representation and rule changes separately. Transfer depended on representation. |
| [02 Self-assessment](research/02-rule-induction/docs/白马模型WHR-02结项报告.pdf) | Record predictions first, then test six categories with a 16/20 pass threshold. | All three models predicted six passes. The base and two adapters passed 0, 1 and 1 categories. | Verify claimed skills using independent behavior tests. |
| [03 Base comparison](research/03-lora-finetuning/原始横评/报告.md) | Give stock Qwen3.5 0.8B and 2B the same 200 Chinese cases. | 77 and 101 strict passes. Both scored 0/20 on prohibited calls. | Score required calls, missing fields and prohibitions separately. |
| [03 LoRA pilot](research/03-lora-finetuning/白马首训/报告.md) | Freeze the base and tune the last block with LoRA on 5,000 examples. | All 60 complete requests triggered clarification. General exact match lost 7.5 points. | Tracking only unwanted calls rewards constant clarification. We retired the adapter and checked required calls too. |
| [04 WhiteHorse v1](evaluation/04.md) | Fine-tune the original 0.8B language backbone on 50,000 examples for 16,620 steps. | Exact calls rose from 110/160 to 158/160. Older probes went from 134/200 to 133/200. | Run general probes alongside targeted tests. Both data and trainable scope changed. |
| [05 WhiteHorse v2](evaluation/05.md) | Continue v1 for 3,255 steps on 5,000 new and 2,500 replay examples. | Tool-response synthesis rose from 27/120 to 113/120. Unwanted markers rose from 0/100 to 4/100. | Replay left regressions. Check authorization and confirmation before execution. |
| [05 Release review](evaluation/README.md) | Compare short answers and choices on 100 old questions across the base, v2 and quantized variants. | BF16 gained 20 and lost 16 against the base. 8-bit and 4-bit scored 140/200 and 129/200. | The net gain of four masked 16 regressions. Retest each quantized model. |

Stages [04](training/04-full-sft/) and [05](training/05-agent-alignment/) each trained 752,393,024 language parameters directly. Vision and multi-token prediction stayed frozen. Neither stage used the stage 03 adapter.

## Run without weights

From the repository root with Python 3.11, recount saved decisions and test the text-only preview. Both commands run offline with the standard library. Neither starts training or dispatches tools.

```bash
python3 evaluation/summary.py
python3 examples/agent_demo.py --self-test
```

Original project code uses [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream models and external data.
