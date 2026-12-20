"""Qwen2.5-0.5B training and free-running evaluation on MLX."""
import json
import math
import random
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.tuner import linear_to_lora_layers

from .tasks import examples
from .grading import grade

BASE = Path(".cache/Qwen2.5-0.5B-Instruct")
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0,
        "keys": [f"self_attn.{k}_proj" for k in "qkvo"]}
LAYERS = 16
BATCH = 4
MAX_TOKENS = 24


def log(event, **details):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(stamp, event, json.dumps(details, ensure_ascii=False), flush=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_pair(path=BASE, adapter=None):
    mx.clear_cache()
    return load(str(path), adapter_path=str(adapter) if adapter else None, trust_remote_code=False)


def attach(model, seed):
    mx.random.seed(seed)
    model.freeze()
    linear_to_lora_layers(model, LAYERS, LORA)


def save_adapter(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(folder / "adapters.safetensors"), weights)
    write_json(folder / "adapter_config.json", {"fine_tune_type": "lora",
               "num_layers": LAYERS, "lora_parameters": LORA})


def prompt_ids(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=True, add_generation_prompt=True)


def evaluate(model, tok, run, stage, tasks, split="test", *, grade_fn=grade):
    model.eval()
    results = {}
    folder = run / "predictions" / stage
    folder.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        start = time.monotonic()
        rows = examples(run / "data", task, split)
        prompts = [prompt_ids(tok, q) for q, _ in rows]
        out = batch_generate(model, tok, prompts, max_tokens=MAX_TOKENS,
                             prefill_batch_size=16, completion_batch_size=32,
                             return_token_ids=True)
        correct = formatted = meaning = 0
        with (folder / f"{task}.{split}.jsonl").open("w") as f:
            for i, ((question, gold), pred, tokens) in enumerate(zip(rows, out.texts, out.token_ids, strict=True)):
                truncated = len(tokens) >= MAX_TOKENS
                match = not truncated and pred.strip() == gold
                correct += int(match)
                row = dict(id=i, prompt=question, gold=gold, prediction=pred, truncated=truncated, correct=match)
                row.update(grade_fn(task, gold, pred, truncated))
                formatted += row["format_ok"]
                meaning += row["content_ok"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        results[task] = 100 * correct / len(rows)
        log("评测", stage=stage, split=split, task=task, correct=correct, total=len(rows),
            accuracy=results[task], format_pct=100*formatted/len(rows),
            content_pct=100*meaning/len(rows), seconds=round(time.monotonic() - start, 2))
    return results


def encode(tok, rows):
    return [(prompt_ids(tok, prompt), tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])
            for prompt, answer in rows]


def pack(samples, length, width):
    # Right padding is strictly after every supervised token. Targets start at
    # len(prompt)-1 because each hidden state predicts the following token.
    inputs = np.zeros((len(samples), length), dtype=np.int32)
    positions = np.zeros((len(samples), width), dtype=np.int32)
    targets = np.full_like(positions, -1)
    for i, (p, a) in enumerate(samples):
        inputs[i, :len(p) + len(a) - 1] = p + a[:-1]
        positions[i, :len(a)] = np.arange(len(p)-1, len(p)+len(a)-1)
        targets[i, :len(a)] = a
    return mx.array(inputs), mx.array(positions), mx.array(targets)


def answer_logits(model, inputs, positions):
    # Qwen2.5-0.5B ties its output projection to the input embedding.
    h = model.model(inputs)
    h = h[mx.arange(inputs.shape[0])[:, None], positions]
    return model.model.embed_tokens.as_linear(h).astype(mx.float32)


def loss(model, inputs, positions, targets):
    logits = answer_logits(model, inputs, positions)
    mask = targets >= 0
    ce = nn.losses.cross_entropy(logits, mx.maximum(targets, 0))
    return (ce * mask).sum() / mask.sum()


def train(model, tok, rows, steps, seed, stage, *, full=False, lr=None):
    model.train()
    if lr is None:
        lr = 1e-5 if full else 1e-4
    opt = (optim.Adafactor(lr, relative_step=False, scale_parameter=False)
           if full else optim.Adam(lr, bias_correction=True))
    grad_fn = nn.value_and_grad(model, loss)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(inputs, positions, targets):
        cost, grad = grad_fn(model, inputs, positions, targets)
        opt.update(model, grad)
        return cost

    data = encode(tok, rows)
    length = max(len(p) + len(a) - 1 for p, a in data)
    width = max(len(a) for p, a in data)
    rng = random.Random(seed)
    todo = []
    count = sum(t.size for _, t in tree_flatten(model.trainable_parameters()))
    log("训练开始", stage=stage, trainable=count, examples=len(rows), steps=steps, lr=lr,
        optimizer=type(opt).__name__, batch=BATCH, seed=seed, sequence_length=length)
    start = time.monotonic()
    history, window = [], []
    for step in range(1, steps + 1):
        if len(todo) < BATCH:
            todo.extend(rng.sample(range(len(rows)), k=len(rows)))
        ids, todo = todo[:BATCH], todo[BATCH:]
        x, pos, y = pack([data[i] for i in ids], length, width)
        value = update(x, pos, y)
        mx.eval(state, value)
        window.append(value.item())
        if step == 1 or step % 25 == 0 or step == steps:
            mean = sum(window) / len(window)
            if not math.isfinite(mean):
                raise ArithmeticError(f"非有限损失 {stage} / {step}")
            record = dict(step=step, mean_loss=round(mean, 6),
                          seconds=round(time.monotonic() - start, 2),
                          mlx_peak_gb=round(mx.get_peak_memory()/1e9, 3))
            log("训练进度", stage=stage, **record)
            history.append(record)
            window.clear()
    model.eval()
    return {"trainable": count, "steps": steps, "lr": lr, "seed": seed,
            "optimizer": type(opt).__name__, "history": history}
