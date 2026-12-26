"""Low-memory full-language-parameter Stage-2 SFT starting from WhiteHorse-0.8B v1.

Uses Adafactor with BF16 error feedback, gradient checkpointing, and chunked gated-delta scan.
"""
from pathlib import Path
import json
import random
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models import qwen3_5
from mlx_lm.tuner.trainer import grad_checkpoint
import delta

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
DATA = D.parent / "数据"
BASE = ROOT / "training/04-full-sft/WhiteHorse-0.8B"

mx.set_cache_limit(96 * 1024**2)
mx.set_memory_limit(7 * 1024**3)


def init():
    m, tok = load(str(BASE), lazy=True)
    m.unfreeze()
    m.train()
    weights = dict(tree_flatten(m.trainable_parameters()))
    assert len(weights) == 320 and all("language_model.model." in k for k in weights)
    assert m.language_model.args.tie_word_embeddings
    qwen3_5.gated_delta_update = delta.update
    grad_checkpoint(m.layers[0])
    return m


def batches(split="train"):
    path = DATA / (split + ".tokens")
    with path.open("rb") as f:
        rows = []
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            pre, x = json.loads(line)
            rows.append((offset, len(x) - 1, len(x) - pre))
    # Group nearby lengths, then shuffle batches. All target tokens retained.
    r = random.Random(521)
    r.shuffle(rows)
    rows.sort(key=lambda x: (x[1] // 32, x[2] // 16))
    out = []
    batch = []
    n = 0
    maxlen = 0
    for pos, length, width in rows:
        if batch and ((len(batch) + 1) * max(length, maxlen) > 1200 or n + width > 190 or len(batch) >= 8):
            out.append(batch)
            batch = []
            n = 0
            maxlen = 0
        batch.append(pos)
        n += width
        maxlen = max(maxlen, length)
    if batch:
        out.append(batch)
    r.shuffle(out)
    return out


def pack(f, offsets):
    rows = []
    for p in offsets:
        f.seek(p)
        rows.append(json.loads(f.readline()))
    L = ((max(len(x) - 1 for _, x in rows) + 31) // 32) * 32
    x = np.zeros((len(rows), L), np.int32)
    pos = []
    targets = []
    factor = []
    for i, (pre, row) in enumerate(rows):
        x[i, : len(row) - 1] = row[:-1]
        pos.extend(range(i * L + pre - 1, i * L + len(row) - 1))
        targets.extend(row[pre:])
        factor.extend([1 / (len(row) - pre) / len(rows)] * (len(row) - pre))
    return mx.array(x), mx.array(pos), mx.array(targets), mx.array(factor)


def ce(weight, h, y, f):
    logits = (h @ weight.T).astype(mx.float32)
    return mx.sum(nn.losses.cross_entropy(logits, y) * f)


def loss(m, x, pos, y, f):
    h = m.model(x)
    h = h.reshape(-1, h.shape[-1])[pos]
    w = m.model.embed_tokens.weight
    return ce(w, h, y, f)


@mx.compile
def factor_step(w, g, err, r, c, lr, b):
    g = g.astype(mx.float32).reshape(w.shape[0], -1)
    sq = g * g + 1e-30
    r = r + b * (mx.mean(sq, axis=1) - r)
    c = c + b * (mx.mean(sq, axis=0) - c)
    u = (
        g
        * mx.rsqrt(mx.maximum(r / mx.maximum(mx.mean(r), 1e-30), 1e-30))[:, None]
        * mx.rsqrt(mx.maximum(c, 1e-30))
    )
    u = u / mx.maximum(1.0, mx.sqrt(mx.mean(u * u)))
    accum = w.astype(mx.float32) + (err.astype(mx.float32) - lr * u.reshape(w.shape))
    new = accum.astype(w.dtype)
    return new, (accum - new).astype(w.dtype), r, c


@mx.compile
def vector_step(w, g, err, r, lr, b):
    g = g.astype(mx.float32)
    r = r + b * (g * g + 1e-30 - r)
    u = g * mx.rsqrt(mx.maximum(r, 1e-30))
    u = u / mx.maximum(1.0, mx.sqrt(mx.mean(u * u)))
    accum = w.astype(mx.float32) + (err.astype(mx.float32) - lr * u)
    new = accum.astype(w.dtype)
    return new, (accum - new).astype(w.dtype), r


def apply(model, grads, states, step, rate):
    lr = mx.array(rate, mx.float32)
    b = mx.array(step ** (-0.8), mx.float32)
    weights = dict(tree_flatten(model.parameters()))
    flat = dict(tree_flatten(grads))
    grads.clear()
    grads = flat
    assert weights.keys() == grads.keys()
    pending = []
    for key in sorted(weights, key=lambda k: weights[k].size):
        w = weights[key]
        g = grads.pop(key)
        block = 8192 if w.shape[0] > 32768 else w.shape[0]
        parts = []
        for start in range(0, w.shape[0], block):
            name = key + "_" + str(start)
            a = w[start : start + block]
            d = g[start : start + block]
            err = states.get("e." + name)
            if err is None:
                err = mx.zeros_like(a)
            r = states.get("r." + name)
            if r is None:
                r = mx.zeros((a.shape[0],))
            if a.ndim == 1:
                val, e, r = vector_step(a, d, err, r, lr, b)
            else:
                c = states.get("c." + name)
                if c is None:
                    c = mx.zeros((a.size // a.shape[0],))
                val, e, r, c = factor_step(a, d, err, r, c, lr, b)
                states["c." + name] = c
                pending.append(c)
            parts.append(val)
            states["e." + name] = e
            states["r." + name] = r
            pending.extend([val, e, r])
            if len(pending) >= 48 or block == 8192:
                mx.eval(pending)
                pending = []
        weights[key] = parts[0] if len(parts) == 1 else mx.concatenate(parts)
        if len(parts) > 1:
            mx.eval(weights[key])
    mx.eval(pending)
    model.update(tree_unflatten(list(weights.items())))
