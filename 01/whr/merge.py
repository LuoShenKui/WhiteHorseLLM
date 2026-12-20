"""Merge effective updates, never the separately factored A and B."""
import hashlib
import json
import math
import shutil
import struct

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .engine import BASE, load_pair, log, write_json


def delta(folder):
    cfg = json.loads((folder / "adapter_config.json").read_text())
    weights = mx.load(str(folder / "adapters.safetensors"))
    scale = cfg["lora_parameters"]["scale"]
    keys = sorted(w.removesuffix(".lora_a") for w in weights if w.endswith(".lora_a"))
    if not keys or len(keys) * 2 != len(weights):
        raise ValueError(f"不完整的 LoRA 权重 {folder}")
    # MLX stores A[in, r], B[r, out], linear weight[out, in].
    return {k+".weight": np.asarray((scale * weights[k+".lora_b"].T.astype(mx.float32))
                                   @ weights[k+".lora_a"].T.astype(mx.float32)) for k in keys}


def trim(update, density):
    if not 0 < density <= 1:
        raise ValueError(density)
    if density == 1:
        return update
    mags = np.concatenate([np.abs(v).ravel() for v in update.values()])
    k = int(mags.size * density)
    mags.partition(mags.size - k)
    threshold = mags[-k]
    return {key: np.where(np.abs(x) >= threshold, x, 0) for key, x in update.items()}


def combine(updates, density, scale):
    if any(d.keys() != updates[0].keys() for d in updates):
        raise ValueError("适配器作用层不一致")
    values = [trim(d, density) for d in updates] if density is not None else updates
    merged = {}
    conflicts = active = 0
    for key in values[0]:
        w = np.stack([d[key] for d in values])
        if density is None:
            merged[key] = w.mean(axis=0) * scale
            continue
        direction = np.sign(w.sum(axis=0))
        aligned = w * direction > 0
        summed = np.where(aligned, w, 0).sum(axis=0)
        count = np.maximum(aligned.sum(axis=0), 1).astype(np.float32)
        merged[key] = scale * summed / count
        conflicts += int(((w.min(axis=0) < 0) & (w.max(axis=0) > 0)).sum())
        active += int((w != 0).any(axis=0).sum())
    return merged, dict(density=density, scale=scale, conflicts=conflicts, active=active)


def apply_delta(path, update):
    model, tok = load_pair(path)
    params = dict(tree_flatten(model.parameters()))
    changes = []
    for key, d in update.items():
        old = params[key]
        if d.shape != old.shape or not np.isfinite(d).all():
            raise ValueError(key)
        new = (old.astype(mx.float32) + mx.array(d)).astype(old.dtype)
        changes.append((key, new))
    model.load_weights(changes, strict=False)
    mx.eval(model.parameters())
    return model, tok


def fingerprint(folder):
    path = folder / "model.safetensors"
    with path.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    shapes = {k: (v["shape"], v["dtype"]) for k, v in header.items()}
    topology = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    count = sum(math.prod(shape) for shape, _ in shapes.values())
    return dict(parameters=count, tensors=len(shapes), topology=topology,
                weight_bytes=path.stat().st_size, sha256=digest)


def export_model(model, folder, variant):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["LICENSE", "tokenizer.json", "tokenizer_config.json", "merges.txt",
                 "vocab.json", "generation_config.json"]:
        shutil.copyfile(BASE / name, folder / name)
    config = json.loads((BASE / "config.json").read_text())
    config.update(_name_or_path="白马模型", whr_variant=variant)
    write_json(folder / "config.json", config)
    weights = dict(tree_flatten(model.parameters()))
    if any("lora_" in k for k in weights):
        raise ValueError("导出前必须合入所有增量")
    mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata={"format": "pt"})
    info = fingerprint(folder)
    info["variant"] = variant
    write_json(folder / "whr.json", info)
    (folder / "README.md").write_text(
        f"# 白马模型 · WHR-01\n\n{variant}。名称取自《公孙龙子·白马论》的“白马非马”。\n\n"
        "基于 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 的本地研究权重。"
        "已对规则任务做监督微调并融合权重。保留原始分词器与 Apache-2.0 许可。"
        "推理不加载外部适配器。研究样本，未经通用能力或上线验收。\n")
    log("独立主干已写入", folder=str(folder), **info)
    return info
