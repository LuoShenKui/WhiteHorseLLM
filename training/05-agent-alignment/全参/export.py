"""Export full HF layout for WhiteHorse-0.8B-v2 including unchanged visual and MTP tensors."""
import json
import shutil
import sys
import tempfile
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from train import BASE, D, EXPECTED_TRAIN_ROWS, ck, sha


def export(out: Path):
    orig = BASE / "model.safetensors"
    state, info = mx.load(str(ck), return_metadata=True)
    cfg = json.loads(info["config"])
    assert sha(orig) == cfg["base"]
    if "--check" not in sys.argv:
        assert cfg["step"] == cfg["steps"] and cfg["seen"] == EXPECTED_TRAIN_ROWS
    out.mkdir(parents=True, exist_ok=True)
    weights = mx.load(str(orig))
    count = 0
    for key in list(weights):
        if not key.startswith("model.language_model."):
            continue
        arr = state[key.replace("model.language_model.", "language_model.model.")]
        if key.endswith("conv1d.weight"):
            arr = arr.moveaxis(1, 2)
        if key.endswith(
            (
                ".input_layernorm.weight",
                ".post_attention_layernorm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
            )
        ) or key == "model.language_model.norm.weight":
            arr = arr.astype(mx.float32) - 1
        assert arr.shape == weights[key].shape
        weights[key] = arr.astype(weights[key].dtype)
        count += 1
    assert count == 320
    tmp = out / "model.tmp.safetensors"
    mx.save_safetensors(str(tmp), weights, metadata={"format": "pt"})
    tmp.replace(out / "model.safetensors")
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        shutil.copy2(BASE / f, out / f)
    (out / "generation_config.json").write_text(json.dumps(dict(do_sample=False, eos_token_id=248044)))
    del weights, state
    m, tok = load(str(out))
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "你好"}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    scores = m(mx.array([ids]))[0, -1]
    assert mx.all(mx.isfinite(scores)).item()
    manifest = dict(
        training=cfg,
        sha256=sha(out / "model.safetensors"),
        text_tensors=count,
        verified_reload=True,
    )
    (out / "训练记录.json").write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)


if __name__ == "__main__":
    if "--check" in sys.argv:
        cache_dir = D.parents[2] / ".cache"
        with tempfile.TemporaryDirectory(dir=str(cache_dir)) as path:
            export(Path(path))
    else:
        export(D.parent / "WhiteHorse-0.8B-v2")
