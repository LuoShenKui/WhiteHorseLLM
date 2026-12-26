"""Fixed comparisons and validation-only promotion decisions."""
import gc
import json
import time

import mlx.core as mx

from .engine import BASE, attach, evaluate, load_pair, log, save_adapter, train, write_json
from .merge import apply_delta, combine, delta, export_model, fingerprint
from .tasks import OLD, TASKS, examples

STEPS = 300
MIN_SCORE = 80
MIN_GAIN = 5


def assess(model, tok, run, label, tasks=TASKS):
    return {s: evaluate(model, tok, run, label, tasks, s) for s in ("valid", "test")}


def baseline(run):
    model, tok = load_pair()
    return {"model": fingerprint(BASE), **assess(model, tok, run, "base")}


def sequential(run, seed, full):
    kind = "full" if full else "seq"
    model, tok = load_pair()
    if full:
        model.unfreeze()
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())
    else:
        attach(model, seed)
    records = {}
    for i, task in enumerate(OLD):
        label = f"{kind}_{task}"
        rows = examples(run / "data", task, "train")
        info = train(model, tok, rows, STEPS, seed+i, label, full=full)
        if not full:
            save_adapter(model, run / "adapters" / label)
        scores = evaluate(model, tok, run, label, OLD[:i+1])
        records[task] = {"training": info, "test": scores}
        write_json(run / "curves" / f"{label}.json", records[task])
        gc.collect()
        mx.clear_cache()
    return records


def isolate(run, seed, task, base):
    model, tok = load_pair()
    attach(model, seed)
    rows = examples(run / "data", task, "train")
    label = f"iso_{task}"
    info = train(model, tok, rows, STEPS, seed, label)
    folder = run / "adapters" / label
    save_adapter(model, folder)
    del model
    model, tok = load_pair(BASE, folder)
    scores = assess(model, tok, run, label, [task])
    commit = scores["valid"][task] >= max(MIN_SCORE, base["valid"][task])
    route = str(folder.relative_to(run)) if commit else "base"
    log("提交" if commit else "回滚", task=task, route=route)
    return {"training": info, "route": route, **scores}


def merge(run, density, scale, label, folder=None):
    updates = [delta(run / "adapters" / f"iso_{t}") for t in OLD]
    merged, stats = combine(updates, density, scale)
    del updates
    log("增量合并", stage=label, **stats)
    model, tok = apply_delta(BASE, merged)
    del merged
    result = {"merge": stats}
    if folder:
        result["model"] = export_model(model, folder, label)
        del model
        model, tok = load_pair(folder)
    return {**result, **assess(model, tok, run, label)}


def new_skill(run, seed, source, folder, label, parent, replay=False):
    model, tok = load_pair(source)
    attach(model, seed)
    rows = examples(run / "data", "t6", "train")
    if replay:
        for t in OLD:
            rows.extend(examples(run / "data", t, "train")[:50])
    steps = STEPS if not replay else STEPS + 75
    info = train(model, tok, rows, steps, seed, label)
    adapter = run / "adapters" / label
    save_adapter(model, adapter)
    del model
    model, tok = apply_delta(source, delta(adapter))
    spec = export_model(model, folder, label)
    del model
    model, tok = load_pair(folder)
    scores = assess(model, tok, run, label)
    before, after = parent["valid"], scores["valid"]
    accepted = (after["t6"] >= max(MIN_SCORE, before["t6"]+MIN_GAIN)
                and sum(before[t]-after[t] for t in OLD)/len(OLD) < 3)
    return {"training": info, "model": spec, "accepted": accepted, **scores}


def stage(run, name, function, *args):
    path = run / "stages" / f"{name}.json"
    if path.exists():
        log("读取已完成阶段", stage=name)
        return json.loads(path.read_text())
    start = time.monotonic()
    log("阶段开始", stage=name)
    result = function(run, *args)
    result["seconds"] = round(time.monotonic() - start, 3)
    write_json(path, result)
    log("阶段结束", stage=name, seconds=result["seconds"])
    gc.collect()
    mx.clear_cache()
    return result
