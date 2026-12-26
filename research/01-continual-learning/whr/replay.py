"""Additional controls, separate from the predeclared primary comparison."""
import json

from .engine import attach, examples, load_pair, save_adapter, train, write_json
from .experiment import assess, merge, stage
from .merge import apply_delta, delta
from .tasks import OLD

REPLAY = 50


def replay(run, seed, source, with_t6):
    rows = [row for t in OLD for row in examples(run / "data", t, "train")[:REPLAY]]
    if with_t6:
        label = "t6_replay"
        fresh = examples(run / "data", "t6", "train")
        # Match T6's original 1,200 presentations and add exactly 300 old
        # presentations without increasing the 250-example unique buffer.
        import random
        r = random.Random(seed)
        rows += [row for i in range(len(OLD)) for row in rows[i*REPLAY:i*REPLAY+10]]
        rows += fresh + r.sample(fresh, 200)
        steps = 375
    else:
        label = "ce"
        steps = 125
    model, tok = load_pair(source)
    attach(model, seed)
    info = train(model, tok, rows, steps, seed, label, lr=1e-4 if with_t6 else 5e-5)
    folder = run / "adapters" / label
    save_adapter(model, folder)
    del model
    model, tok = apply_delta(source, delta(folder))
    return {"training": info, "unique_old": REPLAY*len(OLD), **assess(model, tok, run, label)}


def supplements(run, seed, v1):
    # The two primary models already persist on disk. These comparisons only
    # need the small deltas and the same parent to reproduce a fused model.
    stage(run, "ties_alt", merge, 0.7, 1.2, "ties_alt")
    stage(run, "ce", replay, seed+6, v1, False)
    stage(run, "t6_replay", replay, seed+5, v1, True)
    groups = {"before_t6": ["ties", "mean", "ties_alt", "ce"], "after_t6": ["t6", "t6_replay"]}
    choice = {}
    for group, keys in groups.items():
        scores = {k: json.loads((run / "stages" / f"{k}.json").read_text())["valid"] for k in keys}
        tasks = OLD if group == "before_t6" else (*OLD, "t6")
        means = {k: sum(s[t] for t in tasks)/len(tasks) for k, s in scores.items()}
        choice[group] = {"validation_means": means, "highest": max(means, key=means.get)}
    write_json(run / "selection.json", choice)
