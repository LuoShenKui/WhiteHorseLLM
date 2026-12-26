"""Independent follow-up on the validation-approved subset. No further training."""
import json
import random
import sys
from pathlib import Path
from .engine import BASE, load_pair, evaluate, write_json
from .merge import apply_delta, combine, delta, export_model
from .tasks import question, examples, SIZES


def confirm(run):
    root = run / "confirmation"
    routes = json.loads((run/"routes.json").read_text())
    keep = [t for t,v in routes.items() if v != "base"]
    for task in keep:
        seen = {p for split in SIZES for p,a in examples(run/"data",task,split)}
        rng = random.Random("confirm-20261220:"+task)
        rows = []
        while len(rows) < 600:
            p,a,_ = question(task, rng)
            p = f"[{task.upper()}] {p}"
            if p in seen or (task=="t5" and a != len(rows)%2):
                continue
            seen.add(p)
            rows.append({"messages":[{"role":"user","content":p},{"role":"assistant","content":str(a)}]})
        rng.shuffle(rows)
        directory = root / "data" / task
        directory.mkdir(parents=True, exist_ok=True)
        (directory/"test.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    updates = [delta(run/routes[t]) for t in keep]
    merged, stats = combine(updates,0.5,1.0)
    model,tok = apply_delta(BASE,merged)
    folder = root/"白马模型-三任务"
    info = export_model(model,folder,"T3-T5 TIES")
    del model, merged, updates
    scores = {}
    for task in keep:
        model,tok = load_pair(BASE,run/routes[task])
        scores.update(evaluate(model,tok,root,"iso",[task]))
        del model
    model,tok = load_pair(folder)
    fused = evaluate(model,tok,root,"accepted",keep)
    del model
    model,tok = load_pair(run/"TIES-v1")
    all_fused = evaluate(model,tok,root,"all",keep)
    write_json(root/"results.json",dict(iso=scores,accepted=fused,all=all_fused,model=info,merge=stats))


if __name__=="__main__":
    confirm(Path(sys.argv[1]))
