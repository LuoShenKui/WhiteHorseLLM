"""Post-hoc check using only modules that passed validation."""
import json
import sys
from pathlib import Path

from .engine import BASE, evaluate, write_json
from .merge import apply_delta, combine, delta


def check(run):
    routes = json.loads((run/"routes.json").read_text())
    keep = [k for k,v in routes.items() if v != "base"]
    if not keep:
        return
    updates = [delta(run / routes[t]) for t in keep]
    merged, stats = combine(updates, 0.5, 1.0)
    model, tok = apply_delta(BASE, merged)
    scores = evaluate(model, tok, run, "accepted", keep)
    write_json(run/"accepted.json", {"test": scores, "merge": stats})


if __name__ == "__main__":
    check(Path(sys.argv[1]))
