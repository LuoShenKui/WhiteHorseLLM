"""Separately check new-skill acquisition before merging and before repair."""
import mlx.core as mx
from round3 import root, measure, TASKS
from .engine import BASE, load_pair, write_json
from .merge import delta, combine, apply_delta
from .stress_metrics import score


def audit():
    mx.set_cache_limit(512*1024**2)
    checks={}
    folders=[root/'adapters/shared_t3']
    for i,t in enumerate(TASKS[1:],1):
        folder=root/'adapters'/('ties_'+t)
        if not folder.exists():
            break
        folders.append(folder)
        path=root/'audit'/f'{t}.json'
        if path.exists():
            continue
        model,tok=load_pair(BASE,folder)
        measure(model,tok,'solo',[t])
        del model
        merged,_=combine([delta(p) for p in folders],.5,1.)
        model,tok=apply_delta(BASE,merged)
        del merged
        measure(model,tok,'raw',[t])
        del model
        checks[t]={k:score(root,k,t) for k in ['solo','raw','ties_'+t]}
        write_json(path,checks[t])


if __name__=='__main__':
    audit()
