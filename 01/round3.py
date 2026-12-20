"""Fixed-budget ER vs independent LoRA + TIES + repair."""
import os
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import time
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from whr.engine import load_pair, attach, train, evaluate, save_adapter, write_json, log, BASE
from whr.merge import delta, combine, apply_delta
from whr.grading import grade
from whr.stress_data import make, pool, examples, TASKS, FIRST, SECOND, write

root=Path(os.environ.get('WHR_ROUND3','runs/round3'))
parent=FIRST/'confirmation/白马模型-三任务'


def learn(model,tok,label,rows,seed):
    attach(model,seed)
    result=train(model,tok,rows,len(rows)//4,seed,label)
    save_adapter(model,root/'adapters'/label)
    write_json(root/'training'/f'{label}.json',result)


def add(m,folder):
    d=delta(folder)
    values=dict(tree_flatten(m.parameters()))
    m.load_weights([(k,(values[k].astype(mx.float32)+mx.array(v)).astype(values[k].dtype))
                    for k,v in d.items()],strict=False)
    mx.eval(m.parameters())


def measure(m,tok,label,ts,split='test'):
    return evaluate(m,tok,root,label,ts,split,grade_fn=grade)


def date_control():
    rows=examples(SECOND/'data','date','train')[:960]
    old=[r for t in TASKS[:3] for r in examples(FIRST/'data',t,'train')[:40]]
    for t in TASKS[:3]:
        write(root/'data'/t/'control.jsonl',examples(FIRST/'confirmation/data',t,'test'))
    (root/'data/date').mkdir(exist_ok=True)
    write(root/'data/date/control.jsonl',examples(SECOND/'data','date','test'))
    m,tok=load_pair(parent)
    learn(m,tok,'control',rows+old*2,62)
    del m
    m,tok=apply_delta(parent,delta(root/'adapters/control'))
    measure(m,tok,'control',['date',*TASKS[:3]],'control')


def checkpoint(m,label):
    weights={k:v for k,v in tree_flatten(m.parameters())
             if '.self_attn.' in k and k.endswith('_proj.weight') and int(k.split('.')[2])>=8}
    assert len(weights)==64
    mx.save_safetensors(str(root/f'{label}.safetensors'),weights)


def run(er_only=False):
    mx.set_cache_limit(512*1024**2)
    if not (root/'ready.json').exists():
        make(root)
        write_json(root/'ready.json',dict(start=time.time(),device=mx.device_info(),seed=310))
    if not er_only and not (root/'control.json').exists():
        date_control()
        write_json(root/'control.json',{'done':True})
    for i,t in enumerate(TASKS):
        seed=310+i
        new=examples(root/'data',t,'train')
        old=pool(root,i)*2 if i else []
        if i:
            new=new[:960]
            write(root/'data'/t/'replay.jsonl',old)
        else:
            new+=new[:200]
        assert len(old)+len(new)==1200
        arms=['er'] if er_only else ['er','ties']
        for arm in (arms if i else ['shared']):
            label=f'{arm}_{t}'
            receipt=root/'stages'/f'{label}.json'
            if receipt.exists():
                continue
            start=time.monotonic()
            log('阶段开始',label=label)
            m,tok=load_pair()
            if arm=='er':
                m.load_weights(str(root/'er.safetensors'),strict=False)
            learn(m,tok,label,new+old if arm=='er' else new,seed)
            del m
            if arm=='ties':
                folders=['shared_t3']+['ties_'+k for k in TASKS[1:i+1]]
                merged,stats=combine([delta(root/'adapters'/k) for k in folders],.5,1.)
                m,tok=apply_delta(BASE,merged)
                del merged
                learn(m,tok,'repair_'+t,old,seed+100)
                # Keep only the trained low-rank change, rounded once as in ER.
                m.update_modules(tree_unflatten(
                    [(k,layer.linear) for k,layer in m.named_modules() if hasattr(layer,'lora_a')]))
                add(m,root/'adapters'/('repair_'+t))
            else:
                m,tok=load_pair()
                if i:
                    m.load_weights(str(root/'er.safetensors'),strict=False)
                add(m,root/'adapters'/label)
                stats={}
            scores=measure(m,tok,label,TASKS[:i+1])
            if i==9:
                measure(m,tok,label,TASKS,'probe')
            if arm!='ties' or i==9:
                checkpoint(m,'er' if arm=='shared' else arm)
            del m
            write_json(receipt,dict(scores=scores,merge=stats,seconds=time.monotonic()-start))
            mx.clear_cache()


if __name__=='__main__':
    import sys
    run("--er-only" in sys.argv)
