"""Run from WHLLM. All assets are local. Date conversion replaces the old T6."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import datetime as dt
import random
import json
from pathlib import Path

import mlx.core as mx
from whr.engine import BASE, load_pair, train, attach, save_adapter, evaluate, write_json
from whr.tasks import examples, OLD
from whr.merge import apply_delta, delta, export_model, fingerprint

src = Path('runs/20261220-093522')
conf = src/'confirmation'
parent = conf/'白马模型-三任务'
out = Path(os.environ.get('WHR_ROUND2','runs/round2'))
tasks = ('t3','t4','t5')


def data(task, split, rows):
    p = out/'data'/task
    p.mkdir(parents=True,exist_ok=True)
    with (p/f'{split}.jsonl').open('w') as f:
        for q,a in rows:
            f.write(json.dumps({'messages':[{'role':'user','content':q},
                                            {'role':'assistant','content':a}]},ensure_ascii=False)+'\n')


def fit(path, label, rows, seed):
    model,tok = load_pair(path)
    attach(model,seed)
    replay = label=='ce'
    info = train(model,tok,rows,125 if replay else 300,seed,label,
                 lr=5e-5 if replay else 1e-4)
    save_adapter(model,out/'adapters'/label)
    write_json(out/f'{label}.json',info)


def main():
    mx.set_cache_limit(512*1024**2)
    out.mkdir(exist_ok=False)
    assert fingerprint(parent)['sha256']==json.loads((conf/'results.json').read_text())['model']['sha256']
    for t in tasks:
        rows=examples(conf/'data',t,'test')
        data(t,'test',rows)
        data(t+'n','test',[(q.removeprefix(f'[{t.upper()}] '),a) for q,a in rows])
    dates=random.Random(902).sample(range(36525),1700)
    rows=[]
    for i in dates:
        d=dt.date(1950,1,1)+dt.timedelta(days=i)
        rows.append((f'把日期{d.year}年{d.month}月{d.day}日转换为DD/MM/YYYY，日、月补齐两位，只输出结果：', d.strftime('%d/%m/%Y')))
    data('date','train',rows[:1000])
    data('date','valid',rows[1000:1100])
    data('date','test',rows[1100:])
    for label,path in [('base',BASE),('before',parent)]:
        m,tok=load_pair(path)
        evaluate(m,tok,out,label,['date'])
        del m
    passed=True
    for label,path,seed in [('solo',BASE,61),('increment',parent,62),('replica',parent,63)]:
        fit(path,label,rows[:1000],seed)
        m,tok=load_pair(path,out/'adapters'/label)
        valid=evaluate(m,tok,out,label,['date'],'valid')
        passed &= valid['date']>=90
        evaluate(m,tok,out,label,['date'])
        del m
    if passed:
        m,tok=apply_delta(parent,delta(out/'adapters/increment'))
        info=export_model(m,out/'白马模型-第二轮','T3-T5 + date')
        assert info['topology']==fingerprint(parent)['topology']
        del m
        m,tok=load_pair(out/'白马模型-第二轮')
        evaluate(m,tok,out,'after',['date',*tasks,*(t+'n' for t in tasks)])
        del m
    for t in tasks:
        m,tok=load_pair(BASE,src/'adapters'/f'iso_{t}')
        evaluate(m,tok,out,'iso',[t+'n'])
        del m
    m,tok=load_pair(parent)
    evaluate(m,tok,out,'before',[t+'n' for t in tasks])
    del m
    buffer=[row for t in OLD for row in examples(src/'data',t,'train')[:50]]
    data('buffer','train',buffer)
    for t in OLD:
        data('r'+t,'test',examples(src/'data',t,'test'))
    fit(src/'TIES-v1','ce',buffer,48)
    m,tok=apply_delta(src/'TIES-v1',delta(out/'adapters/ce'))
    evaluate(m,tok,out,'ce',['r'+t for t in OLD])


if __name__=='__main__':
    main()
