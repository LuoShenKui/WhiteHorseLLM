"""CPU-only paired audit of round two predictions. No model access."""
import os
import json
import re
from pathlib import Path

import numpy as np
from .tasks import examples, OLD
from .analysis import predictions

SRC=Path('runs/20261220-093522')
CONF=SRC/'confirmation'
RUN=Path(os.environ.get('WHR_ROUND2','runs/round2'))
TASKS=('t3','t4','t5')


def parse(task, text):
    text=text.strip()
    if task=='t3':
        m=re.fullmatch(r'(age|price|score|level)\s*(>=|<=|!=|=|>|<)\s*(\d+)', text, re.I)
        return (m[1].lower(),m[2],int(m[3])) if m else None
    if task=='t4':
        if text.startswith('(') and text.endswith(')'):
            text=text[1:-1].strip()
        m=re.fullmatch(r'(-?\d+)\s*,\s*(-?\d+)',text)
        return (int(m[1]),int(m[2])) if m else None
    if task=='t5':
        return text if text in ('0','1') else None
    return text


def classify(task,row):
    if row['truncated']:
        return 'unparsed'
    if row['prediction'].strip()==row['gold']:
        return 'exact'
    pred=parse(task,row['prediction'])
    if pred is None:
        return 'unparsed'
    return 'format' if pred==parse(task,row['gold']) else 'wrong'


def audit(path,label,task,split='test'):
    rows=predictions(path,label,task,split)
    assert [(x['prompt'],x['gold']) for x in rows]==examples(path/'data',task,split)
    states=np.array([classify(task.removesuffix('n'),r) for r in rows])
    assert (states=='exact').tolist()==[r['correct'] for r in rows]
    return states


def compare(x,y):
    return {'lost':int((x & ~y).sum()),'gained':int((~x & y).sum()),
            'change_pp':round(float(y.mean()-x.mean())*100,3)}


def breakdown(a):
    return {key:int((a==key).sum()) for key in ('exact','format','wrong','unparsed')}


def interval(a,b,ratio=False):
    rng=np.random.default_rng(921)
    n=a.shape[1]
    aa=np.zeros(5000)
    bb=np.zeros(5000)
    for x,y in zip(a,b,strict=True):
        idx=rng.integers(0,n,(5000,n))
        aa+=x[idx].sum(axis=1)
        bb+=y[idx].sum(axis=1)
    values=100*bb/aa if ratio else 100*(bb-aa)/a.size
    return np.percentile(values,[2.5,97.5]).round(3).tolist()


def prior():
    return {task:{s:breakdown(audit(SRC,s,task)) for s in ('ties','t6')} for task in TASKS}


def matrix(stage,tagged):
    if tagged and stage in ('before','iso'):
        return np.array([audit(CONF,'accepted' if stage=='before' else 'iso',t) for t in TASKS])
    return np.array([audit(RUN,stage,t if tagged else t+'n') for t in TASKS])


def summarize():
    result={'previous':prior()}
    for t in TASKS:
        original=examples(CONF/'data',t,'test')
        assert original==examples(RUN/'data',t,'test')
        assert [(p[5:],a) for p,a in original]==examples(RUN/'data',t+'n','test')
    for tagged in (True,False):
        group={}
        arrays={}
        for stage in ('iso','before','after'):
            a=matrix(stage,tagged)
            group[stage]=[breakdown(row) for row in a]
            arrays[stage]=a=='exact'
        iso,x,y=arrays.values()
        group['retention']=round(100*x.sum()/iso.sum(),3)
        group['retention_ci']=interval(iso,x,True)
        group['after_vs_iso']=round(100*y.sum()/iso.sum(),3)
        group['change']=compare(x,y)
        group['change_ci']=interval(x,y)
        group['changes']=[compare(i,j) for i,j in zip(x,y)]
        result['tagged' if tagged else 'untagged']=group
    result['tag_effect']={}
    for stage in ('iso','before','after'):
        a,b=(matrix(stage,v)=='exact' for v in (True,False))
        result['tag_effect'][stage]={**compare(a,b),'ci':interval(a,b)}
    result['date']={s:int((audit(RUN,s,'date')=='exact').sum())
                    for s in ('base','before','solo','increment','replica','after')}
    result['valid']={s:int((audit(RUN,s,'date','valid')=='exact').sum())
                     for s in ('solo','increment','replica')}
    assert examples(RUN/'data','buffer','train')==[row for t in OLD for row in examples(SRC/'data',t,'train')[:50]]
    for t in OLD:
        assert examples(RUN/'data','r'+t,'test')==examples(SRC/'data',t,'test')
    if (RUN/'predictions/kl').exists():
        a,b=[np.array([audit(RUN,s,'r'+t)=='exact' for t in OLD]) for s in ('ce','kl')]
        result['replay']={'ce':a.sum(axis=1).tolist(),'kl':b.sum(axis=1).tolist(),
                          'kl_minus_ce':compare(a,b),'ci':interval(a,b)}
    else:
        result['replay']={'ce':[int((audit(RUN,'ce','r'+t)=='exact').sum()) for t in OLD]}
    (RUN/'paired.json').write_text(json.dumps(result,indent=2,default=float)+'\n')
    return result


if __name__=='__main__':
    print(summarize())
