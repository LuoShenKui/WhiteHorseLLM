"""Offline audit. Compute every reported rate directly from paired predictions."""
from collections import Counter
from statistics import mean
from .analysis import read, predictions
from .grading import grade, parse
from .stress_data import SECOND, TASKS, PAIRS, examples, pool

KEYS=('correct','format_ok','content_ok')


def score(root,label,t,split='test',source=None):
    rows=predictions(source or root,label,t,split if not source else 'test')
    assert [(x['prompt'],x['gold']) for x in rows]==examples(root/'data',t,split)
    for row in rows:
        pred=row['prediction']
        cut=row['truncated']
        g=grade(t,row['gold'],pred,cut)
        assert row['correct']==(not cut and pred.strip()==row['gold'])
        if 'format_ok' in row:
            assert all(row[k]==g[k] for k in g)
        row.update(g)
    return {k:100*sum(x[k] for x in rows)/len(rows) for k in KEYS}


def control(root):
    return {s:[score(root,s,t,'control',None if s=='control' else SECOND)
               for t in ['date','t3','t4','t5']] for s in ['after','control','date_replay']}


def label(arm,t):
    return 'shared_t3' if t=='t3' else arm+'_'+t


def curves(root,arm):
    matrix=[]
    history=[]
    for i,t in enumerate(TASKS):
        name=label(arm,t)
        receipt=root/'stages'/f'{name}.json'
        if not receipt.exists():
            break
        stats=read(receipt)
        steps=read(root/'training'/f'{name}.json')['steps']
        if i:
            old=examples(root/'data',t,'replay')
            assert old==pool(root,i)*2 and len(Counter(old))==120
            if arm=='ties':
                steps+=read(root/'training'/f'repair_{t}.json')['steps']
        assert steps==300
        row=[score(root,name,k) for k in TASKS[:i+1]]
        assert [x['correct'] for x in row]==list(stats['scores'].values())
        matrix.append(row)
        item={'task':t,'seconds':stats['seconds']}
        for key in KEYS:
            avg=mean(x[key] for x in row)
            item[key]={'avg':avg,'new':row[i][key]}
            if i:
                drop=mean(matrix[j][j][key]-row[j][key] for j in range(i))
                peak=mean(max(r[j][key] for r in matrix[j:])-row[j][key] for j in range(i))
                last=mean(a[key]-b[key] for a,b in zip(matrix[-2],row))
                item[key].update(drop=drop,peak=peak,last=last)
        history.append(item)
    result=dict(matrix=matrix,history=history)
    if len(matrix)==10:
        result['probe']=[score(root,name,t,'probe') for t in TASKS]
        for split in ['test','probe']:
            conflicts=[]
            for left,right in PAIRS:
                same=hits=count=both=0
                for a,b in zip(predictions(root,name,left,split),predictions(root,name,right,split),strict=True):
                    if a['gold']==b['gold']:
                        continue
                    count+=1
                    x,y=[parse(t,r['prediction'].strip())[0] if not r['truncated'] else None
                         for t,r in [(left,a),(right,b)]]
                    u,v=[parse(t,r['gold'])[0] for t,r in [(left,a),(right,b)]]
                    same+=int(x is not None and x==y)
                    hits+=int(x==v)+int(y==u)
                    both+=int(x==u and y==v)
                conflicts.append(dict(pair=left+'/'+right,n=count,other=hits,same=same,both=both))
            result['pairs_'+split]=conflicts
    return result
