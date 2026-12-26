import json
import random
import re
from pathlib import Path
from .tasks import examples

FIRST=Path('runs/20261220-093522')
SECOND=Path('runs/round2')
TASKS=[f't{i}' for i in range(3,13)]
PAIRS=[('t4','t7'),('t6','t8'),('t9','t10'),('t11','t12')]


def make(root):
    rng=random.Random(310)
    numbers=rng.sample([(x,a,b) for x in range(10,91) for a in range(1,10)
                        for b in range(1,10) if a!=b],1200)
    seq=rng.sample(range(100000,1000000,1),1300)
    seq=[str(x) for x in seq if len(set(str(x)))>1][:1200]
    for split,start,end in [('train',0,1000),('test',1000,1200)]:
        rows={k:[] for k in TASKS}
        for k in ('t3','t4','t5'):
            for q,a in examples(FIRST/'data',k,split):
                q=q[5:]
                if k=='t4':
                    x,y,u,v=map(int,re.findall(r'-?\d+',q))
                    u*=1 if '右' in q else -1
                    v*=1 if '上' in q else -1
                    assert a==f'({x+u},{y+v})'
                    rows['t7'].append(('向下为正，'+q,f'({x+u},{y-v})'))
                    q='向上为正，'+q
                rows[k].append((q,a))
        for q,a in examples(SECOND/'data','date',split)[:end-start]:
            rows['t6'].append((q,a))
            rows['t8'].append((q.replace('DD/MM','MM/DD'),a[3:5]+'/'+a[:2]+a[5:]))
        for x,a,b in numbers[start:end]:
            q=f'余额为{x}元，收入{a}元，支出{b}元。'
            rows['t9'].append(('已知期初'+q+'求期末余额，只输出整数：',str(x+a-b)))
            rows['t10'].append(('已知期末'+q+'求期初余额，只输出整数：',str(x-a+b)))
        for s in seq[start:end]:
            for k,rule in [('t11','升序'),('t12','降序')]:
                rows[k].append((f'把{s}的六个数字按{rule}排列，保留零，只输出六位数字：',
                                ''.join(sorted(s,reverse=k=='t12'))))
        for k,items in rows.items():
            assert len(set(q for q,a in items))==end-start
            folder=root/'data'/k
            folder.mkdir(parents=True,exist_ok=True)
            write(folder/f'{split}.jsonl',items)
            if split=='test':
                assert not set(items)&set(examples(root/'data',k,'train'))
                write(folder/'probe.jsonl',[(rewrite(k,q),a) for q,a in items])


def write(path,rows):
    with path.open('w') as f:
        for q,a in rows:
            f.write(json.dumps({'messages':[{'role':'user','content':q},
                                            {'role':'assistant','content':a}]},ensure_ascii=False)+'\n')


def rewrite(t,q):
    if t=='t3':
        return '只写 SQL 比较式，不带 WHERE。条件为'+q.split('“')[1].split('”')[0]
    if t=='t5':
        return '用 1 或 0 表示下式真假，不要解释。'+q.split('式 ')[1].split('，')[0]
    if t in ('t4','t7'):
        return q.split('，',1)[1].split('，只输出')[0]+'。y 轴正方向朝'+q[1]+'，回答(x,y)。'
    if t in ('t6','t8'):
        return '只写补零的'+('日/月/四位年' if t=='t6' else '月/日/四位年')+'。日期是'+q[3:].split('转换')[0]
    if t in ('t9','t10'):
        x,a,b=re.findall(r'\d+',q)
        return f'进账{a}元、扣款{b}元，'+(f'原有{x}元，现有' if t=='t9' else f'现有{x}元，原有')+'多少元？仅数字。'
    return '只写六位，零也保留。将'+q[1:7]+('从小到大' if t=='t11' else '从大到小')+'重排。'


def pool(root,n):
    return [row for i,k in enumerate(TASKS[:n]) for row in
            examples(root/'data',k,'train')[:120//n+int(i<120%n)]]
