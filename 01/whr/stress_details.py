"""Attribution diagnostics, without relaxing the original scoring contract."""
import csv
from .stress_metrics import TASKS, predictions, parse, PAIRS


def errors(root,arm,task,split):
    rows=predictions(root,arm+'_t12',task,split)
    counts=[0]*4
    for r in rows:
        value,_=parse(task,r['prediction'].strip())
        if r['correct']:
            bucket=0
        elif r['content_ok']:
            bucket=1
        elif value is None or r['truncated']:
            bucket=3
        else:
            bucket=2
        counts[bucket]+=1
    return counts


def write_errors(root):
    with (root/'errors.csv').open('w',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['组别','模板','任务','严格正确','仅格式错误','可解析内容错','无法解析或截断'])
        for arm in ['er','ties']:
            for split in ['test','probe']:
                for task in TASKS:
                    writer.writerow([arm,split,task,*errors(root,arm,task,split)])
