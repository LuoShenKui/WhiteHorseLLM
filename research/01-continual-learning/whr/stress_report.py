"""Create the paired tables and machine-readable data for the forgetting plot."""
import os
import json
from pathlib import Path
from statistics import mean

from .stress_metrics import TASKS, KEYS, curves, control

ROOT=Path(os.environ.get('WHR_ROUND3','runs/round3'))
NAMES=['SQL','上正坐标','布尔','日月年','下正坐标','月日年','余额正推','余额反推','升序','降序']
ARMS=['er','ties']
TITLES=['纯重放','隔离 + TIES + 重放']


def table(header,rows):
    return '\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in
                     [header,['---']+['---:']*(len(header)-1),*rows])+'\n'


def triple(row):
    return ' / '.join(f'{row[k]:.2f}' for k in KEYS)


def summary(result):
    lines=['# 白马模型第三轮实验','',
           '## 等步数日期对照','',
           '从第二轮三任务主干出发，沿用种子 62、同一批 600 道日期题及 1,800 道带编号旧题。表内三数依次为严格匹配率、格式合规率、内容正确率，单位均为 %。','']
    rows=[]
    for name,arr in zip(['300 步纯日期','300 步混训','375 步混训'],result['control'].values()):
        rows.append([name,triple(arr[0]),triple({k:mean(a[k] for a in arr[1:]) for k in KEYS})])
    pure,mixed,_=result['control'].values()
    diff=mean(b[KEYS[0]]-a[KEYS[0]] for a,b in zip(pure[1:],mixed[1:]))
    lines+=[table(['方案','日期','旧题均值'],rows),
            f'两个 300 步组分别使用 1,200 次新题与 960 新 + 240 旧。混训相对纯日期的严格旧题均分变化 {diff:+.2f} 点。375 步混训使用 1,200 新 + 300 旧，旧题池由 120 道增至 150 道。375 步组同时改变步数与池容量，无法单独归因。','',
            '## 十任务连续训练','',
            '从同一原始 Qwen2.5-0.5B-Instruct 开始。首项共用一次 300 步训练，后续固定每项 1,200 次呈现。两组各计 3,000 步，使用相同的训练题、重放题和评测题。全部去掉任务编号。','',
            '纯重放在前一主干上用新旧题混训。另一组从原始底座独立学新题 240 步，历次独立模块一起做 TIES，再用旧题修复 60 步。每轮从未修复的独立增量重建，先前修复不累积。比较覆盖合并、训练顺序与历史修复的继承方式，不能仅归因于符号选举。','']
    if min(len(result[k]['history']) for k in ARMS)<10:
        return lines+['实验进行中，以下结果尚未齐全。']
    lines+=['![遗忘曲线](curves.png)','']
    rows=[]
    for arm,title in zip(ARMS,TITLES):
        data=result[arm]
        hist=data['history']
        final=hist[-1]
        alarm=next((x['task'].upper() for x in hist[1:] if x['content_ok']['drop']>=3),'无')
        rows.append([title,triple({k:final[k]['avg'] for k in KEYS}),
                     f"{final['content_ok']['drop']:+.2f}",f"{final['content_ok']['peak']:.2f}",alarm,
                     f"{sum(h['seconds'] for h in hist)/60:.1f}"])
    lines+=[table(['路线','终点严格 / 格式 / 内容 %','相对初学遗忘（点）','相对峰值遗忘（点）','首次告警','分钟'],rows),
            '相对初学遗忘取此前各任务刚学完时的内容正确率减当前值，再求均值。负值表示改善。相对峰值取含当前时点的历史最高分减当前值。首次相对初学遗忘 ≥3 点记为告警。时间含训练、合并和评测，共用首项计入两组。','',
            '### 当轮学习和遗忘','']
    rows=[]
    for i,t in enumerate(TASKS):
        row=[f'{t.upper()} {NAMES[i]}']
        for arm in ARMS:
            h=result[arm]['history'][i]['content_ok']
            row.extend([f"{h['new']:.1f}",f"{h['avg']:.2f}",f"{h['drop']:+.2f}" if i else '—'])
        rows.append(row)
    lines+=[table(['刚学完','ER 新项','ER 均分','ER 遗忘','TIES 新项','TIES 均分','TIES 遗忘'],rows),
            '新项列是该阶段结束后模型的内容正确率，低于 90% 说明当期没有充分学会或没有保留新任务。低起点会压低后续遗忘值，必须结合绝对准确率理解。','',
            '### 终点逐项对照','',
            '每项 200 题。每格为严格 / 格式 / 内容（%）。改写沿用原题输入与真值，只更换指令措辞，独立于主判定。','']
    rows=[]
    for i,t in enumerate(TASKS):
        rows.append([t.upper()+' '+NAMES[i]]+[triple(result[a]['matrix'][-1][i]) for a in ARMS]
                    +[triple(result[a]['probe'][i]) for a in ARMS])
    rows.append(['平均']+[triple({k:mean(x[k] for x in col) for k in KEYS}) for col in
                          [*[result[a]['matrix'][-1] for a in ARMS],*[result[a]['probe'] for a in ARMS]]])
    lines+=[table(['任务','ER','TIES','ER 改写','TIES 改写'],rows),'### 成对规则冲突','',
            '对相同操作数给出两种明确规则。排除两种真值相同的输入。双对率要求两问都答对，反规则率按单问统计输出恰好等于对侧真值的比例。这是可观察的错误模式，不能据此直接断言模型内部发生了路由错误。','']
    rows=[]
    for split in ['test','probe']:
        for x,y in zip(*(result[a]['pairs_'+split] for a in ARMS)):
            rows.append([('原题 ' if split=='test' else '改写 ')+x['pair'],x['n']]+
                        [f"{100*v['both']/v['n']:.1f}% / {50*v['other']/v['n']:.1f}%" for v in (x,y)])
    lines+=[table(['任务对','题对数','ER 双对 / 反规则','TIES 双对 / 反规则'],rows),'### 完整内容正确率矩阵','']
    for arm,title in zip(ARMS,TITLES):
        rows=[[TASKS[i].upper()]+[f"{x['content_ok']:.1f}" for x in row]+['—']*(9-i)
              for i,row in enumerate(result[arm]['matrix'])]
        lines+=[title,'',table(['阶段']+[t.upper() for t in TASKS],rows)]
    if 'audit' in result:
        rows=[]
        for task,stages in result['audit'].items():
            rows.append([task.upper()]+[triple(v) for v in stages.values()])
        lines+=['### TIES 当轮新任务分段核对','',
                '固定训练所得的候选，用同一批 200 题事后核对。三列分别是在底座上挂独立模块、合并本轮及此前候选、再用旧题修复后的新题成绩。每格为严格 / 格式 / 内容（%）。不根据结果回选模型。','',
                table(['新任务','独立候选','合并未修复','修复后'],rows)]
    lines+=['### 解释边界','',
            '输入没有编号，但指令仍明确指定规则。日期按输出中的有序数字比较，坐标允许缺外括号及额外空格，SQL 比较字段、运算符、数值，排序保留每个数字及零。格式只检查约定的输出形状。不可解析及截断均算内容错。每个准确率都以全部测试题为分母。','',
            '固定容量限制的是每轮保留的 120 个旧样本和 240 次旧题呈现，完整题库仅作实验留档。最后一轮九个旧任务分到各 13 或 14 道旧题。TIES 还需要保存逐任务增量，训练步数相同不代表合并时间、内存与存储相同。','',
            '本次只有一个任务顺序和一次训练。任务新增、规则冲突、旧题份额下降同时发生，告警不能单独证明容量不足，也不代表第 20 项必然失败。详见同目录 metrics.json、training、data、predictions 和 stages。']
    return lines


def main():
    import sys
    if '--er-only' in sys.argv:
        d=curves(ROOT,'er')
        (ROOT/'er.json').write_text(json.dumps(d,indent=2)+'\n')
        rows=[[t.upper(),triple(d['matrix'][-1][i]),triple(d['probe'][i])] for i,t in enumerate(TASKS)]
        (ROOT/'报告.md').write_text('# 白马模型十任务纯重放\n\n各格为严格 / 格式 / 内容（%）。\n\n'+
            table(['任务','原题','改写'],rows))
        return
    result={'control':control(ROOT)}
    from .stress_details import write_errors
    if (ROOT/"stages/ties_t12.json").exists():
        write_errors(ROOT)
    for arm in ARMS:
        result[arm]=curves(ROOT,arm)
    if (ROOT/'audit/t12.json').exists():
        result['audit']={t:json.loads((ROOT/'audit'/f'{t}.json').read_text()) for t in TASKS[1:]}
    (ROOT/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'报告.md').write_text('\n'.join(summary(result))+'\n')
    for arm in ARMS:
        print(arm,[(h['task'],round(h['content_ok']['avg'],2)) for h in result[arm]['history']])


if __name__=='__main__':
    main()
