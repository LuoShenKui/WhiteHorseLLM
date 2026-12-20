"""Format measured results from the paired audit for the local experiment."""
from .paired import RUN, summarize, audit, matrix, interval, compare, breakdown
import json


def report():
    r=summarize()
    d=r['date']
    lines=['# 白马模型 WHR-01 第二轮验证','',
           '## 1. 三任务主干继续学习日期转换','',
           '本轮 T6 用中文年月日转 DD/MM/YYYY 替换上轮进制题。日期按天无放回抽样，训练 1,000、验证 100、测试 600。日期任务从头到尾不加编号。所有评测均用同一贪心解码和 24 token 上限。','',
           '| 模型 | 验证答对 / 100 | 测试答对 / 600 | 严格准确率 |','|---|---:|---:|---:|']
    for k,name in [('base','原始 Qwen'),('before','三任务主干'),('solo','Qwen 单训，种子 61'),
                   ('increment','主干增量，种子 62'),('replica','主干增量复验，种子 63'),('after','种子 62 融合后重载')]:
        lines.append(f"| {name} | {r['valid'].get(k,'—')} | {d[k]} | {d[k]/6:.2f}% |")
    lines+=['','每次独立训练 300 步，batch 4，学习率 0.0001，Adam。仅三次验证都 ≥90% 才写入预先指定的种子 62 增量。使用一个新 LoRA 在三任务主干上学习，将其稠密增量直接加回父权重，按 BF16 保存后无外挂重载。没有重新合并原始三份适配器。','',
            '## 2. 标签消融与第二轮保持','',
            '沿用第一次复核的 1,800 道新题，每项 600 题。无标签组只在推理时去掉开头的任务编号和空格。带标签的隔离及合并前成绩复用上轮同题记录。隔离组仍按正确任务选择模块。','']
    for group,name in [('tagged','带编号'),('untagged','无编号')]:
        g=r[group]
        lines += [f'### {name}','','| 任务 | 独立 | 三项融合 | 再学日期 | 严格变化（点） | 内容变化（点） | 原对变错 / 原错变对 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for i,t in enumerate(['SQL','坐标','布尔']):
            a,b,c=[g[k][i] for k in ('iso','before','after')]
            diff=g['changes'][i]
            content=(c['exact']+c['format']-b['exact']-b['format'])/6
            lines.append(f"| {t} | {a['exact']/6:.2f}% | {b['exact']/6:.2f}% | {c['exact']/6:.2f}% | {diff['change_pp']:+.2f} | {content:+.2f} | {diff['lost']} / {diff['gained']} |")
        means=[sum(row['exact'] for row in g[k])/18 for k in ('iso','before','after')]
        lines+=['',f"三组严格均分依次为 {means[0]:.2f}%、{means[1]:.2f}%、{means[2]:.2f}%。三项融合相对同条件隔离保留率 {g['retention']:.2f}%（95% 区间 {g['retention_ci']}%），学完日期后相对隔离保留 {g['after_vs_iso']:.2f}%。旧项均分较学日期前变化 {g['change']['change_pp']:+.2f} 点（95% 区间 {g['change_ci']} 点）。",'']
    lines+=['### 去掉编号造成的净变化','','| 同一权重 | 严格均分变化（点） | 95% 区间 |','|---|---:|---:|']
    for k,name in zip(('iso','before','after'),('隔离','三项融合','再学日期')):
        v=r['tag_effect'][k]
        lines.append(f"| {name} | {v['change_pp']:+.2f} | {v['ci']} |")
    a=r['replay']
    lines+=['','## 3. 相同预算的重放对照','',
            '从五任务 TIES v1 出发，每项前 50 道训练题各呈现两次。种子 48、125 步、batch 4、Adam、学习率 0.00005。新运行只做纯真值重放。','',
            '| 方法 | 取模 | 移位 | SQL | 坐标 | 布尔 | 均分 | 相对 61.2% 保留率 |','|---|---:|---:|---:|---:|---:|---:|']
    for k,name in [('ce','纯真值'),('kl','真值 + KL')]:
        if k not in a:
            continue
        counts=a[k]
        lines.append('| '+name+' | '+' | '.join(f'{n/2:.1f}%' for n in counts)+f' | {sum(counts)/10:.1f}% | {sum(counts)/612*100:.2f}% |')
    if "kl" in a:
        lines+=['',f"KL 相对纯真值差值 {a['kl_minus_ce']['change_pp']:+.2f} 点（95% 区间 {a['ci']} 点）。两者比较使用同一批 1,000 道题。该对照只做一次配对训练，不证明两种方法等效。"]
    lines+=['',
            '## 4. 上轮格式与内容复核','',
            '| 项目 | 严格正确 | 仅格式错 | 可解析但内容错 | 无法判定 | 内容正确率 |','|---|---:|---:|---:|---:|---:|']
    for t,pair in r['previous'].items():
        for k,row in pair.items():
            lines.append(f"| {t.upper()} {'v1' if k=='ties' else 'v2'} | {row['exact']} | {row['format']} | {row['wrong']} | {row['unparsed']} | {(row['exact']+row['format'])/2:.1f}% |")
    lines+=['','SQL 只接受单条件，解析字段、比较符、整数，忽略大小写与分隔空格。坐标按有序整数对比较，允许省略外括号及空格。布尔只接受单个 0 或 1。截断和无法解析的输出单列，不能由此判断模型是否理解规则。各区间为任务内按题配对重抽 5,000 次的百分位区间，未覆盖训练随机性。','',
            '所有数据来自既有本机实验及 runs/round2。编号消融保留自然语言任务说明和固定模板，不能推出跨模板或冲突规则的泛化。']
    if (RUN/'date_replay.json').exists():
        date=int((audit(RUN,'date_replay','date')=='exact').sum())
        lines+=['','## 5. 看到坐标下降后的补充实验','',
                f'在三任务主干上使用种子 62，保持日期题呈现 1,200 次的样本多重集不变。再混入每项 50 道旧训练题各两遍，共 300 次，合计 375 步。5% 指各旧题库的取样比例，旧题在训练中占 20%。日期测试答对 {date}/600。融合在内存完成，另存增量和独立主干，重载核对 290 个张量。','',
                '| 条件 | SQL | 坐标 | 布尔 | 均分 | 相对学日期前（点） | 相对单训日期（点） |','|---|---:|---:|---:|---:|---:|---:|']
        extra={}
        for tag,name in [(True,'带编号'),(False,'无编号')]:
            a=matrix('before',tag)=='exact'
            b=matrix('after',tag)=='exact'
            raw=matrix('date_replay',tag)
            c=raw=='exact'
            extra[name]=dict(rows=[breakdown(row) for row in raw], change=compare(a,c),
                             ci=interval(a,c), benefit=compare(b,c), benefit_ci=interval(b,c))
            lines.append('| '+name+' | '+' | '.join(f'{x.mean()*100:.2f}%' for x in c)+
                         f' | {c.mean()*100:.2f}% | {(c.mean()-a.mean())*100:+.2f} | {(c.mean()-b.mean())*100:+.2f} |')
        (RUN/'date_replay_paired.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2))
        lines+=['','该分支增加了 75 步并改变了样本次序，属于事后干预，不能分离额外步数和旧题重放的独立贡献。']
    (RUN/'报告.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
