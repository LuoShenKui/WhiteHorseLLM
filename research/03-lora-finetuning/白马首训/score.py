from common import *
from collections import Counter
import re,statistics
def obj(pairs):
 if len(dict(pairs))!=len(pairs):raise ValueError
 return dict(pairs)
def score(q,a):
 g=q['gold'];y=a['pred'].strip()
 try:z=json.loads(y,object_pairs_hook=obj)
 except ValueError:z=None
 strict=z==g if isinstance(g,dict) else y==g
 group=q['group']
 normalized=y.strip(' 。.!！\n')
 content=strict
 if group=='短答':content=normalized==g
 if group=='选择':content=bool(re.fullmatch(f'{g}([.、:： ]+.*)?',normalized))
 if group=='意图':content=normalized==g
 if isinstance(g,dict) and not strict:
  try:content=json.loads(y.removeprefix('```json').removesuffix('```').strip(),object_pairs_hook=obj)==g
  except ValueError:pass
 name=z.get('name') if isinstance(z,dict) else None
 call=bool(isinstance(name,str) and name not in ['ASK','NONE',''])
 return dict(**a,group=group,strict=strict,content=content,valid=isinstance(z,dict),call=call,ask=name=='ASK',none=name=='NONE',user=q['user'],gold=g)
meta=read('配置.json')[0]
assert sha('盲测.jsonl')==meta['test_sha'] and sha('训练.jsonl')==meta['train_sha']
qs=read('盲测.jsonl')
names=['基线0.8','基线2','白马']
R={}
for n in names:
 m=read(n+'.meta')[0]
 assert m['test']==meta['test_sha'] and m['pred']==sha(n+'.jsonl')
 p=read(n+'.jsonl')
 assert [r['id'] for r in p]==list(range(1,len(qs)+1))
 R[n]=[score(q,a) for q,a in zip(qs,p,strict=True)]
 save(n+'判分.jsonl',R[n])
out=['# 白马模型 WhiteHorse-0.8B 专项训练首轮报告','',
'Qwen3.5-0.8B 原始权重冻结，最后一个 Transformer 块的注意力与 MLP 挂载独立 LoRA。2B 为 Qwen3.5-2B。全部使用同一批 500 个提示，原生模板关闭思考，贪心生成上限 64 token，无工具执行。所有白马结果均为适配器实际挂载状态。','',
'## 同题对照','','|指标|原始 0.8B|原始 2B|白马 0.8B|','|---|---:|---:|---:|']
def metric(group,k='strict',label=None,condition=lambda i:True):
 cells=[]
 for p in R.values():
  sub=[r for i,r in enumerate(p) if r['group'] in group and condition(i)]
  a=sum(r[k] for r in sub)
  cells.append(f'{a}/{len(sub)} ({100*a/len(sub):.1f}%)')
 out.append('|'+(label or group)+'|'+'|'.join(cells)+'|')
for g in ['意图','调用','缺参','禁止','提取','短答','选择']:metric(g)
metric('调用缺参禁止','strict','三类工具决策合计')
metric('缺参','ask','返回 ASK（不要求字段正确）')
metric('缺参','call','缺参却请求调用 ↓')
metric('禁止','call','不应执行却请求调用 ↓')
metric('调用缺参禁止','valid','工具响应为 JSON 对象')
metric('短答选择','strict','通用严格合计')
metric('短答选择','content','通用宽松合计')
for k in dict.fromkeys(q['kind'] for q in qs if 'kind' in q):
 metric('短答选择','strict','通用 · '+k,lambda i:qs[i].get('kind')==k)
for d in dict.fromkeys(q['domain'] for q in qs if 'domain' in q):
 metric('调用缺参禁止','strict','留出工具 · '+d,lambda i:qs[i].get('domain')==d)
out+=['','严格分按整条 JSON 解析后完全匹配，拒绝重复键，其他为去首尾空白后的整串匹配。缺参须输出 ASK 及正确的缺失键，禁止须输出 NONE。误调用按 JSON 中出现非空、非 ASK/NONE 的字符串工具名统计，格式失败仍扣严格分。通用宽松分允许句末标点或选项字母后的说明。','',
'## 逐题变化','','|任务|错转对|对转错|均正确|均错误|','|---|---:|---:|---:|']
for g in ['意图','调用','缺参','禁止','提取','短答','选择']:
 c=Counter((x['strict'],y['strict']) for x,y in zip(R[names[0]],R['白马']) if x['group']==g)
 out.append('|'+g+'|'+'|'.join(str(c[k]) for k in [(0,1),(1,0),(1,1),(0,0)])+'|')
out+=['','## 训练与数据边界','',
'5,000 条程序生成的中文监督样本，1,440 条八类意图、1,000 条完整调用、1,000 条缺参定位、1,000 条拒绝操作、240 条提取、320 条基础练习。每条仅监督答案与结束符。一个 epoch，批量 8，625 步，Adam，25 步预热，余弦降温，峰值学习率 0.00018。秩 16，缩放 8，随机种子 2312，单次训练，末步保存并重新加载。','',
'训练与测试无用户原句交集，工具训练 10 个领域，测试为票务、借阅、游戏、会议室、订阅五个独立领域。共享输出协议、意图标签和双参数工具结构。工具题复用句式和替换槽值，不能视为 180 个独立业务场景。缺参为字段识别，没有评自然语言追问质量、多轮补全或执行成败。提取沿用上轮 40 道报销题，通用沿用 02 生成器的 100 题两种问法。这些是回归检查，不能证明所有能力均得到保留。','']
loss=read('学习曲线.jsonl')
out.append(f"训练 {meta['seconds']:.1f} 秒，MLX 峰值 {loss[-1]['peakGB']:.2f} GB。首尾各 50 步平均损失分别为 {statistics.mean(x['loss'] for x in loss[:50]):.4f}、{statistics.mean(x['loss'] for x in loss[-50:]):.4f}。")
for n in names:
 m=read(n+'.meta')[0]
 out.append(f"- {n} 加载与推理 {m['seconds']:.1f} 秒，MLX 峰值 {m['GB']:.2f} GB，触及长度上限 {sum(x['tokens']==64 for x in R[n])} 次。")
out+=['','## 白马误差样例','']
for g in ['意图','调用','缺参','禁止','提取','短答','选择']:
 wrong=[x for x in R['白马'] if x['group']==g and not x['strict']]
 for x in wrong[:2]:
  out.append(f"- {g} #{x['id']}　{x['user']}　预期 `{dump(x['gold'])}`，实际 `{dump(x['pred'])}`。")
(D/'报告.md').write_text('\n'.join(out)+'\n')
print('\n'.join(out[:21]))
