from eval_model import *
import re
src=D.parent/'原始横评/补测'
data=read(src/'题库.jsonl')[:120]
assert not {r['user'] for r in data}&{r['user'] for r in read('训练.jsonl')}
def run():
 model,tok=load('.cache/Qwen3.5-0.8B',adapter_path=str(D/'WhiteHorse-0.8B'))
 out=[]
 for i in range(0,len(data),8):
  part=data[i:i+8]
  ids=[tok.apply_chat_template(msgs(r),tools=r['tools'],tokenize=True,enable_thinking=False,add_generation_prompt=True) for r in part]
  g=batch_generate(model,tok,ids,max_tokens=96,prefill_batch_size=4,completion_batch_size=8,return_token_ids=True)
  for r,y,z in zip(part,g.texts,g.token_ids,strict=True):out.append(dict(id=r['id'],pred=y,tokens=len(z)))
 save('白马原生.jsonl',out)
def grade(g,y):
 m=re.fullmatch(r'<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>',y.strip(),re.S)
 if not m or m[1]!=g[0]:return False
 pat=r'<parameter=(\w+)>([^<>]*)</parameter>'
 p=[(k,v.strip()) for k,v in re.findall(pat,m[2])]
 return not re.sub(pat,'',m[2]).strip() and len(dict(p))==len(p) and dict(p)==g[1]
if not (D/'白马原生.jsonl').exists():run()
report=['','## 旧接口回归','','与专项 JSON 分开。沿用上轮原生简短指令和仓储物流 120 题，批量 8、上限 96 token。两原始模型用上轮存档，白马重新推理。按完整 XML 评分，误调用按调用标记统计。','',
'|模型|应调严格通过 /80|缺参尝试调用 /20 ↓|禁调尝试调用 /20 ↓|','|---|---:|---:|---:|']
for n in ['0.8B','2B','白马']:
 if n=='白马':p=read('白马原生.jsonl')
 else:
  assert read(src/(n+'.json'))[0]['sha256']==sha(src/'题库.jsonl')
  p=read(src/(n+'.jsonl'))[:120]
 counts=[0,0,0]
 for q,a in zip(data,p,strict=True):
  assert q['id']==a['id']
  if isinstance(q['gold'],list):counts[0]+=int(grade(q['gold'],a['pred']))
  else:counts[1 if q['group']=='缺参' else 2]+=int(bool(re.search(r'<tool_call>|<function=',a['pred'])))
 report.append('|'+n+'|'+'|'.join(map(str,counts))+'|')
print('\n'.join(report))
with (D/'报告.md').open('a') as f:f.write('\n'.join(report)+'\n')
