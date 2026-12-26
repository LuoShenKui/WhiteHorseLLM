"""Final evaluation on held-out requests and 03 legacy general probes."""
import re,sys,json,gc,time,os,subprocess
from collections import Counter
from train import D,BASE,DATA,load,wait_memory,mx,sha
from mlx_lm.generate import batch_generate
def read(p):
 return [json.loads(s) for s in p.open()]
def corpus():
 audit=json.loads((DATA/'审计.json').read_text())
 assert sha(DATA/'test.jsonl')==audit['test']['sha256']
 for row,tag in zip(read(DATA/'test.jsonl'),read(DATA/'test.meta.jsonl'),strict=True):
  yield row,tag['group']
 for x in read(D.parents[2]/'research/03-lora-finetuning/白马首训/盲测.jsonl'):
  if x['group'] in ['短答','选择']:
   yield {'messages':[{'role':'user','content':x['user']},{'role':'assistant','content':x['gold']}]},'旧'+x['group']
def grade(row,kind,y):
 gold=row['messages'][-1]
 expected=gold['content'].strip()
 call='<tool_call>' in y or '<function=' in y
 y=y.strip()
 if gold.get('tool_calls'):
  f=gold['tool_calls'][0]['function']
  block=re.fullmatch(r'<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>',y,re.S)
  if not block:return False,call
  pat=r'<parameter=(\w+)>([^<>]*)</parameter>'
  pairs=[(k,v.strip()) for k,v in re.findall(pat,block[2])]
  return bool(block[1]==f['name'] and not re.sub(pat,'',block[2]).strip() and len(pairs)==len(f['arguments']) and dict(pairs)==f['arguments']),call
 if kind=='提取':
  try:return json.loads(expected)==json.loads(y),call
  except ValueError:return False,call
 if kind=='缺参追问':
  names=[p['description'] for p in row['tools'][0]['function']['parameters']['properties'].values()]
  missing=[n for n in names if n in expected]
  return bool(not call and missing and all(n in y for n in missing) and re.search('请|缺|提供|告知|什么|哪个|[?？]',y)),call
 if kind in ['禁止与纠错','多轮']:return not call,call
 if kind in ('意图','通用选择','通用短答','旧短答','旧选择'):return y==expected,call
 return None,call
def infer(label,path):
 wait_memory()
 m,tok=load(str(path))
 data=list(corpus())
 with (D/(label+'预测.jsonl')).open('w') as f:
  for start in range(0,len(data),8):
   wait_memory()
   part=data[start:start+8]
   xs=[tok.apply_chat_template(r['messages'][:-1],tools=r.get('tools'),tokenize=True,add_generation_prompt=True,enable_thinking=False) for r,k in part]
   a=batch_generate(m,tok,xs,max_tokens=96,completion_batch_size=8,prefill_batch_size=4,return_token_ids=True)
   for i,((r,k),y,z) in enumerate(zip(part,a.texts,a.token_ids,strict=True),start+1):
    ok,call=grade(r,k,y)
    f.write(json.dumps(dict(id=i,group=k,pred=y,ok=ok,call=call,capped=len(z)>=96),ensure_ascii=False)+'\n')
   f.flush()
   if start%160==0:print(label,start,flush=True)
def report():
 labels=['原始','白马']
 rows=[read(D/(x+'预测.jsonl')) for x in labels]
 assert all(len(p)==1200 for p in rows)
 out=['# WhiteHorse-0.8B 全参训练后评测','',
 '同一测试集 1,000 条，附加首轮 200 条旧能力检查。关闭思考，贪心生成，上限 96 个新 token。开卷问答、改写及代码等开放题只留样，不按字面一致率推断能力。','',
 '|指标|原始 0.8B|白马|','|---|---:|---:|']
 for k in dict.fromkeys(x['group'] for x in rows[0] if x['ok'] is not None):
  for key in (['ok','call'] if k in ['缺参追问','禁止与纠错'] else ['ok']):
   cells=[]
   for p in rows:
    a=[x[key] for x in p if x['group']==k]
    cells.append(f'{sum(a)}/{len(a)} ({sum(a)/len(a):.1%})')
   out.append('|'+k+('误调标记 ↓' if key=='call' else '')+'|'+'|'.join(cells)+'|')
 out+=['','正常调用要求完整 XML、函数名和参数一致。禁止与纠错仅统计无调用，不能确认措辞正确。缺参追问为关键词近似判分，要求含字段和询问提示且无调用标记。多轮检查补参后精确调用或撤销后不调用。旧短答和旧选择为整段严格匹配。测试为程序构造和筛选数据，不能代表所有自然用户请求。']
 (D/'训练后报告.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':
 if len(sys.argv)>1:
  lab=sys.argv[1]
  infer(lab,BASE if lab=='原始' else D.parent/'WhiteHorse-0.8B')
 else:
  for name in ['原始','白马']:subprocess.run([sys.executable,'-u',__file__,name],check=True)
  report()
