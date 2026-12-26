import json,random,re,unicodedata,hashlib
from pathlib import Path
from collections import Counter
import tools_data,intent,general,reason
D=Path(__file__).parent
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s).lower())
def turns(msgs):return '|'.join(norm(m['content']) for m in msgs if m['role']=='user')
def legacy():
 for f in ['research/03-lora-finetuning/白马首训/盲测.jsonl','research/03-lora-finetuning/原始横评/题库.jsonl']:
  for l in open(f):yield norm(json.loads(l)['user'])
seen=set(legacy())
for split,name in [(2,'test'),(1,'valid'),(0,'train')]:
 rows=[];duplicates=Counter();counts=Counter()
 quotas={'正常调用':(400,80),'缺参追问':(250,50),'禁止与纠错':(250,50),'多轮':(200,40),'意图':(8000,160),'提取':(6000,120),'代码与指令':(4000,80),'数学逻辑':(4000,80),'通用问答':(1200,24)}
 def emit(group,q,a,system=None,history=None,tools=None,domain=None,source=None):
  quota=quotas.get(group,(600,12))[int(split>0)]
  if counts[(group,domain)]>=quota:return False
  msgs=([dict(role='system',content=system)] if system else [])+(history or [])+[dict(role='user',content=q)]
  key=turns(msgs)
  if key in seen:
   duplicates[group]+=1
   return False
  seen.add(key);counts[(group,domain)]+=1
  msgs.append(a if isinstance(a,dict) else dict(role='assistant',content=a))
  row=dict(messages=msgs)
  if tools:row['tools']=tools
  meta=dict(group=group,domain=domain,source=source)
  rows.append((row,meta))
  return True
 for module in (tools_data,intent,general,reason):module.make(split,emit)
 print(name,len(rows),duplicates)
 assert len(rows)==(1000 if split else 50000),counts
 random.Random(545+split).shuffle(rows)
 for idx,suffix in [(0,'.jsonl'),(1,'.meta.jsonl')]:
  with (D/(name+suffix)).open('w') as f:
   for x in rows:f.write(dump(x[idx])+'\n')
