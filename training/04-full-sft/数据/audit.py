import hashlib,json,re,random,ast,unicodedata,statistics,resource,os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
from collections import Counter,defaultdict
from pathlib import Path
from transformers import AutoTokenizer
root=Path(__file__).parent
tok=AutoTokenizer.from_pretrained('.cache/Qwen3.5-0.8B',trust_remote_code=False,local_files_only=True)
def render(ms,tools,gen):
 return tok.apply_chat_template(ms,tools=tools,tokenize=False,add_generation_prompt=gen,enable_thinking=False)
def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s).lower())
seen=set();past=set();orig=set()
for old in ['research/03-lora-finetuning/白马首训/盲测.jsonl','research/03-lora-finetuning/原始横评/题库.jsonl']:
 for l in open(old):past.add(norm(json.loads(l)['user']))
report={}
for split in ['test','valid','train']:
 path=root/(split+'.jsonl')
 domain=set();counts=Counter();digits=defaultdict(Counter);sizes=[];answer=Counter();tokens=Counter();ncall=0
 for i,(line,tag) in enumerate(zip(path.open(),(root/(split+'.meta.jsonl')).open(),strict=True),1):
  row=json.loads(line);meta=json.loads(tag);ms=row['messages'];g=meta['group'];ts=row.get('tools')
  assert '<|' not in line and '<tool_call>' not in line and '<think>' not in line
  assert ms[-1]['role']=='assistant' and ms[-2]['role']=='user'
  users=[m['content'] for m in ms if m['role']=='user']
  key='|'.join(map(norm,users))
  assert key not in seen
  assert key not in past
  seen.add(key)
  counts[g]+=1
  if meta['source']:
   assert meta['source'] not in orig
   orig.add(meta['source'])
  if ts:
   domain.add(meta['domain'])
   digits[g][len(re.findall(r'\d+',users[0]))]+=1
   funcs={t['function']['name']:t['function']['parameters'] for t in ts}
   assert len(funcs)==len(ts)
   calls=ms[-1].get('tool_calls',[])
   assert bool(calls)==(g=='正常调用' or (g=='多轮' and not users[-1].startswith('算了')))
   for call in calls:
    f=call['function'];prop=funcs[f['name']];args=f['arguments']
    assert set(prop['required'])<=args.keys()<=prop['properties'].keys()
    assert all(v and any(v in u for u in users) for v in args.values()),(split,i)
    ncall+=1
   if g in ('缺参追问','多轮'):
    fields=next(iter(funcs.values()))['properties']
    assert any(fields[k]['description'] in ms[1]['content'] for k in fields if k!='note')
  if g=='提取':assert isinstance(json.loads(ms[-1]['content']),dict)
  if g=='代码与指令' and ms[-1]['content'].startswith('def '):ast.parse(ms[-1]['content'])
  if g=='意图':assert ms[-1]['content'] in ms[0]['content'].split('标签：')[-1].split('、')
  prompt=render(ms[:-1],ts,True)
  full=render(ms,ts,False)
  assert full.startswith(prompt) and full.endswith('<|im_end|>\n'),(split,i,full[-120:])
  ids=tok.encode(full,add_special_tokens=False)
  prompt_ids=tok.encode(prompt,add_special_tokens=False)
  assert ids[:len(prompt_ids)]==prompt_ids and len(ids)>len(prompt_ids)+2,(split,i)
  sizes.append(len(ids));tokens[g]+=len(ids);answer[g]+=len(ids)-len(prompt_ids)-1
  if i%10000==0:print(split,i,flush=True)
 assert len(sizes)==(50000 if split=='train' else 1000)
 for prev in report.values():assert not domain.intersection(prev['domains'])
 sizes.sort()
 with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 report[split]=dict(rows=i,sha256=sha,domains=sorted(domain),counts=counts,digits=digits,calls=ncall,tokens=tokens,answer=answer,total=sum(sizes),p95=sizes[int(i*.95)],maximum=max(sizes),gt1024=sum(s>1024 for s in sizes))
 print(split,i,sum(sizes),max(sizes),flush=True)
report['audit_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(root/'审计.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
