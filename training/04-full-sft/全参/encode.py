from pathlib import Path
import hashlib,json,os
os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoTokenizer
D=Path('training/04-full-sft/数据')
tok=AutoTokenizer.from_pretrained('.cache/Qwen3.5-0.8B',trust_remote_code=False,local_files_only=True)
audit=json.loads((D/'审计.json').read_text())
for key in ('valid','test','train'):
 src=D/(key+'.jsonl')
 with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==audit[key]['sha256']
 out=D/(key+'.tokens')
 with out.with_suffix('.tmp').open('w') as dest:
  for i,s in enumerate(src.open()):
   r=json.loads(s)
   enc=lambda ms,gen:tok.apply_chat_template(ms,tools=r.get('tools'),return_dict=False,tokenize=True,enable_thinking=False,add_generation_prompt=gen)
   full=list(enc(r['messages'],False))
   prompt=list(enc(r['messages'][:-1],True))
   assert full[:len(prompt)]==prompt and full[-2]==tok.eos_token_id
   dest.write(json.dumps([len(prompt),full[:-1]],separators=(',',':'))+'\n')
   if i%10000==0:print(key,i,flush=True)
 out.with_suffix('.tmp').replace(out)
