from common import *
import sys,time,os
os.environ['HF_HUB_OFFLINE']='1'
import mlx.core as mx
mx.set_cache_limit(128*1024**2)
from mlx_lm import load
from mlx_lm.generate import batch_generate
def msgs(r):return ([dict(role='system',content=r['system'])] if r['system'] else [])+[dict(role='user',content=r['user'])]
def encode(tok,r):
 return tok.apply_chat_template(msgs(r),tokenize=True,enable_thinking=False,add_generation_prompt=True)
def evaluate(n):
 t=time.monotonic()
 m,tok=load('.cache/Qwen3.5-'+('2' if n=='基线2' else '0.8')+'B',adapter_path=str(D/'WhiteHorse-0.8B') if n=='白马' else None)
 m.freeze()
 data=read('盲测.jsonl')
 out=[]
 for i in range(0,len(data),16):
  part=data[i:i+16]
  xs=[encode(tok,r) for r in part]
  a=batch_generate(m,tok,xs,max_tokens=64,prefill_batch_size=8,completion_batch_size=16,return_token_ids=True)
  for y,z in zip(a.texts,a.token_ids,strict=True):out.append(dict(id=len(out)+1,pred=y,tokens=len(z)))
  if i%80==0:print(time.ctime(),n,len(out),flush=True)
 assert len(out)==len(data)
 save(n+'.jsonl',out)
 save(n+'.meta',[dict(test=sha('盲测.jsonl'),pred=sha(n+'.jsonl'),seconds=time.monotonic()-t,GB=mx.get_peak_memory()/1e9)])
 print(time.ctime(),n,read(n+'.meta'),flush=True)
if __name__=='__main__':evaluate(sys.argv[1])
