from common import *
import os,math,time,sys
os.environ['HF_HUB_OFFLINE']='1'
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten,tree_unflatten
mx.set_cache_limit(128*1024**2)
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner import linear_to_lora_layers
from eval_model import encode
from importlib.metadata import version
sys.path.insert(0,str(D.parents[1]/'01-continual-learning'))
from whr.engine import pack,loss
dest=D/'WhiteHorse-0.8B'
dest.mkdir(exist_ok=True)
cfg=dict(rank=16,scale=8.0,dropout=0.0,keys=['self_attn.'+x+'_proj' for x in 'qkvo']+['mlp.'+x+'_proj' for x in ['gate','up','down']])
seed=2312
random.seed(seed);mx.random.seed(seed)
base=Path('.cache/Qwen3.5-0.8B')
digest=json.loads((D.parent/'原始横评/wh0.8.json').read_text())
weight=next(base.glob('*.safetensors'))
expected=next(x['lfs']['sha256'] for x in digest['siblings'] if x['rfilename']==weight.name)
with weight.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
m,tok=load(str(base))
m.freeze()
assert m.language_model.args.tie_word_embeddings
linear_to_lora_layers(m,1,cfg)
m.eval()
params=dict(tree_flatten(m.trainable_parameters()))
assert len(params)==14 and all('layers.23.' in k and 'lora_' in k for k in params)
count=sum(t.size for t in params.values())
data=read('训练.jsonl')
assert len(data)==5000
pairs=[]
for row in data:
 a=row['gold']
 ids=tok.encode(a if isinstance(a,str) else dump(a),add_special_tokens=False)+[tok.eos_token_id]
 pairs.append((encode(tok,row),ids))
# Group by length to reduce right padding; shuffle whole minibatches.
pairs.sort(key=lambda x:len(x[0])+len(x[1]))
batches=[pairs[i:i+8] for i in range(0,len(pairs),8)]
random.shuffle(batches)
meta=dict(base=digest['id'],revision=digest['sha'],sha256=expected,seed=seed,lora=cfg,layers=1,trainable=count,steps=len(batches),batch=8,optimizer='Adam',peak_lr=0.00018,epochs=1,train_sha=sha('训练.jsonl'),test_sha=sha('盲测.jsonl'),env={k:version(k) for k in ['mlx','mlx-lm','transformers']})
print(time.ctime(),meta,flush=True)
opt=optim.Adam(0.00018,bias_correction=True)
grad_fn=nn.value_and_grad(m,loss)
ck=D/'恢复.safetensors'
skip=0
elapsed=0
if ck.exists():
 weights,info=mx.load(str(ck),return_metadata=True)
 assert info['train']==meta['train_sha']
 skip=int(info['step'])
 elapsed=float(info['elapsed'])
 m.load_weights([(k[2:],v) for k,v in weights.items() if k.startswith('m.')],strict=False)
 opt.state=tree_unflatten([(k[2:],v) for k,v in weights.items() if k.startswith('o.')])
 save('学习曲线.jsonl',read('学习曲线.jsonl')[:skip])
 print('恢复',skip,flush=True)
t=time.monotonic()-elapsed
with (D/'学习曲线.jsonl').open('a' if skip else 'w') as f:
 for step,batch in enumerate(batches,1):
  if step<=skip:continue
  length=max(len(p)+len(a)-1 for p,a in batch)
  width=max(len(a) for p,a in batch)
  x,pos,y=pack(batch,length,width)
  lr=0.00018*min(step/25,1)*(0.6+0.4*math.cos(math.pi*step/len(batches)))
  opt.learning_rate=lr
  value,g=grad_fn(m,x,pos,y)
  opt.update(m,g)
  mx.eval(m.parameters(),opt.state,value)
  v=value.item()
  assert math.isfinite(v)
  rec=dict(step=step,loss=v,lr=lr,seconds=round(time.monotonic()-t,2),peakGB=round(mx.get_peak_memory()/1e9,3))
  f.write(dump(rec)+'\n')
  if step==1 or step%25==0:
   print(time.ctime(),rec,flush=True)
   f.flush()
   tmp=D/'临时.safetensors'
   mx.save_safetensors(str(tmp),dict(tree_flatten({'m':m.trainable_parameters(),'o':opt.state})),metadata=dict(step=str(step),elapsed=str(rec['seconds']),train=meta['train_sha']))
   tmp.replace(ck)
mx.save_safetensors(str(dest/'adapters.safetensors'),dict(tree_flatten(m.trainable_parameters())))
(dest/'adapter_config.json').write_text(dump(dict(fine_tune_type='lora',num_layers=1,lora_parameters=cfg)))
meta.update(seconds=read('学习曲线.jsonl')[-1]['seconds'],adapter_sha=sha('WhiteHorse-0.8B/adapters.safetensors'))
save('配置.json',[meta])
print('训练完成',meta,flush=True)
