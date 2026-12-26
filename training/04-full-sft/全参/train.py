from step import *
import time,math,os,sys,subprocess,hashlib,shutil,fcntl
from datetime import datetime
def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def log(*a):print(stamp(),*a,flush=True)
def sha(f):
 with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def pressure():
 return int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True))
def wait_memory():
 while pressure()!=1:
  mx.clear_cache()
  log('等待系统内存恢复')
  time.sleep(30)
ck=D/'恢复点.safetensors'
def save(m,state,meta):
 if shutil.disk_usage(D).free<6*1024**3:raise RuntimeError('磁盘余量不足，保留上次检查点')
 tmp=D/'写入中.safetensors'
 weights=dict(tree_flatten(m.parameters()))
 mx.save_safetensors(str(tmp),{**weights,**state},metadata={'config':json.dumps(meta)})
 tmp.replace(ck)
 log('已保存',meta['step'])
def run():
 guard=(D/'任务锁').open('w')
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 wait_memory()
 base_hash=sha(next(BASE.glob('*.safetensors')))
 assert base_hash=='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
 jobs=batches()
 assert sum(map(len,jobs))==50000
 model=init()
 count=sum(x.size for k,x in tree_flatten(model.trainable_parameters()))
 n=len(jobs)
 meta=dict(base=base_hash,train=sha(DATA/'train.tokens'),steps=n,step=0,seen=0,params=count,seed=421)
 state={}
 if ck.exists():
  arrays,info=mx.load(str(ck),return_metadata=True)
  old=json.loads(info['config'])
  assert all(old[k]==meta[k] for k in ('train','base','steps','params','seed'))
  model.load_weights([(k,v) for k,v in arrays.items() if k.startswith('language_model.')],strict=True)
  state={k:v for k,v in arrays.items() if not k.startswith('language_model.')}
  meta=old;mx.eval(state,model.parameters());del arrays
 saved=meta['step']
 log('全部文本参数',meta)
 grad=nn.value_and_grad(model,loss)
 with (DATA/'train.tokens').open('rb') as f,(D/'进度.jsonl').open('a') as records:
  for i in range(meta['step']+1,n+1):
   if pressure()!=1:
    mx.clear_cache()
    log('系统告警，暂停计算',i)
    for _ in range(6):
     if pressure()!=2:break
     time.sleep(3)
    if pressure()!=1:
     if saved!=meta['step']:save(model,state,meta)
     log('释放内存，稍后重载')
     sys.exit(75)
   start=time.monotonic()
   x,p,y,a=pack(f,jobs[i-1])
   value,gs=grad(model,x,p,y,a)
   mx.eval(value,gs)
   v=value.item()
   if not math.isfinite(v):raise ArithmeticError(i)
   lr=3e-6*min(1.,i/100)*(.55+.45*math.cos(math.pi*i/n))
   apply(model,gs,state,i,lr)
   del gs
   meta.update(step=i,seen=meta['seen']+len(jobs[i-1]))
   rec=dict(time=stamp(),step=i,seen=meta['seen'],loss=round(v,5),lr=lr,seconds=round(time.monotonic()-start,3),shape=list(x.shape),targets=y.size,peakGB=round(mx.get_peak_memory()/1e9,3))
   records.write(json.dumps(rec)+'\n');records.flush()
   if i<=4 or i%20==0:log(rec)
   if i==4 or i%300==0 or i==n or (D/'暂停').exists():
    save(model,state,meta)
    saved=meta['step']
    if (D/'暂停').exists():return
   if '--preflight' in sys.argv and i>=4:return
 log('完成',meta)
 (D/'完成.json').write_text(json.dumps(meta))
if __name__=='__main__':run()
