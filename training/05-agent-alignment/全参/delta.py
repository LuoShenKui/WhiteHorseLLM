"""Differentiable chunked gated-delta scan for Qwen3.5-0.8B, no KV cache."""
import mlx.core as mx
from mlx_lm.models.gated_delta import compute_g,gated_delta_ops
def chunks(q,k,v,g,beta):
 B,T,H,D=q.shape
 C=32
 N=(T+C-1)//C
 def blocks(x,fill=0):
  x=x.astype(mx.float32).reshape(B,T,H,-1).transpose(0,2,1,3)
  if N*C!=T:x=mx.pad(x,[(0,0),(0,0),(0,N*C-T),(0,0)],constant_values=fill)
  return x.reshape(B,H,N,C,-1)
 Q,K,V,G,U=blocks(q),blocks(k),blocks(v),blocks(g,1),blocks(beta)
 p=mx.cumsum(mx.log(mx.maximum(G,1e-35)),axis=-2)
 idx=mx.arange(C)
 lower=idx[:,None]>=idx
 decay=mx.exp(mx.minimum(p-p.swapaxes(-1,-2),0))*lower
 # Solve for all within-block prediction errors using a finite triangular series.
 KT=K.swapaxes(-1,-2)
 A=-(U*(K@KT))*decay*(idx[:,None]>idx)
 I=mx.eye(C)
 inv=I+A
 for _ in range(4):
  A=A@A
  inv=inv+inv@A
 accum=mx.exp(p)
 L=(Q@KT)*decay
 state=mx.zeros((B,H,D,D),mx.float32)
 ys=[]
 for i in range(N):
  q1,k1,v1,b1,p1=[x[:,:,i] for x in (Q,K,V,U,accum)]
  d=inv[:,:,i]@(b1*(v1-p1*(k1@state)))
  ys.append(p1*(q1@state)+L[:,:,i]@d)
  state=p1[:,:,-1:]*state+(k1*decay[:,:,i,-1,:,None]).swapaxes(-1,-2)@d
 y=mx.concatenate(ys,axis=2)[:,:,:T].swapaxes(1,2)
 return y.astype(q.dtype),state.swapaxes(-1,-2)
def update(q,k,v,a,b,A_log,dt_bias,state=None,mask=None,use_kernel=False,**kwargs):
 assert state is None and mask is None and q.shape==k.shape==v.shape
 return chunks(q,k,v,compute_g(A_log,a,dt_bias),mx.sigmoid(b))
if __name__=='__main__':
 mx.random.seed(332)
 for t in [17,64,91]:
  a=[mx.random.normal((1,t,2,128))*.07 for _ in range(3)]
  a.extend([mx.random.uniform(.85,1.,(1,t,2)),mx.random.uniform(.05,.95,(1,t,2))])
  def check(fn):
   def cost(*xs):
    y,s=fn(*xs)
    return mx.sum(y**2)+mx.sum(s**2)
   return mx.value_and_grad(cost,argnums=list(range(5)))(*a)
  x,dx=check(chunks);y,dy=check(gated_delta_ops)
  errors=[(mx.max(mx.abs(l-r))/mx.maximum(mx.max(mx.abs(r)),1e-8)).item() for l,r in zip([*chunks(*a),*dx],[*gated_delta_ops(*a),*dy])]
  print(t,errors,flush=True)
  assert max(errors)<1e-4
