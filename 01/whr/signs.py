"""CPU cross-check of sign changes after including weak modules."""
import os
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file


def trimmed(folder):
    a=load_file(folder/'adapters.safetensors')
    scale=json.loads((folder/'adapter_config.json').read_text())['lora_parameters']['scale']
    keys=sorted(k[:-7] for k in a if k.endswith('.lora_a'))
    d=np.concatenate([((scale*a[k+'.lora_b'].T)@a[k+'.lora_a'].T).ravel() for k in keys])
    mag=np.abs(d)
    norm=float(np.sqrt(np.sum(d*d,dtype=np.float64)))
    mag.partition(d.size//2)
    d[np.abs(d)<mag[d.size//2]]=0
    return d,norm


if __name__=='__main__':
    p=Path('runs/20261220-093522/adapters')
    norms={}
    for i in (3,4,5,1,2):
        x,norms[i]=trimmed(p/f'iso_t{i}')
        if i==3:
            total=np.zeros_like(x)
            pos=np.zeros_like(x,dtype=bool)
            neg=pos.copy()
        total+=x
        pos|=x>0
        neg|=x<0
        if i==5:
            strong=np.sign(total)
    r=dict(norms=norms, active=int((neg|pos).sum()),conflicts=int((neg&pos).sum()),
           three_nonzero=int((strong!=0).sum()), flipped=int((strong*total<0).sum()))
    (Path(os.environ.get('WHR_ROUND2','runs/round2'))/'signs.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)
