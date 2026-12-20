"""Restore archived checkpoints from the original local Qwen safetensors file."""
from pathlib import Path
import hashlib, json, sys, zipfile

base = Path('.cache/Qwen2.5-0.5B-Instruct/model.safetensors')
index = Path('runs/weights.json')

def layout(f):
    header = f.read(8)
    header += f.read(int.from_bytes(header, 'little'))
    return header, {k: v['data_offsets'] for k,v in json.loads(header[8:]).items() if k != '__metadata__'}

def tensor(f, header, offsets):
    start, end = offsets
    f.seek(len(header)+start)
    return f.read(end-start)

def stream(path):
    with base.open('rb') as b, zipfile.ZipFile(path.with_suffix('.delta.zip')) as z:
        bh, bm = layout(b)
        h, m = layout(z.open('header'))
        yield h
        for k in sorted(m,key=m.get):
            yield z.read(k) if k in z.NameToInfo else tensor(b,bh,bm[k])

def restore(path, sha, verify=False):
    digest = hashlib.sha256()
    out = None if verify else path.open('xb')
    try:
        for block in stream(path):
            digest.update(block)
            if out: out.write(block)
        if digest.hexdigest()!=sha: raise ValueError(path)
    finally:
        if out: out.close()
    print('OK',path)

if __name__=='__main__':
    for i, (p,sha) in enumerate(json.loads(index.read_text()).items(),1):
        if sys.argv[1:]==['--verify']: restore(Path(p),sha,True)
        elif sys.argv[1:]==[str(i)]: restore(Path(p),sha)
        else: print(i,p)
