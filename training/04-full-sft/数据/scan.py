"""Only accept the pinned JSONL shard. No imports or execution from the source."""
import hashlib,json,sys
from pathlib import Path
p=Path('.cache/wh_general.quarantine')
h=hashlib.sha256()
size=n=0
with p.open('wb') as f:
 while b:=sys.stdin.buffer.readline(1048577):
  size+=len(b)
  if size>809877145 or len(b)>1048576 or b'\0' in b:raise ValueError('invalid length or byte')
  row=json.loads(b.decode('utf8'))
  if not isinstance(row,dict):raise ValueError('not a JSON object')
  h.update(b); f.write(b); n+=1
if size != 809877145 or h.hexdigest() != '07f98de195c9318db7e074ead7c10e19f11e4af8ed133e7d8706b87eb98d4319':
 raise ValueError("unexpected source size or digest")
print(n,size,h.hexdigest())
p.replace('.cache/wh_general.jsonl')
