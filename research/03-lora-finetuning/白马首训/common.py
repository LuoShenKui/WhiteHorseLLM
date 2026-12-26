import json,hashlib,random
from pathlib import Path
D=Path(__file__).resolve().parent
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def save(f,rows):(D/f).write_text(''.join(dump(x)+'\n' for x in rows))
def read(f):return [json.loads(x) for x in (D/f).read_text().splitlines()]
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
labels='创建提醒 取消提醒 查询日程 记录支出 查询支出 查询天气 控制设备 其他'.split()
def intent(q,k,rng,style):
 opts=labels.copy();rng.shuffle(opts)
 return dict(group='意图',system=style+'、'.join(opts),user=q,gold=labels[k])
def request(domain,verbs,fields,values,j,mode,q,rng,style):
 names=rng.sample(['f'+str(i) for i in range(10,99)],len(verbs))
 keys=rng.sample(list('abcdefghjkmnpqrstuvwxyz'),2)
 defs=[dict(name=n,description=v,required=dict(zip(keys,fields))) for n,v in zip(names,verbs)]
 rng.shuffle(defs)
 if mode=='禁止':g=dict(name='NONE')
 elif mode.startswith('缺'):g=dict(name='ASK',missing=[keys[int(mode[-1])]])
 else:g=dict(name=names[j],arguments=dict(zip(keys,values)))
 return dict(group=mode if not mode.startswith('缺') else '缺参',domain=domain,system=style+'。仅输出JSON。明确要求且参数齐全用 {"name":"工具名","arguments":{"参数名":"原文值"}}。缺必填项用 {"name":"ASK","missing":["缺少的参数名"]}。禁止操作、假设、只咨询用法、无关请求用 {"name":"NONE"}。只看所选工具，禁止猜测。工具列表'+dump(defs),user=q,gold=g)
