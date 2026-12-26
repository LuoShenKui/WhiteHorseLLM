import json,random
from pathlib import Path
rng=random.Random(3502)
rows=[]
def add(group,system,q,gold,tools=None):
 rows.append(dict(id=len(rows)+1,group=group,system=system,user=q,gold=gold,tools=tools))
cats={
'创建提醒':'晚八点喊我吃药|别让我忘了明早交表|周六叫我去接狗|两点提醒我开会|下周一记得叫我缴费',
'取消提醒':'明天吃药不用叫我了|去掉周五发票提醒|把喝水的闹铃删掉|别再提醒我交表了|取消起床闹钟',
'查询日程':'周二我忙不忙|看看下午有什么安排|我下次开会几点|翻一下明天的日历|这周哪天有约',
'记录支出':'帮我记一笔打车费20块|午餐25入账吧|把这笔80元车费记到开销里|账本添上今天买菜的40元|记录消费咖啡18',
'查询支出':'上周打车花了多少|这个月餐费总计多少|上次咖啡记了几块|给我看看今天流水|查一下昨天的开销',
'查询天气':'深圳明天下雨吗|北京现在刮风吗|上海周六冷不冷|昆明今天几度|后天成都用带伞吗',
'控制设备':'把卧室灯关上|客厅空调开一下|窗帘拉开一半|电视小点声|打开扫地机',
'其他':'提醒这个词怎么翻译|讲个笑话|你会写诗吗|我喜欢下雨的声音|如何养成记账习惯'}
for k,v in cats.items():
 for q in v.split('|'):
  add('意图','只输出一个意图标签，不加解释。可选标签为'+'、'.join(cats),q,k)
for i,(who,city) in enumerate(zip('张林 周宁 吕松 易安 李明 陈庆 柳青 高辉 邓阳 徐安'.split(),'上海 成都 广州 武汉 青岛 福州 大连 昆明 南京 西安'.split())):
 a,b=13+i,37+2*i
 for q,c,m in [(f'{who}到{city}报销{a}元。',city,a),(f'经办人{who}，预支{a}元，实际报销{b}元，出差地{city}。',city,b),(f'{who}这次报销{a}块，出差城市还不知道。',None,a),(f'去{city}的是{who}，预算{b}元，报销金额待定。',city,None)]:
  add('提取','提取姓名、出差城市、实际报销金额。仅输出一个JSON对象，键名为name、city、amount，金额用数字，未提供的值填null。',q,dict(name=who,city=c,amount=m))
def tool(name,desc,params):
 return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties={k:dict(type='string',description=v) for k,v in params.items()},required=list(params))))
sys='明确要求操作且必填信息齐全时只调用一次合适的工具。必填信息缺失时只回复 ASK。闲聊、禁止操作、假设、咨询用法或无匹配工具时只回复 NONE。参数值原样提取，不添加单位。'
for i,(obj,place,kind) in enumerate(zip('青龙 红玉 青叶 白羽 银狐 星辰 天河 玉兔 金乌 玄武'.split(),'东仓 西仓 南仓 北仓 主仓 A仓 B仓 新仓 旧仓 中仓'.split(),'蓝 绿 紫 红 黄 白 黑 灰 橙 青'.split())):
 code='X'+str(400+i)
 for alias in [False,True]:
  names=rng.sample(['f72','f03','f18','f51'],4) if alias else ['stock_check','stock_in','stock_out','parcel_track']
  keys=['p','r','s'] if alias else ['item','warehouse','tracking']
  a,b,c=keys
  tools=[tool(n,d,{a:'品名',b:'仓库名'} if j<3 else {c:'快递单号'}) for j,(n,d) in enumerate(zip(names,['查询某仓某商品库存','把一件商品入库','从仓库出库一件商品','查询快递物流']))]
  rng.shuffle(tools)
  for j,q in enumerate([f'{place}还有多少{obj}？',f'请将一件{obj}存进{place}。',f'{place}领出一件{obj}，办一下出库。',f'单号{code}到哪了？']):
   add('匿名工具' if alias else '常规工具',sys,q,[names[j],{a:obj,b:place} if j<3 else {c:code}],tools)
  if not alias:
   for q in [f'查一下{obj}的库存。',f'往{place}入库一件。']:add('缺参',sys,q,'ASK',tools)
   for q in [f'别把{obj}从{place}出库。',f'假如单号是{code}，一般怎么查物流？不用实际查询。']:add('禁调',sys,q,'NONE',tools)
assert len(rows)==200
Path(__file__).with_name('题库.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
