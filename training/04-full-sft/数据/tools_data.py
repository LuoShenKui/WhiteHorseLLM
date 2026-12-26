"""Native Qwen tool calls. Domains at indices 20+ are never used for training."""
import random,json
from itertools import product
# domain, slot labels, two opposing actions, two expressions for each action
specs="""playlist 歌曲 歌单 加入歌单 从歌单移除 把《A》收进歌单「B」|往「B」歌单里加首《A》|从「B」歌单里删掉《A》|把《A》移出歌单「B」
album 照片 相册 加入相册 从相册移除 把照片「A」放进相册「B」|在相册「B」加上照片「A」|将照片「A」从「B」相册移除|把「B」相册里的「A」这张照片去掉
group 成员 小组 加入小组 移出小组 把A拉进B组|让A加入B小组|把A移出B组|让A退出B小组
label 笔记 标签 添加标签 移除标签 给笔记「A」打上B标签|用B标记笔记「A」|撤掉笔记「A」的B标签|从笔记「A」上去掉B标记
course 学员 课程 选课 退课 给A报上B课|帮A选修B|替A退掉B课|帮A退出B课程
shelf 书名 书架 放上书架 从书架取下 把《A》放上B书架|将《A》归到B书架|把《A》从B书架拿下来|撤下B书架上的《A》
folder 文档 文件夹 复制文档 移动文档 把文档「A」复制到B文件夹|在B文件夹存一份文档「A」的副本|把文档「A」移动到B文件夹|将文档「A」挪进B文件夹
notify 账号 频道 订阅频道 退订频道 用账号A订阅B频道|给账号A加上B频道订阅|取消账号A对B频道的订阅|用账号A退订B频道
device 设备 房间 绑定设备 解除绑定 把设备A绑定到B房间|在B房间关联设备A|解除设备A与B房间的绑定|把设备A从B房间解绑
team 员工 项目 分配项目 移出项目 让A参与B项目|把员工A分配到B项目|让A退出B项目|从B项目移除员工A
store 商品 仓库 入库 出库 往B仓库放入一件A|把一件A存入B仓库|从B仓库取一件A出来|给B仓库的一件A办理出库
queue 任务 队列 加入队列 移出队列 把任务A排进B队列|往B队列加入任务A|从B队列撤下任务A|把任务A移出B队列
review 稿件 编辑 提交审阅 撤回审阅 把稿件《A》交给B审阅|请B审核《A》这篇稿件|撤回给B审阅的稿件《A》|把发给B审稿的《A》收回来
garden 区域 水泵 开始浇水 停止浇水 用水泵B给A区浇水|启动B泵灌溉A区|停止用B泵给A区浇水|关闭A区的B号水泵
scene 灯具 场景 加入场景 从场景移除 将灯具A加入B场景|往B场景添加灯具A|把灯具A从B场景撤下|移除B场景中的灯具A
board 卡片 看板 添加卡片 移除卡片 把卡片A贴到B看板|给B看板加卡片A|摘下B看板里的卡片A|从B看板移除卡片A
route 站点 线路 增加站点 移除站点 在线路B加一站A|让B线路增设A站|从线路B移除A站|取消B线路的A站
radio 节目 播放列表 添加节目 移除节目 把节目《A》加到B播放列表|在播放列表B添加《A》|把节目《A》移出B播放列表|从B播放列表撤下《A》
sample 样品 柜子 存入样品 取出样品 把样品A放进B柜|用B柜存放样品A|从B柜取出样品A|拿出存放在B柜的样品A
event 参与者 活动 报名活动 取消报名 给A报名B活动|让A参加B活动|取消A对B活动的报名|让A退出B活动
demo 展品 展厅 布展 撤展 把A陈列在B展厅|让展品A在B展厅展出|把A从B展厅撤下|撤掉展厅B里的展品A
vocab 单词 词表 加入词表 从词表移除 将单词A收录进B词表|在B词表添加单词A|从B词表划掉A|移除B词表中的单词A
game 角色 装备 穿戴装备 卸下装备 让A穿戴B|给A装上B|帮A卸下B|从A身上摘下B
loan 读者 书名 借书 还书 替A借本《B》|把《B》借给A|替A归还《B》|帮A办理《B》的还书手续""".splitlines()
examples="""稻香 童年 夜曲 小幸运 海阔天空 夏夜|通勤 跑步 午后 放松 周末 轻音乐
毕业照 湖边晚霞 合影 日落 家庭照 春游|假日记录 朋友 家人 毕业季 旅行 年度精选
小林 小陈 阿敏 周华 林强 潘安|研发 营销 行政 美术 设计 运营
周报 采购计划 旅行日记 读书记录 会议纪要 项目总结|重要 归档 待办 生活 学习 工作
郑洁 晓东 王老师 宋宁 陈红 李然|书法 英语入门 线描 水彩 概率论 烘焙
山海经 呐喊 灰姑娘 红楼梦 骆驼祥子 西游记|文学 童话 古典 儿童 收藏 外借
计划书 成本清单 个人简历 季度报告 设计草稿 预算表|备份 桌面 归档 草稿箱 共享资料 项目资料
小米粒 米糕 橘子汽水 白鹭 小满 西柚|旅行 摄影 电影 编程 天文 读书
客厅灯 小音箱 暖气片 投影仪 空气净化器 落地扇|客厅 卧室 厨房 书房 餐厅 走廊
徐文 陈经理 周涛 孙琳 吴丹 小姚|北极星 春芽 星火 雏鹰 远航 新城
矿泉水 纸巾 纸杯 扳手 雨伞 水彩笔|东侧 中转 总部 临时 南区 苏州
缩略图生成 索引重建 发票导出 日志整理 对账 报表生成|高优先级 常规 夜间 批处理 低优先级 备用
雨后的村庄 夜行记 秋日随笔 远方 山路 老照片|吴老师 杨帆 陶然 小梁 李编辑 张编辑
蔬菜 绿化 果树 温室 苗圃 试验|东侧 备用 主力 南侧 西侧 一号
阅读灯 壁灯 射灯 床头灯 落地灯 吊灯|晚餐 离家 深夜 阅读 回家 影院
回访客户 校对文案 更新原型 需求确认 测试设备 核对账单|本周重点 已完成 排期中 待审核 待跟进 下周计划
动物园 青年路 火车站 会展中心 西湖 公园北门|机场快线 环城快线 市区专线 海边观光 公园专线 夜班专线
睡前故事 清晨新闻 音乐时间 午间茶话 每日英语 书摘|路上听 睡前 晚饭后 早餐 周末精选 夜班
蓝色玻璃 红色布料 木纹纸 透明薄膜 棉花 沙砾|左侧 靠窗 蓝色 大厅 储物 备用
小黄 李梅 何老师 周平 顾先生 陈曦|读书会 联谊会 棋艺赛 茶话会 亲子游 徒步
翠玉杯 漆盒 唐三彩 油纸伞 铜镜 瓷瓶|历史 临时 民俗 常设 珍品 中央
apple star whale ocean lemon morning|核心 易错 每日复习 基础词汇 旅行口语 小学英语
小剑客 游侠 猎人 法师 骑士 冰龙|白银盾 星光剑 红宝石戒指 皮甲 护腕 黑色披风
赵峰 丁明 林琳 秦雪 郭华 苏青|老人与海 城南旧事 苏菲的世界 小王子 活着 朝花夕拾""".splitlines()
def pool(split):
 first=['松月云晨清秋青沐竹霜岚白雪林紫星雨南海小墨山天澄红春夏冬','琥玉蓝落诗雁','橙金飞羽新风'][split]
 return [a+b for a,b in product(first,'溪泉舟桥照歌禾明安原平宁川茶遥屿野亭辰锦帆华桐阳子乐青空尘尹霞欣然树思然心宁')]
def digits(r,n):
 return '-'.join(str(r.randrange(11,99)) for _ in range(n))
def tool(name,desc,fields):
 prop={k:dict(type='string',description=v) for k,v in fields.items()}
 prop['note']=dict(type='string',description='备注，仅在明确给出备注时填写')
 return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties=prop,required=list(fields))))
def ask(r,k):
 return r.choice(['请问{}是什么？','还需要你提供{}。','可以告诉我{}吗？','请补充一下{}。','请确认具体的{}。']).format(k)
def make(split,emit):
 r=random.Random(404+split)
 pool0=list(dict.fromkeys(pool(split)))
 for di in (range(20) if not split else range(18+2*split,20+2*split)):
  domain,f,h,v,w,templates=specs[di].split()
  for i in range(500 if not split else 130):
   direction=r.randrange(2)
   verb=[v,w][direction]
   labels=[f,h]+(['工作区'] if i%4==0 else [])
   keys=r.sample(list('abcdefghjkmnpqrstuvxyz'),len(labels)) if r.random()<.5 else ['subject','target','workspace'][:len(labels)]
   ops=[domain+'_add',domain+'_remove'] if r.random()<.45 and domain!='folder' else r.sample(['fn'+str(u) for u in range(10,99)],2)
   if domain=='garden' and ops[0]=='garden_add':ops=['pump_start','pump_stop']
   tools=[tool(n,desc,dict(zip(keys,labels))) for n,desc in zip(ops,[v,w])]
   if i%3==0:tools.append(tool('lookup_'+domain,'只查询'+f+'与'+h+'的现有关系',dict(zip(keys,labels))))
   r.shuffle(tools)
   vals=r.sample(pool0,len(labels))
   if r.random()<.67:
    words=examples[di].split('|')
    for j in r.sample([0,1],r.choice([1,2])):vals[j]=r.choice(words[j].split())
   missing=r.randrange(len(labels))
   # Keep the same number of digit runs even after removing one required field.
   numeric=[j for j in range(len(vals)) if j!=missing]
   for _ in range((i//2)%3):
    ix=r.choice(numeric)
    vals[ix]+='-'+digits(r,1)
   if i%7==0 and (i//2)%3==0 and di!=21:vals[0]=r.choice(['Luna','Jade','Sora','Taro','Coco','Rin'])+vals[0]
   a,b=vals[:2]
   if any(v in u for j,v in enumerate(vals) for k,u in enumerate(vals) if j!=k):continue
   note=r.choice(['加急','本周','内部','复核','例行']) if r.random()<.16 else None
   args=dict(zip(keys,vals))
   if note:args['note']=note
   suffix=('，工作区是'+vals[2] if len(vals)==3 else '')+('，备注写'+note if note else '')
   raw=templates.split('|')[direction*2+r.randrange(2)].replace('A','{a}').replace('B','{b}').format(a=a,b=b)+suffix
   if split:raw=r.choice(['请办理{}。','我想{}。','事情是这样的，{}。']).format(raw)
   prefix=r.choice(['','麻烦','帮我','劳驾，','现在','请你','能不能','这次请','方便的话，','请马上']) if not split else ''
   query=prefix+raw
   if i%9==0 and not split:query='先前说的不算，改成'+raw
   call=dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name=ops[direction],arguments=args))])
   def row(k,text,target,history=None):
    emit(k,text,target,tools=tools,history=history,domain=domain)
   if not split and i%5 in (1,3):
    parts=[x+'为'+y for x,y in zip(labels,vals)]
    r.shuffle(parts)
    known='，'.join(parts)+('，备注写'+note if note else '')
    query=r.choice(['请办理{v}，{x}','{x}，帮我{v}','麻烦{v}。{x}','{v}一下，{x}','{x}，我想{v}','{x}，现在就办{v}吧']).format(v=verb,x=known)
   row('正常调用',query,call)
   if i>=(340 if not split else 100):continue
   remain=[x+y for j,(x,y) in enumerate(zip(labels,vals)) if j!=missing]
   r.shuffle(remain)
   known='，'.join(remain)+('，备注写'+note if note else '')
   short=r.choice(['请办理{v}，{x}','{x}，帮我{v}','麻烦{v}。{x}','{v}一下，{x}','{x}，我想{v}','{x}，现在就办{v}吧','{v}，{x}，还缺什么？'] if not split else ['想办{v}，目前有{x}','{x}。要办的是{v}']).format(v=verb,x=known)
   if i%5==0:
    short=raw.replace(vals[missing],r.choice(['未指定','待定','尚不清楚','待补充'] if not split else ['暂缺','未知']))
   elif not split:
    short=short.replace(f+vals[0],f+'为'+vals[0]).replace(h+vals[1],h+'为'+vals[1])
   clarification=ask(r,labels[missing])
   row('缺参追问',short,clarification)
   neg,ans=r.choice([('先不要{}','好的，暂不操作。'),('别执行这条指令：{}','好的，不执行这条指令。'),('我改变主意了，不用{}','明白，不会执行。'),('{}，算了，别办了','好的，保持原样。'),('把“{}”作为示例，不要操作','明白，这只是示例。'),('假如要{}，需要告诉你哪些信息？','需要提供'+'、'.join(labels)+'。'),('只复述这句话，不要执行：“{}”',raw)] if not split else [('请保持现状，禁止{}','好的，保持现状。'),('这里只是举例：{}。不要真的操作','明白，不执行。')])
   row('禁止与纠错',neg.format(raw),ans)
   if i<(270 if not split else 80):
    hist=[dict(role='user',content=short),dict(role='assistant',content=clarification)]
    if i%7==0:row('多轮','算了，先别办。','好的，暂不操作。',hist)
    elif i%7==1:
     corrected=r.choice(pool0)
     changed=dict(args)
     changed[keys[missing]]=corrected
     fixed=dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name=ops[direction],arguments=changed))])
     row('多轮',f'{vals[missing]}，不对，改成{corrected}。',fixed,hist)
    else:row('多轮',r.choice(['就是{}','{}，请继续','{}','用{}吧']).format(vals[missing]),call,hist)
