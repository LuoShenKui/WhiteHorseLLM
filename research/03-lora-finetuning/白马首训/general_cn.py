"""Local short-answer and balanced multiple-choice ability probes."""
from itertools import permutations

FACTS="""一年有几个季度？ 4 3 6 12
地球的天然卫星叫什么？ 月球 火星 金星 太阳
中国的首都是哪座城市？ 北京 上海 广州 南京
太阳通常从哪个方向升起？ 东方 西方 南方 北方
一小时有多少分钟？ 60 30 24 100
水结成的固体通常叫什么？ 冰 雪 雾 霜
《西游记》中手持金箍棒的是谁？ 孙悟空 唐僧 猪八戒 沙僧
鱼主要用什么器官在水里呼吸？ 鳃 肺 翅膀 鱼鳍
《静夜思》的作者是谁？ 李白 杜甫 王维 苏轼
正方形有几条边？ 4 3 5 6
一年中春季之后是哪个季节？ 夏季 秋季 冬季 春季
在中文十二生肖中排第一的动物是什么？ 鼠 牛 龙 虎
一个星期有多少天？ 7 5 6 8
地球围绕哪颗恒星公转？ 太阳 北极星 月球 火星
用来测量温度的常见仪器叫什么？ 温度计 直尺 天平 指南针
一米等于多少厘米？ 100 10 1000 60
蚕吐出的天然纤维叫什么？ 蚕丝 棉花 羊毛 亚麻
植物进行光合作用时吸收哪种主要气体作为碳源？ 二氧化碳 氧气 氮气 氢气
三国故事中刘备、关羽与谁桃园结义？ 张飞 赵云 曹操 孙权
一年有几个月？ 12 10 24 30"""
WORDS="""填一个字补全成语「画蛇添＿」。 足 手 翼 眼
「冷」的反义词是什么？ 热 冰 凉 寒
填一个字补全成语「守株待＿」。 兔 鱼 鸟 马
「黑」的反义词是什么？ 白 灰 夜 暗
「他慢慢地走进教室」中，表示动作快慢的叠词是什么？ 慢慢 教室 走进 他
补全「床前明月光，疑是地上＿」。 霜 雪 花 冰
填一个量词「一＿白纸」。 张 条 只 辆
「小猫追着蝴蝶跑」中，被追的是什么？ 蝴蝶 小猫 小狗 蜻蜓
「高」的反义词是什么？ 低 长 大 远
用一个字填空「一心一＿」。 意 生 手 理
「小红把雨伞借给小刚」中，谁借出了雨伞？ 小红 小刚 小明 小王
填一个字补全成语「亡羊补＿」。 牢 圈 门 网
填一个量词「一＿汽车」。 辆 把 张 匹
「早」的反义词是什么？ 晚 晨 快 先
「小鱼被白鹭叼走了」中，谁叼走了小鱼？ 白鹭 小鱼 麻雀 老鹰
填一个字补全成语「井底之＿」。 蛙 鱼 龙 蛇
「左」的反义词是什么？ 右 上 下 前
补全「春眠不觉晓，处处闻啼＿」。 鸟 鸡 虫 风
填一个量词「一＿马」。 匹 辆 本 封
填一个字补全成语「掩耳盗＿」。 铃 鼓 笛 钟"""

def items(rng):
    for kind,block in [('常识',FACTS),('语文',WORDS)]:
        for line in block.splitlines():
            q,*opts=line.split()
            yield kind,q,opts
    names='小青 小兰 小华 小李 小刚 阿宁 阿月 小梅 小云 小海 小南 小乐'.split()
    for i in range(20):
        a,b,c,d=rng.sample(names,4)
        q=[f'{a}比{b}早到，{c}比{a}早到。谁最早到？',
           f'{a}把钥匙交给{b}，随后{b}又把钥匙交给{c}。最后钥匙在谁手中？',
           f'{b}比{a}高，{c}比{b}高。谁最高？',
           f'原计划{a}值日，因生病改由{c}代替，{b}负责检查。谁实际值日？'][i%4]
        yield '阅读',q,[c,a,b,d]
    for i in range(20):
        a,b=rng.randint(11,36),rng.randint(2,9)
        x,y=rng.sample(range(2,10),2)
        q,g=[(f'{a}加{b}等于多少？',a+b),(f'{a}减{b}等于多少？',a-b),
             (f'{x}乘{y}等于多少？',x*y),(f'{x*y}除以{y}等于多少？',x)][i%4]
        yield '算术',q,list(map(str,[g,g-1,g+1,g+2]))
    for i in range(20):
        pool='铅笔 雨伞 牛奶 黄瓜 手表 书包 帽子 牙刷 气球 窗户 饼干 鲜花'.split()
        obj=pool[i//4+i%4]
        opts=[obj]+rng.sample([w for w in pool if w!=obj],3)
        a,b,c,d=opts
        q=[f'请只回复引号里的内容：「{a}」。',
           f'从清单「{b}、{a}、{c}、{d}」中只写出第二项。',
           f'订单信息为“商品={a}，数量=3”。仅提取商品名。',
           f'请只返回括号内部的词：{b}（{a}）{c}。'][i%4]
        yield '指令',q,opts

def general(rng):
    keys=list('ABCD')*5
    seen=set()
    for i,(kind,q,opts) in enumerate(items(rng)):
        assert len(set(opts))==4 and q not in seen,q
        seen.add(q)
        if i%20==0:rng.shuffle(keys)
        gold=opts[0]
        fmt='num' if gold.isdigit() else 'cn'
        lead='只写答案，不要解释。'+('用阿拉伯数字表示。' if fmt=='num' else '')
        data=dict(section='通用',kind=kind,pair=str(i),query=q,rule=kind)
        yield dict(**data,mode='短答',gold=gold,fmt=fmt,prompt=lead+'\n'+q)
        key=keys[i%20]
        distract=opts[1:]
        rng.shuffle(distract)
        distract.insert('ABCD'.index(key),gold)
        suffix='\n'.join(k+'. '+v for k,v in zip('ABCD',distract))
        yield dict(**data,mode='选择',gold=key,fmt='ab',prompt='单选题。只输出正确选项的字母，不要解释。\n'+q+'\n'+suffix)
