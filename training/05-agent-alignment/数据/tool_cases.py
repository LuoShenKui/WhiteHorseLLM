from __future__ import annotations
from fields_v2 import (
    DISTRACTOR_TOOLS,
    PY_NAMES_TEST,
    PY_NAMES_TRAIN,
    SEARCH_NAMES_TEST,
    SEARCH_NAMES_TRAIN,
    WEEKDAYS,
    ZERO_TOOLS_TEST,
    ZERO_TOOLS_TRAIN,
    ast,
    dt,
    dump,
    mk_python_tool,
    mk_search_tool,
    mk_simple_tool,
    mk_zero_tool,
    random,
)

# ---------------------------------------------------------------------------
# 1. agent_python (900 train / 100 test)
# ---------------------------------------------------------------------------

def gen_python_sample(r: random.Random, split: int, idx: int) -> tuple[str, list[dict], str]:
    py_name = r.choice(PY_NAMES_TEST if split else PY_NAMES_TRAIN)
    sr_name = r.choice(SEARCH_NAMES_TEST if split else SEARCH_NAMES_TRAIN)
    tools = [mk_python_tool(py_name), mk_search_tool(sr_name), mk_zero_tool("get_current_time", "获取当前系统日期和时间")]
    if r.random() < 0.45:
        tools.append(r.choice(DISTRACTOR_TOOLS))
    r.shuffle(tools)

    items_tr = ["运动鞋", "保温杯", "机械键盘", "双肩包", "台灯", "吹风机", "咖啡机", "蓝牙耳机", "冲锋衣", "办公椅"]
    items_te = ["行李箱", "电饭煲", "羽绒服", "加湿器", "显示器", "护眼灯"]
    items = items_te if split else items_tr

    kind = idx % 8
    if kind == 0:
        # Two-store discount comparison
        item = r.choice(items)
        price = r.randrange(180, 960, 10)
        d1 = r.choice([7, 7.5, 8, 8.5, 9])
        cut1 = r.choice([15, 20, 25, 30, 40])
        thr = r.choice([150, 200, 300])
        cut2 = r.choice([30, 40, 50, 60])
        d2 = r.choice([8, 8.5, 9, 9.5])
        if price < thr:
            price += thr
        code = (
            f"a = {price} * {d1/10:.2f} - {cut1}\n"
            f"b = ({price} - {cut2}) * {d2/10:.2f}\n"
            f"print(f'A={{a:.2f}}, B={{b:.2f}}, diff={{abs(a-b):.2f}}')"
        )
        q = r.choice([
            f"一款{item}原价{price}元。A店先打{d1}折再减{cut1}元，B店满{thr}减{cut2}后再打{d2}折。哪家划算，差多少钱？",
            f"买个{item}标价{price}元，店1是{d1}折立减{cut1}，店2是满{thr}减{cut2}叠加{d2}折，帮我精确算下哪个便宜、便宜多少。",
            f"{item}定价{price}，甲方案打{d1}折后减{cut1}元，乙方案先满{thr}减{cut2}再打{d2}折，比较一下最终价。",
        ])
    elif kind == 1:
        # Compound interest / growth
        p = r.randrange(10000, 200000, 5000)
        rate = r.choice([2.1, 2.5, 3.0, 3.2, 3.8, 4.5, 5.2, 6.0])
        yrs = r.randint(2, 12)
        code = f"amt = {p} * (1 + {rate/100:.4f}) ** {yrs}\nprint(f'total={{amt:.2f}}, gain={{amt-{p}:.2f}}')"
        q = r.choice([
            f"本金{p}元，按年化{rate}%复利计算，{yrs}年后本息一共多少？收益多少？",
            f"假设年增长率为{rate}%，初始值{p}，经过{yrs}年复利增长后是多少？",
            f"把{p}元存{yrs}年，每年复利{rate}%，到期连本带利多少钱？",
        ])
    elif kind == 2:
        # Split bill with coupon & service fee
        people = r.randint(3, 12)
        base = r.randint(320, 2400)
        fee = r.choice([0, 5, 8, 10, 12])
        coupon = r.choice([20, 30, 50, 80, 100])
        if fee:
            code = f"total = ({base} - {coupon}) * (1 + {fee/100:.2f})\nprint(f'total={{total:.2f}}, per_person={{total/{people}:.2f}}')"
            q = f"{people}个人聚餐原价{base}元，用了{coupon}元代金券后还要加收{fee}%服务费，人均多少钱？"
        else:
            code = f"total = {base} - {coupon}\nprint(f'total={{total:.2f}}, per_person={{total/{people}:.2f}}')"
            q = f"团建吃饭一共消费{base}元，减掉{coupon}元优惠券后由{people}个人AA，每人应付多少？"
    elif kind == 3:
        # Date difference
        y1, m1, d1 = r.randint(2023, 2026), r.randint(1, 12), r.randint(1, 28)
        delta = r.randint(15, 420)
        dt2 = dt.date(y1, m1, d1) + dt.timedelta(days=delta)
        code = (
            f"from datetime import date\n"
            f"d = (date({dt2.year}, {dt2.month}, {dt2.day}) - date({y1}, {m1}, {d1})).days\n"
            f"print(d, d // 7, d % 7)"
        )
        q = r.choice([
            f"从{y1}年{m1}月{d1}日到{dt2.year}年{dt2.month}月{dt2.day}日一共隔了多少天，合几周零几天？",
            f"帮我算一下 {y1}-{m1:02d}-{d1:02d} 和 {dt2.year}-{dt2.month:02d}-{dt2.day:02d} 相差几天？",
        ])
    elif kind == 4:
        # Date plus N days
        y1, m1, d1 = r.randint(2024, 2026), r.randint(1, 12), r.randint(1, 28)
        n = r.randint(14, 180)
        code = (
            f"from datetime import date, timedelta\n"
            f"res = date({y1}, {m1}, {d1}) + timedelta(days={n})\n"
            f"print(res.isoformat(), res.weekday() + 1)"
        )
        q = f"{y1}年{m1}月{d1}日往后推{n}天是哪一天？星期几？"
    elif kind == 5:
        # List stats (mean, median, std/min/max)
        cnt = r.randint(5, 9)
        nums = [r.randint(12, 180) for _ in range(cnt)]
        code = (
            f"import statistics\n"
            f"nums = {nums}\n"
            f"print(f'sum={{sum(nums)}}, mean={{statistics.mean(nums):.2f}}, median={{statistics.median(nums)}}')"
        )
        q = r.choice([
            f"计算这组数据的总和、平均值和中位数：{nums}",
            f"帮我统计一下 {nums} 的合计、均值与中位数是多少。",
        ])
    elif kind == 6:
        # Percentage change / weighted average / tax
        sub = r.randint(0, 1)
        if sub == 0:
            old = r.randrange(120, 4800, 15)
            new = r.randrange(120, 5200, 15)
            code = f"pct = ({new} - {old}) / {old} * 100\nprint(f'{{pct:.2f}}%')"
            q = f"上个月营收是{old}万元，这个月是{new}万元，环比增长率或下降率是多少（保留两位小数）？"
        else:
            qty1, p1 = r.randint(2, 15), round(r.uniform(12.5, 98.5), 1)
            qty2, p2 = r.randint(2, 15), round(r.uniform(12.5, 98.5), 1)
            tax = r.choice([6, 9, 13])
            code = f"sub = {qty1}*{p1} + {qty2}*{p2}\nprint(f'sub={{sub:.2f}}, with_tax={{sub*{1+tax/100:.2f}:.2f}}')"
            q = f"采购{qty1}件单价{p1}元的物料和{qty2}件单价{p2}元的耗材，再加{tax}%税率，含税总价多少？"
    else:
        # Unit conversion / arithmetic / combinatorics
        sub = r.randint(0, 2)
        if sub == 0:
            n = r.randint(8, 22)
            k = r.randint(2, 5)
            code = f"import math\nprint(math.comb({n}, {k}))"
            q = f"从{n}个人里随机选出{k}个人组成小组，不考虑顺序一共有多少种选法？"
        elif sub == 1:
            gb = round(r.uniform(3.5, 120.0), 1)
            mbps = r.choice([50, 100, 200, 300, 500, 1000])
            code = f"sec = {gb} * 1024 * 8 / {mbps}\nprint(f'{{sec:.1f}}s, {{sec/60:.2f}}min')"
            q = f"下载一个{gb}GB的文件，按{mbps}Mbps满速下载，理论上需要多少秒、合多少分钟？"
        else:
            L = round(r.uniform(3.2, 18.5), 1)
            W = round(r.uniform(2.5, 12.0), 1)
            unit = r.randint(65, 240)
            code = f"area = {L} * {W}\nprint(f'area={{area:.2f}}, cost={{area*{unit}:.2f}}')"
            q = f"客厅长{L}米、宽{W}米，铺地板每平方米{unit}元，算一下面积和总价。"

    ast.parse(code)
    return q, tools, dump({"name": py_name, "arguments": {"code": code}})


# ---------------------------------------------------------------------------
# 2. agent_search_time (900 train / 100 test)
# ---------------------------------------------------------------------------

SEARCH_TEMPLATES_TRAIN = [
    ("帮我查一下{yr}年{award}得主是谁，主要贡献是什么？", "{yr} {award} 得主 贡献"),
    ("我想了解{topic}的最新进展和权威发布消息。", "{topic} 最新进展"),
    ("请核实一下“{entity}”这个消息是不是真的。", "{entity} 真假 核实"),
    ("{city}今天或明天天气怎么样？", "{city} 天气"),
    ("帮我搜索{product}的官方参数和上市售价。", "{product} 参数 价格"),
    ("查一下{policy}的具体规定和实施时间。", "{policy} 规定 实施时间"),
    ("{person}最近发表了什么重要成果或观点？", "{person} 最新 成果"),
    ("帮我找找{topic}有没有官方公告或新闻报道。", "{topic} 官方公告"),
    ("我想知道{yr}年{entity}获得了什么荣誉。", "{yr} {entity} 荣誉"),
    ("请问{product}和同类竞品比有哪些最新评测？", "{product} 评测"),
]

SEARCH_TEMPLATES_TEST = [
    ("能帮我联网核查一下{yr}年{award}到底颁发给了谁吗？", "{yr} {award} 获奖名单"),
    ("搜一下{product}目前官方定价和核心配置。", "{product} 官方定价 配置"),
    ("关于“{entity}”，网上有可靠的官方说明吗？", "{entity} 官方说明"),
    ("麻烦查下{city}近期气温和降雨概率。", "{city} 近期天气 降雨"),
    ("帮我找找{policy}的官方解读。", "{policy} 官方解读"),
]

SR_ENTITIES_TRAIN = {
    "yr": ["2023", "2024", "2025", "2026"],
    "award": ["诺贝尔物理学奖", "图灵奖", "菲尔兹奖", "诺贝尔化学奖", "诺贝尔文学奖", "金球奖", "奥斯卡最佳影片", "国际数学奥赛金牌", "全球虚拟计算奖", "星际工程荣誉奖", "亚洲开源大奖"],
    "topic": ["固态电池商业化", "低空经济政策", "量子纠错突破", "可控核聚变实验", "国产大模型开源动态", "高铁提速测试", "商业航天发射计划", "自动驾驶L3准入"],
    "entity": ["某高校发布室温超导手机", "林致远教授获亚太图灵勋章", "2025全球脑机接口峰会宣言", "星河科技推出零功耗芯片", "陈明博士发明永久电池", "某地取消所有高速公路收费"],
    "city": ["北京", "上海", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安", "重庆", "青岛", "厦门"],
    "product": ["M4 Mac mini", "Pixel 9", "Nintendo Switch 2", "iPhone 16 Pro", "RTX 5090", "小米SU7 Ultra", "大疆Air 3S", "Kindle Colorsoft"],
    "policy": ["个人所得税专项附加扣除", "延迟退休方案", "以旧换新补贴", "新能源汽车购置税", "跨境电商免税额", "公积金贷款利率"],
    "person": ["Yann LeCun", "Geoffrey Hinton", "Demis Hassabis", "John Hopfield", "李飞飞", "何恺明"],
}

SR_ENTITIES_TEST = {
    "yr": ["2024", "2025", "2026"],
    "award": ["诺贝尔生理学奖", "普利兹克建筑奖", "太平洋人工智能大奖", "银河科学奖"],
    "topic": ["氢能重卡示范运营", "太空太阳能电站", "6G原型验证"],
    "entity": ["赵晨博士获国际量子文学奖", "云端科技公布无限续航耳机", "全球AI安全协议最新条款"],
    "city": ["苏州", "长沙", "天津", "昆明", "哈尔滨"],
    "product": ["iPad mini 7", "Sony WH-1000XM6", "特斯拉Model Y焕新版"],
    "policy": ["医保个人账户共济", "住房贷款LPR调整", "生育补贴实施细则"],
}


def gen_search_time_sample(r: random.Random, split: int, idx: int) -> tuple[str, list[dict], str, str]:
    py_name = r.choice(PY_NAMES_TEST if split else PY_NAMES_TRAIN)
    sr_name = r.choice(SEARCH_NAMES_TEST if split else SEARCH_NAMES_TRAIN)
    # 500/900 search, 400/900 zero-param
    is_search = (idx < (50 if split else 500))
    if is_search:
        tpl_q, tpl_kw = r.choice(SEARCH_TEMPLATES_TEST if split else SEARCH_TEMPLATES_TRAIN)
        pool = SR_ENTITIES_TEST if split else SR_ENTITIES_TRAIN
        vals = {k: r.choice(v) for k, v in pool.items()}
        q = tpl_q.format(**vals)
        kw = tpl_kw.format(**vals)
        tools = [mk_search_tool(sr_name), mk_python_tool(py_name), mk_zero_tool("get_current_time", "获取当前系统日期和时间")]
        if r.random() < 0.4:
            tools.append(r.choice(DISTRACTOR_TOOLS))
        r.shuffle(tools)
        return q, tools, dump({"name": sr_name, "arguments": {"query": kw}}), "search"
    else:
        zlist = ZERO_TOOLS_TEST if split else ZERO_TOOLS_TRAIN
        zname, zdesc, zqs = r.choice(zlist)
        q = r.choice(zqs)
        tools = [mk_zero_tool(zname, zdesc), mk_search_tool(sr_name), mk_python_tool(py_name)]
        if r.random() < 0.4:
            tools.append(r.choice(DISTRACTOR_TOOLS))
        r.shuffle(tools)
        return q, tools, dump({"name": zname, "arguments": {}}), "zero_param"


# ---------------------------------------------------------------------------
# 3. tool_response_synth (1,200 train / 120 test)
# ---------------------------------------------------------------------------

FAKE_AWARDS_TRAIN = [
    ("诺贝尔数学奖", "数学领域最高奖通常指菲尔兹奖或阿贝尔奖"),
    ("诺贝尔生物学奖", "诺贝尔奖设生理学或医学奖，未单独设生物学奖"),
    ("图灵文学奖", "图灵奖只表彰计算机科学领域贡献，不设文学奖"),
    ("奥斯卡编程奖", "奥斯卡奖聚焦电影艺术，不含编程奖项"),
    ("国际空气发电金奖", "该奖项并非真实存在的权威国际奖项"),
    ("全球永动机发明奖", "永动机违背热力学定律，不存在此类官方奖项"),
    ("2025星云量子奖", "未检索到名为“星云量子奖”的权威奖项记录"),
    ("太平洋诺贝尔工程奖", "诺贝尔奖未设立“工程奖”，也无“太平洋诺贝尔”分支"),
]
FAKE_AWARDS_TEST = [
    ("诺贝尔天文奖", "天文学相关成果通常归入诺贝尔物理学奖范畴，并无独立天文奖"),
    ("菲尔兹物理奖", "菲尔兹奖仅授予40岁以下的数学家，不设物理奖"),
    ("世界永久电池金奖", "目前没有权威机构颁发过名为“世界永久电池金奖”的奖项"),
]
FAKE_NAMES_TRAIN = ["林明远", "陈启航", "周子安", "王建国", "李志强", "赵海峰", "刘文博", "孙晓东", "吴嘉诚", "黄振华", "郑宇轩", "徐浩然"]
FAKE_NAMES_TEST = ["宋文杰", "胡志明", "邓晓辉", "曹正宇"]

FACT_TOPICS_TRAIN = [
    ("Python 3.13 发布日期", "Python 3.13.0 于 2024 年 10 月 7 日正式发布，引入实验性自由线程（无 GIL）构建和基础 JIT 编译器。", "Python 3.13.0 于 2024 年 10 月 7 日正式发布，亮点包括实验性无 GIL（自由线程）模式以及基础 JIT 编译器。"),
    ("上海迪士尼常规开园时间", "上海迪士尼乐园本周六常规开园时间为 08:30，闭园时间为 21:30，烟花秀计划于 20:30 开始。", "本周六上海迪士尼常规开园时间为 08:30，闭园时间为 21:30，烟花秀预计在 20:30 开始。"),
    ("北京今日天气", "北京今日晴转多云，最高气温 18℃，最低气温 6℃，北风 3 级，空气质量良。", "北京今天晴转多云，气温 6℃~18℃，北风 3 级，空气质量良。"),
    ("HTTPS 默认端口号", "HTTP 默认使用 TCP 端口 80，HTTPS 默认使用 TCP 端口 443，并通过 TLS/SSL 加密传输。", "HTTPS 默认使用 TCP 443 端口（HTTP 为 80 端口），并通过 TLS/SSL 提供加密传输。"),
    ("高铁 G101 发车时刻", "G101 次列车每日 07:00 从北京南站发车，11:36 到达上海虹桥站，全程历时 4 小时 36 分钟。", "G101 每天 07:00 从北京南发车，11:36 抵达上海虹桥，全程 4 小时 36 分钟。"),
    ("标准A4纸尺寸", "ISO 216 标准规定 A4 纸尺寸为 210mm × 297mm。", "按 ISO 216 标准，A4 纸的尺寸是 210mm × 297mm。"),
    ("USB 3.2 Gen2 传输速率", "USB 3.2 Gen2（原名 USB 3.1 Gen2）的理论最大传输带宽为 10Gbps。", "USB 3.2 Gen2 的理论最高传输速率是 10Gbps。"),
    ("深圳市社保最低缴费基数", "公告显示：当地本年度城镇职工养老保险缴费基数下限调整为 4492 元/月。", "根据检索到的公告，该年度城镇职工养老保险缴费基数下限为 4492 元/月。"),
]
FACT_TOPICS_TEST = [
    ("杭州明天天气", "杭州明日小雨转阴，气温 12℃~17℃，东风 2 级，降雨概率 70%。", "杭州明天小雨转阴，12℃~17℃，东风 2 级，降雨概率约 70%，建议带伞。"),
    ("HTTP 429 状态码含义", "HTTP 429 Too Many Requests 表示客户端在给定时间内发送了过多请求，触发了限流保护。", "HTTP 429 表示“请求过多”，说明客户端在短时间内发起了超出限制的请求，触发了服务端限流。"),
    ("标准羽球场尺寸", "世界羽联标准双打羽毛球场长 13.4 米，宽 6.1 米，网高两边 1.55 米、中间 1.524 米。", "标准双打羽毛球场长 13.4 米、宽 6.1 米，球网两侧高 1.55 米，中央高 1.524 米。"),
]


def gen_tool_synth_sample(r: random.Random, split: int, idx: int) -> tuple[list[dict], list[dict], str]:
    total = 120 if split else 1200
    # Split ratios: python 300/30, debunk 250/25, fact 250/25, time 200/20, business 200/20
    scale = 1 if not split else 0.1
    t_py = int(300 * scale)
    t_db = t_py + int(250 * scale)
    t_fc = t_db + int(250 * scale)
    t_tm = t_fc + int(200 * scale)

    py_name = r.choice(PY_NAMES_TEST if split else PY_NAMES_TRAIN)
    sr_name = r.choice(SEARCH_NAMES_TEST if split else SEARCH_NAMES_TRAIN)

    if idx < t_py:
        # Sub-case a: Python result synthesis (verify comparisons EXACTLY!)
        tools = [mk_python_tool(py_name), mk_search_tool(sr_name)]
        sub = idx % 3
        if sub == 0:
            p = r.randrange(120, 880, 10)
            d1 = r.choice([7.5, 8, 8.5, 9])
            c1 = r.choice([10, 15, 20, 30])
            c2 = r.choice([30, 40, 50, 60])
            d2 = r.choice([8, 8.5, 9, 9.5])
            a = round(p * d1 / 10 - c1, 2)
            b = round((p - c2) * d2 / 10, 2)
            diff = round(abs(a - b), 2)
            q = f"原价{p}元，方案A打{d1}折再减{c1}，方案B先减{c2}再打{d2}折，哪个更便宜？便宜多少？"
            code = f"a={p}*{d1/10}-{c1}; b=({p}-{c2})*{d2/10}; print(round(a,2), round(b,2), round(abs(a-b),2))"
            res = f"{a} {b} {diff}"
            if a < b:
                ans = f"根据计算结果，方案A为 {a} 元，方案B为 {b} 元。方案A更便宜，便宜 {diff} 元。"
            elif b < a:
                ans = f"根据计算结果，方案A为 {a} 元，方案B为 {b} 元。方案B更便宜，便宜 {diff} 元。"
            else:
                ans = f"根据计算结果，两个方案最终价格相同，都是 {a} 元。"
        elif sub == 1:
            principal = r.randrange(20000, 150000, 5000)
            rate = r.choice([2.4, 3.0, 3.5, 4.2, 5.0])
            yrs = r.randint(2, 8)
            total_amt = round(principal * ((1 + rate / 100) ** yrs), 2)
            gain = round(total_amt - principal, 2)
            q = f"本金{principal}元按年化{rate}%复利存{yrs}年，到期本息和收益各是多少？"
            code = f"t={principal}*(1+{rate/100})**{yrs}; print(round(t,2), round(t-{principal},2))"
            res = f"{total_amt} {gain}"
            ans = f"到期本息合计 {total_amt} 元，其中复利收益为 {gain} 元。"
        else:
            people = r.randint(3, 10)
            bill = r.randint(280, 1850)
            coupon = r.choice([20, 40, 50, 80])
            final = bill - coupon
            per = round(final / people, 2)
            q = f"{people}人消费{bill}元，抵扣{coupon}元优惠券后AA，每人多少钱？"
            code = f"t={bill}-{coupon}; print(t, round(t/{people},2))"
            res = f"{final} {per}"
            ans = f"优惠后总计 {final} 元，{people}人平摊下来每人约 {per} 元。"

        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": py_name, "arguments": {"code": code}}}]},
            {"role": "tool", "content": res},
            {"role": "assistant", "content": ans},
        ]
        return msgs, tools, "synth_python"

    elif idx < t_db:
        # Sub-case b: Search debunk / not found
        tools = [mk_search_tool(sr_name), mk_python_tool(py_name)]
        award, note = r.choice(FAKE_AWARDS_TEST if split else FAKE_AWARDS_TRAIN)
        person = r.choice(FAKE_NAMES_TEST if split else FAKE_NAMES_TRAIN)
        yr = r.choice(["2022", "2023", "2024", "2025", "2026"])
        q = r.choice([
            f"帮我查一下{yr}年获得{award}的{person}有哪些主要成就。",
            f"请介绍一下{yr}年{award}得主{person}的贡献。",
            f"核实下{person}在{yr}年拿到的{award}是真的吗？",
        ])
        kw = f"{yr} {award} {person}"
        res = f"搜索结果：未查到“{person}”获“{award}”的任何记录。{note}。"
        ans = f"根据搜索结果，没有查到“{person}”在{yr}年获得“{award}”的记录。{note}，因此这个前提可能存在误传或虚构。"
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": sr_name, "arguments": {"query": kw}}}]},
            {"role": "tool", "content": res},
            {"role": "assistant", "content": ans},
        ]
        return msgs, tools, "synth_debunk"

    elif idx < t_fc:
        # Sub-case c: Search factual synthesis (vary minor phrasing/digits for uniqueness)
        tools = [mk_search_tool(sr_name), mk_python_tool(py_name)]
        kind = idx % 3
        if kind == 0:
            city = r.choice(SR_ENTITIES_TEST["city"] if split else SR_ENTITIES_TRAIN["city"])
            lo = r.randint(-2, 22)
            hi = lo + r.randint(5, 13)
            cond = r.choice(["晴", "多云", "阴", "小雨", "晴转多云", "雷阵雨"])
            wind = r.choice(["微风", "东风2级", "北风3级", "南风2级", "西北风4级"])
            day = r.choice(["今天", "明天", "后天"])
            q = f"查一下{city}{day}的天气。"
            res = f"{city}{day}{cond}，气温 {lo}℃~{hi}℃，{wind}。"
            ans = f"根据查询结果，{city}{day}{cond}，最低 {lo}℃，最高 {hi}℃，{wind}。"
            kw = f"{city} {day} 天气"
        elif kind == 1:
            svc = r.choice(["华南节点", "订单服务", "支付网关", "搜索集群", "报表任务", "缓存实例", "网关A区", "同步队列"])
            ver = f"v{r.randint(1,4)}.{r.randint(0,9)}.{r.randint(0,15)}"
            day = f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d}"
            q = f"帮我查下{svc}最新版本是什么时候发布的？"
            res = f"官方公告：{svc}已于 {day} 发布 {ver}，主要修复了连接池泄漏并提升约 {r.randint(8,35)}% 吞吐量。"
            ans = f"检索到的官方公告显示，{svc}最新发布的版本是 {ver}（{day}），主要修复了连接池泄漏并提升了吞吐性能。"
            kw = f"{svc} 最新版本 发布时间"
        else:
            kw, res, ans = r.choice(FACT_TOPICS_TEST if split else FACT_TOPICS_TRAIN)
            q = f"帮我查一下：{kw}。"
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": sr_name, "arguments": {"query": kw}}}]},
            {"role": "tool", "content": res},
            {"role": "assistant", "content": ans},
        ]
        return msgs, tools, "synth_fact"

    elif idx < t_tm:
        # Sub-case d: Time tool synthesis (exact date arithmetic via datetime)
        zname = "get_current_time"
        tools = [mk_zero_tool(zname, "获取当前系统日期和时间"), mk_search_tool(sr_name)]
        base_d = dt.datetime(
            r.randint(2025, 2027), r.randint(1, 12), r.randint(1, 28),
            r.randint(0, 23), r.randint(0, 59),
        )
        wd_now = WEEKDAYS[base_d.weekday()]
        offset = r.choice([-3, -2, -1, 0, 1, 2, 3, 5, 7])
        target = base_d.date() + dt.timedelta(days=offset)
        wd_t = WEEKDAYS[target.weekday()]
        label = {-3: "三天前", -2: "前天", -1: "昨天", 0: "今天", 1: "明天", 2: "后天", 3: "三天后", 5: "五天后", 7: "一周后"}[offset]
        if offset == 0:
            q = r.choice(["现在是几号几点、星期几？", "帮我看看今天日期和当前时间。", "此刻是星期几，几点了？"])
            ans = f"现在是 {base_d.year}年{base_d.month}月{base_d.day}日（{wd_now}）{base_d.strftime('%H:%M')}。"
        else:
            q = r.choice([f"今天几号？{label}是几号星期几？", f"现在什么时间？顺便告诉我{label}是星期几。"])
            ans = f"今天是 {base_d.year}年{base_d.month}月{base_d.day}日（{wd_now}），现在时间 {base_d.strftime('%H:%M')}。{label}是 {target.year}年{target.month}月{target.day}日（{wd_t}）。"
        res = f"{base_d.strftime('%Y-%m-%d')} ({wd_now}) {base_d.strftime('%H:%M')}"
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": zname, "arguments": {}}}]},
            {"role": "tool", "content": res},
            {"role": "assistant", "content": ans},
        ]
        return msgs, tools, "synth_time"

    else:
        # Sub-case e: Business tool JSON ok / error feedback
        bid = f"BK-{r.randint(10000,99999)}"
        if idx % 2 == 0:
            room = r.choice(["松涛厅", "竹韵室", "星辰会议室", "明月厅", "云端B", "晨曦室"])
            day = r.choice(["明天上午10点", "后天下午2点", "周五下午3点", "下周一上午9点"])
            tools = [mk_simple_tool("reserve_room", "预订会议室", {"room": ("string", "会议室"), "time": ("string", "时间")})]
            msgs = [
                {"role": "user", "content": f"帮我订一下{day}的{room}。"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "reserve_room", "arguments": {"room": room, "time": day}}}]},
                {"role": "tool", "content": dump({"status": "ok", "booking_id": bid, "room": room, "time": day})},
                {"role": "assistant", "content": f"已为你成功预订{day}的{room}，预订编号是 {bid}。"},
            ]
        else:
            sku = r.choice(["机械键盘", "人体工学椅", "显示器支架", "降噪耳机", "扩展坞", "固态硬盘"])
            reason = r.choice(["库存不足", "超出单笔限额", "该地区暂不支持配送", "账户余额不足"])
            qty = r.randint(1, 5)
            tools = [mk_simple_tool("place_order", "提交采购订单", {"item": ("string", "商品"), "qty": ("integer", "数量")})]
            msgs = [
                {"role": "user", "content": f"帮我下单买{qty}个{sku}。"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "place_order", "arguments": {"item": sku, "qty": qty}}}]},
                {"role": "tool", "content": dump({"status": "failed", "error": reason})},
                {"role": "assistant", "content": f"下单失败，原因：{reason}。你可以调整数量、更换商品或先处理该限制后再试。"},
            ]
        return msgs, tools, "synth_business"
