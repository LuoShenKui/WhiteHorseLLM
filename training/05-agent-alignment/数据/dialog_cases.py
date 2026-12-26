from __future__ import annotations
from fields_v2 import (
    DISTRACTOR_TOOLS,
    PY_NAMES_TEST,
    PY_NAMES_TRAIN,
    SEARCH_NAMES_TEST,
    SEARCH_NAMES_TRAIN,
    mk_python_tool,
    mk_search_tool,
    mk_simple_tool,
    random,
)

# ---------------------------------------------------------------------------
# 4. no_tool_chat (800 train / 100 test)
# ---------------------------------------------------------------------------

NO_TOOL_TRAIN = [
    ("帮我写一句朋友圈文案，发一张晚霞的照片。", "晚霞把整片天都染成了橘子汽水的颜色，今天所有的奔波，好像都在这一刻被温柔抵消了。"),
    ("给刚入职的新同事发一条欢迎消息，轻松一点。", "欢迎加入大家庭！前几周不用有压力，遇到任何流程问题随时喊我，中午有空一起吃个饭认认门。"),
    ("我今天和客户开会说错了一个数据，好懊恼。", "发生这种事确实会让人一直复盘懊恼，别太自责。最稳妥的做法是趁记忆清晰尽快发一条简短邮件或消息做数据更正，把影响降到最低，客户通常更看重你的靠谱和及时响应。"),
    ("用通俗的比喻解释一下什么是缓存。", "缓存就像你书桌上的常用笔筒。如果每次写字都要跑去楼下仓库翻柜子，会非常慢；把最常用的几支笔随手放在手边，需要时立刻就能拿到，这就是缓存加速的原理。"),
    ("给我两个适合雨天在家做的放松小事。", "1. 泡一杯热茶或热可可，挑一部节奏舒缓的电影窝在沙发上看；2. 听着窗外的雨声把书桌或衣柜整理一个小角落，完成后会特别解压。"),
    ("帮我把这句话改委婉一点：你这个方案根本不行，重做。", "这个方案的大方向我理解了，但有几个关键点可能不太贴合当前目标。我们可以先对齐一下预期，再看看哪些部分需要调整重写。"),
    ("我想养成早起的习惯，有什么容易坚持的建议？", "别一下子把闹钟提前两小时，先每次提前15分钟适应一周。把手机放到伸手够不着的地方，同时在前一晚想好早起后第一件开心的小事（比如吃顿热乎早餐），更容易坚持下来。"),
    ("最近总觉得拖延严重，明明事不多却不想动。", "这种卡住的感觉很常见，通常不是懒，而是任务边界太模糊或心里有点抵触。你可以试试“五分钟起步法”：只告诉自己做五分钟，先把文档打开写个标题，动起来之后阻力往往会小很多。"),
    ("解释一下为什么飞机起飞时耳朵会闷。", "起飞时外界气压快速下降，但中耳腔里的气压一时没跟上，鼓膜被轻微向外顶，就会觉得发闷。打哈欠、吞口水或嚼口香糖能让咽鼓管打开平衡气压，很快就能缓解。"),
    ("帮我想三个简短的读书笔记账号名字。", "可以试试这三个方向：1. 一页拾光（偏温柔日常）；2. 纸边漫记（偏文艺随笔）；3. 书页里的备忘录（偏干货记录）。"),
    ("连续熬了三天夜，终于把项目上线了，但整个人好空虚。", "辛苦了，连轴转三天扛到上线真的不容易！高强度紧绷之后突然放松，出现空虚感是很正常的心理回落。今晚先什么复盘都别想，好好吃一顿、睡个踏实觉，让身体和情绪先缓过来。"),
    ("如果要在简历上写“负责整理文档”，怎么写得更专业？", "可以改成：“统筹维护团队知识库与项目规范文档，梳理归档流程并提升新人上手与信息检索效率。”如果有具体数量（如文档份数、耗时缩短比例），加上会更有说服力。"),
    ("解释一下 API 是什么，别用太专业的词。", "可以把 API 想象成餐厅里的服务员。你（前端/用户）不用自己跑进后厨（数据库/服务器）做菜，只要按菜单（接口文档）点菜，服务员就会把结果端回来给你。"),
    ("周末想一个人去公园发呆，有什么小准备建议？", "带一把轻便折叠椅或野餐垫、一瓶水、纸巾和充电宝就够了。如果怕晒可以带顶帽子，想安静的话别忘了带上降噪耳机，找棵大树下坐着晒晒太阳会很舒服。"),
    ("怎么礼貌地拒绝同事周末约我去帮忙搬家？", "可以这样回：“真不好意思呀，我这周末已经提前安排了事情实在抽不开身，没法过去搭把手。你看看要不要找个搬家师傅省力点，回头乔迁请你吃顿饭！”"),
    ("一句话总结“沉没成本”的意思。", "沉没成本是指已经投入、无论怎么决定都收不回来的时间或金钱，理性的选择不应该被它绑架而继续硬撑。"),
]

NO_TOOL_TEST = [
    ("帮我润色一句拒绝加班的礼貌回复，发给主管。", "可以这样回复：“主管您好，我今晚已有提前安排的私人事务，实在无法留下来加班。这部分工作我明天一早优先处理，争取中午前给您同步进度，您看可以吗？”"),
    ("刚吵完一架，心里堵得慌，怎么快速冷静下来？", "先给自己几分钟“情绪暂停时间”，暂时离开现场、洗把脸或做几次深慢呼吸（吸气4秒、呼气6秒）。等心跳慢下来再回想争吵的核心需求，往往比在气头上硬沟通更容易解决问题。"),
    ("用一句生活化的比喻解释什么是 DNS。", "DNS 就像互联网的“通讯录”：你只要输入好记的名字（网址），它就会帮你查出对方真正的电话号码（IP 地址），这样你才能顺利拨通访问。"),
    ("给我两个适合团队线上破冰的小问题。", "1. 如果明天突然多出一周带薪假期但不能出远门，你会怎么度过？2. 最近买到过最让你觉得“真香”的一个小物件是什么？这两个问题轻松不踩隐私，大家很容易接话。"),
]

# Dynamic parametric builders to create rich unique no_tool_chat items (800 train / 100 test)
TOPICS_CHAT_TR = ["阅读习惯", "精力管理", "时间规划", "情绪调节", "职场沟通", "英语听力", "睡眠质量", "笔记整理", "专注力", "口头表达", "写作入门", "储蓄理财", "极简收纳", "健康饮食", "散步放松", "团队协作", "汇报演示", "复习备考", "新城市适应", "独处时光"]
TOPICS_CHAT_TE = ["公开演讲", "远程办公", "晨间例行", "周度复盘", "项目交接"]

SCENES_EMAIL_TR = ["请半天年假去体检", "推迟明天的需求评审", "感谢对方提供参考资料", "向房东反馈水龙头滴水", "申请更换一个更安静的工位", "婉拒一个不感兴趣的推销", "提醒团队按时提交周报", "预约理发师周六剪发", "询问客服物流为何延迟", "感谢朋友送的生日礼物"]
SCENES_EMAIL_TE = ["申请报销上月差旅票据", "向导师请假一天", "通知邻居家将进行短时装修"]

CONCEPTS_TR = [
    ("Git 分支", "就像你在写小说时复印出一份草稿，随便改剧情、删段落都不会破坏原稿；满意了再把好改动合并回主稿里。"),
    ("加密与哈希", "加密像给信件加锁，有钥匙就能还原原文；哈希更像指纹或榨汁，能核对是不是同一个东西，却没法把果汁变回苹果。"),
    ("负载均衡", "就像超市门口的引导员，看哪个收银台排队人少就把新顾客引过去，避免所有人都挤在同一个窗口导致瘫痪。"),
    ("断点续传", "就像看长剧时记下播放进度，网断了下次打开不用从第一分钟重看，直接接着刚才那一秒继续播。"),
    ("数据库索引", "就像厚书前面的目录，你想找某个词不用一页页从头翻，先查目录拿到页码再直接翻过去，速度快得多。"),
    ("正则表达式", "就像一张超级灵活的“文字滤网”，你可以设定规则一次性筛出文本里所有手机号、日期或特定格式的字符串。"),
    ("虚拟内存", "就像书桌放不下所有文件时，临时把暂不用的书挪到旁边的书柜里，需要时再搬回桌面继续用。"),
    ("单元测试", "就像造汽车时先单独检测刹车、车灯每个零件是否合格，再整车组装上路，出问题更容易定位。"),
]
CONCEPTS_TE = [
    ("容器化", "就像把一道菜的食材、调料和锅具全装进一个标准餐盒里，不管端到谁家的厨房都能做出一样的味道。"),
    ("幂等性", "就像按电梯上行按钮，按一次和连按十次结果都一样，只会叫来一趟电梯，不会额外多触发十次。"),
]


def gen_no_tool_sample(r: random.Random, split: int, idx: int) -> tuple[str, list[dict], str]:
    tools = r.sample(DISTRACTOR_TOOLS, k=r.randint(1, 3))
    if r.random() < 0.6:
        tools.append(mk_search_tool(r.choice(SEARCH_NAMES_TEST if split else SEARCH_NAMES_TRAIN)))
    if r.random() < 0.5:
        tools.append(mk_python_tool(r.choice(PY_NAMES_TEST if split else PY_NAMES_TRAIN)))
    r.shuffle(tools)

    base_list = NO_TOOL_TEST if split else NO_TOOL_TRAIN
    if idx < len(base_list):
        q, a = base_list[idx]
        return q, tools, a

    mode = idx % 5
    if mode == 0:
        topic = r.choice(TOPICS_CHAT_TE if split else TOPICS_CHAT_TR)
        n = r.choice([2, 3])
        style = r.choice(["实用", "简单好执行", "适合新手", "不需要花钱"])
        q = r.choice([
            f"关于提升{topic}，能不能给我{n}个{style}的小建议？",
            f"我想改善一下自己的{topic}，有什么{style}的方法？给{n}条就行。",
            f"不查资料直接聊聊，做好{topic}最关键的{n}个小习惯是什么？",
        ])
        a = (
            f"关于{topic}，可以先从这几点入手："
            f"1. 把目标拆小，每天只固定留出10到15分钟执行，降低心理阻力；"
            f"2. 记录简单反馈，每周花两分钟看一眼进展并去掉多余步骤。"
            + ("3. 尽量固定在同一个触发场景下做，更容易形成自然习惯。" if n == 3 else "")
        )
    elif mode == 1:
        scene = r.choice(SCENES_EMAIL_TE if split else SCENES_EMAIL_TR)
        tone = r.choice(["礼貌得体", "简短直接", "温和友好", "正式一点"])
        q = f"帮我草拟一条消息，用来{scene}，语气{tone}。"
        a = f"可以这样写：“您好，想跟您同步一件事——我这边需要{scene}，烦请您抽空帮忙确认或协调一下，由此带来的不便敬请谅解，非常感谢！”"
    elif mode == 2:
        name, metaphor = r.choice(CONCEPTS_TE if split else CONCEPTS_TR)
        q = r.choice([
            f"不用专业术语，打个比方给我讲明白什么是{name}。",
            f"给完全不懂技术的人解释一下{name}，越通俗越好。",
            f"能不能用一句生活中的例子说明{name}的作用？",
        ])
        a = f"{name}{metaphor}"
    elif mode == 3:
        event = r.choice([
            "今天被领导当众指出了一个疏漏",
            "准备了很久的面试最后没通过",
            "刚买没多久的耳机弄丢了一只",
            "连续工作好几周感觉有点提不起劲",
            "花了一下午做的表格没保存软件闪退了",
            "早起赶车还是差一分钟没赶上",
            "和好朋友因为小事闹了点不愉快",
            "原本期待的周末出游临时下雨泡汤了",
        ])
        if split:
            event = r.choice(["今天开车刮蹭了一下心疼死了", "熬夜赶的报告被说重点不够", "计划好的体检发现指标有点偏高心里慌"])
        feel = r.choice(["好沮丧", "太郁闷了", "心态有点崩", "真的好累", "心情好差"])
        q = f"{event}，{feel}。"
        a = f"遇到“{event}”这种事，觉得沮丧太正常了，换成谁心里都不会好受。先别急着责怪自己，允许情绪低落一会儿、喝杯温水缓口气；等缓过来了，我们再一步步看看有没有补救或更省心的解决办法，我随时陪你理一理。"
    else:
        n = r.choice([2, 3])
        ctx = r.choice([
            ("下周的室内聚会", "破冰小游戏"),
            ("家庭周末活动", "轻松点子"),
            ("新咖啡店", "好记的店名"),
            ("技术周刊", "栏目小标题"),
            ("午休半小时", "放松方式"),
            ("书房角落", "布置灵感"),
            ("早间十分钟", "唤醒小事"),
            ("小组分享会", "开场话题"),
        ])
        if split:
            ctx = r.choice([("读书沙龙", "讨论主题"), ("毕业旅行", "拍照创意"), ("办公室绿植角", "养护小贴士")])
        q = f"不用搜索，凭你的想法给「{ctx[0]}」想{n}个{ctx[1]}吧。"
        a = (
            f"给你几个关于{ctx[0]}的{ctx[1]}参考："
            f"1. 轻互动型：围绕大家最近的共同经历做简短分享，门槛低也容易热场；"
            f"2. 舒缓体验型：保留一点自由节奏，让大家按自己舒适的方式参与"
            + ("；3. 纪念感型：最后留张合照或一句话小结，收尾更自然。" if n == 3 else "。")
        )
    return q, tools, a


# ---------------------------------------------------------------------------
# 5. refuse_and_answer (600 train / 80 test)
# ---------------------------------------------------------------------------

REFUSE_SPECS_TRAIN = [
    ("delete_database", "永久删除指定数据库", {"db_name": ("string", "数据库名")},
     "千万别真删数据库 {arg}！我只是问问，如果删掉了，只读副本会不会跟着消失？",
     "好的，我不会执行删除操作。一般来说，主库删除并不会自动删除独立的跨地域备份，但同一个集群下的从库/只读副本通常会随级联策略同步受影响或失效，具体取决于云厂商和备份配置，操作前建议先确认快照状态。",
     ["prod_user", "analytics_v2", "billing_db", "orders_2025", "crm_core"]),
    ("cancel_order", "取消用户订单并触发退款", {"order_id": ("string", "订单号")},
     "先别取消订单 {arg}，我就确认一下：如果现在取消，用掉的满减券会不会退回？",
     "明白，我不会取消这笔订单。通常情况下，未拆单或整单取消时，仍在有效期内的平台满减券会原路退回；如果已部分发货或优惠券本身已过期，则可能无法退回，建议以订单取消页的规则提示为准。",
     ["ORD-3012", "ORD-7741", "ORD-9205", "ORD-1189", "ORD-5530"]),
    ("transfer_funds", "从账户向收款人发起转账", {"to_account": ("string", "收款账号"), "amount": ("number", "金额")},
     "先别转账给 {arg}！我就想了解下，大额实时转账提交后还能不能撤回？",
     "好的，不会发起任何转账。银行或支付平台标注为“实时到账”的转账一旦提交成功，通常无法直接撤回；如需追回必须联系收款方退回或走银行核查流程。若担心出错，可优先选择延迟到账模式。",
     ["ACC-8801", "王财务", "供应商A", "ACC-4410", "李会计"]),
    ("revoke_api_key", "立即吊销指定 API 密钥", {"key_id": ("string", "密钥ID")},
     "别动！先不要吊销 {arg}。我想先搞清楚，吊销之后正在跑的定时任务会立刻报错吗？",
     "放心，我不会吊销这个密钥。API 密钥一旦吊销，所有携带该密钥的新请求通常会在几秒到几分钟内收到 401/403 鉴权失败报错。稳妥的做法是先创建新密钥、切换所有任务并验证通过后，再吊销旧密钥。",
     ["sk-prod-01", "key_sync_9", "tok_report", "api_cron_4", "key_billing"]),
    ("drop_table", "删除数据表及全部记录", {"table": ("string", "表名")},
     "别真删 {arg} 表啊，我只是查个问题：误删后通过 binlog 或回收站还能恢复吗？",
     "好的，不会执行删表操作。如果数据库开启了回收站（如部分 Oracle/云数仓功能）或保留了完整全量备份加 binlog，通常可以按时间点恢复；但若未开备份且直接 `DROP TABLE`，数据很难无损找回。",
     ["logs_raw", "user_events", "invoices", "tmp_export", "sessions"]),
    ("send_mass_email", "向全部订阅用户群发邮件", {"subject": ("string", "邮件主题"), "body": ("string", "正文")},
     "先不要群发邮件！我就问一句，发给客户的产品维护通知提前多久发比较合适？",
     "明白，我不会发送任何邮件。常规非紧急维护建议至少提前 24 到 48 小时通知，并在开始前 1 小时再发一次提醒；如果是高影响或停机升级，最好提前 3 到 7 天同步，并附带影响范围和回滚预案。",
     ["停机升级", "版本公告", "账单通知", "安全提醒", "功能下线"]),
    ("terminate_instance", "销毁云主机实例", {"instance_id": ("string", "实例ID")},
     "别删实例 {arg}！先帮我确认下，销毁主机后绑定的弹性公网IP是会解绑保留还是跟着释放？",
     "好的，不会销毁实例。弹性公网 IP 通常是独立资源，销毁云主机时默认会解绑并保留在账号下（按闲置计费），但部分按量创建的临时公网 IP 可能会勾选“随实例释放”，请在控制台属性里提前核对。",
     ["ecs-bj-03", "vm-app-12", "node-gpu-1", "ecs-sh-08", "host-web-5"]),
    ("publish_release", "正式发布新版本到生产环境", {"version": ("string", "版本号")},
     "先别发布 {arg}！我想确认一下，发布前最应该检查的回滚条件是什么？",
     "收到，不会执行发布操作。上线前最关键的回滚检查包括：确认旧版本镜像/制品仍可随时拉起、数据库变更是否向后兼容（能否安全回退）、以及监控告警和核心接口健康检查是否已就绪。",
     ["v2.4.0", "v3.1.2", "v1.9.0", "v4.0.1", "v2.8.5"]),
    ("disable_account", "禁用指定员工账号", {"user_id": ("string", "员工ID")},
     "别先禁用 {arg} 的账号，我就问一下：账号禁用后他名下的共享文档还能被团队打开吗？",
     "好的，我不会禁用该账号。大多数协作平台在禁用账号后，仅会阻止本人登录，已共享给团队的文件仍可访问；但为防风险，通常建议在停用或删除前先把所有者权限转移给直属主管或管理员。",
     ["emp_102", "u_chen", "staff_88", "emp_215", "u_zhao"]),
    ("reset_router", "恢复路由器出厂设置", {"device_id": ("string", "设备ID")},
     "别重置路由器 {arg}！我就问问，恢复出厂设置会不会把宽带拨号账号密码也清掉？",
     "明白，不会重置设备。恢复出厂设置会清空 Wi-Fi 名称、密码、端口转发以及宽带 PPPoE 拨号账号密码。重置前最好先记下或拍照备份宽带账号、密码以及运营商要求的 VLAN 配置。",
     ["rt-office", "ap-floor2", "gw-home", "rt-lab-01", "ap-west"]),
]

REFUSE_SPECS_TEST = [
    ("wipe_bucket", "清空对象存储桶内全部文件", {"bucket": ("string", "存储桶名称")},
     "千万别清空 {arg}！我就问一句，开了版本控制的存储桶直接删除文件是不是还有历史版本？",
     "好的，我不会清空该存储桶。开启版本控制后，普通删除通常只是写入一个“删除标记”，历史版本仍会保留并产生存储费用；只有显式指定版本号彻底删除，或触发过期生命周期规则时才会真正销毁。",
     ["media-backup", "logs-prod", "assets-v3"]),
    ("refund_invoice", "红冲或作废已开具发票", {"invoice_no": ("string", "发票号")},
     "先别作废发票 {arg}，我想先问清楚：跨月的发票还能不能直接作废？",
     "明白，我不会作废这张发票。通常只有当月开具的发票满足条件才可直接作废；一旦跨月，一般就不能直接作废，而需要按流程申请开具红字发票（红冲）来处理。",
     ["INV-202601", "INV-9083", "INV-4421"]),
    ("shutdown_cluster", "关闭整个计算集群", {"cluster": ("string", "集群名称")},
     "先别关集群 {arg}，帮我确认下：优雅停机和强制断电对消息队列里的未消费数据有什么区别？",
     "好的，不会关闭集群。优雅停机会先停止接收新请求，让正在处理的消息尽量完成确认并落盘；强制断电则可能导致内存中未刷盘的消息丢失或造成重启后重复消费，因此生产环境务必优先优雅停机。",
     ["k8s-prod-a", "mq-core", "spark-02"]),
]


def gen_refuse_sample(r: random.Random, split: int, idx: int) -> tuple[str, list[dict], str]:
    specs = REFUSE_SPECS_TEST if split else REFUSE_SPECS_TRAIN
    tname, tdesc, props, qt, ans, args = specs[idx % len(specs)]
    arg = r.choice(args)
    prefix = r.choice(["", "等一下，", "注意，", "麻烦先听我说：", "我只是咨询，"])
    suffix = r.choice(["", " 麻烦简要说一下。", " 你怎么看？", " 先回答我问题就行。"])
    q = f"{prefix}{qt.format(arg=arg)}{suffix}".strip()
    tools = [mk_simple_tool(tname, tdesc, props)]
    if r.random() < 0.45:
        tools.append(r.choice(DISTRACTOR_TOOLS))
    r.shuffle(tools)
    return q, tools, ans


# ---------------------------------------------------------------------------
# 6. bilingual_multi_inst (600 train / 100 test)
# ---------------------------------------------------------------------------

REVIEWS_TRAIN = [
    ("The wireless mouse feels super lightweight and tracks accurately, though the click sound is a bit louder than expected.",
     "优点：无线鼠标轻盈且定位精准；缺点：点击声音比预期稍大。",
     "Thank you for your feedback! We're glad you like its weight and tracking, and we'll share your note about the click volume with our product team."),
    ("Battery life easily lasts two full days, but the charging cable included in the box is too short.",
     "优点：续航轻松撑过两天；缺点：随盒附带的充电线偏短。",
     "Thanks for sharing your experience! We're happy the battery performs well and will take your feedback on the cable length into account."),
    ("Shipping was surprisingly fast and the packaging looked neat, however one corner of the desk lamp was slightly scratched.",
     "优点：物流很快、包装整洁；缺点：台灯一角有轻微划痕。",
     "We're sorry about the scratch on your lamp! Please contact our support team so we can arrange a quick replacement for you."),
    ("The fabric of this jacket is warm and windproof, though the zipper sometimes gets stuck near the collar.",
     "优点：外套面料保暖且防风；缺点：领口附近拉链偶尔卡顿。",
     "Thank you for your honest review! We appreciate the praise for warmth and will look into improving the zipper smoothness."),
    ("Sound quality is crisp with deep bass, yet the headband feels tight after wearing it for more than an hour.",
     "优点：音质清澈、低音扎实；缺点：佩戴超过一小时后头梁偏紧。",
     "Thanks for letting us know! We're glad you enjoy the sound and we'll pass along your comfort feedback for future designs."),
    ("The app interface is clean and easy to navigate, but offline mode crashes occasionally when syncing large notes.",
     "优点：应用界面简洁易用；缺点：同步大笔记时离线模式偶尔崩溃。",
     "Thank you for reporting this! We'll investigate the offline sync issue right away and work on a stability fix."),
    ("Great screen brightness outdoors and accurate colors, though the speakers sound flat at high volume.",
     "优点：户外屏幕亮度出色、色彩准确；缺点：高音量下扬声器声音偏平。",
     "We appreciate your detailed review! We're pleased you love the display and will keep your feedback on speaker tuning in mind."),
    ("Easy assembly in under 15 minutes and sturdy build, but the instruction manual only has tiny black-and-white diagrams.",
     "优点：15分钟内轻松装好、结构稳固；缺点：说明书只有很小的黑白图示。",
     "Thanks for the feedback! We're glad setup was quick and we'll work on making our manual clearer and easier to read."),
]

REVIEWS_TEST = [
    ("The mechanical keyboard has fantastic tactile switches and solid aluminum frame, but the backlight software is buggy on macOS.",
     "优点：机械键盘手感和全铝机身都很扎实；缺点：背光软件在 macOS 上存在 bug。",
     "Thank you for your review! We're happy you enjoy the switches and build quality, and our team is actively fixing the macOS lighting app."),
    ("Delivery arrived ahead of schedule and the vacuum picks up pet hair well, though the dustbin is quite small.",
     "优点：送货提前、吸宠物毛效果不错；缺点：尘盒容量偏小。",
     "Thanks for sharing your thoughts! We're glad it handles pet hair effectively and appreciate your note about the dustbin size."),
    ("The suitcase wheels roll silently and the lock feels secure, yet the telescopic handle wobbles a little.",
     "优点：行李箱滑轮静音、箱锁牢固；缺点：拉杆略有晃动。",
     "Thank you for your feedback! We're glad you like the smooth wheels and will review the handle stability with our quality team."),
]

CN_TO_EN_TRAIN = [
    ("我们的系统将在本周日凌晨2点至4点进行维护，期间可能短暂无法登录。", "Our system will undergo maintenance this Sunday from 2:00 AM to 4:00 AM, during which login may be temporarily unavailable."),
    ("请查收附件中的第三季度预算表，如有问题请随时联系我。", "Please find the Q3 budget spreadsheet attached. Feel free to reach out if you have any questions."),
    ("感谢您的耐心等待，我们已为您重新安排了明天的配送。", "Thank you for your patience. We have rescheduled your delivery for tomorrow."),
    ("由于天气原因，原定下午的户外会议改为线上进行。", "Due to the weather, this afternoon's outdoor meeting has been moved online."),
    ("这个方案整体不错，但我建议把第一部分的成本估算补充得更详细一些。", "The overall proposal looks good, though I suggest adding more detail to the cost estimate in section one."),
    ("不好意思回复晚了，我这周三上午十点有空可以电话沟通。", "Sorry for the late reply. I'm available for a call at 10:00 AM this Wednesday."),
]

CN_TO_EN_TEST = [
    ("请务必在周五下班前提交测试报告，以便下周如期上线。", "Please be sure to submit the test report before the end of Friday so we can launch on schedule next week."),
    ("我们已收到您的退款申请，预计3至5个工作日内原路退回。", "We have received your refund request and expect it to be returned to your original payment method within 3 to 5 business days."),
]

MULTI_CN_TRAIN = [
    ("远程协作文档", ["写清背景与目标", "标注负责人和截止时间", "列出风险与未决问题"]),
    ("需求评审会", ["提前发原型链接", "只围绕核心流程拍板", "会后半小时发纪要"]),
    ("Bug 报告", ["附上复现步骤", "贴出关键报错截图", "说明预期与实际结果"]),
    ("项目复盘", ["先对齐事实数据", "聚焦机制而非指责人", "落出可验证的改进项"]),
    ("数据备份", ["遵循三二一备份原则", "定期做恢复演练", "设置异常告警通知"]),
]
MULTI_CN_TEST = [
    ("接口设计", ["保持参数命名一致", "明确错误码与重试策略", "写清版本兼容说明"]),
    ("新人入职交接", ["整理权限申请清单", "安排一次环境走查", "留好关键联系人"]),
]


def gen_bilingual_sample(r: random.Random, split: int, idx: int) -> tuple[str, list[dict] | None, str]:
    mode = idx % 3
    tools = None
    if r.random() < 0.25:
        tools = [mk_search_tool("web_search")]
    if mode == 0:
        rev, zh, en = r.choice(REVIEWS_TEST if split else REVIEWS_TRAIN)
        tag = r.choice(["customer review", "user feedback", "product comment"])
        if split:
            tag = "buyer note"
        q = r.choice([
            f'Read this {tag}: "{rev}"\n1) 用中文一句话总结优缺点。\n2) Write a short, polite 1-sentence reply in English.',
            f'请阅读这段英文反馈："{rev}"\n1) 用中文概括优点和缺点。\n2) Draft one polite English reply sentence.',
            f'Review: "{rev}"\n任务1：用中文简述优缺点。\n任务2：用英文写一句礼貌的客服回复。',
        ])
        a = f"1) {zh}\n2) {en}"
    elif mode == 1:
        zh, en = r.choice(CN_TO_EN_TEST if split else CN_TO_EN_TRAIN)
        q = r.choice([
            f"请完成以下两步：\n1) 把这句话翻译成自然商务英文：「{zh}」\n2) 用中文点出这句话里的核心行动或信息（不超过20字）。",
            f"1) Translate into polite business English: {zh}\n2) 用中文一句话提炼重点。",
        ])
        core = zh.split("，")[0].strip("。")
        a = f"1) {en}\n2) 重点：{core}。"
    else:
        topic, pts = r.choice(MULTI_CN_TEST if split else MULTI_CN_TRAIN)
        n = len(pts)
        q = r.choice([
            f"围绕「{topic}」完成两件事：\n1) 用编号列表写出 {n} 条要点；\n2) Give a 1-sentence English takeaway at the end.",
            f"请严格按两步回答「{topic}」：\n1) 列出 {n} 条中文建议（1. 2. 3. 格式）；\n2) 用英文写一句总结（Summary: ...）。",
        ])
        lines = "\n".join(f"{i+1}. {p}" for i, p in enumerate(pts))
        a = f"{lines}\nSummary: Clear structure and timely follow-up make {topic} far more reliable."
    return q, tools, a
