import json,re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
doc=Document()
sec=doc.sections[0]
sec.page_width=Inches(8.5); sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
for style,size in [('Normal',12),('Title',18),('Heading 1',15),('Heading 2',13)]:
 s=doc.styles[style];s.font.name='Times New Roman';s.font.size=Pt(size);s.font.color.rgb=RGBColor(0,0,0);s.font.bold=style!='Normal'
 fonts=s.element.rPr.rFonts
 for key in list(fonts.attrib):
  if 'theme' in key.lower(): del fonts.attrib[key]
 fonts.set(qn('w:eastAsia'),'Hiragino Sans GB')
 s.paragraph_format.space_before=Pt(0 if style in ['Normal','Title'] else 10)
 s.paragraph_format.space_after=Pt(6);s.paragraph_format.line_spacing=Pt(size+5)
 for b in s.element.xpath('./w:pPr/w:pBdr'):b.getparent().remove(b)
f=sec.footer.paragraphs[0];f.alignment=1
el=OxmlElement('w:fldSimple');el.set(qn('w:instr'),'PAGE');f._p.append(el)
def p(t):
 par=doc.add_paragraph()
 for x in re.split(r'(\[.*?\]\(.*?\))',t):
  if not x.startswith('['):par.add_run(x);continue
  name,url=x[1:-1].split('](')
  link=OxmlElement('w:hyperlink');link.set(qn('r:id'),par.part.relate_to(url,RT.HYPERLINK,is_external=True))
  r=par.add_run(name);r.font.color.rgb=RGBColor.from_string('145778');r.font.underline=True;link.append(r._r);par._p.append(link)
 return par
def h(t): doc.add_heading(t,1)
def table(rows,widths):
 tab=doc.add_table(rows=0,cols=len(widths));tab.autofit=False
 for c,w in zip(tab.columns,widths):c.width=Inches(w)
 for i,row in enumerate(rows):
  tr=tab.add_row()
  for j,(cell,v) in enumerate(zip(tr.cells,row)):
   cell.width=Inches(widths[j]);par=cell.paragraphs[0];par.alignment=2 if j and len(widths)>3 else 0
   par.paragraph_format.space_before=Pt(1);par.paragraph_format.space_after=Pt(1)
   r=par.add_run(str(v));r.font.size=Pt(11);r.bold=i==0
   sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DAE5ED' if not i else ('F0F4F7' if i%2 else 'FBFBFB'));cell._tc.get_or_add_tcPr().append(sh)
  if not i:tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
def page(name):
 doc.add_page_break()
 doc.add_heading(name,1)
def ref(t):
 a=p(t)
 for r in a.runs:r.font.size=Pt(10)
def rows(path,start,n):
 lines=Path(path).read_text().splitlines()
 i=next(i for i,line in enumerate(lines) if line.startswith(start))
 return [[v.strip() for v in line.strip('|').split('|')] for line in lines[i:i+n]]
doc.add_heading('白马模型 WHR-01 固定参数实验结项报告',0)
p('三轮实验修订版　　2026 年 12 月 20 日　　M4 16 GB　　Qwen2.5-0.5B-Instruct')
p('本次结项仅限于 WHR-01 的三轮固定参数实验，训练暂停。现有方案未能稳定跨问法迁移。动态扩容和自主归纳规律均未经过直接检验，白马整体设想仍待验证。')
h('最初的设想')
p('“白马”取自《公孙龙子·白马论》。项目希望从小规模预训练模型起步，依靠可核验的反馈发现能力缺口，隔离学习新技能，验证失败时回滚，再定期将技能整合进主干。理想情况下，长期部署无需为每项任务常驻一个模块。')
p('三轮实验只检验了其中两个环节，即学习新任务时保留旧技能，以及把更新写回同一规模的主干。任务、规则、训练顺序和评分标准都由人预设。')
h('三轮证据如何改变判断')
table([['轮次','实验问题','决定性结果'],['第一轮','独立技能能否合并？','五项只学会三项。合并保留率 69.77%，未达 95%。'],['第二轮','旧题重放是否有效？','日期学会后坐标下降 12.17 点。重放能改善旧题，蒸馏收益不明确。'],['第三轮','旧题预算固定后，技能能否迁移？','纯重放原句式领先 29.95 点，但换问法后自身下降 59.55 点。']],[.87,2.22,3.41])
h('两项核心假设仍待验证')
p('动态增长　训练期间挂载过临时适配器，融合后的部署主干保持 494,032,768 个参数。没有让系统按学习需要增加常驻参数，也没有和相同最终规模的固定模型比较。零增长是预设约束。')
p('自主归纳　第三轮同一批 2,000 道题换问法后，纯重放内容正确率从 92.10% 降至 32.55%。这衡量了已指定规则对措辞的敏感性。没有要求模型从未知规则的样例出发，自选实验、排除假设并预测反例。')
p('三轮均缺少通用中文能力前后测和大模型工具组同题对照。底座是否退化、相对其他路线的性价比如何，均无法据此判定。')
ref('依据　docs/实验约定.md、docs/第三轮约定.md。各轮数字对应下文列出的原始报告。')
page('第一轮　隔离训练与五任务合并')
p('每项使用 1,000 道训练题、100 道验证题、200 道测试题。原草案布尔题仅有 8 种组合，进制题也易重复。正式实验扩大题域，按题目键无放回划分，取模题交换加数视为同题。只用验证集决定提交，测试集用于计分。')
p('每项 300 步，每步 4 题。顺序 LoRA 和全参微调依次学习五项。隔离组冻结底座，为每项训练独立的秩 8 适配器。先还原每个模块的稠密权重增量，再保留绝对值最大的 50%、选举符号、求同号均值，避免分别合并两个低秩因子产生跨任务交叉项。')
h('整条回答严格匹配率（%）')
r1='runs/20261220-093522/whr_mve_report.md'
table([['任务','底座','顺序 LoRA','全参','隔离','合并','学完 T6']]+rows(r1,'| T1 取模',7),[1.44,.65,1.12,.72,.74,.77,1.06])
p('隔离组评测时已知正确任务。SQL、坐标、布尔达到 80% 提交线，另两项退回底座。为压力测试，合并分支仍纳入全部五项。合并保留率为 42.7 ÷ 61.2，即 69.77%，按题配对重抽样的 95% 区间为 66.13% 至 73.65%。')
h('为什么判为未通过')
p('简单平均得 48.5%，顺序 LoRA 得 57.3%，均高于 TIES 的 42.7%。T6 进制转换只答对 23/200 题。旧题均分虽回升 4.6 点，SQL 的上升掩盖了坐标下降 10.5 点。新任务尚未学会，旧均分稳定无法证明持续学习成功。')
p('主实验耗时 27.6 分钟，低于 24 小时，部署参数增长为零。全参组使用 Adafactor，LoRA 使用 Adam，遗忘差异同时受到优化器影响。')
ref('来源　runs/20261220-093522/whr_mve_report.md，主要结果、判定与合并对照。')
page('第二轮　分离学习、格式与重放收益')
p('仅合并首轮通过的三项，在另外 1,800 道去重新题上复核。带编号时，隔离均分为 96.00%，融合后为 92.00%。两者之比 95.83% 是保留率。这个结果只适用于筛选后的三项，不能替代首轮五项的判定。')
h('把 T6 换成能独立学会的日期转换')
p('将中文日期转换为日/月/年。原底座答对 10/600，三任务主干答对 53/600。底座独立训练和两次主干增量训练都答对 600/600。直接将新 LoRA 增量加回主干后重载，日期仍全对。下表为旧题严格匹配率（%）。')
table([['条件','SQL','坐标','布尔','均分'],['带编号，学日期前','100.00','89.33','86.67','92.00'],['带编号，单训日期后','99.50','77.17','85.67','87.44'],['无编号，学日期前','100.00','84.50','85.00','89.83'],['无编号，单训日期后','100.00','73.00','84.83','85.94'],['带编号，另加旧题混训','100.00','94.17','91.83','95.33']],[2.48,1,1,1,1.02])
p('去编号只在推理时移除任务 ID，仍保留固定指令。带编号组单训日期后，坐标下降 12.17 点，远大于 SQL 和布尔。补充混训从每项抽取 5% 的训练题，每题两遍，旧题占总呈现次数的 20%，总步数从 300 增到 375。')
h('蒸馏是否值得保留')
p('另从首轮五项合并模型出发，用相同的 250 道题、顺序、初始化和 125 步预算。纯真值重放得 57.2%，等权加入教师 KL 后得 57.7%。配对差值为 +0.50 点，95% 区间为 −0.5 至 +1.6 点。单次实验无法证明两者等效，额外收益也不足以支持维护教师模块。后续停用 KL。')
h('重新解释首轮 SQL 的回升')
p('首轮 SQL 严格分由 50.5% 升至 85.0%，内容分仅由 88% 升至 98%。仅格式出错从 75 题减至 26 题，解释了其中 24.5 点的净变化。此后同时报告严格匹配、格式和内容，解析失败仍计入分母。')
ref('来源　runs/round2/报告.md，第 1 至 5 节。置信区间反映题目抽样，不含训练随机性。')
page('第三轮　固定训练预算下的十任务对照')
p('先用第二轮三任务主干复核日期实验。固定 300 步后，新任务仍为 100%，旧题严格匹配率提高 5.94 点（按未取整计数计算）。375 步组同时扩大旧题池，额外收益不能只归因于步数。')
table([['日期训练方案','新题呈现','旧题呈现','日期正确率','旧题严格均分'],['300 步单训','1,200','0','100%','87.44%'],['300 步混训','960','240','100%','93.39%'],['375 步混训','1,200','300','100%','95.33%']],[1.6,1.08,1.08,1.29,1.45])
h('十任务从原始底座重新开始')
p('移除任务编号，两组共享首项，之后每项 300 步、每步 4 题，各计 3,000 步。固定 120 道旧题，每题出现两次，最后九个旧任务各分得 13 或 14 题。两组使用同样的训练题、重放题、测试题和 Adam 优化器。')
p('纯重放组在上轮融合主干混训新旧题。TIES 组每轮从原底座独立训练新题 240 步，合并历次候选，再仅用旧题修复 60 步。前轮修复不累积。两组还存在训练次序和修复继承方式的差异，无法把全部差距归因于符号选举。')
h('新任务学得怎样，旧任务还剩多少')
p('表中为该轮刚学完时的内容正确率（%）。新项列只计算刚加入的任务，均分列覆盖当时全部已学任务。第八项加入余额反推后，TIES 组该项只答对 15/200 题。此后两项的初学成绩也都低于 15%。')
rates=rows('runs/round3/报告.md','| T3 SQL | 100.0 |',10)
table([['刚学完','重放新项','重放均分','TIES 新项','TIES 均分']]+[[row[j] for j in (0,1,2,4,5)] for row in rates],[1.7,1.14,1.14,1.26,1.26])
page('十项连续学习中的遗忘曲线')
doc.add_picture('runs/round3/curves.png',width=Inches(6.12))
doc.paragraphs[-1].paragraph_format.line_spacing=1.0
ref('图 1　每项结束后复测所有已学任务。数据见 runs/round3/报告.md 和 metrics.json。')
p('上图以刚学完时的分数为基准，负值表示后来有所改善。中图以历史最高分为基准，可以识别初学分数较低、后续先改善再回落的情况。下图同时考察新技能的获取与旧技能的保留。')
page('第三轮　相同题目换一种问法')
p('每项测试 200 道题。两种问法使用相同的输入值与答案，只改变指令措辞。下表为全部测试题的内容正确率（%），允许解析规则认可的格式变化。')
r3='runs/round3/报告.md'
data=rows(r3,'| T3 SQL | 100.00 /',11)
table([['任务','纯重放','纯重放改写','TIES','TIES 改写']]+[[r[0]]+[r[i].split(' / ')[2] for i in [1,3,2,4]] for r in data],[1.62,1.08,1.41,1,1.39])
p('纯重放在原句式下的严格、格式、内容三项依次为 92.05%、100%、92.10%，改写后为 32.35%、77.00%、32.55%。TIES 原句式为 61.90%、99.75%、62.15%，改写后为 20.60%、74.25%、20.60%。')
h('格式合规仍可能答错')
p('纯重放组改写后，647 题严格正确，4 题仅格式有误，889 题可解析但内容错误，460 题无法解析或被截断。余额正推的格式合规率仍为 100%，内容正确率却从 85% 降至 4%。只有调整格式无法弥补这部分损失。')
p('在共享操作数的相反规则题中，要求同一对题同时答对，纯重放坐标双对率从 93% 降至 6%，余额双对率从 69% 降至 0%。SQL 改写仍有 100%。结果表明不同任务对措辞的敏感程度差异很大。每项仅使用一种改写，不能当作开放语言能力的总体估计。')
ref('来源　runs/round3/报告.md 的终点逐项对照、规则对测试及 errors.csv。')
page('固定参数方案的局限与结项决定')
h('哪些环节出了问题')
p('一、技能获取不稳定。首轮取模和移位在隔离时已失败，继续合并无法保证获得可靠技能。只看旧任务均分，还可能把新任务没有学会误判为抗遗忘。现有实验没有测出 0.5B 模型的绝对能力上限。')
p('二、合并与修复都可能削弱新技能。第三轮降序任务独立训练得 95%，合并后降至 17%，再用旧题修复后仅 1.5%。月日年转换则在合并时保持 100%，修复后降至 76%。单看最终均分无法判断损伤发生在哪一步。')
p('三、保留固定问法的成绩不足以证明规则迁移。十项原句式的内容均分相差 29.95 点，纯重放占优。但即使去掉任务编号，固定句式仍可作为线索。改写后的低分支持暂停这套训练方案。模型是否在监督中隐式学到部分规律，仍需单独检验。')
h('为什么没有宣布纯重放全面通过')
p('以各任务刚学完的成绩为基准，末轮旧题平均降幅为纯重放 3.06 点、TIES −3.44 点。后者部分任务初学分极低，后续改善拉低了遗忘值。纯重放未满足预设的“平均遗忘也不更差”。以历史峰值为基准，降幅分别为 3.78 和 10.39 点。两组计时为 12.8 和 12.6 分钟，均含共用首项和评测。')
p('纯重放第十项才首次超过 3 点告警线，旧题净少答对 55/1,800 题，门槛为 54 题。只有一个训练顺序，规则冲突与旧题份额同步变化，无法认定池容量已经耗尽。未执行第四轮训练。')
h('结项范围与归档')
p('停止沿用本轮固定参数微调配方。保留纯重放作为后续比较基线。受测的 TIES 流程未达预期，不能外推到所有合并算法。动态增长和自主归纳不作通过或失败判定。')
p('保留原始底座及白马模型第三轮 ER 独立主干。后者有 494,032,768 个参数，重载后 290 个张量逐一相等，推理无需外挂。前两轮五份完整权重改存差分，依赖原始底座还原。保留代码、题库、逐题预测、日志与各轮报告。')
ref('复核路径　项目根目录 README.md 列出恢复方法。runs/weights.json 记录旧权重摘要，runs/round3/verified.json 记录最终主干校验，runs/round3/audit 保存分段测试。')
doc.save('docs/白马模型三轮实验结项报告.docx')
