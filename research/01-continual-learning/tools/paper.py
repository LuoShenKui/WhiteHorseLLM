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
 s.paragraph_format.space_after=Pt(6);s.paragraph_format.line_spacing=Pt(size+4)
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
   cell.width=Inches(widths[j]);par=cell.paragraphs[0];par.alignment=2 if j else 0
   par.paragraph_format.space_before=Pt(1);par.paragraph_format.space_after=Pt(1)
   r=par.add_run(str(v));r.font.size=Pt(11);r.bold=i==0
   sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DAE5ED' if not i else ('F0F4F7' if i%2 else 'FBFBFB'));cell._tc.get_or_add_tcPr().append(sh)
  if not i:tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
doc.add_heading('白马模型持续学习可行性研究',0)
p('WHR-01　2026 年 12 月 20 日　Apple M4，16 GB 统一内存')
p('结论为 No-Go。建议保留验证与回滚机制，暂缓扩大模型。五项任务中只有三项通过独立验证。把全部五个模块合并后，旧任务均分从 61.2% 降到 42.7%，仅保留 69.77%，低于预定的 95%。')
h('一台机器上的六项测试')
p('每项用 1,000 道题训练、100 道题验证、200 道题测试。下表单位为百分比。隔离列为按标签选择的独立候选，v1 是五项合并后的单一主干，v2 是继续训练并融合 T6 后的白马模型。')
table([['任务','底座','顺序 LoRA','全参 SFT','隔离','v1','v2'],['T1 取模','4.5','14.0','9.5','13.5','12.5','12.0'],['T2 字母移位','0.0','0.5','4.0','1.5','0.5','0.0'],['T3 SQL 条件','0.0','100.0','99.5','100.0','50.5','85.0'],['T4 坐标','10.0','80.5','44.0','99.0','64.5','54.0'],['T5 布尔','50.0','91.5','89.5','92.0','85.5','85.5'],['五项均值','12.9','57.3','49.3','61.2','42.7','47.3'],['T6 进制','0.5','—','—','—','0.0','11.5']],[1.42,.68,1.12,1.02,.8,.73,.73])
h('四条原定红线中有三条通过')
p('底座和两版独立主干均有 494,032,768 个参数，290 个张量的名称、形状和类型一致。两版均从磁盘独立重载后评测，推理参数增长为零。主实验用时 27.6 分钟，连同重放等对照共 32.1 分钟。')
p('学 T6 后旧题均分上升 4.6 个百分点，符合平均下降小于 3 点的约定。但坐标题单项下降 10.5 点，SQL 上升 34.5 点抵消了损失。T6 仅答对 23 题。按新增的 80% 学会门槛，持续演进仍未通过。')
p('合并保留率的配对重抽样 95% 区间为 66.13% 至 73.65%。按任务分层重抽 5,000 次，只反映题目抽样，未衡量换训练种子或任务顺序的波动。')
doc.add_page_break()
doc.add_heading('从“白马非马”到可验证的学习问题',0)
p('模型取名自[《公孙龙子·白马论》](https://plato.stanford.edu/entries/school-names/index.html)。原讨论提出用外部反馈校验技能，小模型先独立快学，再离线整合。这个设想借鉴了[互补学习系统](https://pubmed.ncbi.nlm.nih.gov/7624455/)中快速记忆与缓慢整合的分工。主干能否吸收新技能，需要独立测量。')
h('先排除训练题泄漏')
p('按附件随机种子 42 复算，原布尔题只有 8 种输入，测试集 200 题全部在训练中出现。原进制题仅 240 种，重复 198 题。SQL 和坐标分别重复 26 和 16 题。用这些分数判断泛化会高估效果。')
p('本轮按题目去重，取模的两个加数交换也视为同题。布尔题扩为六个输入和可变运算符，正反答案各半。进制题扩至 16–2047。难度随之改变，结果仅适用于新版题库。每题按程序真值比较完整回答，空答、截断和多余解释均判错。')
h('分开测量学会、遗忘与合并')
p('用[千问 0.5B 指令版](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)做两种顺序对照，每项 300 步，每步 4 题。全参采用 [Adafactor](https://arxiv.org/abs/1804.04235)，[LoRA](https://arxiv.org/abs/2106.09685) 用 Adam 更新最后 16 层注意力的秩 8 模块，每个模块训练 720,896 个参数。两组优化器不同，结果不能单独归因于参数规模。')
p('参照[持续学习的后向迁移指标](https://arxiv.org/abs/1706.08840)，从刚学完各项到学完 T5，前四项平均变化为顺序 LoRA −3.62 点、全参 −15.12 点。全参坐标从 99% 降至 44%，是最明显的遗忘。')
p('独立训练的取模题有 173 道格式正确但数值错误。字母题有 85 道格式不合要求、112 道格式正确但内容错误。两项在合并前就未学会。验证路由把它们退回底座，保留候选仅供压力测试。')
p('融合前按 MLX 的权重方向还原每项稠密增量，再做 [TIES](https://arxiv.org/abs/2306.01708) 剪枝、符号选举与同号均值。每项保留幅值最大的约一半，缩放为 1。分别混合两个低秩因子会引入跨任务乘积，故未照搬附件算法。')
doc.add_page_break()
doc.add_heading('筛选模块，比本轮直接调整合并参数更有效',0)
p('五项一起合并时，简单平均得到 48.5%，高于 TIES 的 42.7%。把保留密度从 0.5 调到 0.7、缩放从 1.0 调到 1.2，结果为 43.3%。主配置下，至少一个模块有更新的位置中，57.4% 同时出现正负方向。这个比例描述冲突，无法单独确定掉分原因。')
h('回放少量旧题能恢复多少')
p('从 v1 出发，每项抽 50 道训练题，共 250 道。再用 125 步等权学习程序真值和独立模块的[软分布](https://arxiv.org/abs/1503.02531)，五项均分恢复到 57.7%，保留率为 94.28%。SQL 从 50.5% 回到 100%，坐标从 64.5% 回到 86.5%。没有同预算的纯标签对照，无法把全部提升归功于蒸馏。')
p('另从同一 v1 训练 T6，加入 300 次旧题呈现，旧题均分从单训 T6 的 47.3% 提高到 55.3%，但 T6 从 11.5% 降至 7%。这说明只优化旧题均值会掩盖新任务的损失。')
h('事后复核用 1,800 道新题')
p('只合并验证通过的三项，原测试集保留 553 / 582，即 95.02%。为检查临界结果，另取每项 600 道未参与原三种划分的新题，不再调参。下表在完全相同的三组题上比较答对题数。')
table([['每项 600 题','独立模块','五项合并','仅三项合并'],['SQL 条件',600,347,600],['坐标',584,359,536],['布尔',544,519,520],['合计','1,728','1,225','1,656'],['相对保留率','100%','70.89%','95.83%']],[2,1.5,1.5,1.5])
h('下一轮应验证什么')
p('建议把通过验证作为进入合并的条件。优先让取模、移位和进制转换在独立训练时达标，再换种子与顺序复验。三任务复核仍使用同一批训练权重、固定模板和已知标签，尚未测试三任务版继续学 T6。它不能证明自动路由、跨任务推理或长期自主学习。')
doc.save('docs/白马模型持续学习研究.docx')
