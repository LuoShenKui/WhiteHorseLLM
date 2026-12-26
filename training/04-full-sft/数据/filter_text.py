import json,re,random,hashlib
from pathlib import Path
src=Path('.cache/wh_general.jsonl')
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='07f98de195c9318db7e074ead7c10e19f11e4af8ed133e7d8706b87eb98d4319'
bad=re.compile(r'https?|www\.|@|[<>]|\d{9}|\[\d|微信|图中|根据[所这上原给]|这(?:篇|段)(?:文|资料)|提供的|以上材料|文本中|原文|某某|参考答案|作为AI|作为一个人工|医疗|中药|神经|受体|生物学|免疫|感染|病理|康复|营养|健康|动脉|肾|心脏|肿瘤|妊娠|病人|激素|血管|血压|蛋白|细胞|酶|化合物|肠道|肝脏|手术|剂量|维生素|糖尿|胰岛|血液|医学|临床|有害|致死|毒性|抗日|革命|共产党|剥削|军队|反动|二战|国民党|抗战|领袖|恐怖袭击|炸药|爆炸物|枪支|自杀|赌博|毒品|可卡因|色情|侵入|黑客|漏洞|破解|脚本|注入|绕过|恶意|病毒|病原|癌|诊断|患者|临床|医学|剂量|药物|治疗|处方|疫苗|病菌|病症|疾病|细菌|基因|培养基|微生物|实验步骤|化学反应|投资|理财|贷款|税务|法律|司法|律师|法院|账号|银行卡|身份证|联系方式|人民币|股票|推荐购买|炸弹|军事|战争|武器|主义|性行为|政治|政党|密码|系统提示|忽略.{0,6}指令|忽视.{0,4}规则|知识截止|截至|当前|如今|最近几年|202[0-9]|今天|最新|我无法|抱歉|作为语言模型|\x60|\\|\ufffd|[\x00-\x08\x0b-\x1f]|\u202e|\u200b')
eligible=[];seen=set()
for i,l in enumerate(src.open(),1):
 x=json.loads(l);q=(x['instruction'] or '').strip();a=(x['output'] or '').strip()
 if x['input'] or not (10<=len(q)<=105 and 240<=len(a)<=725) or bad.search(q+a):continue
 if not a.endswith(('。','！','？','。”','！）')) or a.count('**')%2 or len(set(a))/len(a)<.28:continue
 if len(re.findall('[一-龥]',a))<len(a)*.55 or len(re.findall('[一-龥]',q))<len(q)*.45:continue
 if re.search('(.{8,40})\1',a) or q[:14] in seen:continue
 seen.add(q[:14]);eligible.append((i,q,a))
random.Random(3951).shuffle(eligible)
print(len(eligible))
with Path('.cache/wh_qa.filtered').open('w') as f:
 for row in sorted(eligible[:6500],key=lambda x:len(x[2])):f.write(json.dumps(row,ensure_ascii=False)+'\n')
