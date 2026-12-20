"""Plot only the measured values in metrics.json using macOS system fonts."""
import json
import math
import os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

root=Path(os.environ.get('WHR_ROUND3','runs/round3'))
r=json.loads((root/'metrics.json').read_text())
scale=2
im=Image.new('RGB',(1140*scale,1260*scale),'#ffffff')
draw=ImageDraw.Draw(im)
ink='#122D40'
muted='#53687A'
colors=['#006C75','#C85023']
arms=['er','ties']


def text(x,y,s,size=16,color=ink,anchor='lm',bold=False):
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size*scale,index=int(bold))
    draw.text((x*scale,y*scale),str(s),fill=color,font=font,anchor=anchor)


def line(points,color,w=1):
    draw.line([(int(x*scale),int(y*scale)) for x,y in points],fill=color,width=w*scale)


def dot(x,y,c):
    draw.ellipse(((x-5)*scale,(y-5)*scale,(x+5)*scale,(y+5)*scale),fill=c,outline='white',width=2)


def panel(top,key,title):
    series=[[s['content_ok'].get(key) for s in r[k]['history']] for k in arms]
    vals=[v for a in series for v in a if v is not None]
    low=min(-5,5*math.floor((min(vals)-1)/5)) if key=='drop' else 0
    high=max(10,5*math.ceil((max(vals)+1)/5)) if key!='avg' else 100
    step=max(5,5*math.ceil((high-low)/25))
    text(55,top,title,21,bold=True)
    def y(v):
        return top+42+202*(high-v)/(high-low)
    for tick in sorted(set(range(low,high,step))|{high}):
        if high-tick<step/2 and tick!=high:
            continue
        line([(100,y(tick)),(1045,y(tick))],'#92A4AC' if tick==0 else '#DEE6EB')
        text(87,y(tick),tick,15,muted,'rm')
    if key=='drop':
        for x in range(100,1040,14):
            line([(x,y(3)),(x+7,y(3))],'#875D29')
        text(1055,y(3),'3 点',14,'#875D29')
    for data,c in zip(series,colors):
        points=[(100+i*105,y(v)) for i,v in enumerate(data) if v is not None]
        line(points,c,3)
        for x,v in points:
            dot(x,v,c)
    for i,task in enumerate(['SQL','上正','布尔','日月年','下正','月日年','正推','反推','升序','降序']):
        x=100+i*105
        text(x,top+268,'T'+str(i+3),15,ink,'mm',True)
        text(x,top+291,task,14,muted,'mm')
    for j,(data,c) in enumerate(zip(series,colors)):
        text(620+j*230,top,f'{["纯重放","TIES"][j]}  {data[-1]:.2f}',17,c,bold=True)


text(55,47,'白马模型   连续学习十项任务的遗忘曲线',30,bold=True)
text(55,91,'同一 Qwen 底座，每轮 300 步。首轮后每轮 960 次新题、240 次旧题。每项测试 200 题。',17,muted)
panel(155,'drop','旧任务较刚学完时的平均降幅（百分点）')
panel(501,'peak','旧任务较历史峰值的平均降幅（百分点）')
panel(845,'avg','截至该阶段全部已学任务的内容正确率（%）')
line([(55,1168),(1080,1168)],'#DDE6EA')
text(55,1198,'前两图越低越好。虚线为 3 点警戒线，负值表示旧任务平均改善。首项没有旧任务。',16,muted)
text(55,1229,'末图越高越好。若新任务刚学完时得分就低，遗忘小也可能伴随低准确率。数值标注为末轮结果。',16,muted)
im.resize((1425,1575),Image.Resampling.LANCZOS).save(root/'curves.png')
