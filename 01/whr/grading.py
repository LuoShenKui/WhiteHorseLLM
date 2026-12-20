"""Whole answer checks. Parsing never extracts one correct substring from prose."""
import re


def parse(task,s):
    if task=='t3':
        m=re.fullmatch(r'(age|score|price|level)\s*(<=|>=|!=|=|>|<)\s*(\d+)',s,re.I)
        if m:
            return (m[1].lower(),m[2],int(m[3])),bool(re.fullmatch(r'(age|score|price|level) [<>=] \d+',s))
    elif task in ('t4','t7'):
        inner=s[1:-1].strip() if s.startswith('(') and s.endswith(')') else s
        m=re.fullmatch(r'(-?\d+)\s*,\s*(-?\d+)',inner)
        if m:
            return tuple(map(int,m.groups())),bool(re.fullmatch(r'\(-?\d+,-?\d+\)',s))
    elif task in ('t6','t8','date'):
        m=re.fullmatch(r'(\d{1,2})([/.-])(\d{1,2})\2(\d{4})',s)
        if m:
            a,sep,b,y=m.groups()
            return (int(a),int(b),int(y)),sep=='/' and len(a)==len(b)==2
    elif task in ('t11','t12'):
        if re.fullmatch(r'\d(?:[ ,]*\d){5}',s):
            return re.sub('[ ,]','',s),len(s)==6
    elif task in ('t9','t10','t1') and re.fullmatch(r'-?\d+',s):
        return int(s),True
    elif task=='t5' and s in ('0','1'):
        return s,True
    elif task=='t2' and re.fullmatch('[a-z]{6}',s):
        return s,True
    return None,False


def grade(task,gold,pred,cut):
    task=task.removesuffix('n')
    if task.startswith('rt'):
        task=task[1:]
    if task=='t6' and '/' not in gold:
        return {'format_ok':bool(re.fullmatch('1[01]*',pred.strip())) and not cut,
                'content_ok':pred.strip()==gold and not cut}
    value,valid=parse(task,pred.strip())
    target,_=parse(task,gold)
    assert target is not None,(task,gold)
    return {'format_ok':valid and not cut,'content_ok':value==target and not cut}
