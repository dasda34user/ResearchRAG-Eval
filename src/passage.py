"""Bounded secondary passage retrieval. No evaluation files or labels."""
import re,sqlite3,math,unicodedata
from functools import lru_cache
from collections import Counter,defaultdict
from library import root
terms={
'屈伸':'flexion extension','外展':'abduction','肌电':'muscular muscle emg','记忆':'memory','半模拟':'simulated semi','手指':'finger','敲击':'tap tapping','上肢':'upper limb','尝试':'attempt','听觉':'auditory','模拟':'simulation simulated','时间序列':'time series','斜率':'slope','垂直':'vertical','水平':'horizontal','拼写':'speller spelling','快速视觉':'rsvp visual','每类':'class','举例':'example','分支':'branch branches learning','概率':'probability threshold','训练':'training','损失':'loss objective','特征':'features extraction','滑动':'sliding window stride','轨迹':'trajectory trajectories inference','反弹':'rebound','定位':'localizing localization','校正':'correction','推理':'inference','矩阵':'matrix','分解':'decomposition','弱':'weak','参考':'reference','显著':'significant','通道':'channels','电极':'electrodes','频段':'frequency band','纳入':'included studies','伪迹':'artifact artifacts','被试':'subjects participants volunteers','采样率':'sampling rate sampled frequency hz','试次':'trials','眼电':'eog ocular','运动想象':'motor imagery','双足':'feet foot','振荡':'oscillatory oscillations','功率谱':'power spectral','协方差':'covariance','眼动':'eye movements','周期':'periodic aperiodic','参考':'reference','坏导':'bad channels','综述':'review','跨日':'sessions days','β':'beta','γ':'gamma','高通':'filtered high pass','基线':'baseline','时窗':'window time','监督':'supervision target','比例':'percentage proportion','脑区':'cortex','混杂':'contamination','开放获取':'open access','记录':'recordings','标签':'labels','来源':'sources','标注':'classification','生成器':'generator','编码':'encoding','结构':'architecture consists','目标':'objective','伪干净':'pseudo clean','条件':'conditional conditioning','扩散':'diffusion','步长':'stride','长度':'length','跨数据集':'cross dataset generalization','解码器':'decoder','滤波':'filter','一致性':'consistency','掩码':'masked','重建':'reconstruction'}
terms.update({'训练':'training','训练和测试':'training test phase','左右手':'left right hand','信号':'signal','学习':'learning','概率':'probability threshold','标签':'labels','记录数':'recordings','成分':'components ics','扩散':'diffusion conditioning','标注':'classification','数据集':'dataset','跨数据集':'cross dataset generalization performance','脑源':'brain','眼动':'eye movements ocular','重采样':'resampling','时频':'time frequency maps','周期峰':'periodic peaks parameters','黎曼':'riemannian','单位阵':'identity matrix','可解释':'interpretable explainable','域':'domain domains','振荡峰':'oscillatory peaks','非振荡':'aperiodic','试次':'trial trials','每类':'class trials','测试':'test testing','架构':'architecture network modules','模块':'modules blocks','基线':'baseline','监督':'supervision supervised','片段':'segments','ICLabel':'ICLabel ICA brain non-brain artifact classification','作用':'role function purpose used serve','功能':'role function purpose used serve','承担':'role function purpose used serve','数据生成':'training data synthetic data noisy clean pairs','生成数据':'training data synthetic data noisy clean pairs'})
terms.update({'眼动':'eye movements saccades ocular','伪迹':'artifacts artifact','来源':'sources origin','参数化':'parameterization parameters algorithm','周期峰':'periodic peaks parameters','功率':'power','绝对':'absolute','精确':'unique total','成分数':'ics components','分类标注':'classification labels','训练和测试':'training test trials phases','概率阈值':'probability threshold percentage','架构模块':'architecture blocks modules components','主要':'main consists','条件输入':'conditioning input factor','条件信号':'conditioning signal input','作为条件':'conditioning input factor'})
def words(s):
    return set(re.findall('[a-z0-9]{2,}',unicodedata.normalize('NFKC',s).lower()))-{'the','for','and','with','of','to','in','on','by','is','an','as','at','or','are','that','from'}
@lru_cache(1)
def index():
    db=sqlite3.connect((root/'catalog.sqlite3').as_uri()+'?mode=ro',uri=True)
    groups=defaultdict(list)
    df=Counter()
    for i,d,p,b,title in db.execute('select rowid,doc_id,locator,body,title from blocks order by rowid'):
        if not str(p).isdigit() or 'zh-CN' in title:continue
        ws=words(b)
        df.update(ws)
        groups[d].append((int(p),i,ws,words(title),b))
    db.close()
    return groups,df

def supplement(task,q,query,wiki,v):
    groups,df=index()
    raw=words(q)
    context=raw|words(' '.join(val for k,val in terms.items() if k in q))
    tokens=context|words(query)
    if not tokens:return []
    weights={w:(1.8 if w in context else 1)*math.log(14000/(df[w]+2)) for w in tokens}
    def score(ws):return sum(weights[w] for w in sorted(tokens&ws))
    candidates=[]
    scoped=task['doc']
    if not scoped and task['name']:return []
    for d in ([scoped] if scoped else groups):
        for p,i,ws,title,b in groups.get(d,[]):
            val=score(ws)
            if not val:continue
            if not scoped:
                val+=3*score(title&raw)+0.8*score(title&context)
                if p==1 and re.search('找|有没有|哪篇|研究|综述',q):val*=1.5
            if any(re.search(rx,b) for _,rx in task['need']):val+=6
            candidates.append((val,d,p,i,b))
    results=[]
    def add(d,p,i,s,source):
        if v.verify(d,p,s)=='QUOTE_OK':
            results.append(dict(doc=d,page=p,chunk=i,source=source,quotes={'context':s}))
    card=wiki.get(task['name'])
    if card and card['id']==scoped:
        for fact in card['facts']:
            if (tokens&words(fact['text']+' '+fact['tags']) or any(t in q for t in fact['tags'].split() if len(t)>1)) and v.verify(scoped,fact['page'],fact['text'],card['sha'])=='QUOTE_OK':
                add(scoped,fact['page'],0,fact['text'],'wiki')
    if not scoped:
        best_doc=max(candidates,default=(0,''))[1]
        if best_doc and raw and any(raw&title for _,_,_,title,_ in groups[best_doc]):
            candidates=[(val*(1.8 if d==best_doc else 1),d,p,i,b) for val,d,p,i,b in candidates]
    if not scoped and re.search('找|有没有|哪篇',q):
        first=sorted((x for x in candidates if x[2]==1),reverse=True)[:3]
        candidates=[(val+1000,d,p,i,b) for val,d,p,i,b in first]+candidates
    if not scoped and re.search('方法|算法|参数化|训练|实验|流程',q):
        author_docs={d for d,group in groups.items() if group and any(len(w)>4 and w in group[0][3] for w in raw)}
        if len(author_docs)==1:
            focus=next(iter(author_docs))
            # Include the opening of the methods/results discussion in author-scoped queries.
            body_pages=sorted({x[2] for x in candidates if x[1]==focus and x[2]>1 and not re.search('(?i)references|bibliography',x[4][:60])})
            methods=[x for x in candidates if x[1]==focus and x[2] in body_pages[:4]]
            candidates=[(val+800,d,p,i,b) for val,d,p,i,b in methods]+candidates
    seen=set()
    for val,d,p,i,b in sorted(candidates,reverse=True)[:35]:
        if (d,p) in seen:continue
        seen.add((d,p))
        try:page=v.page(d,p)
        except (ValueError,RuntimeError,OSError):continue
        windows=[page[j:j+1400] for j in range(0,len(page),220)]
        if not windows:continue
        def rank(s):
            return score(words(s))+8*sum(bool(re.search(rx,s)) for _,rx in task['need'])
        if scoped and re.search('记录数|成分数|样本数|数量|各有多少',q):
            # Joint count questions may refer to distant sentences within a page.
            for m in list(re.finditer(r'(?i)\b[\d,]+\s+(?:EEG\s+)?(?:recordings|unique|segments|participants|subjects|samples|trials)\b',page))[:3]:
                add(d,p,i,page[max(0,m.start()-110):m.end()+210],'pdf')
        best=max(windows,key=rank)
        if rank(best)>0:
            add(d,p,i,best,'pdf')
            if scoped and len(windows)>1 and re.search('阈值|模块|成分数|训练和测试|架构|目标|条件输入',q):
                anchors=re.compile(r'(?i)\d[\d,.]+\s*(?:%|trials|recordings|unique)|(?:consists of|composed of|modules|threshold|phases|conditioning)')
                focused=max(windows,key=lambda x:rank(x)+12*len(anchors.findall(x)))
                if focused!=best and anchors.search(focused):add(d,p,i,focused,'pdf')
            if scoped and len(windows)>1:
                second=max(windows,key=lambda x:rank(x)+score(words(x)-words(best)))
                if second!=best and len(words(second)-words(best))>=25 and rank(second)>=0.7*rank(best):
                    add(d,p,i,second,'pdf')
        if len(seen)>=(7 if not scoped or re.search('阈值|模块|成分数|架构|条件输入',q) else 5):break
    return results
