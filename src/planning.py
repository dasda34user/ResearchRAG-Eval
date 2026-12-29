import re,json,os,urllib.request
from pydantic import BaseModel,Field,ConfigDict
class Plan(BaseModel):
    model_config=ConfigDict(extra='forbid')
    papers:list[str]=Field(default_factory=list,max_length=4)
    keywords:str=Field(default='',max_length=220)

IGNORE={'eeg','eog','emg','ecg','snr','hz','erd','ers','cnn','ica','bci','mi','pdf','fps','compare','what','how','which','find','explain','sampling','why','where','who','when','does','is','vs','and','the','in','of','or'}
QUERY_GENERIC={'paper','study','studies','method','methods','model','models','architecture','architectures','module','modules','component','components','learning','result','results','analysis','information','generalization','evaluation','cross','dataset','datasets','two','what','which'}
TERMS=[
 ('伪干净','pseudo clean data generation',r'(?i)pseudo.clean data are generated.{0,150}'),
 ('来源库','repositories datasets',r'(?i)(?:\d+|[a-z]+) repositories'),
 ('生成器|判别器|架构|结构|模块|组件|特征提取','architecture components feature extraction generator',r'(?i)(?:generator|discriminator|architecture|components?|modules?|feature extraction|encoder|decoder).{0,320}'),
 ('采样率|采样频率|sampling','sampling rate frequency Hz sampled',r'(?i)(?:sampling (?:rate|frequency)|sampled|recorded|acquired|digitized)[^.;]{0,45}?\d[\d,. ]*\s*k?hz'),
 ('试次数|试次数量|试验次数|trial count|number of trials|trials per class','trials per class',r'(?i)\d+\s*(?:training |test |motor imagery )?trials?'),
 ('受试者|被试|招募','subjects participants volunteers',r'(?i)\d+\s*(?:(?:healthy|human) )?(?:participants|subjects|volunteers|users)'),
 ('编码器','encoder architecture',r'(?i)encoder'),('解码器','decoder architecture',r'(?i)decoder'),
 ('时长|几秒','duration seconds segment',r'(?i)\d+(?:\.\d+)?[ -]*(?:seconds?|s)\b'),
 ('通道|电极','electrodes channels',r'(?i)\d+[ -]*(?:EEG |Ag/AgCl )?(?:electrodes|channels)'),
 ('训练输入','training input noisy',r'(?i)input'),('监督目标|训练目标','training target clean',r'(?i)target|ground truth'),
 ('作用|功能|承担|role|function|purpose','role function purpose used serve',r'(?i)(?:role|function|purpose|used|serve|responsib|designed|applied).{0,260}'),
 ('ICLabel','ICLabel brain non-brain artifact classification',r'(?i)ICLabel'),
 ('数据生成|生成数据|training data|data generation','training data synthetic data noisy clean pairs',r'(?i)(?:training|synthetic|noisy.?clean).{0,220}data'),
 ('条件输入|条件信号|作为条件|conditioning input','conditional diffusion conditioning input noisy EEG signal',r'(?i)(?:noisy EEG as a conditioning input|original noisy EEG signal as a conditioning factor|conditioning input|conditioning factor)')]
# Compact, answer-free EEG vocabulary for low-cost local query construction.
# Each entry maps a query concept to retrieval terms, never to a factual answer.
DOMAIN_TERMS=[
 (r'去噪|降噪|denois\w*','EEG denoising artifact removal'),
 ('伪迹|伪差|artifact|ocular|eye blink','EEG artifact removal EOG ocular artifacts'),
 ('眼电|EOG','EOG ocular artifact correction'),
 ('肌电|EMG','EMG muscle artifact contamination'),
 ('独立成分|ICA','independent component analysis ICA'),
 ('运动想象|motor imagery','motor imagery BCI EEG'),
 ('脑机接口|脑机|BCI','brain computer interface EEG BCI'),
 ('事件相关去同步|ERD|事件相关同步|ERS','event related desynchronization synchronization ERD ERS'),
 ('分类器|分类|classification|classifier','EEG classification classifier'),
 ('解码|decoding','EEG decoding classifier'),
 (r'预处理|预处理流程|preprocess\w*','EEG preprocessing pipeline'),
 (r'带通|滤波|filter\w*','bandpass filtering high pass low pass'),
 ('频带|频段|频率范围|frequency band','frequency band spectral features'),
 ('跨被试|跨受试|跨个体|cross.subject','cross subject generalization transfer'),
 ('跨会话|跨时段|跨日|session transfer','cross session transfer EEG'),
 ('泛化|迁移学习|domain adaptation|transfer learning','generalization transfer learning domain adaptation'),
 ('数据划分|训练集|测试集|验证集|train.test split','training validation test split'),
 ('滑动窗口|时窗|时间窗|window length|stride','sliding window segmentation stride length'),
 ('通道选择|电极选择|channel selection','EEG channel electrode selection'),
 ('空间滤波|CSP|common spatial pattern','common spatial pattern CSP spatial filter'),
 ('卷积|CNN|convolution','convolutional neural network CNN feature extraction'),
 ('注意力|attention','attention mechanism transformer'),
 ('编码器|encoder','encoder feature extraction architecture'),
 ('解码器|decoder','decoder reconstruction architecture'),
 ('损失函数|目标函数|loss function','loss objective function supervision'),
 ('数据增强|augmentation','EEG data augmentation'),
 ('开源数据集|数据集|dataset','EEG dataset subjects trials channels'),
 ('采样率|sampling rate','sampling rate frequency Hz'),
 ('试次|trial','EEG trials per class experimental protocol'),
 ('被试|受试者|participants|subjects','subjects participants demographics'),
 ('通道数|电极数|channels','EEG electrodes channels montage'),
 ('片段时长|试次时长|epoch duration','epoch duration seconds segmentation'),
 ('ICLabel','ICLabel ICA brain non-brain artifact classification'),
 ('作用|功能|承担|role|function|purpose','role function purpose used serve'),
 ('数据生成|生成数据|training data|data generation','training data synthetic data noisy clean pairs'),
 ('条件输入|条件信号|作为条件|conditioning input','conditional diffusion conditioning input noisy EEG signal'),
]
QUERY_STOP={'a','an','the','of','for','with','from','into','and','or','to','in','on','at','by','is','are','was','were','what','which','how','does','do','describe','identify','find','paper','study','method','methods','result','results','eeg','eog','emg','bci','hz','dataset'}
def facets(q):return [(words,rx) for pat,words,rx in TERMS if re.search(pat,q,re.I)]

def domain_terms(q):
    """Return deduplicated answer-free scientific retrieval terms for a question."""
    found=[]
    for pattern,terms in DOMAIN_TERMS:
        if re.search(pattern,q,re.I):found.append(terms)
    return merge_query_terms(*found,limit=450)

def query_candidates(question,papers=(),missing=(),max_queries=3):
    """Build up to three complementary local queries without producing answers.

    The first query targets explicitly missing fields, the second expands domain
    concepts, and the third preserves useful English terms already in the prompt.
    Callers may submit these independently and fuse/deduplicate retrieved chunks.
    """
    scoped=str(question or '')
    for paper in sorted((p for p in papers if p),key=len,reverse=True):
        scoped=re.sub(r'(?<![A-Za-z0-9])'+re.escape(paper)+r'(?![A-Za-z0-9])',' ',scoped,flags=re.I)
    field_query=merge_query_terms(' '.join(str(x) for x in missing),
                                  ' '.join(words for words,_ in facets(scoped)),limit=450)
    concepts=domain_terms(scoped)
    raw_terms=[x for x in re.findall(r'[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*',scoped)
               if x.casefold() not in QUERY_STOP and len(x)>1]
    raw_query=merge_query_terms(' '.join(raw_terms),concepts,limit=450)
    candidates=[]
    for query in (field_query,concepts,raw_query):
        query=' '.join(query.split())
        if query and query.casefold() not in {x.casefold() for x in candidates}:
            candidates.append(query)
        if len(candidates)>=max(1,min(3,int(max_queries))):break
    return candidates

def local(q):
    names=re.findall(r'[A-Za-zÀ-ž][A-Za-zÀ-ž0-9]*(?:[-_][A-Za-zÀ-ž0-9]+)*',q)
    names=[n for n in names if n.lower() not in IGNORE and (n[0].isupper() or any(c.isupper() for c in n[1:]))]
    keywords=merge_query_terms(' '.join(w for w,_ in facets(q)),domain_terms(q),limit=220)
    papers=list(dict.fromkeys(names))
    # An explicit author citation scopes the other terms to that paper.
    if len(papers)>1 and not re.search(r'比较|对比|相比|各自|两篇|以及.*论文|(?:和|与).{0,25}(?:论文|综述)|compare|versus',q,re.I):
        lead=re.match(r'^\s*([A-Z][a-zÀ-ž-]+)\s*(?:(?:19|20)\d\d|(?:等人?|的)?(?:综述|论文|研究|指南|实验|那篇))',q)
        if lead and lead[1] in papers:papers=[lead[1]]
    cited=list(dict.fromkeys(re.findall(r'(?<![A-Za-z0-9])([A-Z][a-zÀ-ž-]+)\s*(?:(?:19|20)\d\d|审稿报告)',q)))
    if 2<=len(cited)<=4 and all(n in names for n in cited):
        papers=cited
    elif len(cited)==1 and q.strip().startswith(cited[0]) and re.search(r'^\s*[^，。]{1,48}(?:综述|论文|报告)[中里]',q):
        papers=cited
    if len(papers)>4:
        # Capitalized terms may be hardware or metrics. Do not silently drop
        # constraints. Retain an explicit author/year or use global retrieval.
        authors=list(dict.fromkeys(re.findall(r'\b([A-Z][A-Za-z-]+)\s+(?:19|20)\d{2}',q)))
        papers=authors if len(authors)==1 and not re.search(r'比较|对比|分别|compare|versus',q,re.I) else []
    return Plan(papers=papers,keywords=keywords)

def query_quality(query,papers=()):
    """Reject copied CJK prompts and short, non-discriminative search strings."""
    if not isinstance(query,str) or not query.strip():return False,'empty'
    if re.search(r'[\u3400-\u9fff]',query):return False,'contains_cjk'
    excluded=IGNORE|QUERY_GENERIC
    for name in papers:
        excluded.update(re.findall(r'[a-z0-9]+',name.casefold()))
    terms={x for x in re.findall(r'[a-z0-9]+',query.casefold()) if len(x)>1 and x not in excluded}
    if len(terms)<3:return False,'too_generic'
    return True,'ok'

def merge_query_terms(*queries,limit=450):
    """Join planner and local-domain terms while preserving their first-seen order."""
    out=[];seen=set()
    for query in queries:
        for term in re.findall(r'[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*',str(query)):
            key=term.casefold()
            if key not in seen:
                seen.add(key);out.append(term)
    return ' '.join(out)[:limit]

def target_question(question,name,papers):
    """Return the clause scoped to a named paper, preserving a global fallback."""
    if not name or len(papers)<2:return question
    found=[]
    for paper in papers:
        match=re.search(r'(?<![A-Za-z0-9])'+re.escape(paper)+r'(?![A-Za-z0-9])',question,re.I)
        if match:found.append((match.start(),match.end(),paper))
    found.sort()
    current=next((i for i,x in enumerate(found) if x[2].casefold()==name.casefold()),None)
    if current is None:return question
    start=found[current][0]
    end=found[current+1][0] if current+1<len(found) else len(question)
    segment=question[start:end].strip(' ,，;；:：')
    return segment or question

def target_facets(question,name,papers,global_facets=None):
    scoped=target_question(question,name,papers)
    local_facets=facets(scoped)
    if '生成器' in scoped and '判别器' not in scoped:
        local_facets=[(w,r'(?i)(?:architecture of the generator|generator(?: G)? (?:consists|contains|comprises|includes|is composed))(?:(?!discriminator).){0,500}?(?:feature extraction|encoder|encoding|modules?).{0,140}' if w.startswith('architecture components') else rx) for w,rx in local_facets]
    if re.search('试次.*时长|trial duration',scoped,re.I):
        local_facets=[(w,r'(?i)(?:each trial (?:lasted|was)|trial duration (?:was|of)|duration of each trial was|trial lasted for)\s*(?:for )?\d+(?:\.\d+)?[ -]*(?:seconds?|s)\b' if w.startswith('duration') else rx) for w,rx in local_facets]
    if local_facets:return local_facets
    all_facets=global_facets if global_facets is not None else facets(question)
    shared=bool(re.search(r'分别|均|都|两篇|各自|both|each|respectively|compare|comparison',question,re.I))
    if len(papers)>1 and shared:return all_facets
    return all_facets if len(papers)<2 else []

def model_metered(q):
    """Explicit opt-in. Only the question leaves this process."""
    url=os.environ['ANTHROPIC_BASE_URL'].rstrip('/')
    if not url.startswith('https://'):raise ValueError('HTTPS required')
    url+=('/messages' if url.endswith('/v1') else '/v1/messages')
    body=dict(model=os.environ['ANTHROPIC_MODEL'],max_tokens=600,thinking={'type':'disabled'},
        system='Return only JSON {"papers":[],"keywords":""}. Extract at most four explicitly named papers/models/authors verbatim, no generic terms. Supply short English scientific search keywords. No answers.',
        messages=[dict(role='user',content=q)])
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json','anthropic-version':'2023-06-01','Authorization':'Bearer '+os.environ['ANTHROPIC_AUTH_TOKEN']})
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args):return None
    with urllib.request.build_opener(NoRedirect).open(req,timeout=40) as r:
        response=json.load(r);content=response['content']
    s=next((i['text'] for i in content if i['type']=='text'),'')
    if not s:raise RuntimeError('No text response: '+str(response.get('stop_reason')))
    p=Plan.model_validate_json(s[s.index('{'):s.rindex('}')+1])
    if any(not n.strip() or n not in q for n in p.papers):raise ValueError('invented paper')
    return p,response.get('usage',{})

def model(q):
    return model_metered(q)[0]

