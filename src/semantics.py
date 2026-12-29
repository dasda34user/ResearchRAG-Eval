"""Local English evidence entailment. No network."""
import re,sys,os
from pathlib import Path
from functools import lru_cache
base=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def engine():
    sys.path.insert(0,str(base/'runtime_nli'))
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(base/'nli/tokenizer.json'))
    tokenizer.enable_truncation(max_length=512)
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    session=ort.InferenceSession(str(base/'nli/model_quantized.onnx'),options,providers=['CPUExecutionProvider'])
    return tokenizer,session

def check(premise,claim):
    if not premise.strip() or not claim.strip() or re.search('[一-鿿]',claim):
        return dict(decision='review')
    try:
        tokenizer,session=engine()
        import numpy as np
        normalize=lambda x:re.sub(r'(?<=\d),(?=\d{3}\b)','',x)
        pair=tokenizer.encode(normalize(premise),normalize(claim))
        if pair.overflowing:return dict(decision='review')
        x=np.asarray([pair.ids],dtype='int64')
        logits=session.run(None,dict(input_ids=x,attention_mask=np.ones_like(x)))[0][0]
        prob=np.exp(logits-logits.max())
        prob/=prob.sum()
        idx=int(prob.argmax())
        label=['conflict','support','review'][idx] if prob[idx]>=0.85 else 'review'
        nums=lambda s:set(re.findall(r'\d+(?:\.\d+)?',s.replace(',','')))
        if label=='support' and nums(claim)-nums(premise):label='review'
        return dict(decision=label,score=round(float(prob[idx]),4))
    except Exception as e:
        return dict(decision='review',error=type(e).__name__)

def compose(answer,claim=''):
    lines=[]
    comparison={}
    for target in answer['targets']:
        name=target['name']
        report=target.get("verification",{})
        if report.get('decision')=='abstain':
            from evidence_guard import explain
            lines.append(name+' · '+explain(report))
            continue
        if not claim:
            from grounded import extract
            bound=extract(target)
            if bound and bound.get('conflict'):
                target['answer_decision']='abstain'
                target['status']='evidence_insufficient'
                lines.append(name+' · 引文中有多个不同的候选值，需核对实验条件。')
                continue
            if bound:
                target['facts']=bound['facts']
                target['verification']['basis']='verified_literal'
                target['answer_decision']='supported'
                target['status']='evidence_complete'
                target['missing']=[]
                for fact in target['facts']:
                    lines.append(name+' · '+fact['label']+'为 '+fact['value']+' [第 '+str(fact['page'])+' 页]('+fact['uri']+')')
                continue
        accepted=[]
        excerpts=[]
        for field in target['fields']:
            if not field['verified']:continue
            if field.get('field')=='context':continue
            quote=field['quote']
            label=field['label']
            statement=claim
            if not statement:
                if label=='采样率':
                    m=re.search(r'(?i)\b(?:sampling (?:rate|frequency)(?: of| was)?|sampled at|recorded at)\s*([\d,.]+\s*k?Hz)\b',quote)
                    if m and not re.search('(?i)resampl|downsampl|upsampl',quote):
                        statement='The sampling rate was '+m[1]+'.'
                elif label=='被试人数':
                    m=re.search(r'\b\d+ (?:healthy |human )?(?:participants|subjects|volunteers)\b',quote,re.I)
                    if m:statement='The study included '+m[0]+'.'
                elif label=='试次数':
                    m=re.search(r'(?i)(?:each phase had|each session contains|each run consisted of)\s+\d+ trials',quote)
                    if m:statement=m[0]+'.'
            if not statement:
                if label in ('模型结构候选片段','编码器结构','解码器结构'):
                    sentences=re.split(r'(?<=[.!?])\s+',quote)
                    match=next((x for x in sentences if re.search(r'(?i)consists of|comprises|is composed of',x) and x.endswith('.')),None)
                    if match:excerpts.append((match,field))
                elif label not in ('采样率','被试人数','试次数'):
                    terms=set(re.findall('[a-z]{4,}',target.get('query','').lower()))
                    candidates=[z for z in re.split(r'(?<=[.!?])\s+',quote) if 35<=len(z)<=450 and z.endswith('.') and len(terms&set(re.findall('[a-z]{4,}',z.lower())))>=2]
                    if candidates:
                        excerpts.append((max(candidates,key=lambda z:len(terms&set(z.lower().split()))),field))
                continue
            field['nli']=dict(claim=statement,**check(quote,statement))
            decision=field['nli']['decision']
            if decision=='support':
                accepted.append((statement,field))
        if claim and any(f.get('nli',{}).get('decision')=='conflict' for f in target['fields']):
            target['answer_decision']='abstain'
            target['status']='evidence_insufficient'
            lines.append(name+' 有冲突信号，暂不确认该断言。')
            continue
        if claim and not accepted:
            target['answer_decision']='abstain'
            target['status']='evidence_insufficient'
            lines.append(name+' · 证据不足，无法确认指定断言。')
            continue
        if not claim and not accepted and not excerpts and target.get('scoped_question'):
            from bibliography import focused_quotes
            excerpts=focused_quotes(target['scoped_question'],target['fields'])
            if excerpts:lines.append(name+' · 仅找到与问题直接匹配的原文，尚未确认完整结论。')
        confirmed={f.get('field') for _,f in accepted}
        asked={f.get('field') for f in target['fields'] if f.get('field')!='context'}
        target['answer_decision']='supported' if accepted and (claim or confirmed>=asked) else ('review' if excerpts or accepted else 'abstain')
        for quote,f in excerpts[:2]:
            lines.append(name+' · 原文摘录 '+quote+' [第 '+str(f['page'])+' 页]('+f['uri']+')')
        for statement,f in accepted:
            if not claim:
                value=statement.removeprefix('The sampling rate was ').removeprefix('The study included ').rstrip('.')
                comparison.setdefault(f['label'],[]).append((name,value,f['uri']))
            display=statement
            if not claim and statement.startswith('The sampling rate was '):
                display='采样率为 '+statement.removeprefix('The sampling rate was ').rstrip('.')
            lines.append(name+' · '+display+' [第 '+str(f['page'])+' 页]('+f['uri']+')')
        if (not accepted and not excerpts) or target['missing']:
            lines.append(name+' 的证据不足以形成完整结论，请检查缺项或下方原文。')
    if len(answer['targets'])>1 and any(t.get('verification',{}).get('decision')!='abstain' for t in answer['targets']):
        lines.insert(0,'各论文按原文口径分别列出。实验条件可能不同。')
    for label,values in comparison.items():
        if len(values)==len(answer['targets']) and len(set(n for n,_,_ in values))==len(values)>1:
            lines.insert(1,label+'对照为 '+'，'.join('['+name+' '+value+']('+uri+')' for name,value,uri in values)+'。')
    answer['summary']=lines
