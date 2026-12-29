"""One bounded graph per research question. All decisions use observable state."""
import json,re,time,uuid,argparse
from pathlib import Path
from typing import TypedDict
import os,sys
sys.path.insert(0,str(Path(__file__).parent/'vendor'))
os.environ['LANGCHAIN_TRACING_V2']='false'
os.environ['LANGSMITH_TRACING']='false'
from langgraph.graph import StateGraph,START,END
from transport import MCP
from planning import local,model,facets,Plan

class State(TypedDict):
    tasks:list
    cursor:int
    next_node:str
    event:str

def select(name,papers):
    rx=r'(?<![a-z0-9])'+re.escape(name)+r'(?![a-z0-9])'
    return [p for p in papers if re.search(rx,p['title']+' '+p['preferred_filename'],re.I)]

def extract(text,patterns):
    txt=' '.join(text.split())
    out={}
    for label,rx in patterns:
        m=re.search(rx,txt)
        if m:out[label]=txt[max(0,m.start()-95):m.end()+130]
    return out

class Budget(Exception):pass
class Agent:
    def __init__(self,client,question,limit=16,planner='local',papers=None):
        self.c=client;self.q=question;self.limit=limit;self.planner=planner;self.names=papers
        self.calls=[];self.events=[];self.cache={};self.need=facets(question)
        self.tasks=[];self.run_id=uuid.uuid4().hex[:12]
    def tool(self,name,**args):
        key=json.dumps([name,args],sort_keys=True)
        if key in self.cache:return self.cache[key]
        if len(self.calls)>=self.limit or time.monotonic()>=self.c.end:raise Budget()
        t=time.monotonic()
        item=dict(tool=name,args=args,status='error')
        self.calls.append(item)
        try:
            r=self.c.call(name,**args)
            item.update(status=r.get('status','ok'),hits=len(r.get('hits',r.get('papers',r.get('additional_hits',[])))))
            self.cache[key]=r
            return r
        finally:item['ms']=round((time.monotonic()-t)*1000,1)
    def need_for(self,task):
        return task.get('need',self.need)
    def plan(self,s):
        if self.names:p=Plan(papers=self.names,keywords=' '.join(w for w,_ in self.need)[:220])
        elif self.planner=='model':
            try:
                p=model(self.q)
                self.events.append('model_plan_ok')
                self.events.append(dict(proposed=p.model_dump()))
                if not p.papers and local(self.q).papers:
                    p.papers=local(self.q).papers
                    self.events.append('restore_explicit_targets')
            except Exception as e:
                self.events.append('model_fallback_'+type(e).__name__);p=local(self.q)
        else:p=local(self.q)
        seed=self.tool('plan_search_queries',question=self.q)
        self.keywords=p.keywords or seed.get('translation_keywords') or self.q
        self.tasks=[dict(name=n,status='pending',doc='',seen=[],proof=[],missing=[w for w,_ in self.need],round=0,queue=[]) for n in dict.fromkeys(p.papers or [''])]
        return dict(tasks=self.tasks,cursor=0,next_node='locate',event='decompose')
    def locate(self,s):
        a=s['tasks'][s['cursor']]
        if a['name']:
            found=self.tool('find_papers',query=a['name'],limit=8)['papers']
            matches=select(a['name'],found)
            if len(matches)!=1:
                a['status']='ambiguous' if matches else 'not_found'
                a['candidates']=[p['title'] for p in matches]
                return dict(next_node='advance',event=a['status'])
            a['doc']=matches[0]['preferred_doc_id'];a['title']=matches[0]['title']
        return dict(next_node='search',event='scoped' if a['doc'] else 'global')
    def search(self,s):
        a=s['tasks'][s['cursor']]
        a['round']+=1
        query=(self.keywords if a['round']==1 else ' '.join(a['missing']) or self.keywords)[:480]
        if a['doc']:
            for target in s['tasks']:
                query=re.sub(r'(?<![a-z0-9])'+re.escape(target['name'])+r'(?![a-z0-9])',' ',query,flags=re.I)
            query=query.strip() or self.keywords
        if a['round']==1:
            args=dict(question=self.q,top_k=5)
            if a['doc']:args.update(doc_id=a['doc'],query=query)
            hits=self.tool('search_papers',**args)['hits']
        elif a['doc']:
            hits=self.tool('search_papers',doc_id=a['doc'],query=query,top_k=8)['hits']
        else:
            v=self.tool('search_deep',question=self.q,query=query,depth=12)
            hits=v['primary_hits']+v['additional_hits']
        need=self.need_for(a)
        def score(h):return len(extract(h['text'],[(w,r) for w,r in need if w in a['missing']]))
        a['queue']=[h for h in sorted(hits,key=score,reverse=True) if (not a['doc'] or h['doc_id']==a['doc']) and h['chunk_id'] not in a['seen']][:2]
        return dict(next_node='read' if a['queue'] else 'judge',event='first_search' if a['round']==1 else 'retry_missing')
    def read(self,s):
        a=s['tasks'][s['cursor']]
        h=a['queue'].pop(0);a['seen'].append(h['chunk_id'])
        v=self.tool('read_evidence',doc_id=h['doc_id'],locator=h['locator'],chunk_id=h['chunk_id'],max_chars=4000)
        if v.get('text') and v['doc_id']==h['doc_id'] and v['locator']==h['locator']:
            need=self.need_for(a)
            parts=extract(v['text'],[(w,rx) for w,rx in need if w in a['missing']])
            if parts or not need:
                a['proof'].append(dict(doc=v['doc_id'],page=v['locator'],uri=v['source_uri'],chunk=h['chunk_id'],quotes=parts or {'candidate':' '.join(v['text'].split())[:4000]}))
                a['missing']=[w for w in a['missing'] if w not in parts]
        return dict(next_node='judge',event='read_source')
    def judge(self,s):
        a=s['tasks'][s['cursor']]
        if self.need_for(a) and not a['missing']:
            a['status']='candidate_coverage'
        elif a['queue']:return dict(next_node='read',event='inspect_next')
        elif a['round']<2:return dict(next_node='search',event='insufficient_retry')
        else:a['status']='partial' if a['proof'] else 'insufficient'
        return dict(next_node='advance',event=a['status'])
    def advance(self,s):
        i=s['cursor']+1
        return dict(cursor=i,next_node='locate' if i<len(s['tasks']) else 'finish',event='next_target')
    def run(self):
        g=StateGraph(State)
        for node in ('plan','locate','search','read','judge','advance'):
            g.add_node(node,getattr(self,node))
            g.add_conditional_edges(node,lambda s:s['next_node'])
        g.add_node('finish',lambda s:dict(event='finish'))
        g.add_edge(START,'plan');g.add_edge('finish',END)
        status='finished'
        try:
            for update in g.compile().stream(dict(tasks=[],cursor=0,next_node='plan',event='start'),dict(recursion_limit=100)):
                for k,v in update.items():self.events.append([k,v['event'],len(self.calls)])
        except (TimeoutError,Budget):status='budget_or_timeout'
        except Exception as e:status='error_'+type(e).__name__
        for a in self.tasks:a.pop('queue',None)
        return dict(id=self.run_id,question=self.q,status=status,planner=self.planner,keywords=getattr(self,'keywords',''),tasks=self.tasks,events=self.events,calls=self.calls)

def render(r):
    lines=['# '+r['question'],'','执行状态 '+r['status']+' · MCP 调用 '+str(len(r['calls']))+' 次','以下是待核对的原文片段，字段命中不代表结论已验证。']
    if r['planner']=='model':lines+=['模型规划状态 '+str(r['events'][0])]
    for a in ([] if 'answer' in r else r['tasks']):
        lines+=['','## '+(a['name'] or '全库')+' · '+a['status'],a.get('title','')]
        if a.get('candidates'):lines+=a['candidates']
        if a['missing']:lines+=['未覆盖字段 '+', '.join(a['missing'])]
        for p in a['proof']:
            lines+=['','[原文第 '+str(p['page'])+' 页]('+p['uri']+')']
            for k,v in p['quotes'].items():lines+=['- '+k+'  …'+v+'…']
    answer=r.get('answer')
    if answer:
        lines+=['','## 回答']+answer.get('summary',[])
        lines+=['','## 可核验字段证据 · '+answer.get('status','unknown'),answer.get('note','')]
        for target in answer.get('targets',[]):
            if not target['fields']:lines+=['证据不足，无法作答。']
            lines+=['','### '+target.get('name','全库')+' · '+target.get('status','unknown')]
            if target.get('missing'):lines+=['缺少字段 '+', '.join(target['missing'])]
            for field in target.get('fields',[]):
                if field.get('field')=='context':
                    lines+=['- [补充原文，第 '+str(field['page'])+' 页]('+field['uri']+')，仅供复核']
                    continue
                if field.get('nli'):lines+=['NLI · '+field['nli']['claim']+' · '+field['nli']['decision']]
                if field.get('claim_check'):
                    check=field['claim_check']
                    verdict={'SUPPORTED':'支持','CONTRADICTED':'与片段冲突'}.get(check['decision'],'需复核')
                    lines+=['原始采样率 '+check['expected_hz']+' Hz 的片段核对结果为'+verdict+'，请确认实验条件。']
                lines+=['- **'+field.get('label',field.get('field','字段'))+'** '+field.get('quote',''),
                        '  [原文第 '+str(field.get('page','?'))+' 页]('+field.get('uri','')+') · '+field.get('source','unknown')+' · 原文片段已核验']
    return '\n'.join(lines)
def save(r):
    out=Path(__file__).parent/'runs'/r['id'];out.mkdir(parents=True,exist_ok=False)
    (out/'trace.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'report.md').write_text(render(r),encoding='utf8')
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('question');p.add_argument('--paper',action='append')
    p.add_argument('--planner',choices=['local','model'],default='local',help='model sends question only to configured Anthropic-compatible endpoint')
    p.add_argument('--limit',type=int,default=16)
    opt=p.parse_args()
    if not 0<len(opt.question.strip())<=1000 or not 1<=opt.limit<=40:p.error('Invalid length or budget')
    with MCP(90 if opt.planner=='model' else 60) as c:r=Agent(c,opt.question,opt.limit,opt.planner,opt.paper).run()
    print(render(r));print(save(r))
    if r['status']!='finished':raise SystemExit(1)
