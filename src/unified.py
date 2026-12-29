"""P3.5 graph. Same deterministic retrieval for model and human plans."""
from telemetry_v4 import install,wrap
from agent import *
sys.path.insert(0,str(Path(__file__).parent/'evidence_wiki'))
from vocabulary import plan as domain_plan
sys.path.insert(0,str(Path(__file__).parent/'evidence_wiki'))
from research import Research as Retrieval
from claims import verify_claim
from planning import model_metered,query_quality,merge_query_terms,target_question,target_facets,query_candidates
class Unified(Agent):
    def __init__(self,client,q,plan_mode='local',manual=None,papers=None,doc_map=None,limit=16,retriever=None,claim='',summarize=True):
        self.claim=claim;self.summarize=summarize
        super().__init__(client,q,limit=limit,planner='local',papers=papers)
        self.plan_mode=plan_mode;self.manual=manual or {};self.usage={'input_tokens':0,'output_tokens':0};self.plan_ms=0
        self.retriever=retriever or os.getenv('RAG_RETRIEVER','lexical')
        self.doc_map=doc_map or {}
        # Wiki verification uses local PDF snapshots. The inherited Agent owns
        # the sole MCP client used by the RAG fallback.
        self.retrieval=Retrieval('wiki',reserve=True);self.query_map={};self.answer_result=None
    def plan(self,s):
        start=time.perf_counter()
        names=self.names or local(self.q).papers or ['']
        if self.plan_mode=='model':
            try:
                p,u=model_metered(self.q)
                if not isinstance(u,dict) or not {'input_tokens','output_tokens'}<=set(u):
                    self.events.append('model_usage_missing')
                    u={}
                self.usage['input_tokens']+=u.get('input_tokens',0)
                self.usage['output_tokens']+=u.get('output_tokens',0)
                self.events.append('model_plan_ok')
            except Exception as e:
                self.events.append('model_fallback_'+type(e).__name__)
                p=local(self.q)
            if not p.papers or set(p.papers)!=set(names):
                p.papers=names
                self.events.append('preserve_explicit_names')
            terms=p.keywords
        elif self.plan_mode=='manual':
            p=Plan(papers=names,keywords=self.manual.get('keywords',''))
            terms=p.keywords
            self.events.append('manual_plan')
        else:
            p=local(self.q)
            p.papers=names
            terms=p.keywords
            self.events.append('local_plan')
        self.need_map={n:target_facets(self.q,n,names,self.need) for n in names}
        self.query_map={}
        for n in names:
            q_for=target_question(self.q,n,names)
            target_names=[n] if n else []
            local_terms=domain_plan(q_for,' '.join(w for w,_ in self.need_map[n]),target_names)
            local_ok,_=query_quality(local_terms,target_names)
            if local_terms and not re.search('[一-鿿]',local_terms):local_ok=True
            if not local_ok:
                local_terms=merge_query_terms(' '.join(w for w,_ in self.need_map[n]),'EEG signal research methods')
            if self.plan_mode=='model':
                usable,reason=query_quality(terms,names)
                if not usable:
                    target_terms=local_terms
                    self.events.append('query_repaired_'+reason)
                else:
                    target_terms=merge_query_terms(terms,local_terms if local_ok else '')
                    if local_ok:self.events.append('query_enriched_local_domain')
            elif self.plan_mode=='manual':
                target_terms=terms or local_terms
            else:
                terms=merge_query_terms(' '.join(w for w,_ in self.need_map[n]),*query_candidates(q_for,target_names))
                usable,_=query_quality(terms,names)
                target_terms=merge_query_terms(terms,local_terms if local_ok else '') if usable else local_terms
            cleaned=re.sub(r'(?<![a-z0-9])'+re.escape(n)+r'(?![a-z0-9])',' ',target_terms,flags=re.I).strip() if n else target_terms.strip()
            self.query_map[n]=cleaned[:450] or local_terms[:450]
        self.tasks=[dict(name=n,status='pending',doc='',seen=[],proof=[],need=self.need_map[n],missing=[w for w,_ in self.need_map[n]],round=0,queue=[],wiki_hits=[]) for n in names]
        self.plan_ms=(time.perf_counter()-start)*1000
        self.events.append(dict(plan=dict(names=names,keywords=self.query_map,query_mode=self.plan_mode,usage=self.usage.copy())))
        return dict(tasks=self.tasks,cursor=0,next_node='wiki',event='planned')
    def wiki(self,s):
        a=s['tasks'][s['cursor']]
        if not a['name'] or a['name'] not in self.retrieval.w:
            return dict(next_node='locate',event='wiki_miss_fallback_rag')
        card=self.retrieval.w[a['name']]
        if self.doc_map.get(a['name'],card['id'])!=card['id']:
            return dict(next_node='locate',event='wiki_scope_mismatch')
        a['doc']=card['id'];a['title']=card['name']
        query=self.query_map[a['name']]
        qwords=set(re.findall(r'[a-z0-9]{2,}',query.lower()))
        need=self.need_for(a)
        for f in card['facts']:
            fwords=set(re.findall(r'[a-z0-9]{2,}',(f['tags']+' '+f['text']).lower()))
            if not qwords & fwords:continue
            check=self.retrieval.v.verify(a['doc'],f['page'],f['text'],card['sha'])
            if check!='QUOTE_OK':continue
            parts=extract(f['text'],need)
            if not parts:continue
            a['proof'].append(dict(doc=a['doc'],page=f['page'],uri=(Path(os.getenv('RAG_ORIGINALS_DIR', './data/originals'))/(a['doc']+'.pdf')).resolve().as_uri()+'#page='+str(f['page']),chunk=0,quotes=parts,source='wiki'))
            a['wiki_hits'].append(dict(page=f['page'],quote=f['text'],query=query))
            a['missing']=[w for w in a['missing'] if w not in parts]
        a['wiki_best']=bool(a['wiki_hits'])
        if need and not a['missing'] and a['proof']:
            a['status']='candidate_coverage'
            return dict(next_node='advance',event='wiki_covered')
        return dict(next_node='locate',event='wiki_partial_fallback_rag' if a['proof'] else 'wiki_miss_fallback_rag')
    def locate(self,s):
        a=s['tasks'][s['cursor']]
        if a['name'] in self.doc_map:
            a['doc']=self.doc_map[a['name']]
            a['title']=a['name']
            return dict(next_node='search',event='fixed_scope')
        if a.get('doc'):
            return dict(next_node='search',event='wiki_doc_scope')
        result=super().locate(s)
        if a['name'] and a.get('status') in ('not_found','ambiguous') and hasattr(self.retrieval.v,'page'):
            from bibliography import resolve
            match=resolve(a['name'],self.q)
            if match:
                a['doc'],a['title']=match
                a['status']='pending'
                return dict(next_node='search',event='bibliographic_scope')
        return result
    def search(self,s):
        a=s['tasks'][s['cursor']]
        a['round']+=1
        base=self.query_map[a['name']]
        if self.plan_mode=='manual':
            queries=[base]
        else:
            scoped=target_question(self.q,a['name'],[t['name'] for t in self.tasks if t['name']])
            missing=[name for name in a.get('missing',[])]
            queries=query_candidates(scoped,[a['name']] if a['name'] else [],missing,max_queries=2)
            queries=list(dict.fromkeys([base]+queries))[:2]
            if a['round']>1 and missing:queries=[' '.join(missing)[:450]]
            if len(self.calls)+3>self.limit:queries=queries[:1]
        if self.plan_mode!='manual' and len(self.calls)+3<=self.limit and hasattr(self.c,'tools') and (not a['doc'] or not a['need']):
            try:
                suggestion=self.tool('plan_search_queries',question=scoped).get('translation_keywords','')
                if suggestion and not re.search('[一-鿿]',suggestion):
                    queries=list(dict.fromkeys([suggestion]+queries))[:2]
            except RuntimeError:
                self.events.append('translation_unavailable')
        if not queries:queries=[base or self.q]
        a['query_candidates']=queries
        gathered={}
        for query_index,query in enumerate(queries):
            if a['doc']:
                hits=self.tool('search_papers',doc_id=a['doc'],query=query,top_k=5 if a['round']==1 else 8)['hits']
            else:
                result=self.tool('search_deep',question=self.q,query=query,depth=12)
                hits=result['primary_hits']+result['additional_hits']
            voted=set()
            for rank,hit in enumerate(hits,1):
                if a['doc'] and hit.get('doc_id')!=a['doc']:continue
                key=(hit.get('doc_id'),hit.get('chunk_id'),hit.get('locator'))
                if key in voted:continue
                voted.add(key)
                if key not in gathered:gathered[key]=dict(hit,rrf=0.0,query_hits=[])
                gathered[key]['rrf']+=1.0/(60+rank)
                gathered[key]['query_hits'].append(query_index)
        need=self.need_for(a)
        def score(item):
            h=item[1]
            coverage=len(extract(h.get('text',''),[(w,rx) for w,rx in need if w in a['missing']]))
            return (coverage,item[0])
        ranked=sorted(((data['rrf'],data) for data in gathered.values()),key=lambda item:(-score(item)[0],-item[0]))
        effective='lexical'
        if self.retriever in ('hybrid','rerank'):
            from ranking import retrieve
            retrieve=wrap(retrieve,'ranking.fuse','RETRIEVER')
            try:
                rows=retrieve(queries[0],a['doc'],[h['chunk_id'] for _,h in ranked],self.retriever)
                if rows:
                    effective=self.retriever
                    ranked=[(h['rrf'],h) for h in rows]
                    ranked.sort(key=lambda item:-score(item)[0])
                self.events.append(dict(retriever=self.retriever,returned=len(rows),dense=sum('dense' in h['query_hits'] for h in rows),lexical=sum('lexical' in h['query_hits'] for h in rows)))
            except Exception as e:
                self.events.append('ranking_fallback_'+type(e).__name__)
        self.events.append(dict(kind='retrieval', requested=self.retriever,
            effective=effective, candidates=len(ranked), round=a['round']))
        a['fusion_candidates']=[dict(doc=x[1].get('doc_id'),chunk=x[1].get('chunk_id'),ce=x[1].get('ce'),rank_score=round(x[0],6),query_hits=x[1]['query_hits']) for x in ranked]
        a['queue']=[item[1] for item in ranked if item[1].get('chunk_id') not in a['seen']][:2]
        return dict(next_node='read' if a['queue'] else 'judge',event='multi_query_fused' if len(queries)>1 else ('first_search' if a['round']==1 else 'retry_missing'))
    def read(self,s):
        a=s['tasks'][s['cursor']]
        before=len(a['proof'])
        result=super().read(s)
        if len(a['proof'])>before:
            proof=a['proof'][-1]
            proof['source']='rag'
            for k,v in list(proof['quotes'].items()):
                if self.retrieval.v.verify(proof['doc'],proof['page'],v)!='QUOTE_OK':
                    sentences=re.split(r'(?<=[.!?])\s+',v)
                    patterns=[x for x in a['need'] if x[0]==k]
                    valid=[z for z in sentences if len(z)>25 and (k=='candidate' or extract(z,patterns)) and self.retrieval.v.verify(proof['doc'],proof['page'],z)=='QUOTE_OK']
                    if valid:
                        terms=set(self.query_map[a['name']].lower().split())
                        proof['quotes'][k]=max(valid,key=lambda z:len(terms & set(z.lower().split())))
                        continue
                    del proof['quotes'][k]
                    if k!='candidate':a['missing'].append(k)
            if not proof['quotes']:a['proof'].pop()
        return result
    def judge(self,s):
        a=s['tasks'][s['cursor']]
        if self.need_for(a) and not a['missing']:
            a['status']='candidate_coverage'
            return dict(next_node='advance',event=a['status'])
        if a.get('queue'):
            return dict(next_node='read',event='inspect_next')
        if not self.need_for(a) and a.get('proof') and len(self.tasks)>1 and len(self.calls)+5+4*(len(self.tasks)-s['cursor']-1)>self.limit:
            a['status']='partial'
            return dict(next_node='advance',event='reserve_remaining_targets')
        if a.get('round',0)<2:
            return dict(next_node='search',event='insufficient_retry')
        if self.plan_mode=='local_then_model' and (a['missing'] or not a['proof']) and not a.get('model_replanned') and len(self.calls)+2<=self.limit:
            return dict(next_node='replan',event='local_insufficient_model_replan')
        a['status']='partial' if a['proof'] else 'insufficient'
        return dict(next_node='advance',event=a['status'])
    def replan(self,s):
        a=s['tasks'][s['cursor']]
        local_query_before=self.query_map[a['name']]
        a['model_replanned']=True
        q_for=target_question(self.q,a['name'],[t['name'] for t in self.tasks])
        missing_terms=' '.join(field for field in a.get('missing',[]))
        model_input=(q_for+'\nSearch terms for still-missing fields: '+missing_terms)[:1000]
        try:
            proposed,usage=model_metered(model_input)
            if isinstance(usage,dict) and {'input_tokens','output_tokens'}<=set(usage):
                self.usage['input_tokens']+=usage['input_tokens']
                self.usage['output_tokens']+=usage['output_tokens']
            else:
                self.events.append('model_usage_missing')
            usable,reason=query_quality(proposed.keywords,[a['name']] if a['name'] else [])
            local_query=self.query_map.get(a['name'],'')
            if usable:
                merged=merge_query_terms(proposed.keywords,local_query)
                self.events.append('model_replan_query_enriched')
            else:
                merged=local_query
                self.events.append('model_replan_query_rejected_'+reason)
            self.events.append('model_replan_ok')
            if merged and merged!=local_query:self.query_map[a['name']]=merged
        except Exception as e:
            self.events.append('model_replan_fallback_'+type(e).__name__)
        if self.query_map[a['name']]==local_query_before:
            a['status']='partial' if a['proof'] else 'insufficient'
            return dict(next_node='advance',event='no_new_query')
        a['round']=0
        a['queue']=[]
        return dict(next_node='search',event='model_replanned')
    def advance(self,s):
        i=s['cursor']+1
        return dict(cursor=i,next_node='wiki' if i<len(s['tasks']) else 'answer',event='next_target')
    def answer(self,s):
        labels={'context':'补充原文',
            'sampling rate frequency Hz sampled':'采样率','trials per class':'试次数',
            'subjects participants volunteers':'被试人数','duration seconds segment':'片段时长',
            'electrodes channels':'通道数','training input noisy':'训练输入',
            'training target clean':'训练目标','encoder architecture':'编码器结构',
            'decoder architecture':'解码器结构','architecture components feature extraction generator':'模型结构候选片段'
        }
        targets=[]
        for task in self.tasks:
            if hasattr(self.retrieval.v,'page') and self.plan_mode!='manual' and task.get('status') not in ('not_found','ambiguous') and not task.get('supplemented'):
                from passage import supplement
                supplement=wrap(supplement,'pdf.supplement','RETRIEVER')
                scoped=target_question(self.q,task['name'],[t['name'] for t in self.tasks])
                if (task['doc'] or not task['name']) and (not task.get('wiki_best') or task['missing'] or len(scoped)>18):
                    task['proof'].extend(supplement(task,scoped,self.query_map[task['name']],self.retrieval.w,self.retrieval.v))
                    task['supplemented']=True
            fields=[];seen=set()
            for proof in task.get('proof',[]):
                for field,quote in proof.get('quotes',{}).items():
                    if not quote or (task.get('doc') and proof['doc']!=task['doc']):continue
                    check=self.retrieval.v.verify(proof['doc'],proof['page'],quote)
                    key=(field,proof['doc'],proof['page'],quote)
                    if check!='QUOTE_OK' or key in seen:continue
                    seen.add(key)
                    if field in ('candidate','context'):
                        from grounded import complete_sentence
                        quote=complete_sentence(self.retrieval.v,proof['doc'],proof['page'],quote)
                    canonical_uri=(Path(os.getenv('RAG_ORIGINALS_DIR', './data/originals'))/(proof['doc']+'.pdf')).resolve().as_uri()+'#page='+str(proof['page'])
                    fields.append(dict(field=field,label=labels.get(field,field),quote=quote,
                        doc=proof['doc'],page=proof['page'],uri=canonical_uri,source=proof.get('source','rag'),verified=True))
            question=target_question(self.q,task['name'],[t['name'] for t in self.tasks])
            claim=re.search(r'(?i)(?:原始|采集|记录).*?采样率\s*(?:是否为|是不是|是|为|是否是)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*Hz\b',question)
            if claim and task.get('doc') and not re.search('重采样|降采样|模拟|滤波|不同数据集',question):
                checks=[]
                for f in fields:
                    if not f['field'].startswith('sampling rate'):continue
                    if not re.search(r'(?i)\bEEG\b[^.;]{0,55}\b(?:recorded|acquired|sampled)\b',f['quote']):continue
                    if re.search(r'(?i)resampl|downsampl|upsampl|simulat|negat|\bnot\b',f['quote']):continue
                    decision=verify_claim(self.retrieval.v,dict(f,field='recording_hz',value=claim[1].replace(',',''),unit='Hz'))
                    checks.append((f,decision['decision']))
                if len({d for _,d in checks})==1:
                    for f,d in checks:
                        f['claim_check']=dict(expected_hz=claim[1],decision=d)
            required=[name for name,_ in self.need_for(task)]
            covered={f['field'] for f in fields}
            missing=[name for name in required if name not in covered]
            if required:status='evidence_complete' if not missing else ('evidence_partial' if fields else 'evidence_insufficient')
            else:status='candidate_evidence' if fields else 'insufficient'
            targets.append(dict(query=self.query_map.get(task['name'],''),name=task['name'] or '全库',status=status,fields=fields,missing=missing))
            from evidence_guard import guard_target,comparison
            if not comparison(self.q):question=self.q
            target=targets[-1]
            target['scoped_question']=question
            guard_target(target,question,self.claim,task['name'] if task.get('doc') else '')
            if task.get('doc') and not self.claim and target['verification']['reason']=='context_only' and target['verification']['expected_hz'] is None:
                from bibliography import focused_quotes
                if focused_quotes(question,fields):
                    target['verification'].update(reason='literal_excerpt_only',decision='review')
                    target['status']='candidate_evidence'
        complete=sum(t['status']=='evidence_complete' for t in targets)
        self.answer_result=dict(status='evidence_complete' if targets and complete==len(targets) else ('evidence_partial' if any(t['fields'] and t['verification']['decision']!='abstain' for t in targets) else 'evidence_insufficient'),
            mode='verified_quote_field_coverage',targets=targets,
            note='字段归类来自规则匹配。引用已核对为对应 PDF 页中的原文片段，但仅对标明 NLI 的英文断言检查语义蕴含关系，模型可能误判。')
        if self.summarize:
            from semantics import compose
            compose=wrap(compose,'answer.compose')
            compose(self.answer_result,self.claim)
        from evidence_guard import finalize
        finalize(self.answer_result)
        return dict(next_node='finish',event='answer_verified')
    def run(self):
        g=StateGraph(State)
        g.add_node('plan',self.plan);g.add_node('wiki',self.wiki);g.add_node('locate',self.locate);g.add_node('search',self.search);g.add_node('read',self.read);g.add_node('judge',self.judge);g.add_node('replan',self.replan);g.add_node('advance',self.advance);g.add_node('answer',self.answer);g.add_node('finish',lambda s:dict(event='finish'))
        for n in ('plan','wiki','locate','search','read','judge','replan','advance','answer'):g.add_conditional_edges(n,lambda s:s['next_node'])
        g.add_edge(START,'plan');g.add_edge('finish',END)
        status='finished';t=time.perf_counter()
        try:
            for update in g.compile().stream(dict(tasks=[],cursor=0,next_node='plan',event='start'),dict(recursion_limit=100)):
                for k,v in update.items():self.events.append([k,v['event'],len(self.calls)])
        except (Budget,TimeoutError):
            status='budget_or_timeout'
            self.answer({})
        except Exception as e:status=type(e).__name__
        self.wall_ms=(time.perf_counter()-t)*1000
        for a in self.tasks:a.pop('queue',None)
        return dict(id=self.run_id,question=self.q,status=status,planner=self.plan_mode,usage=self.usage,usage_available=('model_usage_missing' not in self.events),plan_ms=round(self.plan_ms,2),wall_ms=round(self.wall_ms,2),tasks=self.tasks,answer=self.answer_result,events=self.events,calls=self.calls)

install(Unified)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('question');p.add_argument('--planner',choices=['local','model','local_then_model'],default='local',help='local_then_model sends the question only after local evidence coverage is insufficient');p.add_argument('--manual',help='use a supplied English keyword string');p.add_argument('--paper',action='append',help='explicit paper target, repeatable');p.add_argument('--limit',type=int,default=24);p.add_argument('--retriever',choices=['lexical','hybrid','rerank']);p.add_argument('--claim',default='');o=p.parse_args()
 if not 0<len(o.question.strip())<=1000 or not 1<=o.limit<=40:p.error('Invalid question length or MCP budget')
 mode='manual' if o.manual else o.planner
 with MCP(120) as c:r=Unified(c,o.question,mode,dict(keywords=o.manual or ''),papers=o.paper,limit=o.limit,retriever=o.retriever or os.getenv('RAG_RETRIEVER','lexical'),claim=o.claim).run()
 print(render(r));print(save(r))
 if r['status']!='finished':raise SystemExit(1)
