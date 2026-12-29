from pathlib import Path
import json,functools,http.client,threading,sys
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SpanExporter, SimpleSpanProcessor, SpanExportResult
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.trace import StatusCode

root=Path(__file__).resolve().parent/'telemetry'
import os
if os.getenv('RR4_TEST'):root=root.parent/'test_traces'
root.mkdir(exist_ok=True)
def send(path):
    if path.with_suffix('.sent').exists():return True
    conn=http.client.HTTPConnection('127.0.0.1',6006,timeout=2)
    try:
        conn.request('POST','/v1/traces',path.read_bytes(),{'Content-Type':'application/x-protobuf'})
        resp=conn.getresponse()
        data=resp.read()
        if resp.status==200:
            from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
            if ExportTraceServiceResponse.FromString(data).partial_success.rejected_spans:return False
            path.with_suffix('.sent').touch()
            return True
    except Exception as exc:
        print('Phoenix pending:',type(exc).__name__,file=sys.stderr)
    finally:conn.close()
    return False

class Archive(SpanExporter):
    def __init__(self):self.groups={}
    def export(self,spans):
        for s in spans:
            key=format(s.context.trace_id,'032x')
            group=self.groups.setdefault(key,[])
            group.append(s)
            if s.name!='researchrag.run':continue
            items=sorted(self.groups.pop(key),key=lambda p:p.start_time)
            path=root/(key+'.pb')
            path.write_bytes(encode_spans(items).SerializeToString())
            rows=[dict(name=p.name,id=format(p.context.span_id,'016x'),parent=format(p.parent.span_id,'016x') if p.parent else None,ms=round((p.end_time-p.start_time)/1e6,2),attrs=dict(p.attributes),status=p.status.status_code.name) for p in items]
            path.with_suffix('.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
            if not os.getenv("RR4_TEST"):threading.Thread(target=send,args=(path,),daemon=False).start()
        return SpanExportResult.SUCCESS

provider=TracerProvider(resource=Resource({'service.name':'researchrag-v4','phoenix.project.name':'ResearchRAG-V4'}))
provider.add_span_processor(SimpleSpanProcessor(Archive()))
tracer=provider.get_tracer('researchrag.v4')
def wrap(fn,name,kind='CHAIN'):
    @functools.wraps(fn)
    def traced(*args,**kw):
        title='mcp.'+args[1] if name=='tool' else name
        with tracer.start_as_current_span(title,attributes={'openinference.span.kind':kind},record_exception=False,set_status_on_exception=False) as span:
            obj=args[0]
            if name=='tool':
                n=len(obj.calls)
                span.set_attribute('tool.name',args[1])
            try:r=fn(*args,**kw)
            except Exception as exc:
                span.set_status(StatusCode.ERROR,type(exc).__name__)
                raise
            if name=='researchrag.run':
                r['trace_id']=format(span.get_span_context().trace_id,'032x')
                fb=any(isinstance(e,str) and e.startswith('ranking_fallback_') for e in r['events'])
                span.set_attributes({'run.id':r['id'],'run.status':r['status'],'answer.decision':str((r.get('answer') or {}).get('decision')),'retriever.requested':obj.retriever,'ranking.fallback':fb,'tool.calls':len(r['calls']),'graph.ms':r['wall_ms']})
                rounds=[e for e in r['events'] if isinstance(e,dict) and 'retriever' in e]
                modes=set()
                for e in rounds:
                    modes.add('hybrid' if e['dense'] and e['lexical'] else 'dense' if e['dense'] else 'lexical' if e['lexical'] else 'empty')
                if fb or (obj.retriever=='lexical' and any(c['tool'] in ('search_papers','search_deep') for c in r['calls'])):modes.add('lexical')
                span.set_attributes({'retriever.actual':'+'.join(sorted(modes)) or 'not_run','ranking.rounds':len(rounds),'ranking.dense_hits':sum(e['dense'] for e in rounds),'ranking.lexical_hits':sum(e['lexical'] for e in rounds)})
                if not rounds:
                    span.set_attribute('ranking.lexical_hits',sum(c.get('hits',0) for c in r['calls'] if c['tool'] in ('search_papers','search_deep')))
                if r['status']!='finished':span.set_status(StatusCode.ERROR,r['status'])
            elif name=='ranking.fuse':
                span.set_attributes({'lexical.count':sum('lexical' in h['query_hits'] for h in r),'dense.count':sum('dense' in h['query_hits'] for h in r),'merged.count':len(r),'reranked.count':sum(h.get('ce') is not None for h in r)})
            elif name=='tool':
                cached=len(obj.calls)==n
                span.set_attribute('cache.hit',cached)
                if not cached:
                    rec=obj.calls[-1]
                    span.set_attributes({'tool.hits':rec.get('hits',0),'tool.status':str(rec.get('status'))})
            elif isinstance(r,dict) and 'event' in r:
                span.set_attribute('node.event',str(r['event']))
                span.set_attribute('next.node',str(r.get('next_node','')))
            elif isinstance(r,list):span.set_attribute('result.count',len(r))
            return r
    return traced
def install(cls):
    for name in 'plan wiki locate search read judge replan advance answer'.split():
        setattr(cls,name,wrap(getattr(cls,name),'graph.'+name))
    cls.tool=wrap(cls.tool,'tool','TOOL')
    cls.run=wrap(cls.run,'researchrag.run','AGENT')
if __name__=='__main__':
    for p in root.glob('*.pb'):
        if not p.with_suffix('.sent').exists():print(p.stem,send(p))

