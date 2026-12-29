from pathlib import Path
import html,json
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
base=Path(__file__).resolve().parent
def page(only=None):
 out=['''<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ResearchRAG V4 追踪</title>
<style>body{margin:4% auto;max-width:1100px;padding:0 20px;background:#f4f7fa;color:#16334a;font:15px/1.65 "Microsoft YaHei",sans-serif}details{background:white;padding:16px;margin:14px 0;border:1px solid #dce4eb;border-radius:9px;overflow:auto}summary{cursor:pointer}b{color:#007365}code{font-size:12px;color:#536478}.row{display:grid;grid-template-columns:245px 95px 1fr;min-width:650px;border-top:1px solid #edf1f4;padding:5px}i{display:block;height:9px;margin-top:8px;background:#128374;min-width:2px}small{display:block;color:#57657a}h1{margin-bottom:4px}a{color:#006b60}</style><h1>ResearchRAG V4　执行追踪</h1>本机 OpenTelemetry 数据 · 点击问题展开。横轴为相对起点和耗时，父节点已包含子节点耗时。<p>先看回答状态，再展开耗时最长的步骤。supported 表示系统自判支持，review 表示待复核，abstain 表示拒答。finished 仅代表执行结束。</p>''']
 for p in sorted((base/'telemetry').glob('*.pb'),key=lambda v:v.stat().st_mtime):
    if only is not None and p.stem not in only:continue
    rows=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
    a=rows[0]['attrs']
    f=base/'runs'/a['run.id']/'trace.json'
    if not f.exists():continue
    run=json.loads(f.read_text(encoding='utf8'))
    packet=ExportTraceServiceRequest.FromString(p.read_bytes())
    spans={s.span_id.hex():s for g in packet.resource_spans for h in g.scope_spans for s in h.spans}
    assert len(spans)==len(rows) and all(s.trace_id.hex()==p.stem and (not s.parent_span_id or s.parent_span_id.hex() in spans) for s in spans.values())
    start=spans[rows[0]['id']].start_time_unix_nano
    esc=html.escape
    out.append(f"""<details><summary><b>{a['retriever.requested']} → {a.get('retriever.actual','未标注')}　</b><strong>{esc(run['question'])}</strong><br><b>{a['answer.decision']}　{rows[0]['ms']} ms</b>　{a['tool.calls']} 次 MCP 请求　{len(rows)} 个 Span　{'已发送' if p.with_suffix('.sent').exists() else '本地保存，待发送'}</summary><p><code>{p.stem}</code>　{a['run.status']}　{a['retriever.requested']}</p>""")
    if 'retriever.actual' in a:
        detail = [v for v in rows if v['name']=='ranking.fuse']
        out.append(f"""<p>排序降级　{a['ranking.fallback']}　　融合轮数　{len(detail)}　　融合耗时合计　{sum(v['ms'] for v in detail):.1f} ms</p>""")
        for n,v in enumerate(detail,1):
            z=v['attrs']
            out.append(f"""<p>第 {n} 轮　词法 {z['lexical.count']}　向量 {z['dense.count']}　去重后 {z['merged.count']}　重排 {z['reranked.count']}</p>""")
    for r in rows:
        s=spans[r['id']]
        length=max(1,spans[rows[0]['id']].end_time_unix_nano-start)
        x=(s.start_time_unix_nano-start)*100/length
        w=(s.end_time_unix_nano-s.start_time_unix_nano)*100/length
        attr=esc('　'.join(str(k)+'='+str(v) for k,v in r['attrs'].items() if k not in ('openinference.span.kind','tool.name')))
        out.append(f"""<div class=row><code style="padding-left:{24 if r['parent'] and r['parent']!=rows[0]['id'] else 0}px">{esc(r['name'])}</code><span>{r['ms']} ms</span><div><i style="margin-left:{x}%;width:{w}%"></i><small>{attr}</small></div></div>""")
    out.append('</details>')
 return ''.join(out)+'</html>'
if __name__=='__main__':
 s=page();(base/'traces.html').write_text(s,encoding='utf8');print(s.count('<details>'),s.count('class=row'))
