from viewer import page,base,json
traces=json.loads((base/'comparison.json').read_text())
assert len(traces)==8
summary=[]
for tid in traces:
 rows=json.loads((base/'telemetry'/(tid+'.json')).read_text())
 a=rows[0]['attrs']
 f=[s for s in rows if s['name']=='ranking.fuse']
 print(tid[:8],a['retriever.requested'],a['retriever.actual'],a['answer.decision'],rows[0]['ms'],a['tool.calls'],[(s['ms'],s['attrs']['lexical.count'],s['attrs']['dense.count'],s['attrs']['merged.count']) for s in f])
 assert not a['ranking.fallback'] and a['run.status']=='finished'
 summary.append(a['retriever.actual'])
assert summary.count('hybrid')>=2
s=page(set(traces))
assert s.count('<details>')==len(traces)
s=s.replace('本机 OpenTelemetry 数据','词法与混合检索对照 · 本机 OpenTelemetry 数据').replace('<details>', '<details open>',1)
(base/'hybrid-traces.html').write_text(s,encoding='utf8')
print(s.count('class=row'))
