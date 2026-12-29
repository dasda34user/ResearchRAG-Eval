from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json,re,threading,os
from unified import Unified,MCP,save
base=Path(__file__).resolve().parent
cfg=json.loads((base/'settings.json').read_text(encoding='utf-8-sig'))
port=int(os.getenv('RAG_PORT',cfg['port']))
host='127.0.0.1:'+str(port)
gate=threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def send(self,body,kind='application/json',code=200):
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.headers.get('Host')!=host:return self.send_error(403)
        if self.path=='/':return self.send((base/'index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/traces':
            from viewer import page
            return self.send(page().encode(),'text/html; charset=utf-8')
        if self.path=='/health':return self.send(json.dumps(cfg).encode())
        match=re.fullmatch('/pdf/([a-f0-9]{64})',self.path)
        if match:
            from library import root
            file=root/'originals'/(match[1]+'.pdf')
            if file.is_file():return self.send(file.read_bytes(),'application/pdf')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/ask' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host or self.headers.get_content_type()!='application/json':return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 1<=size<=12000:raise ValueError
            data=json.loads(self.rfile.read(size))
            q=data['q'].strip()
            claim=data.get('claim','').strip()
            mode=data.get('mode') or cfg['retriever']
            if not 1<=len(q)<=1000 or len(claim)>400 or mode not in ('lexical','hybrid','rerank'):raise ValueError
        except Exception:return self.send_error(400)
        if not gate.acquire(False):return self.send_error(429)
        try:
            with MCP(cfg['timeout']) as c:
                r=Unified(c,q,retriever=mode,claim=claim,limit=cfg['limit']).run()
            folder=save(r)
            self.send(json.dumps(dict(trace_id=r['trace_id'],answer=r['answer'],status=r['status'],calls=len(r['calls']),ms=r['wall_ms'],report=str(folder),fallback='ranking_fallback' in str(r['events']))).encode())
        except Exception as e:self.send(json.dumps(dict(status=type(e).__name__)).encode(),code=500)
        finally:gate.release()
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print('http://'+host,flush=True)
    server.serve_forever()
