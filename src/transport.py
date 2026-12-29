"""Bounded stdio transport for the existing local read-only server."""
import json,queue,threading,subprocess,time,os
from pathlib import Path

ROOT=Path(os.getenv("RAG_ROOT","./data"))
PY=ROOT/"ResearchRAG_v2/.venv/Scripts/python.exe"
ENTRY=ROOT/"ResearchRAG_release_20261217/deep_release_mcp.py"
DATA=ROOT/"ResearchRAG_v2/data"
TOOLS={'search_papers','search_deep','read_evidence','plan_search_queries','find_papers','read_passages','compare_papers'}

class MCP:
    def __init__(self,seconds=60):
        self.end=time.monotonic()+seconds
        self.proc=subprocess.Popen([str(PY),'-B','-u',str(ENTRY),'--data',str(DATA)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            env={k:v for k,v in os.environ.items() if k.upper() in {'PATH','SYSTEMROOT','WINDIR','TEMP','TMP','USERPROFILE','APPDATA','LOCALAPPDATA'}})
        self.q=queue.Queue()
        self.seq=0
        threading.Thread(target=self.pump,daemon=True).start()
        try:
            self.req("initialize",dict(protocolVersion="2025-06-18",capabilities={},clientInfo=dict(name="ResearchAgent",version="3.0")))
            self.send(dict(jsonrpc="2.0",method="notifications/initialized"))
            self.tools={t["name"]:t for t in self.req("tools/list",{})["tools"]}
            if TOOLS-self.tools.keys():raise RuntimeError("MCP tools missing")
        except BaseException:
            self.close()
            raise
    def pump(self):
        try:
            for line in self.proc.stdout:self.q.put(line)
        finally:self.q.put(None)
    def send(self,obj):
        self.proc.stdin.write((json.dumps(obj)+'\n').encode())
        self.proc.stdin.flush()
    def req(self,method,params):
        self.seq+=1
        self.send(dict(jsonrpc="2.0",method=method,params=params,id=self.seq))
        try:line=self.q.get(timeout=max(0,min(15,self.end-time.monotonic())))
        except queue.Empty:raise TimeoutError(method)
        if not line:raise RuntimeError("MCP closed")
        v=json.loads(line)
        if v.get("id")!=self.seq or "error" in v:raise RuntimeError("MCP protocol error")
        return v["result"]
    def call(self,name,**args):
        if name not in TOOLS:raise ValueError(name)
        v=self.req("tools/call",dict(name=name,arguments=args))
        if v.get("isError"):raise RuntimeError("MCP tool failed: "+name)
        return v["structuredContent"]
    def close(self):
        try:self.proc.stdin.close()
        except OSError:pass
        try:self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.proc.stdout.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
