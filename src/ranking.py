import atexit,subprocess,os,json,threading
from pathlib import Path
lock=threading.Lock()
proc=None
def revision():
    data=Path(os.getenv("RAG_ROOT","./data"))/"ResearchRAG_v2/data/catalog.sqlite3"
    files=[data,Path(str(data)+"-wal"),Path(__file__).with_name("v4_dense.npz")]
    return tuple((f.stat().st_size,f.stat().st_mtime_ns) if f.exists() else None for f in files)
version=None
def stop():
    if proc and proc.poll() is None:proc.terminate()
atexit.register(stop)
def retrieve(query,doc,lex,mode):
    global proc,version
    with lock:
        now=revision()
        if now!=version:stop();proc=None;version=now
        if proc is None or proc.poll() is not None:
            proc=subprocess.Popen([os.getenv('RAG_TORCH_PY',os.sys.executable),'-B','-u',str(Path(__file__).with_name('ranking_worker.py'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
        proc.stdin.write(json.dumps(dict(query=query,doc=doc,lex=lex,mode=mode))+'\n')
        proc.stdin.flush()
        timer=threading.Timer(75,proc.kill)
        timer.start()
        try:items=json.loads(proc.stdout.readline())
        finally:timer.cancel()
        if not isinstance(items,list):raise RuntimeError(items)
        return items
