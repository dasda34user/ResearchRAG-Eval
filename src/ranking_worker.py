import json,re,sys,sqlite3,os
import torch as t,torch.nn.functional as F,numpy as np,unicodedata
from pathlib import Path
from functools import lru_cache
t.set_num_threads(6)
root=next(Path.home().glob('.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/model.safetensors')).parent
vocab={w:i for i,w in enumerate((root/'vocab.txt').read_text(encoding='utf8').splitlines())}
with (root/'model.safetensors').open('rb') as f:
 h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
 buf=bytearray(f.read())
W={k:t.frombuffer(buf,dtype=t.float32,count=int(np.prod(v['shape'])),offset=v['data_offsets'][0]).view(v['shape']) for k,v in h.items() if v.get('dtype')=='F32'}
@lru_cache(None)
def word(w):
 a=[]
 while w:
    for i in range(len(w),0,-1):
        z=('##' if a else '')+w[:i]
        if z in vocab:
            a.append(vocab[z]);w=w[i:];break
    else:return [100]
 return a
def tok(s):
 a=[101]
 for w in re.findall(r'[a-z0-9]+|[^a-z0-9\s]',re.sub('[\u0300-\u036f]','',unicodedata.normalize('NFD',s.lower()))):
    a.extend(word(w))
    if len(a)>=192:break
 return a[:191]+[102]
def linear(x,k):return F.linear(x,W[k+'.weight'],W[k+'.bias'])
def norm(x,k):return F.layer_norm(x,(384,),W[k+'.weight'],W[k+'.bias'],1e-12)
def tokens(s):
 return [i for w in re.findall(r'[a-z0-9]+|[^a-z0-9\s]',re.sub('[\u0300-\u036f]','',unicodedata.normalize('NFD',s.lower()))) for i in word(w)]
def forward(pairs,cross=False):
 ids=t.nn.utils.rnn.pad_sequence([t.tensor(a) for a,b in pairs],batch_first=True)
 b,n=ids.shape
 seg=(t.arange(n)[None,:]>=t.tensor([v for _,v in pairs])[:,None]).long()
 x=norm(W['embeddings.word_embeddings.weight'][ids]+W['embeddings.position_embeddings.weight'][:n]+W['embeddings.token_type_embeddings.weight'][seg],'embeddings.LayerNorm')
 for i in range(6):
    p=f'encoder.layer.{i}.'
    q,k,v=[linear(x,p+'attention.self.'+z).view(b,n,12,32).transpose(1,2) for z in ['query','key','value']]
    y=F.scaled_dot_product_attention(q,k,v,attn_mask=(ids!=0)[:,None,None,:]).transpose(1,2).reshape(b,n,384)
    x=norm(x+linear(y,p+'attention.output.dense'),p+'attention.output.LayerNorm')
    x=norm(x+linear(F.gelu(linear(x,p+'intermediate.dense')),p+'output.dense'),p+'output.LayerNorm')
 if cross:return linear(t.tanh(linear(x[:,0],'pooler.dense')),'classifier').flatten()
 return F.normalize((x*(ids!=0).unsqueeze(-1)).sum(1))

base=Path(os.getenv('RAG_ROOT','./data'))
assets=base/'rerank36_20261221'
dense_weights=W
with (assets/'model.safetensors').open('rb') as f:
    header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
    buf2=bytearray(f.read())
cross_weights={k.removeprefix('bert.'):t.frombuffer(buf2,dtype=t.float32,count=int(np.prod(v['shape'])),offset=v['data_offsets'][0]).view(v['shape']) for k,v in header.items() if v.get('dtype')=='F32'}
db=sqlite3.connect((base/'ResearchRAG_v2/data/catalog.sqlite3').as_uri()+'?mode=ro',uri=True)
import hashlib
digest=hashlib.sha256(b"minilm-v4-254-230-1")
digest.update((root/'model.safetensors').read_bytes())
digest.update((root/'vocab.txt').read_bytes())
blocks={}
for i,d,p,s,b in db.execute('select rowid,doc_id,locator,section,body from blocks order by rowid'):
    if not re.match(r'^(references|bibliography)\b',s or '',re.I):
        blocks.setdefault((d[:12],int(p)),[]).append((i,d,int(p),b))

db.close()
byid={i:(i,d,p,b) for group in blocks.values() for i,d,p,b in group}
for row in byid.values():
    digest.update(json.dumps(row,ensure_ascii=False).encode())
signature=digest.hexdigest()
path=Path(os.environ.get('RAG_DENSE_INDEX',Path(__file__).resolve().parent/'v4_dense.npz'))
if '--build' in sys.argv:
    jobs=[]
    for i,d,p,b in byid.values():
        a=tokens(b)
        for start in range(0,max(1,len(a)),230):
            jobs.append((i,[101]+a[start:start+254]+[102]))
            if start+254>=len(a):break
    jobs.sort(key=lambda x:len(x[1]))
    vectors=[]
    with t.inference_mode():
        for start in range(0,len(jobs),16):
            vectors.append(forward([(ids,999) for i,ids in jobs[start:start+16]]).numpy())
            if start%1024==0:print(start,len(jobs),flush=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,signature=signature,keys=np.array([i for i,_ in jobs]),matrix=np.vstack(vectors))
    tmp.replace(path)
    print('built',len(byid),len(jobs),signature)
    sys.exit()
with np.load(path,allow_pickle=False) as idx:
    if idx['signature'].item()!=signature:raise RuntimeError('V4_INDEX_STALE')
    matrix=idx['matrix']
    windows=[byid[i] for i in idx['keys'].tolist()]
if matrix.shape!=(len(windows),384) or not np.isfinite(matrix).all() or set(byid)!={x[0] for x in windows}:raise RuntimeError('V4_INDEX_INVALID')
docs=np.array([x[1] for x in windows])
@t.inference_mode()
def rank(query,doc,lex,mode):
    global W
    W=dense_weights
    q=tok(query)[:62]
    scores=matrix@forward([(q,999)])[0].numpy()
    if doc:scores[docs!=doc]=-np.inf
    dense=list(dict.fromkeys(windows[j][0] for j in np.argsort(-scores)[:40] if np.isfinite(scores[j])))[:8]
    ids=list(dict.fromkeys(lex+dense))
    ids=[i for i in ids if i in byid and (not doc or byid[i][1]==doc)]
    def rrf(i):
        return sum(1/(60+lst.index(i)) for lst in (lex,dense) if i in lst)
    ids.sort(key=rrf,reverse=True)
    ce={}
    if mode=='rerank' and ids:
        W=cross_weights
        pairs=[]
        for i in ids[:7]:
            a=tokens(byid[i][3])
            segment=max((a[j:j+190] for j in range(0,max(1,len(a)),150)),key=lambda z:len(set(z)&set(q)))
            pairs.append((q+segment+[102],len(q)))
        ce=dict(zip(ids,forward(pairs,True).tolist()))
        ids.sort(key=lambda i:ce.get(i,-1e6),reverse=True)
    return [dict(chunk_id=i,doc_id=byid[i][1],locator=byid[i][2],text=byid[i][3],rrf=rrf(i),query_hits=(['lexical'] if i in lex else [])+(['dense'] if i in dense else []),ce=ce.get(i)) for i in ids]
for msg in sys.stdin:
    try:print(json.dumps(rank(**json.loads(msg))),flush=True)
    except Exception as e:print(json.dumps({'error':str(e)}),flush=True)
