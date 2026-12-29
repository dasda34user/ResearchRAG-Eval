"""Conservative bibliographic disambiguation for locally indexed PDFs."""
import re,sqlite3,unicodedata
from functools import lru_cache
from contextlib import closing
from transport import DATA

def fold(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if not unicodedata.combining(c))

@lru_cache(1)
def catalog(stamp):
    with closing(sqlite3.connect((DATA/'catalog.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows={}
        for d,name,text in db.execute("SELECT d.id,d.name,b.body FROM documents d JOIN blocks b ON d.id=b.doc_id WHERE d.kind='pdf' AND cast(b.locator as integer)=1 ORDER BY b.rowid"):
            if re.search(r'zh[-_]cn|translated|_dual|_mono',name,re.I):continue
            if d not in rows:rows[d]=[name,'']
            if len(rows[d][1])<1200:rows[d][1]+=text[:1200]+'\n'
        return rows

def resolve(name,q,allowed=None):
    if not name or not re.fullmatch(r'[A-Za-zÀ-ž-]{3,}',name):return None
    files=[DATA/'catalog.sqlite3',DATA/'catalog.sqlite3-wal']
    try:rows=catalog(tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in files if p.exists()))
    except (OSError,sqlite3.Error):return None
    token=re.escape(fold(name))
    year=re.search(r'(?<!\w)'+re.escape(name)+r'\s*[(（]?((?:19|20)\d\d)',q,re.I)
    candidates=[]
    for d,(title,first) in rows.items():
        if allowed is not None and d not in allowed:continue
        head=fold(first[:1100])
        author=fold(title.split(' - ')[0])
        byline=re.search(r'(?<![a-z])'+token+r'(?![a-z])',author) or re.match(r'\s*'+token+r'\s+et al\b',head)
        reviewer='reviewer report' in head and re.search('审稿|审阅',q) and re.search(r'(?:by|reviewer name:)[^\n]{0,55}\b'+token+r'\b',head)
        if not byline and not reviewer:continue
        if year and year[1] not in title+' '+head:continue
        candidates.append((d,title))
    if len(candidates)>1 and re.search('综述|review',q,re.I):
        candidates=[x for x in candidates if re.search(r'\breview\b',x[1],re.I)]
    return candidates[0] if len(candidates)==1 else None

def focused_quotes(question, fields):
    """Select verbatim passages for review, never manufacture a numerical claim."""
    patterns=[]
    if re.search('受试者|被试|参与者|招募',question):
        patterns.append(r'\b\d[\d,]*\s+(?:(?:healthy|adult|human)\s+)?(?:individuals|subjects|participants|volunteers)\b')
    if re.search('采样|sampling',question,re.I):
        patterns.append(r'\b\d[\d,]*\s+samples?\s*(?:per\s+second|/s\b)')
    if re.search('低通|高通|截止|滤波',question):
        patterns.append(r'(?:filter|cutoff|low.pass|high.pass).{0,65}?\d[\d,.]*\s*k?Hz\b')
    if re.search('文献|文章|纳入|篇研究',question):
        patterns.append(r'\b\d[\d,]*\s+(?:studies|papers|articles|publications)\b')
    for num in re.findall(r'(\d+(?:\.\d+)?)\s*(?:赫兹|[Hh][Zz])',question):
        patterns.append(r'(?<![\d.])'+re.escape(num)+r'\s*Hz\b')
    for phrase in re.findall(r'[（(“"]([A-Za-z]+(?: [A-Za-z]+){1,4})[）)”"]',question):
        patterns.append(r'\b'+re.escape(phrase)+r'\b')
    results=[]
    for pattern in patterns:
        for f in fields:
            if not f.get('verified'):continue
            quote=f['quote']
            m=re.search(pattern,quote,re.I)
            if not m:continue
            start=max(0,m.start()-115)
            end=min(len(quote),m.end()+150)
            excerpt=('…' if start else '')+quote[start:end]+('…' if end<len(quote) else '')
            if not any(m[0] in x for x,_ in results):results.append((excerpt,f))
            break
    return results[:2]
