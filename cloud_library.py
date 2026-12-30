"""Read-only FTS5 search over encrypted PDF blocks and attributed JATS paragraphs."""

import base64, json, os, re, sqlite3, threading, zlib
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from src.evidence_guard import assess
from src.grounded import extract

ROOT = Path(__file__).resolve().parent
lock = threading.RLock()
db = None


def library():
    global db
    with lock:
        if db is not None:
            return db
        con = sqlite3.connect(":memory:", check_same_thread=False)
        con.execute(
            "CREATE VIRTUAL TABLE passage USING fts5(title,body,doc UNINDEXED,loc UNINDEXED,section UNINDEXED,tokenize='porter unicode61')"
        )
        con.execute("CREATE TABLE docs(id TEXT PRIMARY KEY,doi,license,authors)")
        docs = json.loads(zlib.decompress((ROOT / "open.zlib").read_bytes()))
        if os.getenv("RR_LIBRARY_KEY"):
            b = (ROOT / "archive.enc").read_bytes()
            payload = AESGCM(
                base64.urlsafe_b64decode(os.environ["RR_LIBRARY_KEY"])
            ).decrypt(b[:12], b[12:], b"rr-v1")
            docs.extend(json.loads(zlib.decompress(payload)))
        for i, title, doi, lic, authors, parts in docs:
            con.execute("insert into docs values (?,?,?,?)", (i, doi, lic, authors))
            con.executemany(
                "insert into passage values (?,?,?,?,?)",
                (
                    (title, text, i, n if lic else loc, loc if lic else "")
                    for n, (loc, text) in enumerate(parts, 1)
                ),
            )
        con.commit()
        con.execute("pragma query_only=on")
        db = con
        return db


def stats():
    with lock:
        c = library()
        return dict(
            c.execute(
                "select case when license='' then 'pdf' else 'pmc' end,count(*) from docs group by 1"
            ).fetchall(),
            blocks=c.execute("select count(*) from passage").fetchone()[0],
        )


def terms(q):
    for zh, en in [
        ("运动想象", " motor imagery "),
        ("去噪", " denoising "),
        ("伪迹", " artifact "),
        ("脑电", " eeg "),
        ("跨被试", " cross subject "),
        ("采样率", " sampling frequency hz "),
        ("被试", " subjects "),
        ("眼电", " eog "),
        ("肌电", " emg "),
        ("数据集", " dataset "),
        ("分类", " classification "),
    ]:
        q = q.replace(zh, en)
    return list(
        dict.fromkeys(
            w
            for w in re.findall("[a-z0-9]{2,}", q.lower())
            if w
            not in "is it to and of how for the did does from what with are was were in on which that or".split()
        )
    )[:16]


def retrieve(q, limit=5, doc_id=None, source="all"):
    words = terms(q)
    if not words:
        return []
    match = " OR ".join('"' + w + '"' for w in words)
    with lock:
        c = library()
        rows = c.execute(
            """select p.rowid,p.doc,p.title,p.loc,p.section,p.body,d.doi,d.license,d.authors
   from passage p join docs d on d.id=p.doc where passage match ? and (? is null or p.doc=?)
   and (?='all' or ?=case when d.license='' then 'pdf' else 'pmc' end)
   order by bm25(passage,0.3,1),p.rowid limit 80""",
            (match, doc_id, doc_id, source, source),
        ).fetchall()
    result = []
    counts = {}
    for rid, i, title, loc, sec, body, doi, lic, authors in rows:
        if not doc_id and counts.get(i, 0) >= 2:
            continue
        spans = re.split(r"(?<=[.!?。])\s+", body)
        text = max(spans, key=lambda s: sum(w in s.lower() for w in words))
        if not any(w in text.lower() for w in words):
            continue
        text = text[:550]
        with lock:
            if not c.execute(
                "select 1 from passage where rowid=? and doc=? and loc=? and instr(body,?)>0",
                (rid, i, loc, text),
            ).fetchone():
                continue
        counts[i] = counts.get(i, 0) + 1
        hit = dict(
            doc_id=i,
            document=title,
            locator=loc,
            chunk_id=rid,
            text=text,
            location_type="paragraph" if lic else "page",
        )
        if lic:
            hit.update(
                section=sec,
                doi=doi,
                license=lic,
                authors=authors,
                url=f"https://pmc.ncbi.nlm.nih.gov/articles/{i}/",
            )
        result.append(hit)
        if len(result) >= limit:
            break
    return result


def answer(question, keywords="", limit=5, doc_id=None, source="all"):
    hits = retrieve(keywords or question, limit, doc_id, source)
    guard = assess(question, hits)
    facts = None
    if (
        doc_id
        and guard["reason"] == "candidate_only"
        and all(h["location_type"] == "page" for h in hits)
    ):
        fields = [
            dict(
                verified=True,
                doc=h["doc_id"],
                quote=h["text"],
                page=h["locator"],
                uri=f"pdf:{doc_id}#page={h['locator']}",
            )
            for h in hits
        ]
        facts = extract(
            dict(scoped_question=question, fields=fields, verification=guard)
        )
    return dict(
        scope="indexed full text",
        decision=guard["decision"],
        reason=guard["reason"],
        missing=guard["missing"],
        evidence=hits,
        literal_candidates=facts,
    )
