"""Frozen page retrieval diagnostic. Generates private, synthetic cloze probes, not human QA."""

import json, re, sqlite3, sys, os, hashlib, subprocess, statistics, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local

root = Path(os.environ["RAG_ROOT"])
db = (root / "ResearchRAG_v2/data/catalog.sqlite3").as_uri() + "?mode=ro"
state = local()


def connect():
    if not hasattr(state, "db"):
        state.db = sqlite3.connect(db, uri=True)
    return state.db


def freeze(dest, files):
    excluded = "".join(Path(f).read_text(encoding="utf8") for f in files)
    docs = connect().execute("select id,name from documents order by id").fetchall()

    def work(name):
        return re.split(r"\.no_watermark|\.zh-CN|\.pdf", name)[0].lower()

    used = {work(n) for d, n in docs if d[:12] in excluded}
    cases = []
    for doc, name in docs:
        if work(name) in used or "zh-CN" in name:
            continue
        used.add(work(name))
        for page, body in connect().execute(
            "select locator,body from blocks where doc_id=? and locator>1 order by locator,rowid",
            (doc,),
        ):
            match = re.search(
                r"(?i)\b(?:sampling|frequency|filtered|electrodes|channels|accuracy|subjects|participants|dataset)\b[^.\n]{1,80}?\d+",
                body,
            )
            if not match:
                continue
            words = re.findall(
                "[A-Za-z]{5,}", body[max(0, match.start() - 80) : match.end()]
            )
            if len(set(words)) < 5:
                continue
            cases.append(dict(doc=doc, page=page, query=" ".join(words[-8:])))
            break
    if not cases:
        raise ValueError("no held-out works")
    with dest.open("x", encoding="utf8") as stream:
        json.dump(cases, stream)


def lexical(q):
    fts = " OR ".join('"' + w + '"' for w in re.findall("[a-zA-Z]+", q))
    return (
        connect()
        .execute(
            "select rowid,doc_id,locator from blocks where blocks match ? order by rank limit 8",
            (fts,),
        )
        .fetchall()
    )


def bench(rows):
    print("frozen", len(rows), flush=True)
    script = Path(__file__).resolve().parents[2] / "src/ranking_worker.py"
    proc = subprocess.Popen(
        [os.environ["RAG_TORCH_PY"], "-u", str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    )
    scores = dict.fromkeys(["bm25", "dense", "hybrid", "rerank"], 0)
    try:
        for c in rows:
            q = c["query"]
            lex = lexical(q)
            scores["bm25"] += any(
                d == c["doc"] and p == c["page"] for _, d, p in lex[:5]
            )
            for mode in ["dense", "hybrid", "rerank"]:
                print(
                    json.dumps(
                        dict(
                            query=q,
                            doc=None,
                            lex=[] if mode == "dense" else [x[0] for x in lex],
                            mode=mode,
                        )
                    ),
                    file=proc.stdin,
                    flush=True,
                )
                out = json.loads(proc.stdout.readline())
                assert isinstance(out, list), out
                scores[mode] += any(
                    x["doc_id"] == c["doc"] and x["locator"] == c["page"]
                    for x in out[:5]
                )
    finally:
        proc.stdin.close()
        proc.wait()
    print("page@5", scores, flush=True)
    for n in [1, 2, 4, 8]:
        for cached in [False, True]:
            lookup = lru_cache(maxsize=256)(lexical) if cached else lexical

            def call(q):
                t = time.perf_counter()
                result = lookup(q)
                return (time.perf_counter() - t) * 1000, result

            batch = [c["query"] for c in rows] * 5
            start = time.perf_counter()
            with ThreadPoolExecutor(n) as pool:
                out = list(pool.map(call, batch))
            elapsed = time.perf_counter() - start
            if not cached:
                baseline = [r for _, r in out]
            assert baseline == [r for _, r in out]
            print(
                n,
                cached,
                len(batch),
                round(len(batch) / elapsed, 1),
                round(statistics.quantiles([t for t, _ in out], n=100)[94], 2),
                flush=True,
            )


if __name__ == "__main__":
    f = Path(sys.argv[1])
    if not f.exists() and len(sys.argv)<3:
        raise ValueError("Missing frozen file or exclusion lists")
    if not f.exists():
        freeze(f, sys.argv[2:])
    print(hashlib.sha256(f.read_bytes()).hexdigest())
    bench(json.loads(f.read_text()))
