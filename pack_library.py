import sqlite3, json, pathlib, re, zlib, os, base64, sys
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from collections import defaultdict

P = pathlib.Path


def norm(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def build(db):
    c = sqlite3.connect(P(db).resolve().as_uri() + "?mode=ro", uri=True)
    docs = {
        i: [i, n, "", "", "", []] for i, n in c.execute("select id,name from documents")
    }
    for i, p, b in c.execute("select doc_id,locator,body from blocks order by rowid"):
        docs[i][-1].append([p, " ".join(b.split())])
    assert all(d[-1] for d in docs.values())
    key = P("data/production.key")
    if not key.exists():
        key.write_bytes(base64.urlsafe_b64encode(os.urandom(32)))
    nonce = os.urandom(12)

    def packed(rows):
        return zlib.compress(json.dumps(rows, ensure_ascii=False).encode(), 9)

    P("archive.enc").write_bytes(
        nonce
        + AESGCM(base64.urlsafe_b64decode(key.read_bytes())).encrypt(
            nonce, packed(list(docs.values())), b"rr-v1"
        )
    )
    names = [norm(d[1]) for d in docs.values()]
    seen = set()
    oa = []
    for f in sorted(P("data/pmc").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf8"))
        title = norm(d[1])
        doi = d[2].lower()
        if re.search(
            r"(?i)^(retraction|correction|erratum|corrigendum|withdrawn)", d[1]
        ):
            continue
        if title in seen or (doi and doi in seen) or any(title in n for n in names):
            continue
        if not re.search(
            r"\b(EEG|electroencephalogra\w*)\b",
            d[1] + " " + " ".join(t for _, t in d[-1]),
            re.I,
        ):
            continue
        assert re.match(
            r"https?://creativecommons.org/(licenses/by/|publicdomain/zero/)", d[3]
        )
        seen.update([title, doi])
        oa.append(d)
    P("open.zlib").write_bytes(packed(oa))
    P("papers.json").write_text(
        json.dumps(
            [
                dict(
                    pmcid=i,
                    title=n,
                    doi=d,
                    license=l,
                    authors=a,
                    url=f"https://pmc.ncbi.nlm.nih.gov/articles/{i}/",
                    paragraphs=len(r),
                )
                for i, n, d, l, a, r in oa
            ],
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf8",
    )
    print(len(docs), len(oa), sum(len(d[-1]) for d in oa))


if __name__ == "__main__":
    build(sys.argv[1])
