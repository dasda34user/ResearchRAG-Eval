import requests, re, json, pathlib, concurrent.futures as cf, time, xml.etree.ElementTree as ET

out = pathlib.Path("data/pmc")
out.mkdir(parents=True, exist_ok=True)
base = "https://www.ebi.ac.uk/europepmc/webservices/rest/"


def fetch(url, **kw):
    for i in range(3):
        try:
            r = requests.get(
                url if url.startswith("https:") else base + url, timeout=25, **kw
            )
            r.raise_for_status()
            return r.content
        except Exception as e:
            time.sleep(2 + i)
    raise RuntimeError(url)


def paper(r):
    try:
        pid = r["pmcid"]
        f = out / (pid + ".json")
        if f.exists():
            return 1
        x = ET.fromstring(
            fetch(f"https://pmc-oa-opendata.s3.amazonaws.com/{pid}.1/{pid}.1.xml")
        )
        lic = x.find(".//article-meta/permissions/license")
        link = (
            lic.get("{http://www.w3.org/1999/xlink}href", "") if lic is not None else ""
        )
        if not link and lic is not None:
            link = next(
                (
                    e.text
                    for e in lic.iter()
                    if e.tag.endswith("license_ref") and e.text
                ),
                "",
            )
        if not re.match(
            "https?://creativecommons.org/(licenses/by/|publicdomain/zero/)", link
        ):
            return 0

        def txt(e):
            return " ".join("".join(e.itertext()).split()) if e is not None else ""

        body = x.find("body")
        for parent in body.iter():
            for e in list(parent):
                if e.tag in [
                    "fig",
                    "table-wrap",
                    "supplementary-material",
                    "boxed-text",
                ]:
                    parent.remove(e)
        rows = []
        for s in body.iter("sec"):
            for p in s.findall("p"):
                if len(txt(p)) >= 100:
                    rows.append([txt(s.find("title")), txt(p)])
        if len(rows) < 10:
            return 0
        f.write_text(
            json.dumps(
                [pid, r["title"], r.get("doi", ""), link, r.get("authorString"), rows],
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
        return 1
    except Exception as e:
        print(pid, str(e)[:60], flush=True)
        return 0


def group(t):
    q = (
        "TITLE_ABS:EEG AND ("
        + t
        + ") AND OPEN_ACCESS:Y AND LICENSE:cc-by AND HAS_FT:Y AND LANG:eng"
    )
    a = json.loads(
        fetch(
            "search",
            params=dict(
                query=q, pageSize=75, format="json", resultType="core", sort=order
            ),
        )
    )["resultList"]["result"]
    print(t, len(a), flush=True)
    return a


topics = [
    'TITLE:"motor imagery"',
    "TITLE:EEG AND (TITLE:denoising OR TITLE:artifact OR TITLE:artifacts)",
    'TITLE:EEG AND (TITLE:"cross-subject" OR TITLE:"transfer learning" OR TITLE:"domain adaptation")',
    "TITLE:EEG AND (TITLE:dataset OR TITLE:benchmark)",
]
with cf.ThreadPoolExecutor(4) as pool:
    items = {}
    for order in ["CITED desc", "FIRST_PDATE_D desc"]:
        items.update(
            {
                r["pmcid"]: r
                for a in pool.map(group, topics)
                for r in a
                if r.get("pmcid") and not r.get("isRetracted") == "Y"
            }
        )
    print(len(items), sum(pool.map(paper, items.values())))
