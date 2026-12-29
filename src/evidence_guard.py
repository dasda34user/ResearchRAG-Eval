"""Local, conservative evidence checks. Lexical coverage never proves entailment."""

import re, unicodedata
from decimal import Decimal


def clean(value):
    return re.sub("[‐‑‒–—−]", "-", unicodedata.normalize("NFKC", value)).casefold()


def contains(text, term):
    pieces = re.split(r"[\s_-]+", clean(term).strip())
    pattern = (
        r"(?<![a-z0-9])" + r"[\s_-]*".join(map(re.escape, pieces)) + r"(?![a-z0-9])"
    )
    return bool(re.search(pattern, clean(text)))


def identifiers(text):
    text = re.sub("[‐‑‒–—−]", "-", unicodedata.normalize("NFKC", text))
    text = re.sub(r"(?i)\b(?:fig(?:ure)?|table)\.?\s*\d+[a-z]\b", "", text)
    words = re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", text)
    ids = set()
    for w in words:
        if re.fullmatch(r"\d+(?:Hz|kHz|ms|s|dB|uV|mV)", w, re.I):
            continue
        if (
            any(c.isdigit() for c in w)
            and any(c.isalpha() for c in w)
            or re.search(r"[a-z][A-Z]|[A-Z]{2}[a-z]", w)
            or (len(w) >= 3 and w.isupper() and w.isalpha())
            or ("-" in w and any(c.isupper() for c in w))
        ):
            ids.add(w)
    if re.search("[一-鿿]", text):
        ids.update(re.findall(r'[(「“"]\s*([a-zA-Z][a-zA-Z0-9_-]{2,})\s*[)」”"]', text))
        ids.update(
            re.findall(
                r"(?<![a-zA-Z])([A-Z][a-z]{2,}(?: +[A-Z][a-z]{2,})+)(?![a-zA-Z])", text
            )
        )
    return sorted(ids)


HZ = r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k?hz|千赫兹|赫兹)(?![a-z])"


def hz(m):
    return Decimal(m[1].replace(",", "")) * (
        1000 if m[2].lower() in ("khz", "千赫兹") else 1
    )


def rates(text):
    values = set()
    for sent in re.split(r"[。;；\n]|(?<=[.!?])\s+", clean(text)):
        if re.search(
            r"\b(?:not|never|no|without|simulated)\b|并非|不是|未采|没有", sent
        ):
            continue
        for m in re.finditer(HZ, sent):
            prefix = sent[max(0, m.start() - 90) : m.start()]
            if re.search(
                r"(?:re[- ]?sampl|down[- ]?sampl|up[- ]?sampl|filter|cutoff|bandpass|high.pass|low.pass|降采样|重采样|滤波|通带)[^,;，]{0,45}$",
                prefix,
            ):
                continue
            if re.search(
                r"(?:\b(?:recorded|acquired|sampled|digitized)\b|\bsampling (?:rate|frequency)|采样率|采样频率|采集频率)[^0-9,;，]{0,45}$",
                prefix,
            ):
                values.add(hz(m))
    return sorted(values)


def expected(text):
    if re.search(
        r"re[- ]?sampl|down[- ]?sampl|up[- ]?sampl|降采样|重采样|滤波|高通|低通|带通",
        text,
        re.I,
    ):
        return None
    if not re.search(
        r"采样率|采样频率|sampling (?:rate|frequency)|\bsampled at", text, re.I
    ):
        return None
    matches = list(re.finditer(HZ, text, re.I))
    return hz(matches[0]) if len(matches) == 1 else None


def comparison(text):
    return bool(
        re.search(
            r"对比|比较|分别|两篇|前者|后者|各自|差别|异同|不同|对照|相比|\b(?:compare|versus|vs)\b",
            text,
            re.I,
        )
    )


def assess(question, hits, required=(), scope_name=""):
    terms = sorted(set(identifiers(question)) | set(required))
    evidence = {}
    for h in hits:
        body = h.get("text", "")
        title = " ".join(
            filter(None, [h.get("document"), h.get("work_title"), scope_name])
        )
        for t in terms:
            if contains(body, t) or (t not in required and contains(title, t)):
                evidence.setdefault(t, []).append(
                    dict(
                        doc_id=h.get("doc_id"),
                        locator=h.get("locator"),
                        chunk_id=h.get("chunk_id"),
                    )
                )
    missing = [t for t in terms if t not in evidence]
    docs = [{e["doc_id"] for e in evidence[t]} for t in terms if t in evidence]
    together = set.intersection(*docs) if docs else set()
    v = expected(question)
    observations = []
    if v is not None:
        for h in hits:
            if terms and h.get("doc_id") not in together:
                continue
            for value in rates(h.get("text", "")):
                observations.append(
                    dict(
                        hz=str(value),
                        doc_id=h.get("doc_id"),
                        locator=h.get("locator"),
                        chunk_id=h.get("chunk_id"),
                    )
                )
    levels = {Decimal(o["hz"]) for o in observations}
    if not hits:
        reason = "no_evidence"
    elif missing:
        reason = "missing_terms"
    elif terms and not together and not required and comparison(question):
        reason = "verify_separately"
    elif terms and not together:
        reason = "split_documents"
    elif v is not None and not levels:
        reason = "rate_unverified"
    elif v is not None and len(levels) > 1:
        reason = "ambiguous_rates"
    elif v is not None and v not in levels:
        reason = "rate_conflict"
    else:
        reason = "candidate_only"
    return dict(
        decision=(
            "abstain"
            if reason not in ("candidate_only", "verify_separately")
            else "review"
        ),
        reason=reason,
        missing=missing,
        term_sources=evidence,
        expected_hz=str(v) if v is not None else None,
        observations=observations,
    )


def guard_target(target, question, claim="", name=""):
    fields = target["fields"]
    hits = [
        dict(text=f["quote"], doc_id=f["doc"], locator=f["page"])
        for f in fields
        if f["verified"]
    ]
    report = assess(question + " " + claim, hits, scope_name=name)
    if report["decision"] == "review" and not any(
        f.get("field") != "context" for f in fields
    ):
        report.update(decision="abstain", reason="context_only")
    target["verification"] = report
    target["coverage_status"] = target["status"]
    if report["decision"] == "abstain":
        target["status"] = "evidence_insufficient"
    return target


def explain(report):
    reason = report["reason"]
    if reason == "context_only":
        return "只有相关背景片段，无法确认所问内容。"
    if reason == "missing_terms":
        return (
            "证据不足。已核对的引文未覆盖 "
            + "、".join(report["missing"])
            + "，请复核名称或版本，暂不作答。"
        )
    if reason == "split_documents":
        return "证据不足。所需条件散落在不同论文中，不能拼接为同一项结果。"
    if reason == "rate_conflict":
        return (
            "采样率与引文冲突，暂不确认所问数值。引文中的候选值为 "
            + "、".join(sorted({o["hz"] + " Hz" for o in report["observations"]}))
            + "。"
        )
    if reason == "ambiguous_rates":
        return "引文中有多个采样率，无法确定对应的实验条件。"
    if reason == "rate_unverified":
        return "缺少可核对的原始采样率，暂不确认所问数值。"
    return "证据不足，暂不作答。"


def finalize(answer):
    targets = answer["targets"]
    for t in targets:
        report = t["verification"]
        if report["decision"] == "abstain":
            t["answer_decision"] = "abstain"
        t.setdefault("answer_decision", "review")
        if t["answer_decision"] == "abstain":
            t["status"] = "evidence_insufficient"
    if not targets or all(t["answer_decision"] == "abstain" for t in targets):
        answer.update(
            status=(
                "evidence_partial"
                if any(t.get("coverage_status") == "evidence_partial" for t in targets)
                else "evidence_insufficient"
            ),
            decision="abstain",
        )
        if not answer.get("summary"):
            answer["summary"] = ["证据不足，暂不作答。"]
    elif any(t["answer_decision"] == "abstain" or t.get("missing") for t in targets):
        answer.update(status="evidence_partial", decision="partial")
    elif all(t["answer_decision"] == "supported" for t in targets):
        answer.update(decision="supported",status="evidence_complete")
    else:
        answer["decision"] = "review"
