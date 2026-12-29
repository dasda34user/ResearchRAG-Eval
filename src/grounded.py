"""Extract only directly bound values from already verified PDF quotations."""

import re
import unicodedata
from collections import defaultdict


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("\xad", "").split())


def extract(target):
    q = normal(target.get("scoped_question", ""))
    if not q or target.get("verification", {}).get("decision") != "review":
        return None
    # Keep comparisons, conditional claims and open reasoning in the review path.
    if re.search(
        r"是否|是不是|为什么|为何|假如|如果|并非|不含|没有|不超过|至少|至多|相比|哪一个更|哪种更|对比|前者|后者|原因|以及|是否为|正确吗",
        q,
    ):
        return None
    docs = {f["doc"] for f in target["fields"] if f.get("verified")}
    if len(docs) != 1:
        return None
    slots = {}
    if re.search("受试者|被试|参与者|人数", q) and re.search("多少|几名|几位|人数", q):
        slots["人数"] = (
            r"\b(?:dataset|study|sample|cohort|data|recordings)\b[^.;]{0,65}?\b(\d[\d,]*)\s+(?:healthy |human )?(?:participants|subjects|volunteers|individuals)\b",
            lambda m: m[1] + " 人",
        )
    if re.search("采样率|采样频率", q) and not re.search(
        "重采样|降采样|下采样|上采样", q
    ):
        slots["采样率"] = (
            r"\b(?:recorded|acquired|digitized|sampled)\b[^.;]{0,70}?\b(\d[\d,]*(?:\.\d+)?)\s+samples?\s+per\s+second\b",
            lambda m: m[1] + " Hz",
        )
    if "低通" in q:
        slots["低通滤波"] = (
            r"\b(\d[\d,]*(?:\.\d+)?)\s*(k?hz)\s+low[- ]pass\s+filter\b",
            lambda m: m[1] + " " + m[2],
        )
    if "排除" in q and re.search("多少|几项", q) and "研究" in q:
        slots["排除研究数"] = (
            r"\b(\d[\d,]*) studies were excluded (?:due to|because|for) ([^.;]{8,160})",
            lambda m: m[1] + " 项",
        )
    if "中位" in q and "准确率" in q:
        slots["中位准确率"] = (
            r"\bmedian accuracies of ([\d.]+%) for ([A-Z]{2,10}) (?:versus|vs\.?|and) ([\d.]+%) for ([A-Z]{2,10})\b",
            lambda m: f"{m[2]} {m[1]}，{m[4]} {m[3]}",
        )
    if (
        re.search("肌电|肌肉", q)
        and re.search("频带|频率范围|频段", q)
        and "上限" not in q
    ):
        slots["肌电频带"] = (
            r"\b(?:muscle|muscular|electromyogram|EMG)\b[^.;]{0,100}?\b(?:frequency band|frequency range|spectrum)\s*[(]?\s*(\d+(?:\.\d+)?)\s*(?:–|-|to)\s*(\d+(?:\.\d+)?)\s*Hz\b",
            lambda m: f"{m[1]}–{m[2]} Hz",
        )
    if "表" in q and re.search("哪|第几", q):
        topics = re.findall(
            r'[“"]([A-Za-z][A-Za-z -]+)[”"]|[（(]([A-Za-z]+(?: [A-Za-z]+)+)[）)]', q
        )
        labels = [x or y for x, y in topics]
        if "统计特征" in q:
            labels.append("statistical features")
        if "数据集" in q and "开源" in q:
            labels.append("open-source")
        labels.extend(re.findall(r"([A-Z]{2,10})\s*算法", q))
        for term in dict.fromkeys(labels):
            label = re.escape(term).replace(r"\-", r"[- ]")
            slots["表号 · " + term] = (
                r"\btable\s+(\d+|[IVX]+)\b\.?[^.;]{0,75}?\b" + label + r"\b",
                lambda m: "表 " + m[1],
            )
    if not slots:
        return None
    if "采样率" in slots and "低通滤波" not in slots and "滤波" in q:
        return None
    if re.search(r"多少|哪|几", q) and re.search(
        r"(?:和|及|与|、).*(?:时长|次数|年龄|性别|模型|名称|方法变体|多少组|多少个)", q
    ):
        return None
    values = defaultdict(dict)
    for field in target["fields"]:
        if not field.get("verified"):
            continue
        quote = normal(field["quote"])
        for label, (rx, render) in slots.items():
            for m in re.finditer(rx, quote, re.I):
                left = re.split(
                    r"[;.!?]\s+", quote[max(0, m.start() - 80) : m.start()]
                )[-1]
                if re.search(
                    r"\b(?:not|never|without|unlike|simulated|hypothetical|previously|other studies)\b|(?:down|up|re)[- ]?sampl",
                    left + m[0],
                    re.I,
                ):
                    continue
                if label == "排除研究数" and (
                    "方法学" in q and "method" not in m[2].lower()
                ):
                    continue
                if label == "排除研究数" and (
                    "深度学习" in q and "deep learning" not in m[2].lower()
                ):
                    continue
                if label == "中位准确率":
                    required = set(re.findall(r"\b[A-Z]{2,8}\b", q))
                    if required - {m[2], m[4]}:
                        continue
                    if "四分类" in q and not re.search(
                        r"four[- ]class|4[- ]class", left, re.I
                    ):
                        continue
                if (
                    label.startswith("表号")
                    and "数据集" in q
                    and not re.search("dataset", quote[m.start() : m.end() + 60], re.I)
                ):
                    continue
                val = render(m)
                values[label].setdefault(
                    val,
                    dict(
                        label=label,
                        value=val,
                        doc=field["doc"],
                        page=field["page"],
                        uri=field["uri"],
                        evidence=quote[max(0, m.start() - 35) : m.end() + 65],
                        method="verified_literal",
                    ),
                )
    if any(len(v) > 1 for v in values.values()):
        return dict(conflict=True)
    if not values or set(values) != set(slots):
        return None
    if re.search(
        "试次|时长|电极|通道数|几秒|准确率.*人数|分别.*(?:多少|哪些).*和|高通|如何|为什么|证据|有何|哪类",
        q,
    ):
        return None
    resolved = {
        "人数": "subjects participants volunteers",
        "采样率": "sampling rate frequency Hz sampled",
    }
    if set(target.get("missing", [])) - {resolved.get(k) for k in slots}:
        return None
    facts = [next(iter(values[k].values())) for k in slots]
    return dict(facts=facts)


def complete_sentence(verifier, doc, page, quote):
    """Complete a cut-off sentence only at a unique, verified position."""
    if (
        not hasattr(verifier, "page")
        or len(quote) < 25
        or quote.rstrip().endswith((".", "!", "?"))
    ):
        return quote
    try:
        source = verifier.page(doc, page)
        if source.count(quote) != 1:
            return quote
        tail = source[source.index(quote) + len(quote) :][:260]
        stop = re.search(r"[.!?](?=\s|$)", tail)
        if stop:
            longer = quote + tail[: stop.end()]
            if verifier.verify(doc, page, longer) == "QUOTE_OK":
                return longer
    except (ValueError, RuntimeError, OSError):
        pass
    return quote
