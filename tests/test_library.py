from cloud_library import answer, stats, retrieve


def test_open():
    assert stats()["pmc"] > 0
    hits = retrieve("运动想象", source="pmc")
    assert hits and all(
        h["license"] and h["location_type"] == "paragraph" for h in hits
    )
    doc = hits[0]["doc_id"]
    assert {h["doc_id"] for h in retrieve("motor imagery", doc_id=doc)} == {doc}
    assert answer("NoSuchEEG999ZZZ")["decision"] == "abstain"


def test_pdf():
    if "pdf" in stats():
        hits = retrieve("EEGdenoiseNet", source="pdf")
        assert hits and all(h["location_type"] == "page" for h in hits)
    else:
        assert not retrieve("EEGdenoiseNet", source="pdf")
