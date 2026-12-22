import json
from frontend.assistant import answer, sop_sources
def get(path):
    if path.startswith("/cases/"): return {"event_ids": ["e1", "e2"]}
    i = path.split("/")[-1]
    return {"event_id": i, "review_state": "confirmed" if i == "e1" else "pending", "metadata": "SECRET"}
def test_only_confirmed_allowlisted_fields():
    r = answer(get, "c", "what", llm=lambda p: "ok [e1]")
    assert r["status"] == "answered" and [s["id"] for s in r["sources"]] == ["e1"] and "SECRET" not in str(r)
def test_bad_citation_or_llm_down_falls_back():
    def down(p): raise OSError
    for llm in (down, lambda p: "x [zzz]", lambda p: None):
        assert answer(get, "c", "q", llm=llm)["status"] == "partial"
def test_unapproved_sop_excluded(tmp_path):
    (tmp_path / "a.md").write_text("## door checklist", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps([{"id": "S", "revision": 1, "file": "a.md", "approved": False}]))
    assert sop_sources("door checklist", tmp_path) == []
