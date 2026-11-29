"""Hand-computed fusion and integration checks, without network or dense models."""
from types import SimpleNamespace

import pytest

from backend.ir.rrf import LexicalRRF
from backend.pipeline import HealthNestPipeline
import backend.pipeline as pipeline_module


def row(cid, score=1):
    return {"chunk_id": cid, "score": score, "chunk": {"chunk_id": cid}, "matched_terms": [cid.lower()]}


def test_hand_computed_ranks_and_missing_contributions():
    results = LexicalRRF(60).fuse([row("A", .99), row("B", .4), row("C", .2)], [row("B", 900), row("C", 10), row("D", 2)], top_k=4)
    assert [r["chunk_id"] for r in results] == ["B", "C", "A", "D"]
    assert results[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert results[1]["score"] == pytest.approx(1 / 63 + 1 / 62)
    assert results[2]["score"] == pytest.approx(1 / 61)
    assert results[2]["bm25_rank"] is None
    assert results[3]["tfidf_rank"] is None
    assert results[0]["tfidf_score"] == .4 and results[0]["bm25_score"] == 900


def test_raw_score_scales_do_not_affect_fused_order():
    a = LexicalRRF().fuse([row("A", .1), row("B", .001)], [row("B", 1000), row("A", 100)])
    b = LexicalRRF().fuse([row("A", 10000), row("B", 999)], [row("B", .01), row("A", .001)])
    assert [(r["chunk_id"], r["score"]) for r in a] == [(r["chunk_id"], r["score"]) for r in b]


def test_empty_lists_deduplication_and_cutoff():
    assert LexicalRRF().fuse([], []) == []
    result = LexicalRRF().fuse([row("A"), row("A")], [], top_k=1)
    assert result[0]["score"] == pytest.approx(1 / 61)
    assert LexicalRRF().fuse([row("A")], [], top_k=0) == []


def test_lexical_pipeline_does_not_search_dense(monkeypatch):
    calls = []
    def tfidf_search(query, **kwargs):
        calls.append(("tfidf", kwargs["top_k"]))
        return [row("A"), row("B")]
    def bm25_search(query, **kwargs):
        calls.append(("bm25", kwargs["top_k"]))
        return [row("B"), row("A")]
    monkeypatch.setattr(pipeline_module, "TfIdfRetriever", lambda index: SimpleNamespace(search=tfidf_search))
    monkeypatch.setattr(pipeline_module, "BM25Retriever", lambda index: SimpleNamespace(search=bm25_search))
    pipeline = HealthNestPipeline.__new__(HealthNestPipeline)
    pipeline.index = None
    pipeline.dense_retriever = None  # touching the dense retriever would fail
    tfidf, dense, fused, bm25 = pipeline._search("test", "rrf", 5, 10, False)
    assert dense == [] and len(fused) == 2 and bm25[0]["chunk_id"] == "B"
    assert calls == [("tfidf", 20), ("bm25", 20)]


def test_api_rrf_inspector_has_real_branch_ranks():
    from backend.app import app
    with app.test_client() as client:
        response = client.post("/api/ask", json={"question": "What are the symptoms of diabetes?", "retriever": "rrf", "model": "mock-demo", "link_mode": "off", "summary": False})
        assert response.status_code == 200
        body = response.json
        assert body["retriever"] == "rrf" and body["sources"]
        assert body["inspector"]["fusion"]["branches"] == ["tfidf", "bm25"]
        assert body["inspector"]["bm25_top5"]
        assert body["inspector"]["dense_top5"] == []
        source = body["sources"][0]
        assert source["rrf_score"] == pytest.approx(sum(1 / (60 + source[k]) for k in ("tfidf_rank", "bm25_rank") if source[k] is not None))


def test_retrieval_only_rrf_and_clusters():
    from backend.app import app
    with app.test_client() as client:
        response = client.get("/api/search?q=diabetes&retriever=rrf&top_k=3")
        assert response.status_code == 200 and response.json["count"] <= 3
        response = client.get("/api/cluster?q=diabetes&retriever=rrf&k=2")
        assert response.status_code == 200 and response.json["retriever"] == "rrf"
