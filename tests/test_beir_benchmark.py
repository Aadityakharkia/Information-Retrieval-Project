"""Dataset/adapter contracts plus an upstream metric cross-check when BEIR is installed."""
import importlib.util
import json
import math
from types import SimpleNamespace

import pytest

from eval import beir_benchmark as benchmark


@pytest.fixture
def data():
    chunks = [{"chunk_id": "a", "question": "Title one", "text": "First passage"},
              {"chunk_id": "b", "question": "Title one", "text": "Second passage"},
              {"chunk_id": "c", "question": "Title two", "text": "Other condition"}]
    needs = [{"id": "need", "en": "an English question", "hinglish": "Hinglish question", "hindi": "हिंदी सवाल",
              "intent": "symptoms", "relevant_titles": {"Title one": 2, "Title two": 1}}]
    return chunks, needs


def test_dataset_preserves_graded_labels_for_every_language(data, tmp_path):
    corpus, queries, qrels, metadata = benchmark.build_dataset(*data)
    assert len(queries) == 3
    assert all(grades == {"a": 2, "b": 2, "c": 1} for grades in qrels.values())
    assert set(queries).isdisjoint(corpus)
    manifest = benchmark.export_dataset(tmp_path, corpus, queries, qrels, metadata)
    assert manifest["queries_by_language"] == {"en": 1, "hinglish": 1, "hindi": 1}
    assert (tmp_path / "qrels" / "test.tsv").read_text().startswith("query-id\tcorpus-id\tscore\n")
    assert json.loads((tmp_path / "queries.jsonl").read_text().splitlines()[2])["text"] == "हिंदी सवाल"


def test_missing_titles_and_duplicate_ids_fail(data):
    chunks, needs = data
    with pytest.raises(benchmark.BenchmarkError, match="Judged title not found"):
        benchmark.build_dataset(chunks[:2], needs)
    with pytest.raises(benchmark.BenchmarkError, match="unique"):
        benchmark.build_dataset(chunks + chunks[:1], needs)
    with pytest.raises(benchmark.BenchmarkError, match="Duplicate query ID"):
        benchmark.build_dataset(chunks, needs + needs)


def test_no_relevant_passages_cannot_be_evaluated(data):
    chunks, needs = data
    needs[0]["relevant_titles"] = {}
    with pytest.raises(benchmark.BenchmarkError, match="no relevant"):
        benchmark.build_dataset(chunks, needs)


@pytest.mark.parametrize("retriever", benchmark.RETRIEVERS)
def test_adapter_preserves_application_rank_order_even_with_tied_scores(data, retriever):
    corpus, queries, *_ = benchmark.build_dataset(*data)
    calls = []
    def search(query, **kwargs):
        calls.append(kwargs)
        return [{"chunk_id": "b", "score": .5}, {"chunk_id": "a", "score": .5}]
    adapter = benchmark.HealthNestSearch(SimpleNamespace(search=search), retriever)
    runs = adapter.search(corpus, queries, 3)
    assert all(list(hits) == ["b", "a"] and hits["b"] > hits["a"] for hits in runs.values())
    assert all(call == {"retriever_type": retriever, "top_k": 3} for call in calls)


def test_adapter_rejects_unknown_documents_and_unsupported_cutoff(data):
    corpus, queries, *_ = benchmark.build_dataset(*data)
    adapter = benchmark.HealthNestSearch(SimpleNamespace(search=lambda *a, **k: [{"chunk_id": "missing"}]), "bm25")
    with pytest.raises(benchmark.BenchmarkError, match="outside"):
        adapter.search(corpus, queries, 5)
    with pytest.raises(benchmark.BenchmarkError, match="up to 10"):
        adapter.search(corpus, queries, 100)


class FakeEvaluator:
    """Contract double, deliberately not used as a production metric implementation."""
    @staticmethod
    def evaluate(qrels, runs, cutoffs, ignore_identical_ids):
        assert not ignore_identical_ids
        assert set(qrels) == set(runs)
        return tuple({f"{name}@{k}": 1.0 for k in cutoffs} for name in ("NDCG", "MAP", "Recall", "P"))

    @staticmethod
    def evaluate_custom(qrels, runs, cutoffs, metric):
        assert metric == "mrr"
        return {f"MRR@{k}": 1.0 for k in cutoffs}


def test_empty_results_remain_in_denominator():
    qrels = {"q1": {"a": 2}, "q2": {"b": 1}}
    runs = {"q1": {"a": 1.0}, "q2": {}}
    scores = benchmark.beir_metrics(FakeEvaluator, qrels, runs, [1, 5])
    assert set(scores.values()) == {.5}
    assert set(benchmark.beir_metrics(FakeEvaluator, qrels, {"q1": {}, "q2": {}}, [1]).values()) == {0.0}


def test_missing_queries_and_nonfinite_scores_are_rejected():
    with pytest.raises(benchmark.BenchmarkError, match="every judged query"):
        benchmark.validate_runs({"q1": {"a": 1}}, {})
    with pytest.raises(benchmark.BenchmarkError, match="Invalid scores"):
        benchmark.validate_runs({"q1": {"a": 1}}, {"q1": {"a": float("nan")}})


def test_saved_runs_are_checked_against_input_fingerprint(data, tmp_path, monkeypatch):
    corpus, queries, qrels, metadata = benchmark.build_dataset(*data)
    benchmark.export_dataset(tmp_path / "dataset", corpus, queries, qrels, metadata)
    path = tmp_path / "dataset" / "queries.jsonl"
    path.write_text(path.read_text() + "\n")
    monkeypatch.setattr(benchmark, "load_beir", lambda: FakeEvaluator)
    with pytest.raises(benchmark.BenchmarkError, match="fingerprint"):
        benchmark.evaluate_saved(tmp_path, [1], ["rrf"], tmp_path / "api_summary.json")


def test_dependency_failure_does_not_publish_metrics(tmp_path, monkeypatch):
    def missing():
        raise benchmark.BenchmarkError("Dependency missing")
    monkeypatch.setattr(benchmark, "load_beir", missing)
    summary = tmp_path / "summary.json"
    assert benchmark.main(["--output", str(tmp_path), "--summary", str(summary)]) == 1
    assert not summary.exists()


def test_summary_and_language_reports_use_beir_contract(data, tmp_path, monkeypatch):
    corpus, queries, qrels, metadata = benchmark.build_dataset(*data)
    manifest = benchmark.export_dataset(tmp_path / "dataset", corpus, queries, qrels, metadata)
    benchmark._write_json(tmp_path / "runs" / "rrf.json", {"depth": 10, "dataset_sha256": manifest["sha256"],
                          "results": {qid: {"a": 10.0} for qid in queries}, "latency": {"mean_ms": 1.0}})
    monkeypatch.setattr(benchmark, "load_beir", lambda: FakeEvaluator)
    result = benchmark.evaluate_saved(tmp_path, [1, 10], ["rrf"], tmp_path / "api_summary.json")
    assert result["status"] == "complete"
    assert result["retrieval_eval"]["rrf"]["en"]["NDCG@10"] == 1.0
    assert (tmp_path / "report.md").exists() and (tmp_path / "metrics.csv").exists()


@pytest.mark.skipif(importlib.util.find_spec("beir") is None or importlib.util.find_spec("pytrec_eval") is None, reason="Official BEIR metric dependencies are not installed")
def test_official_beir_metrics_match_hand_computed_graded_ranking():
    evaluator = benchmark.load_beir()
    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"c": 1}}
    runs = {"q1": {"b": 2.0, "a": 1.0}, "q2": {}}
    actual = benchmark.beir_metrics(evaluator, qrels, runs, [1, 3])
    expected_ndcg = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)) / 2
    assert actual["NDCG@3"] == pytest.approx(expected_ndcg, abs=1e-5)
    assert actual["MRR@3"] == .5
    assert actual["P@3"] == pytest.approx(1 / 3, abs=1e-5)


def test_beir_api_reports_pending_without_metrics_file(tmp_path, monkeypatch):
    import backend.app as app_module
    import config
    monkeypatch.setattr(config, "EVAL_RESULTS_DIR", tmp_path)
    with app_module.app.test_client() as client:
        response = client.get("/api/eval/beir")
        assert response.status_code == 200 and response.json["status"] == "pending"
