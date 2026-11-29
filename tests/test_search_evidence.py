"""Main-search companion: no question-as-claim, invented citations or private-document leaks."""
import pytest

import backend.app as app_module
from backend.web import search_evidence as companion
from backend.web import verify as evidence

QUOTE = "The controlled study found that the specific intervention reduced the measured outcome by twenty percent."
ANSWER = "The specific intervention reduced the measured outcome by twenty percent."


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected external call")
    monkeypatch.setattr(evidence, "web_results", fail)
    monkeypatch.setattr(evidence, "read_page", fail)
    monkeypatch.setattr(evidence, "generate_llm_response", fail)


def setup_pages(monkeypatch, quote=QUOTE):
    sources = [{"rank": i, "url": f"https://study{i}.org/", "title": "Study", "engine": "test"} for i in (1, 2)]
    monkeypatch.setattr(evidence, "web_results", lambda q: sources)
    monkeypatch.setattr(evidence, "read_page", lambda url: {"url": url, "title": "Study", "text": QUOTE})
    calls = []
    def model(instruction, data):
        calls.append(data)
        if "question" in data:
            return {"statements": [{"text": ANSWER, "citations": [{"rank": 1, "quote": quote}]}]}, "test-model"
        return {"evidence": [{"rank": i, "stance": "supports", "quote": QUOTE, "reason": "Direct comparison."} for i in (1, 2)]}, "test-model"
    monkeypatch.setattr(evidence, "_json_model", model)
    return calls


def test_answers_question_and_checks_statements_in_one_model_call(monkeypatch):
    calls = setup_pages(monkeypatch)
    def model(instruction, data):
        calls.append(data)
        return {"statements": [{"text": ANSWER, "supporting_ids": ["p1-1", "p2-1"]}]}, "test-model"
    monkeypatch.setattr(evidence, "_json_model", model)
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["status"] == "complete"
    assert report["web_answer"][0]["text"] == ANSWER
    assert report["checks"][0]["claim"] == ANSWER
    assert report["checks"][0]["verdict"] == report["web_answer"][0]["verdict"] == "supported"
    assert len(calls) == 1 and calls[0]["question"] == "What effect did the intervention have?"
    assert all("excerpt" not in s for s in report["sources"])
    assert all("excerpt" not in s for s in report["checks"][0]["sources"])


def test_one_domain_alone_never_gives_a_verdict(monkeypatch):
    setup_pages(monkeypatch)
    monkeypatch.setattr(evidence, "_json_model", lambda *a: ({"statements": [{"text": ANSWER, "supporting_ids": ["p1-1"]}]}, "m"))
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["status"] == "complete" and report["checks"][0]["verdict"] == "inconclusive"
    stances = {s["rank"]: s["stance"] for s in report["checks"][0]["sources"]}
    assert stances == {1: "supports", 2: "insufficient"}


def test_contradicting_ids_give_mixed_verdict(monkeypatch):
    setup_pages(monkeypatch)
    monkeypatch.setattr(evidence, "_json_model", lambda *a: ({"statements": [{"text": ANSWER, "supporting_ids": ["p1-1"], "contradicting_ids": ["p2-1"]}]}, "m"))
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["checks"][0]["verdict"] == "mixed"


def test_fabricated_citation_cannot_be_displayed_or_counted(monkeypatch):
    calls = setup_pages(monkeypatch, "This exact quote is made up and cannot be found in any of the supplied source passages.")
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["status"] == "unavailable"
    assert report["web_answer"] == report["checks"] == []
    assert len(calls) == 1  # no invented statement is sent on for assessment


def test_search_failure_does_not_turn_question_into_a_failed_claim(monkeypatch):
    def offline(*args):
        raise evidence.VerificationError("Search is unavailable")
    monkeypatch.setattr(evidence, "web_results", offline)
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["checks"] == [] and report["search_unavailable"] is True


def test_model_unavailable_returns_sources_without_an_invented_answer(monkeypatch):
    setup_pages(monkeypatch)
    monkeypatch.setattr(evidence, "_json_model", lambda *a: (None, None))
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["status"] == "unavailable" and len(report["sources"]) == 2
    assert report["web_answer"] == []
    assert report["failure_reason"] == "model_unavailable_or_invalid_json"
    assert report["sources"][0]["passages"] == [QUOTE]


def test_passage_ids_resolve_to_real_server_owned_quotes(monkeypatch):
    setup_pages(monkeypatch)
    def model(instruction, data):
        if "question" in data:
            assert data["pages"][0]["passages"][0]["id"] == "p1-1"
            return {"statements": [{"text": ANSWER, "evidence_ids": ["p1-1"]}]}, "test-model"
        return {"evidence": [{"rank": i, "stance": "supports", "quote": QUOTE} for i in (1, 2)]}, "test-model"
    monkeypatch.setattr(evidence, "_json_model", model)
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["status"] == "complete"
    assert report["web_answer"][0]["citations"] == [{"rank": 1, "quote": QUOTE}]


def test_invented_passage_ids_are_rejected(monkeypatch):
    setup_pages(monkeypatch)
    monkeypatch.setattr(evidence, "_json_model", lambda *a: ({"statements": [{"text": ANSWER, "evidence_ids": ["invented-id"]}]}, "test-model"))
    report = companion.search_evidence("What effect did the intervention have?")
    assert report["web_answer"] == [] and report["failure_reason"] == "no_valid_answer_evidence"


def test_json_wrappers_and_think_blocks_do_not_discard_valid_payloads(monkeypatch):
    monkeypatch.setattr(evidence, "generate_llm_response", lambda *a: ('<think>Internal reasoning</think>\nHere is the result:\n{"statements": []}', "groq"))
    parsed, model = evidence._json_model("Answer", {"question": "test"})
    assert parsed == {"statements": []} and model


def test_multiple_answer_statements_use_one_model_call(monkeypatch):
    setup_pages(monkeypatch)
    calls = []
    texts = [ANSWER, "The study measured a reduction in the outcome following the intervention."]
    def model(instruction, data):
        calls.append(data)
        return {"statements": [{"text": text, "supporting_ids": ["p1-1", "p2-1"]} for text in texts]}, "test-model"
    monkeypatch.setattr(evidence, "_json_model", model)
    report = companion.search_evidence("What effect did the intervention have?")
    assert len(calls) == 1
    assert len(report["checks"]) == 2
    assert all(check["verdict"] == "supported" for check in report["checks"])


def test_rate_limit_failure_is_reported_specifically(monkeypatch):
    setup_pages(monkeypatch)
    monkeypatch.setattr(evidence, "_json_model", lambda *a: (None, None))
    monkeypatch.setattr(evidence, "json_model_diagnostic", lambda: {"stage": "provider", "failures": [{"provider": "groq", "reason": "rate_limited", "http_status": 429}]})
    report = companion.search_evidence("What effect did the intervention have?")
    assert "rate-limiting" in report["message"]
    assert report["generation_diagnostic"]["failures"][0]["http_status"] == 429


def test_shared_assessor_keeps_input_excerpts_for_other_statements(monkeypatch):
    setup_pages(monkeypatch)
    pages = [{"rank": i, "url": f"https://study{i}.org/", "title": "Study", "excerpt": QUOTE, "readable": True,
              "stance": "unassessed", "quote": "", "reason": ""} for i in (1, 2)]
    first = evidence.assess_claim(ANSWER, pages)
    second = evidence.assess_claim(ANSWER, pages)
    assert first["verdict"] == second["verdict"] == "supported"
    assert all(p["excerpt"] == QUOTE for p in pages)


def fake_main_answer(monkeypatch, status="answered", memory=False):
    monkeypatch.setattr(app_module.pipeline, "ask", lambda **kwargs: {"status": status, "question": kwargs["question"], "memory_used": memory})


@pytest.mark.parametrize("status,memory", [("answered", True), ("emergency", False), ("self_harm", False), ("out_of_scope", False)])
def test_no_web_token_for_private_or_safety_responses(monkeypatch, status, memory):
    fake_main_answer(monkeypatch, status, memory)
    client = app_module.app.test_client()
    result = client.post("/api/ask", json={"question": "A test question"})
    assert result.status_code == 200
    assert "web_evidence_token" not in result.json


def test_main_search_token_saves_checks_and_updates_totals(monkeypatch):
    fake_main_answer(monkeypatch)
    calls = []
    def web_answer(question):
        calls.append(question)
        return {"input": question, "kind": "search", "status": "complete", "checks": [{"claim": ANSWER, "verdict": "supported", "sources": []}], "web_answer": [{"text": ANSWER}], "sources": []}
    monkeypatch.setattr(app_module, "search_evidence", web_answer)
    client = app_module.app.test_client()
    token = client.post("/api/ask", json={"question": "A public health question"}).json["web_evidence_token"]
    result = client.post("/api/search-evidence", json={"token": token})
    assert result.status_code == 201 and result.json["stats"]["supported"] == 1
    assert calls == ["A public health question"]
    assert client.get("/api/verifications").json["reports"][0]["kind"] == "search"


def test_web_token_cannot_be_reused_by_another_browser(monkeypatch):
    fake_main_answer(monkeypatch)
    first, other = app_module.app.test_client(), app_module.app.test_client()
    token = first.post("/api/ask", json={"question": "A public health question"}).json["web_evidence_token"]
    assert other.post("/api/search-evidence", json={"token": token}).status_code == 403


def test_invalid_or_missing_tokens_cannot_trigger_external_requests():
    client = app_module.app.test_client()
    assert client.post("/api/search-evidence", json={"question": "arbitrary text"}).status_code == 400
    assert client.post("/api/search-evidence", json={"token": "tampered"}).status_code == 403


def test_main_answer_success_is_independent_of_web_service(monkeypatch):
    fake_main_answer(monkeypatch)
    def unavailable(question):
        raise RuntimeError("Web service failed")
    monkeypatch.setattr(app_module, "search_evidence", unavailable)
    client = app_module.app.test_client()
    answer = client.post("/api/ask", json={"question": "A public health question"})
    assert answer.status_code == 200 and answer.json["status"] == "answered"
    assert client.post("/api/search-evidence", json={"token": answer.json["web_evidence_token"]}).status_code == 503
