"""Overview paragraph(s) from all retrieved pages (backend/rag/summary.py). No real network is used."""
import re

import pytest
import requests

import config
from backend.app import app
from backend.rag import summary as summary_mod

PAGES = [{"chunk_id": "a", "question": "What are the symptoms of Diabetes ?",
          "text": "Common symptoms of diabetes include extreme thirst, frequent urination and blurred vision."},
         {"chunk_id": "b", "question": "What is Diabetes ?", "text": "Diabetes is a disease in which blood glucose levels are too high."}]


def fake(reply, provider="groq"):
    return lambda messages, **kw: (reply, provider)


def test_paragraphs_citations_and_checking(monkeypatch):
    monkeypatch.setattr(summary_mod, "generate_llm_response", fake(
        "Diabetes is a disease in which blood glucose levels are too high [2]. "
        "Common symptoms include extreme thirst, frequent urination and blurred vision [1].\n\n"
        "Diabetes is caused by eating chocolate on Tuesdays [1]. It is also discussed on a page that does not exist [9]."))
    out = summary_mod.summarise("symptoms of diabetes", PAGES, model="openai/gpt-oss-120b")
    assert out["provider"] == "groq" and out["model_used"] == "openai/gpt-oss-120b" and out["pages"] == 2
    assert len(out["paragraphs"]) == 2
    first, second = out["paragraphs"]
    assert [s["citations"] for s in first] == [[2], [1]] and all(s["supported"] for s in first)
    assert not second[0]["supported"]                       # not what page [1] says
    assert second[1]["citations"] == [] and not second[1]["supported"]  # [9] is out of range and dropped
    assert (out["supported"], out["total"]) == (2, 4)
    assert "[" not in first[0]["text"]


@pytest.mark.parametrize("reply,provider", [("anything [1].", "mock"), ("I don't know based on the provided pages.", "groq"), ("", "groq")])
def test_no_summary_without_a_model_or_an_answer(monkeypatch, reply, provider):
    monkeypatch.setattr(summary_mod, "generate_llm_response", fake(reply, provider))
    assert summary_mod.summarise("q", PAGES) is None


def test_prompt_contains_every_page(monkeypatch):
    seen = {}
    def gen(messages, **kw):
        seen["m"] = messages
        return "Diabetes is a disease in which blood glucose levels are too high [2].", "groq"
    monkeypatch.setattr(summary_mod, "generate_llm_response", gen)
    summary_mod.summarise("q", PAGES)
    user = seen["m"][1]["content"]
    assert user.count("Reference Page") == 2 and "blurred vision" in user and "too high" in user


# --- through /api/ask ------------------------------------------------------------------------------------
@pytest.fixture
def groq(monkeypatch):
    """Groq answers the verified-answer prompt and the overview prompt, each quoting a retrieved page."""
    calls = []

    class Res:
        status_code, text = 200, ""
        def __init__(self, c): self.c = c
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": self.c}}]}

    def post(url, json=None, **kw):
        assert "api.groq.com" in url, url
        calls.append(json)
        ctx = json["messages"][1]["content"]
        pages = dict(re.findall(r"\[(\d+)\] Reference Page.*?Content: (.+?)\n", ctx, re.S))
        first = lambda n: pages[n].split(". ")[0].rstrip(".")
        if "short overview" in json["messages"][0]["content"]:
            return Res(f"{first('1')} [1]. {first('2')} [2].\n\n{first('3')} [3].")
        return Res(f"{first('1')} [1].")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk-test-not-real")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    return calls


def ask(**kw):
    return app.test_client().post("/api/ask", json={"question": "what are the symptoms of diabetes", "save_history": False,
                                                     "use_memory": False, **kw}).get_json()


def test_search_shows_overview_from_all_retrieved_pages(groq):
    body = ask(model="openai/gpt-oss-120b")
    assert body["status"] == "answered" and body["generator"] == "groq" and body["sentences"]
    s = body["summary"]
    assert s and s["provider"] == "groq" and s["pages"] == len(body["sources"])
    assert len(s["paragraphs"]) == 2 and s["total"] == 3 and 0 < s["supported"] <= 3
    assert all(1 <= c <= len(body["sources"]) for p in s["paragraphs"] for x in p for c in x["citations"])
    overview_prompt = next(c for c in groq if "short overview" in c["messages"][0]["content"])
    assert overview_prompt["messages"][1]["content"].count("Reference Page") == len(body["sources"])


def test_overview_can_be_switched_off(groq):
    body = ask(model="openai/gpt-oss-120b", summary=False)
    assert body["summary"] is None and len(groq) == 1


def test_no_overview_from_the_offline_generator(groq):
    body = ask(model="mock-demo")
    assert body["summary"] is None and groq == []
