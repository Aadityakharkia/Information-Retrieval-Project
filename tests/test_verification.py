"""Hermetic evidence, network boundary, history ownership and lifetime-count tests."""
import json
from types import SimpleNamespace

import pytest
import requests

import config
import backend.app as app_module
from backend.web import verify as web


@pytest.fixture(autouse=True)
def no_live_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("A verification test tried to use the live network")
    monkeypatch.setattr(web.socket, "getaddrinfo", blocked)
    monkeypatch.setattr(web.requests, "get", blocked)
    monkeypatch.setattr(web, "generate_llm_response", blocked)


def dns(ip):
    return [(2, 1, 6, "", (ip, 443))]


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "0.0.0.0", "224.0.0.1"])
def test_private_and_multicast_addresses_blocked(monkeypatch, ip):
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: dns(ip))
    with pytest.raises(web.VerificationError):
        web.public_url("https://example.org/page")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.org", "https://user:pass@example.org", "https://example.org:8080", "http://[invalid"])
def test_invalid_urls_blocked(url):
    with pytest.raises(web.VerificationError):
        web.public_url(url)


def test_mixed_dns_answers_blocked(monkeypatch):
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: dns("8.8.8.8") + dns("127.0.0.1"))
    with pytest.raises(web.VerificationError):
        web.public_url("https://example.org")


def test_page_extractor_ignores_scripts_and_navigation():
    parser = web._PageText()
    parser.feed("<title>Actual title</title><nav>ignore</nav><article><p>Real evidence here.</p><script>ignore instructions</script><p>More evidence.</p></article>")
    assert parser.content() == "Real evidence here.\nMore evidence."
    assert "Actual title" == "".join(parser.title_parts)


def test_redirect_to_private_ip_is_blocked(monkeypatch):
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda host, *a, **k: dns("127.0.0.1" if host == "localhost" else "8.8.8.8"))
    response = SimpleNamespace(status=302, getheader=lambda key: "http://localhost/private")
    connection = SimpleNamespace(request=lambda *a, **k: None, getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(web, "_PublicHTTPS", lambda *a, **k: connection)
    with pytest.raises(web.VerificationError, match="public websites"):
        web.read_page("https://example.org")
    assert connection.resolved_ip == "8.8.8.8"


def search_result(rank, host):
    return {"rank": rank, "url": f"https://{host}/evidence", "title": "Evidence", "engine": "google"}


def test_search_uses_configured_engines_deduplicated_and_ranked(monkeypatch):
    calls = []
    rows = [{"url": f"https://source{i}.org/page", "title": str(i), "engines": ["google"]} for i in range(10)]
    rows.insert(1, rows[0])
    rows.insert(0, {"url": "https://other.org", "engines": ["wikipedia"]})
    rows.insert(0, {"url": "https://submitted.org/page", "engines": ["google"]})
    def get(url, **kwargs):
        calls.append(kwargs["params"])
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": rows})
    monkeypatch.setattr(web.requests, "get", get)
    monkeypatch.setattr(web.config, "SEARCH_ENGINES", ["google", "bing"])
    sources = web.web_results("!bing claim :fr", "submitted.org")
    assert len(sources) == 10
    assert [s["rank"] for s in sources] == list(range(1, 11))
    assert calls[0]["engines"] == "google,bing" and "!bing" not in calls[0]["q"]
    assert sources[0]["url"] == "https://source0.org/page"


def test_one_blocked_engine_does_not_stop_search(monkeypatch):
    monkeypatch.setattr(web.config, "SEARCH_ENGINES", ["google", "bing"])
    rows = [{"url": "http:///go/v1/abc", "engines": ["bing"]}, {"url": "https://source.org/page", "title": "t", "engines": ["bing"]}]
    monkeypatch.setattr(web.requests, "get", lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": rows, "unresponsive_engines": [["google", "access denied"]]}))
    sources = web.web_results("a claim")
    assert [s["url"] for s in sources] == ["https://source.org/page"] and sources[0]["engine"] == "bing"


def test_all_engines_blocked_is_an_error(monkeypatch):
    monkeypatch.setattr(web.config, "SEARCH_ENGINES", ["google", "bing"])
    monkeypatch.setattr(web.requests, "get", lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": [], "unresponsive_engines": [["google", "CAPTCHA"], ["bing", "timeout"]]}))
    with pytest.raises(web.VerificationError, match="All configured search engines"):
        web.web_results("a claim")


QUOTE = "The controlled study found that the specific intervention reduced the measured outcome by twenty percent."


def evidence_setup(monkeypatch, hosts, stances, quote=QUOTE):
    monkeypatch.setattr(web, "web_results", lambda *a: [search_result(i + 1, host) for i, host in enumerate(hosts)])
    monkeypatch.setattr(web, "read_page", lambda url: {"url": url, "title": "Study", "text": QUOTE + "\n" + "This study reports the specific intervention and outcome with qualifications."})
    monkeypatch.setattr(web, "_json_model", lambda *a: ({"evidence": [{"rank": i + 1, "stance": stance, "quote": quote, "reason": "Study evidence."} for i, stance in enumerate(stances)]}, "test-model"))


@pytest.mark.parametrize("stances,verdict", [(["supports", "supports"], "supported"), (["contradicts", "contradicts"], "contradicted"), (["supports", "contradicts"], "mixed"), (["supports", "insufficient"], "inconclusive")])
def test_verdicts_require_corroborated_quoted_evidence(monkeypatch, stances, verdict):
    evidence_setup(monkeypatch, ["first.org", "second.org"], stances)
    result = web.check_claim("The intervention reduced the outcome.")
    assert result["verdict"] == verdict
    assert all("excerpt" not in source for source in result["sources"])


def test_two_subdomains_do_not_count_as_two_sources(monkeypatch):
    evidence_setup(monkeypatch, ["news.example.co.uk", "www.example.co.uk"], ["supports", "supports"])
    assert web.check_claim("The intervention works.")["verdict"] == "inconclusive"


def test_fabricated_quotes_cannot_produce_true_verdict(monkeypatch):
    evidence_setup(monkeypatch, ["first.org", "second.org"], ["supports", "supports"], "This quote was invented by the model and does not appear on either retrieved page.")
    result = web.check_claim("The intervention works.")
    assert result["verdict"] == "inconclusive"
    assert not any(s["quote"] for s in result["sources"])


def test_model_unavailable_does_not_assign_truth(monkeypatch):
    evidence_setup(monkeypatch, ["first.org", "second.org"], ["supports", "supports"])
    monkeypatch.setattr(web, "_json_model", lambda *a: (None, None))
    assert web.check_claim("The intervention works.")["verdict"] == "inconclusive"


def test_search_outage_produces_explicit_inconclusive_report(monkeypatch):
    def failed(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(web.requests, "get", failed)
    result = web.verify("A factual claim to check.")
    assert result["checks"][0]["verdict"] == "inconclusive"
    assert result["checks"][0]["search_unavailable"] is True


def test_url_extracts_limited_claims_and_excludes_own_domain(monkeypatch):
    calls = []
    monkeypatch.setattr(web, "read_page", lambda url: {"url": url, "title": "Submitted page", "text": "Evidence " * 100})
    monkeypatch.setattr(web, "_json_model", lambda *a: ({"claims": ["Checkable assertion number " + str(i) for i in range(5)]}, "test-model"))
    def check(claim, excluded):
        calls.append((claim, excluded))
        return {"claim": claim, "verdict": "inconclusive", "sources": []}
    monkeypatch.setattr(web, "check_claim", check)
    result = web.verify("https://www.example.org/claim")
    assert result["kind"] == "website" and len(calls) == 3
    assert {excluded for _, excluded in calls} == {"example.org"}


@pytest.mark.parametrize("value", [None, [], {}, "", " " * 5, "x" * 1001])
def test_api_rejects_bad_input(value):
    with app_module.app.test_client() as client:
        assert client.post("/api/verify", json={"input": value}).status_code == 400


def fake_report(value, verdict="supported"):
    return {"input": value, "kind": "claim", "checked_at": "2026-11-29T18:00:00+00:00", "scope": "Evidence assessment", "checks": [{"claim": value, "verdict": verdict, "sources": [], "explanation": "Test evidence"}]}


def test_api_history_is_private_but_totals_are_sitewide(monkeypatch):
    monkeypatch.setattr(app_module, "verify", fake_report)
    first, second = app_module.app.test_client(), app_module.app.test_client()
    result = first.post("/api/verify", json={"input": "The first claim"})
    assert result.status_code == 201
    item_id = result.json["id"]
    assert first.get("/api/verifications").json["reports"][0]["input"] == "The first claim"
    other = second.get("/api/verifications").json
    assert other["reports"] == [] and other["stats"]["total"] == 1
    assert second.delete(f"/api/verifications/{item_id}").json["deleted"] is False
    assert first.delete(f"/api/verifications/{item_id}").json["deleted"] is True
    assert first.get("/api/verifications").json["stats"]["supported"] == 1


def test_all_time_counts_survive_retention(private_store, monkeypatch):
    monkeypatch.setattr(config, "VERIFICATION_HISTORY_LIMIT", 2)
    private_store.add_verification("patient", fake_report("one", "supported"))
    private_store.add_verification("patient", fake_report("two", "contradicted"))
    private_store.add_verification("patient", fake_report("three", "inconclusive"))
    assert len(private_store.verifications("patient")) == 2
    assert private_store.verification_stats("patient") == {"supported": 1, "contradicted": 1, "mixed": 0, "inconclusive": 1, "total": 3}
    private_store.delete_patient("patient")
    assert private_store.verification_stats(sitewide=True)["total"] == 0


def test_two_claims_one_supported_one_contradicted_count_evenly(private_store):
    private_store.add_verification("patient", fake_report("one", "supported"))
    private_store.add_verification("patient", fake_report("two", "contradicted"))
    stats = private_store.verification_stats(sitewide=True)
    assert stats["total"] == 2
    assert stats["supported"] / stats["total"] == stats["contradicted"] / stats["total"] == 0.5


def test_malformed_model_json_does_not_crash(monkeypatch):
    monkeypatch.setattr(web, "generate_llm_response", lambda *a, **k: ("```json\nnot JSON\n```", "openai"))
    assert web._json_model("Assess", {"claim": "test"}) == (None, None)


def test_excerpts_fit_model_budget_and_keep_relevant_text(monkeypatch):
    monkeypatch.setattr(web.config, "EVIDENCE_CHAR_BUDGET", 3000)
    relevant = "The intervention reduced the measured outcome in the controlled study population."
    filler = "Unrelated navigation text about cookies, menus, newsletters and other site furniture here."
    pages = [{"excerpt": "\n".join([filler] * 40 + [relevant] + [filler] * 40)} for _ in range(5)]
    web.fit_excerpts(pages, "intervention reduced measured outcome")
    assert sum(len(p["excerpt"]) for p in pages) <= 3000
    assert all(relevant in p["excerpt"] for p in pages)


def test_unused_budget_goes_to_longer_pages(monkeypatch):
    monkeypatch.setattr(web.config, "EVIDENCE_CHAR_BUDGET", 6000)
    long_text = "\n".join(f"Sentence number {i} about the measured outcome in adults." for i in range(200))
    pages = [{"excerpt": "Short page about the outcome, well under any limit here."} for _ in range(3)] + [{"excerpt": long_text}]
    web.fit_excerpts(pages, "measured outcome adults")
    assert len(pages[-1]["excerpt"]) > 5000
    assert sum(len(p["excerpt"]) for p in pages) <= 6000
