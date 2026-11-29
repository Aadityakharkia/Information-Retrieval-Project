"""OpenAI / Groq / Ollama routing in backend/rag/llm_client.py. No real network is used."""
import pytest
import requests

import config
from backend.rag import llm_client

MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def test_structured_mode_requests_json_and_does_not_leak_to_normal_calls(posts):
    calls, _ = posts
    with llm_client.structured_output():
        llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")
        llm_client.generate_llm_response(MESSAGES, model="openai/gpt-oss-120b")
    assert calls[0]["json"]["response_format"] == {"type": "json_object"}
    assert calls[1]["json"]["response_format"] == {"type": "json_object"}
    llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")
    assert "response_format" not in calls[-1]["json"]


def test_provider_diagnostics_keep_error_categories_without_credentials(posts):
    from types import SimpleNamespace
    calls, script = posts
    error = requests.HTTPError("private upstream response must not be stored", response=SimpleNamespace(status_code=429))
    script["groq.com"] = [error, error]
    script["openai.com"] = [requests.Timeout("private timeout details")]
    assert llm_client.generate_llm_response(MESSAGES, model="openai/gpt-oss-120b")[1] == "mock"
    failures = llm_client.generation_failures()
    assert failures == [{"provider": "groq", "reason": "rate_limited", "http_status": 429}] * 2 + [
                        {"provider": "openai", "reason": "timeout", "http_status": None}]
    assert "private" not in str(failures) and "sk-test" not in str(failures)


class Res:
    def __init__(self, status=200, text="ok answer [1].", body=None):
        self.status_code, self._text, self._body = status, text, body

    @property
    def text(self):
        return self._body or ""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": self._text}}], "message": {"content": self._text}}


@pytest.fixture
def posts(monkeypatch):
    """Records every POST; `script` maps a URL substring to a list of responses (or exceptions) handed out in order."""
    calls, script = [], {}

    def post(url, json=None, headers=None, **kw):
        calls.append({"url": url, "json": dict(json or {}), "headers": headers or {}})
        for part, replies in script.items():
            if part in url and replies:
                r = replies.pop(0)
                if isinstance(r, Exception):
                    raise r
                return r
        return Res()

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk-test-not-real")
    monkeypatch.setattr(config, "OPENAI_MODELS", ["gpt-4o-mini", "gpt-4o"])
    monkeypatch.setattr(config, "OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
    return calls, script


def test_openai_model_goes_to_openai(posts):
    calls, _ = posts
    text, provider = llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")
    assert (text, provider) == ("ok answer [1].", "openai")
    assert len(calls) == 1 and calls[0]["url"] == config.OPENAI_API_URL
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-test-not-real"
    assert calls[0]["json"] == {"model": "gpt-4o-mini", "messages": MESSAGES, "temperature": 0.0}


def test_groq_model_still_goes_to_groq(posts):
    calls, _ = posts
    assert llm_client.generate_llm_response(MESSAGES, model="openai/gpt-oss-120b")[1] == "groq"
    assert calls[0]["url"] == config.GROQ_API_URL


def test_openai_failure_falls_back_to_groq_then_mock(posts):
    calls, script = posts
    script["openai.com"] = [requests.ConnectionError("down")]
    assert llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")[1] == "groq"
    assert calls[1]["json"]["model"] == config.GROQ_MODELS[0]

    script["openai.com"] = [Res(429)]
    script["groq.com"] = [Res(500), Res(500)]
    assert llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")[1] == "mock"


def test_rate_limited_groq_model_falls_back_to_the_next_groq_model(posts):
    calls, script = posts
    script["groq.com"] = [Res(500)]  # e.g. the daily token quota of the first model is used up
    text, provider = llm_client.generate_llm_response(MESSAGES, model=config.GROQ_MODELS[0])
    assert provider == "groq" and calls[-1]["json"]["model"] == config.GROQ_MODELS[1]
    assert llm_client.used_model(provider, config.GROQ_MODELS[0]) == config.GROQ_MODELS[1]


def test_model_that_rejects_temperature_is_retried_without_it(posts):
    calls, script = posts
    script["openai.com"] = [Res(400, body='{"error": {"param": "temperature", "message": "Unsupported value"}}')]
    assert llm_client.generate_llm_response(MESSAGES, model="gpt-4o")[1] == "openai"
    assert "temperature" in calls[0]["json"] and "temperature" not in calls[1]["json"]


def test_no_keys_means_offline(posts, monkeypatch):
    calls, _ = posts
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini")[1] == "mock"
    assert calls == []


def test_missing_ollama_model_uses_openai_default(posts):
    calls, script = posts
    script["localhost"] = [requests.ConnectionError("no ollama")]
    assert llm_client.generate_llm_response(MESSAGES, model="llama3.2:1b")[1] == "openai"
    assert calls[-1]["json"]["model"] == "gpt-4o-mini"


def test_local_only_never_calls_openai(posts):
    calls, script = posts
    script["localhost"] = [requests.ConnectionError("no ollama")]
    assert llm_client.generate_llm_response(MESSAGES, model="gpt-4o-mini", local_only=True)[1] == "mock"
    assert all(c["url"].startswith("http://localhost") for c in calls)


def test_used_model_names_the_model_that_actually_answered(posts):
    # Hugging Face / OpenAI model requested but it failed -> Groq's default answered.
    assert llm_client.used_model("groq", "gpt-4o-mini") == config.GROQ_MODELS[0]
    assert llm_client.used_model("openai", "gpt-4o") == "gpt-4o"
    assert llm_client.used_model("groq", "openai/gpt-oss-20b") == "openai/gpt-oss-20b"
    assert llm_client.used_model("openai", "llama3.2:1b") == "gpt-4o-mini"   # local model missing -> hosted default
    assert llm_client.used_model("ollama", "llama3.1:8b") == "llama3.1:8b"
    assert llm_client.used_model("mock", "gpt-4o-mini") == "offline extractive"
    assert llm_client.used_model("verbatim", "gpt-4o-mini") is None


def test_groq_waits_once_on_short_rate_limit(monkeypatch):
    from types import SimpleNamespace
    from backend.rag import llm_client
    responses = [
        SimpleNamespace(status_code=429, headers={"x-ratelimit-reset-tokens": "1.5s"}, raise_for_status=lambda: None),
        SimpleNamespace(status_code=200, headers={}, raise_for_status=lambda: None,
                        json=lambda: {"choices": [{"message": {"content": " ok "}}]}),
    ]
    slept = []
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(llm_client.time, "sleep", slept.append)
    assert llm_client._call_groq([{"role": "user", "content": "hi"}], "openai/gpt-oss-120b", 0) == "ok"
    assert slept == [2.0]


def test_groq_long_rate_limit_fails_fast(monkeypatch):
    from types import SimpleNamespace
    import pytest, requests as rq
    from backend.rag import llm_client
    def boom():
        raise rq.HTTPError("429")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: SimpleNamespace(status_code=429, headers={"retry-after": "120"}, raise_for_status=boom))
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: pytest.fail("should not wait"))
    with pytest.raises(rq.HTTPError):
        llm_client._call_groq([{"role": "user", "content": "hi"}], "openai/gpt-oss-120b", 0)
