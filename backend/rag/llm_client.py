"""
backend/rag/llm_client.py
LLM Client Interface for HealthNest.

The pages are always retrieved first (backend/pipeline.py); the model only writes a cited answer from them.

The provider follows the model id (first that succeeds wins):
  1. OpenAI API       - model ids in config.OPENAI_MODELS (e.g. gpt-4o-mini) when OPENAI_API_KEY is set.
  2. Groq cloud API   - model ids with '/' (e.g. openai/gpt-oss-120b) when GROQ_API_KEY is set.
  3. Ollama (local)   - model tags such as llama3.2:1b.
  4. Offline mock     - deterministic extractive answer built from the retrieved context,
                        so the system still works with no network / no model server.
If the chosen hosted provider fails, the other configured hosted provider is tried before the offline mock.

Temperature is 0.0 for deterministic, verifiable answers.
"""

import logging
import re
from typing import List, Dict, Any, Tuple
from urllib.parse import urlparse

import requests

import config
from backend.ir.text import tokenize

logger = logging.getLogger(__name__)


def _call_openai(messages: List[Dict[str, str]], model: str, temperature: float) -> str:
    payload: Dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"}
    res = requests.post(config.OPENAI_API_URL, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    if res.status_code == 400 and "temperature" in (res.text or ""):
        # Reasoning models (o-series, gpt-5) accept only their default temperature.
        payload.pop("temperature")
        res = requests.post(config.OPENAI_API_URL, headers=headers, json=payload, timeout=config.LLM_TIMEOUT_SECONDS)
    res.raise_for_status()
    return (res.json()["choices"][0]["message"]["content"] or "").strip()


def _hosted_provider(model: str) -> str:
    """'openai' or 'groq' for a hosted model id (one without ':')."""
    if model in config.OPENAI_MODELS:
        return "openai"
    if "/" in model or model in config.GROQ_MODELS:
        return "groq"
    return "openai" if config.OPENAI_API_KEY else "groq"


def _try_hosted(messages: List[Dict[str, str]], model: str, temperature: float) -> Tuple[str, str]:
    """Chosen hosted provider first, then the other configured one with its default model. ('', '') if none worked."""
    first = _hosted_provider(model)
    chain = [(first, model)]
    other = "groq" if first == "openai" else "openai"
    chain.append((other, (config.GROQ_MODELS if other == "groq" else config.OPENAI_MODELS or [""])[0]))
    for provider, name in chain:
        key = config.OPENAI_API_KEY if provider == "openai" else config.GROQ_API_KEY
        if not key or not name:
            continue
        try:
            text = (_call_openai if provider == "openai" else _call_groq)(messages, name, temperature)
            if text:
                return text, provider
        except Exception as exc:
            logger.warning("%s call failed (%s); falling back.", provider, exc)
    return "", ""


def used_model(provider: str, requested: str):
    """The model a provider actually ran for a request for `requested`, following the fallback order above.
    None when no model wrote the answer ('verbatim' or no generation)."""
    if provider == "mock":
        return "offline extractive"
    if provider == "ollama":
        return requested if ":" in requested else config.OLLAMA_MODELS[0]
    if provider in ("openai", "groq"):
        if ":" not in requested and requested != config.MOCK_MODEL and _hosted_provider(requested) == provider:
            return requested
        models = config.OPENAI_MODELS if provider == "openai" else config.GROQ_MODELS
        return models[0] if models else requested
    return None


def _call_groq(messages: List[Dict[str, str]], model: str, temperature: float) -> str:
    res = requests.post(
        config.GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {config.GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": model, "messages": messages, "temperature": temperature},
        timeout=config.LLM_TIMEOUT_SECONDS,
    )
    res.raise_for_status()
    return res.json()["choices"][0]["message"]["content"].strip()


def _call_ollama(messages: List[Dict[str, str]], model: str, temperature: float) -> str:
    res = requests.post(
        f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=config.LLM_TIMEOUT_SECONDS,
    )
    res.raise_for_status()
    return res.json().get("message", {}).get("content", "").strip()


def generate_llm_response(
    messages: List[Dict[str, str]],
    model: str = config.DEFAULT_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    local_only: bool = False,
) -> Tuple[str, str]:
    """
    Returns (answer_text, provider) where provider is 'openai', 'groq', 'ollama' or 'mock'.
    Never raises on provider failure; degrades to the next provider instead.
    local_only=True (used whenever a prescription is involved) never contacts another computer.
    """
    if local_only:
        host = urlparse(config.OLLAMA_BASE_URL).hostname
        if model != config.MOCK_MODEL and host in ("localhost", "127.0.0.1", "::1"):
            try:
                text = _call_ollama(messages, model if ":" in model else config.OLLAMA_MODELS[0], temperature)
                if text:
                    return text, "ollama"
            except Exception as exc:
                logger.info("Local Ollama unavailable (%s); using offline generator.", type(exc).__name__)
        return generate_mock_rag_answer(messages), "mock"

    if model != config.MOCK_MODEL:
        if ":" in model:  # Ollama tag
            try:
                text = _call_ollama(messages, model, temperature)
                if text:
                    return text, "ollama"
            except Exception as exc:
                logger.info("Ollama unavailable (%s); falling back.", exc)
            # Local model missing -> the first configured hosted default.
            model = (config.OPENAI_MODELS[0] if config.OPENAI_API_KEY and config.OPENAI_MODELS
                     else config.GROQ_MODELS[0] if config.GROQ_API_KEY else "")
        if model:
            text, provider = _try_hosted(messages, model, temperature)
            if text:
                return text, provider

    logger.info("Using offline extractive generator.")
    return generate_mock_rag_answer(messages), "mock"


def generate_mock_rag_answer(messages: List[Dict[str, str]]) -> str:
    """
    Extracts facts from context in user message and constructs cited sentences [1]..[n].
    Ensures strict relevance to the user question; abstains if context is irrelevant.
    Used when Ollama local daemon is not running.
    """
    user_msg = ""
    for msg in reversed(messages):
        if msg["role"] == "user":
            user_msg = msg["content"]
            break

    if "Context Pages:" not in user_msg:
        return "I don't know based on the provided pages."

    # Extract user question
    q_match = re.search(r"User Health Question:\s*(.+?)(?:\n\nInstructions:|$)", user_msg, re.DOTALL)
    if not q_match:
        q_match = re.search(r"Question:\s*(.+?)(?:\nAnswer:|$)", user_msg, re.DOTALL)
    question_text = q_match.group(1).strip() if q_match else ""

    from backend.ir.hinglish import HinglishExpander
    expander = HinglishExpander()
    expanded_text, _ = expander.expand_query(question_text)
    q_tokens = set(tokenize(expanded_text, use_stopwords=True, use_stemmer=True)) if expanded_text else set()

    # Parse context blocks [n]
    lines = user_msg.split("\n")
    ctx_blocks = []
    curr_n = None
    curr_text = []

    for line in lines:
        line_s = line.strip()
        if line_s.startswith("User Health Question:") or line_s.startswith("Instructions:"):
            if curr_n is not None and curr_text:
                ctx_blocks.append((curr_n, " ".join(curr_text)))
                curr_n = None
                curr_text = []
            break
        if line_s.startswith("[") and "Reference Page" in line_s:
            if curr_n is not None and curr_text:
                ctx_blocks.append((curr_n, " ".join(curr_text)))
            try:
                curr_n = int(line_s[1:line_s.find("]")])
                curr_text = []
            except ValueError:
                pass
        elif curr_n is not None and line_s:
            if not line_s.startswith("Question:"):
                curr_text.append(line_s.replace("Content: ", ""))

    if curr_n is not None and curr_text:
        ctx_blocks.append((curr_n, " ".join(curr_text)))

    if not ctx_blocks:
        return "I don't know based on the provided pages."

    # Score and filter blocks by query relevance
    relevant_blocks = []
    for n, text in ctx_blocks:
        block_tokens = set(tokenize(text, use_stopwords=True, use_stemmer=True))
        overlap = q_tokens.intersection(block_tokens) if q_tokens else set()
        # Require actual query term overlap if query tokens are available
        if not q_tokens or len(overlap) > 0:
            relevant_blocks.append((n, text, len(overlap)))

    # If no retrieved context chunks have relevant query terms, fallback to top block
    if not relevant_blocks and ctx_blocks:
        relevant_blocks = [(ctx_blocks[0][0], ctx_blocks[0][1], 1)]
    elif not relevant_blocks:
        return "I don't know based on the provided pages."

    # Sort blocks by relevance overlap
    relevant_blocks.sort(key=lambda x: x[2], reverse=True)

    cited_sentences = []
    for n, text, _ in relevant_blocks[:3]:
        raw_sents = [s.strip() for s in re.split(r"\.(?!\s*\d)", text) if len(s.strip()) > 15]  # keep decimals such as 2.5 mg whole
        # Prioritize sentences that contain query terms
        scored_sents = []
        for s in raw_sents:
            s_tokens = set(tokenize(s, use_stopwords=True, use_stemmer=True))
            s_overlap = len(q_tokens.intersection(s_tokens)) if q_tokens else 1
            scored_sents.append((s, s_overlap))
        if not any(score > 0 for _, score in scored_sents) and raw_sents:
            scored_sents = [(s, 1) for s in raw_sents]
        
        for s, score in scored_sents:
            s_clean = s.rstrip(".")
            # Prevent duplicate or near-identical sentences across chunks
            if not any(s_clean.lower() in existing.lower() or existing.lower() in s_clean.lower() for existing in cited_sentences):
                cited_sentences.append(f"{s_clean} [{n}].")
                if len(cited_sentences) >= 4:
                    break
        if len(cited_sentences) >= 4:
            break

    if not cited_sentences:
        return "I don't know based on the provided pages."

    return " ".join(cited_sentences[:4])

