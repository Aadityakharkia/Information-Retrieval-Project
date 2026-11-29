"""
backend/rag/summary.py
A short overview (one or two paragraphs) written by the language model from ALL the pages retrieved for a search.

It is shown above the sentence-by-sentence verified answer, never instead of it:
  - the model sees every retrieved page [1]..[K] and must cite one in every sentence;
  - each sentence is then fact-checked against the pages it cites (same checker as the answer), so the page can say
    how many sentences were supported;
  - with no language model reachable (offline generator) there is no summary.
"""

import re
from typing import Any, Dict, List, Optional

import config
from backend.data.chunker import split_into_sentences
from backend.rag.checker import verify_all_sentences
from backend.rag.generator import parse_citations
from backend.rag.llm_client import generate_llm_response, used_model
from backend.rag.prompt import format_context

NO_ANSWER = "I don't know based on the provided pages."

SYSTEM_PROMPT = f"""You are HealthNest, an evidence-grounded medical assistant.
Write a short overview that answers the user's question by combining ALL the relevant reference pages below.

RULES:
1. Use ONLY facts stated in the reference pages. No outside knowledge.
2. Write {config.SUMMARY_PARAGRAPHS_MAX} paragraph(s) at most, {config.SUMMARY_WORDS} words in total, in plain language a patient understands.
3. End EVERY sentence with the citation of the page(s) it comes from, like [1] or [2][4].
4. Draw on every page that is relevant, not just the first one. Skip pages that are off-topic.
5. Never give medicine doses. Do not tell the reader to start or stop a medicine.
6. Write in ENGLISH, even when the question is in Hindi or Hinglish.
7. If the pages do not answer the question, reply EXACTLY: "{NO_ANSWER}"
"""


def _messages(question: str, items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    user = (f"Context Pages:\n{format_context(items)}\n\nUser Health Question: {question}\n\n"
            "Instructions: Write the overview now. Separate paragraphs with a blank line. Every sentence ends with [n].")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def summarise(question: str, items: List[Dict[str, Any]], model: str = config.DEFAULT_MODEL,
              local_only: bool = False, enable_checker: bool = True) -> Optional[Dict[str, Any]]:
    """
    items: the retrieved pages in source order (item["chunk"] or the source dict itself), so [n] matches source n.
    Returns {"paragraphs": [[sentence, ...], ...], "provider", "model_used", "pages", "supported", "total"} or None.
    """
    if not items:
        return None
    text, provider = generate_llm_response(_messages(question, items), model=model, local_only=local_only)
    if provider == "mock" or not text or NO_ANSWER.lower().rstrip(".") in text.lower():
        return None
    text = re.sub(r"[【\[]\s*(\d+(?:\s*,\s*\d+)*)\s*[】\]]", r"[\1]", text)  # 【1】 -> [1]
    text = re.sub(r"(?m)^\s*(?:#+\s*|\*\*?(?:summary|overview)\*\*?:?\s*$)", "", text, flags=re.I)  # stray headings
    paragraphs, total, supported = [], 0, 0
    for block in [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()][:config.SUMMARY_PARAGRAPHS_MAX]:
        sentences = []
        for raw in split_into_sentences(" ".join(block.split())) or [block]:
            clean, cites, _ = parse_citations(raw, max_k=len(items))
            cites = list(dict.fromkeys(c for c in cites if 1 <= c <= len(items)))
            if clean:
                sentences.append({"text": clean, "raw_text": raw, "citations": cites, "is_valid_citation": bool(cites)})
        if enable_checker:
            sentences = verify_all_sentences(sentences, items)
        else:
            sentences = [dict(s, support={"supported": True, "badge": "supported", "reasons": ["Fact checker disabled."]}) for s in sentences]
        for s in sentences:
            s["supported"] = bool(s["citations"]) and bool(s["support"].get("supported"))
            s.pop("is_valid_citation", None)
        total += len(sentences)
        supported += sum(s["supported"] for s in sentences)
        if sentences:
            paragraphs.append(sentences)
    if not paragraphs:
        return None
    return {"paragraphs": paragraphs, "provider": provider, "model_used": used_model(provider, model),
            "pages": len(items), "supported": supported, "total": total}
