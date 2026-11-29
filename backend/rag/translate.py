"""
backend/rag/translate.py
Shows a verified English answer in the language the question was asked in (Hindi or Hinglish).

Order matters for trust: the answer is generated and fact-checked in ENGLISH against the English passages
first; only then is each verified sentence translated, one-to-one. The English sentence stays on the page
under its translation and the support badges refer to the English text. Prescription and report lines are
never translated (they must stay word for word). With no language model available (offline generator)
nothing is translated and the English answer is shown as before.
"""

import json
import logging
import re
from typing import List, Optional, Tuple

import config
from backend.rag.llm_client import generate_llm_response

logger = logging.getLogger(__name__)

_STYLE = {
    "hindi": "simple everyday Hindi in Devanagari script",
    "hinglish": "Hinglish: simple Hindi written in Roman (English) letters, the way people type in chat (e.g. 'Bukhar zyada tar infection se hota hai.')",
}


def translate_sentences(sentences: List[str], language: str, model: str = config.DEFAULT_MODEL,
                        local_only: bool = False) -> Tuple[Optional[List[str]], str]:
    """Returns (translations aligned one-to-one with `sentences`, provider) or (None, provider) when not possible."""
    if language not in _STYLE or not sentences:
        return None, "none"
    system = ("You translate verified medical sentences for patients. Translate EACH sentence separately into "
              f"{_STYLE[language]}. Keep numbers, units, doses, medicine names and disease names exactly as written "
              "(you may add the common Hindi name in brackets). Do not add, remove, soften or explain anything. "
              "Reply with ONLY a JSON array of strings, one per input sentence, in the same order.")
    user = json.dumps(sentences, ensure_ascii=False)
    text, provider = generate_llm_response([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                           model=model, local_only=local_only)
    if provider == "mock":
        return None, provider
    m = re.search(r"\[.*\]", text or "", re.S)
    try:
        out = json.loads(m.group(0)) if m else None
    except (ValueError, TypeError):
        out = None
    if not isinstance(out, list) or len(out) != len(sentences) or not all(isinstance(x, str) and x.strip() for x in out):
        logger.info("Translation reply was not a %d-item JSON array; showing English only.", len(sentences))
        return None, provider
    # a translation must keep every number of the original (doses, ranges, percentages)
    for src, dst in zip(sentences, out):
        if sorted(re.findall(r"\d+(?:\.\d+)?", src)) != sorted(re.findall(r"\d+(?:\.\d+)?", dst)):
            logger.info("Translation changed a number; showing English only.")
            return None, provider
    return [x.strip() for x in out], provider
