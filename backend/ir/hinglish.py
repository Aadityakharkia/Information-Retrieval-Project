"""
backend/ir/hinglish.py
Lexicon-based Query Expansion & Vocabulary Normalization Module.
Implements synonym expansion for Hinglish/Hindi medical queries by looking up
terms in 'lexicon_hinglish_health.tsv' and appending equivalent English terms.

Lecture Concept: Synonymy & Vocabulary Mismatch Mitigation in Information Retrieval.

Two layers:
  1. Lexicon (hand-written, ~350 Hindi / Hinglish phrases). Phrases are matched on WHOLE WORDS, longest first,
     so "pet" never fires inside "petrol" and "sukhi khansi" wins over "khansi".
  2. Cross-lingual fallback for Devanagari words the lexicon does not know (attach_model()): the multilingual
     MiniLM model that dense retrieval already uses maps the word to the closest English medical topic name.
     Raw nearest neighbours in this space suffer from "hubness" (a few names, e.g. 'priapism', are close to
     almost every Hindi word), so candidates are scored with CSLS (Conneau et al., 2018):
         CSLS(x, y) = 2 cos(x, y) - r(x) - r(y),   r(.) = mean cosine to its k nearest neighbours on the other side
     and a translation is accepted only when it is clearly better than the hubs.
"""

import logging
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import config
from backend.ir.text import HINDI_STOP_WORDS, HINGLISH_STOP_WORDS, normalize_text, tokenize

logger = logging.getLogger(__name__)

_DEV = r"ऀ-ॿ"
_WORD = re.compile(rf"[\w{_DEV}]+")
CSLS_K = 10
CSLS_MIN = 0.30          # accepted CSLS score (tuned on held-out Hindi words, see tests/test_multilingual.py)
COS_MIN = 0.80           # and plain cosine


def _norm(text: str) -> str:
    # NFC + lowercase, and drop the nukta / chandrabindu variants people type interchangeably (ज़ / ज, ँ / ं)
    t = normalize_text(unicodedata.normalize("NFC", text or ""))
    return t.replace("़", "").replace("ँ", "ं")


def _phrase_rx(phrase: str) -> re.Pattern:
    words = [re.escape(w) for w in phrase.split()]
    return re.compile(rf"(?<![\w{_DEV}])" + r"\s+".join(words) + rf"(?![\w{_DEV}])")


class HinglishExpander:
    def __init__(self, lexicon_path: Path = config.LEXICON_PATH):
        self.lexicon_path = lexicon_path
        self.term_map: Dict[str, List[str]] = {}
        self._rx: List[Tuple[str, re.Pattern]] = []
        self._fallback = None  # (model, names, name_vectors, name_hubness)
        self._fallback_cache: Dict[str, Optional[str]] = {}
        self.load_lexicon()

    def load_lexicon(self) -> None:
        """Loads TSV lexicon file into a dictionary."""
        if not self.lexicon_path.exists():
            logger.warning(f"Lexicon file missing at {self.lexicon_path}. Hinglish expansion will be disabled.")
            return

        with open(self.lexicon_path, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    src_term = _norm(parts[0].strip())
                    eng_terms = [normalize_text(t.strip()) for t in parts[1].split(",") if t.strip()]
                    if src_term and eng_terms:
                        self.term_map[src_term] = eng_terms
        # longest phrases first: they claim their words before shorter phrases can
        self._rx = [(k, _phrase_rx(k)) for k in sorted(self.term_map, key=lambda k: (-len(k.split()), -len(k)))]
        logger.info(f"Loaded Hinglish lexicon with {len(self.term_map)} phrase mappings.")

    # ------------------------------------------------------------------
    def _matches(self, query: str) -> Tuple[List[Tuple[str, List[str]]], str]:
        """[(source phrase, English terms)] found in the query, and the query with those phrases blanked out."""
        q = _norm(query)
        found = []
        for src, rx in self._rx:
            if rx.search(q):
                found.append((src, self.term_map[src]))
                q = rx.sub(" ", q)
        # Devanagari content words the lexicon did not cover: cross-lingual fallback
        rest = [w for w in _WORD.findall(q) if re.search(f"[{_DEV}]", w) and w not in HINDI_STOP_WORDS]
        if rest and self._fallback:
            spans = self._spans(q, rest)
            for span in spans:
                eng = self.translate(span)
                if eng:
                    found.append((span, [eng]))
                    q = q.replace(span, " ")
        return found, q

    @staticmethod
    def _spans(q: str, rest: List[str]) -> List[str]:
        """Runs of adjacent uncovered content words ('गुर्दे की पथरी' stays one phrase), longest first, then single words."""
        words = _WORD.findall(q)
        runs, cur = [], []
        for w in words:
            if w in rest or (cur and w in HINDI_STOP_WORDS and w in ("की", "का", "के", "में")):
                cur.append(w)
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        out = []
        for run in runs:
            while run and run[-1] in HINDI_STOP_WORDS:
                run = run[:-1]
            if run:
                out.append(" ".join(run))
                if len(run) > 1:
                    out += [w for w in run if w not in HINDI_STOP_WORDS]
        return out

    def expand_query(self, query: str) -> Tuple[str, List[str]]:
        """
        Expands query string with English synonym equivalents.

        Returns:
            (expanded_query_string, expanded_terms_added)
        """
        if not query or not (self.term_map or self._fallback):
            return query, []
        norm_query = _norm(query)
        added: List[str] = []
        for _, terms in self._matches(query)[0]:
            for t in terms:
                if t not in added and not re.search(rf"(?<![\w{_DEV}]){re.escape(t)}(?![\w{_DEV}])", norm_query):
                    added.append(t)
        if added:
            return query + " " + " ".join(added), sorted(added)
        return query, []

    def english_view(self, query: str) -> Optional[str]:
        """How a Hindi / Hinglish query was understood, in English ('मधुमेह के लक्षण' -> 'diabetes symptoms'); None for English."""
        found, rest = self._matches(query)
        if not found:
            return None
        q = _norm(query)
        pieces = []
        for src, terms in found:
            m = _phrase_rx(src).search(q)
            pieces.append((m.start() if m else len(q), terms[0]))
        leftover = [w for w in _WORD.findall(rest) if w not in HINGLISH_STOP_WORDS and not re.search(f"[{_DEV}]", w)]
        # Hindi puts the head noun first ("बुखार का इलाज" = fever's treatment), which also reads fine in English
        return " ".join(dict.fromkeys([t for _, t in sorted(pieces)] + leftover))

    def get_concept_groups(self, query: str) -> List[Set[str]]:
        """
        Extracts semantic concept groups for the query.
        For Hinglish/medical queries, each matched term produces one concept group
        containing all of its English synonym tokens (any of which satisfies the concept).
        Non-stopword English tokens from the original query that were not part of
        a matched Hinglish term form additional single-token concept groups.
        Untranslated Devanagari words are left out: the passages are English, so they can never match,
        and counting them made every partly-translated Hindi question abstain.
        """
        if not query:
            return []
        found, rest = self._matches(query)
        concept_groups: List[Set[str]] = []
        for _, terms in found:
            group = {tok for t in terms for tok in tokenize(t, use_stopwords=True, use_stemmer=True)}
            if group:
                concept_groups.append(group)
        for t in tokenize(rest, use_stopwords=True, use_stemmer=True):
            if t not in HINGLISH_STOP_WORDS and len(t) > 2 and not re.search(f"[{_DEV}]", t):
                concept_groups.append({t})
        return concept_groups

    # ------------------------------------------------------------------
    # Cross-lingual fallback
    # ------------------------------------------------------------------
    def attach_model(self, model, english_names: List[str], cache_path: Optional[Path] = None) -> None:
        """Enables the embedding fallback. english_names: candidate English terms (topic names + lexicon targets)."""
        import hashlib

        import numpy as np

        names = sorted({n for n in english_names if n and len(n) <= 60})
        probes = sorted(k for k in self.term_map if re.search(f"[{_DEV}]", k)) or sorted(self.term_map)
        key = hashlib.sha256("\n".join(names + ["--"] + probes).encode()).hexdigest()
        cached = None
        if cache_path and cache_path.exists():
            try:
                z = np.load(cache_path, allow_pickle=False)
                cached = (z["vecs"], z["hub"]) if str(z["key"]) == key else None
            except Exception:
                cached = None
        if cached:
            vecs, hub = cached
        else:
            enc = lambda xs: model.encode(xs, normalize_embeddings=True, convert_to_numpy=True, batch_size=256, show_progress_bar=False)
            vecs, pvecs = enc(names), enc(probes)
            sims = pvecs @ vecs.T  # probes x names
            k = min(CSLS_K, len(probes))
            hub = np.sort(sims, axis=0)[-k:].mean(axis=0)  # r(y): how close each English name is to Hindi words in general
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_path, vecs=vecs, hub=hub, key=np.array(key))
        self._fallback = (model, names, vecs, hub)
        self._fallback_cache.clear()
        logger.info("Cross-lingual term fallback ready (%d English terms).", len(names))

    def translate(self, phrase: str) -> Optional[str]:
        if not self._fallback:
            return None
        if phrase in self._fallback_cache:
            return self._fallback_cache[phrase]
        model, names, vecs, hub = self._fallback
        v = model.encode([phrase], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        cos = vecs @ v
        top = cos.argsort()[-CSLS_K:]
        r_x = float(cos[top].mean())
        csls = 2 * cos - r_x - hub
        best = int(csls.argmax())
        ok = csls[best] >= CSLS_MIN and cos[best] >= COS_MIN
        out = names[best] if ok else None
        self._fallback_cache[phrase] = out
        return out
