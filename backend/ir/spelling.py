"""
backend/ir/spelling.py
Query spelling correction ("Showing results for hemoglobin") for HealthNest.

  1. Vocabulary: every word (3+ letters) in the indexed passages, with its frequency.
  2. Candidate generation with a character BIGRAM (k-gram, k = 2) index: words sharing many bigrams with
     the misspelled word, scored by Jaccard overlap.
  3. Final choice by Damerau-Levenshtein edit distance (insert, delete, substitute, swap neighbours);
     ties go to the more frequent word.

A word is corrected only when it is unknown to the corpus AND a close, common word exists. To avoid
"correcting" words that are fine in another language or simply rare, these rules were added after testing
on the 140 evaluation questions (where a looser version changed 27, mostly Hinglish ones: bimari -> mari):
  * only English questions are corrected; Hinglish and Hindi questions are left exactly as typed
    (most Hinglish words are not in an English vocabulary, which is what the lexicon is for);
  * the first letter must stay the same (real typos rarely change it; blocks tickle -> sickle);
  * one edit for words shorter than 9 letters, two for longer ones;
  * Hinglish lexicon words, stop words, Devanagari, numbers and words under 5 letters are never changed.

Lecture Concepts: Spelling Correction, k-gram Index, Jaccard Coefficient, Edit Distance (IIR ch. 3).
Strict Compliance: hand-written; no spelling library.
"""

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Set, Tuple

import config
from backend.ir.text import ALL_STOP_WORDS, UNIQUELY_HINGLISH, detect_language

_WORD = re.compile(r"[a-z]+")


def bigrams(word: str) -> Set[str]:
    w = f"${word}$"  # boundary markers, as in IIR
    return {w[i:i + 2] for i in range(len(w) - 1)}


def edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance; returns limit+1 once it exceeds limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class SpellingCorrector:
    def __init__(self, texts: Iterable[str], protected: Iterable[str] = ()):
        self.freq: Counter = Counter()
        for t in texts:
            self.freq.update(w for w in _WORD.findall(t.lower()) if len(w) >= 3)
        self.kgram: Dict[str, List[str]] = defaultdict(list)
        for w, n in self.freq.items():
            if n >= config.SPELL_MIN_WORD_FREQ:  # only words common enough to be suggested
                for g in bigrams(w):
                    self.kgram[g].append(w)
        self.protected = {w.lower() for w in protected} | ALL_STOP_WORDS | UNIQUELY_HINGLISH

    def known(self, word: str) -> bool:
        return self.freq.get(word, 0) >= config.SPELL_MIN_WORD_FREQ

    def suggest(self, word: str) -> str:
        """Best correction for one lower-case word, or the word itself."""
        if (len(word) < config.SPELL_MIN_WORD_LEN or not word.isascii() or not word.isalpha()
                or word in self.protected or self.known(word)):
            return word
        grams = bigrams(word)
        overlap: Counter = Counter()
        for g in grams:
            overlap.update(self.kgram.get(g, ()))
        # Jaccard on bigram sets keeps only plausible candidates before the slower edit distance
        cands = [w for w, shared in overlap.items() if shared / len(grams | bigrams(w)) >= config.SPELL_MIN_JACCARD]
        limit = 1 if len(word) < 9 else 2
        cands = [w for w in cands if w[0] == word[0]]
        scored = [(edit_distance(word, w, limit), -self.freq[w], w) for w in cands]
        scored = [s for s in scored if s[0] <= limit]
        return min(scored)[2] if scored else word

    def correct(self, text: str, keep: Set[str] = frozenset()) -> Tuple[str, List[Tuple[str, str]]]:
        """Returns (corrected text, [(original, replacement), ...]); capitals of untouched words are kept.
        Questions detected as Hinglish or Hindi are returned unchanged; words in `keep` (lower case, e.g. the
        words of the patient's own prescriptions and reports) are never changed."""
        changes: List[Tuple[str, str]] = []
        if detect_language(text) != "english":
            return text, changes

        def fix(m: re.Match) -> str:
            original = m.group(0)
            if original.lower() in keep:
                return original
            better = self.suggest(original.lower())
            if better != original.lower():
                changes.append((original, better))
                return better
            return original
        return re.sub(r"[A-Za-z]+", fix, text), changes
