"""
backend/ir/suggest.py
Type-ahead suggestions ("query auto-completion") for the search box.

Candidates (built once at start-up, each with a popularity weight):
  * topic names from the link graph ("Glaucoma", "Hemoglobin E disease"), weighted by PageRank
  * the corpus questions, tidied ("What is (are) Glaucoma ?" -> "What is Glaucoma?")
  * a short list of common searches and the Hinglish lexicon phrases ("pet dard", "khoon ki kami")

Matching works word by word, so sentences work too:
  every content word typed must be the START of some word of the suggestion; the last word may be
  unfinished ("back pa" -> "back pain"). Words are looked up in a SORTED vocabulary with binary search
  (prefix range), then the candidate sets are intersected, so a keystroke costs milliseconds.
  If nothing matches, an unknown word is retried with its closest spelling ("heomo" -> "hemo...").

Ranking: phrase starts with what was typed > all words in order > anywhere; then popularity; then shorter.

Lecture Concepts: Dictionary data structures (sorted term list / prefix search), Boolean AND of postings,
Tolerant retrieval (spelling), Query auto-completion.
"""

import bisect
import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

from backend.ir.text import ALL_STOP_WORDS

_TOKEN = re.compile(r"[\wऀ-ॿ]+")
_TEMPLATES = [  # MedQuAD question templates -> natural phrasing
    (re.compile(r"^what is \(are\)\s*", re.I), "What is "),
    (re.compile(r"^is (.+?) inherited\s*\?*$", re.I), r"Is \1 inherited"),
]


def tidy(question: str) -> str:
    q = re.sub(r"\s*\(Case\s*#\d+\)", "", question.strip())
    for pat, rep in _TEMPLATES:
        q = pat.sub(rep, q)
    q = re.sub(r"[\s?]+$", "", q)
    return q + "?" if re.match(r"(?i)(what|how|who|is|are|do|does|can|why|when)\b", q) else q


class SuggestIndex:
    def __init__(self, items: Iterable[Tuple[str, float]], max_items_per_word: int = 4000):
        best: Dict[str, Tuple[str, float]] = {}
        for text, weight in items:
            text = " ".join(text.split())
            key = text.lower().rstrip("?")
            if not text:
                continue
            if key in best:  # same suggestion from two sources: keep the higher weight, and the "?" if either has it
                old_text, old_w = best[key]
                text = text if text.endswith("?") or not old_text.endswith("?") else old_text
                weight = max(weight, old_w)
            best[key] = (text, weight)
        self.items: List[Tuple[str, float, List[str]]] = [(t, w, _TOKEN.findall(t.lower())) for t, w in best.values()]
        postings: Dict[str, Set[int]] = defaultdict(set)
        for i, (_, _, words) in enumerate(self.items):
            for word in words:
                postings[word].add(i)
        self.postings = dict(postings)
        self.vocab = sorted(self.postings)

    def _prefix_ids(self, prefix: str) -> Set[int]:
        """Union of postings of every vocabulary word that starts with prefix (binary search on the sorted list)."""
        lo = bisect.bisect_left(self.vocab, prefix)
        hi = bisect.bisect_left(self.vocab, prefix + "￿")
        ids: Set[int] = set()
        for word in self.vocab[lo:hi]:
            ids |= self.postings[word]
        return ids

    def suggest(self, text: str, limit: int = 8, speller=None) -> List[str]:
        typed = _TOKEN.findall(text.lower())
        if not typed:
            return []
        content = [w for w in typed if w not in ALL_STOP_WORDS] or typed
        ids = self._match(content)
        if not ids and speller is not None:
            fixed = [self._closest_prefix(w, speller) for w in content]
            if fixed != content:
                content, ids = fixed, self._match(fixed)
        phrase = " ".join(typed)
        scored = []
        for i in ids:
            t, weight, words = self.items[i]
            low = " ".join(words)
            if low.startswith(phrase):
                tier = 0  # "what is dia" -> "What is diabetes?"
            elif _in_order(content, words):
                tier = 1
            else:
                tier = 2
            scored.append((tier, -weight, len(t), t))
        return [t for *_, t in sorted(scored)[:limit]]

    def _match(self, words: List[str]) -> Set[int]:
        ids: Optional[Set[int]] = None
        for w in words:
            got = self._prefix_ids(w)
            ids = got if ids is None else ids & got
            if not ids:
                return set()
        return ids or set()

    def _closest_prefix(self, word: str, speller) -> str:
        """A typed word (often unfinished) with no match: the closest known word start within one edit."""
        if len(word) < 4 or self._prefix_ids(word) or not word.isascii():
            return word
        from backend.ir.spelling import edit_distance
        best = None
        for length in (len(word) - 1, len(word), len(word) + 1):
            for v in self.vocab:
                if len(v) >= length and v[0] == word[0]:
                    d = edit_distance(word, v[:length], 1)
                    if d <= 1 and (best is None or (d, -len(self.postings[v])) < best[0]):
                        best = ((d, -len(self.postings[v])), v[:length])
        return best[1] if best else word


def _in_order(content: List[str], words: List[str]) -> bool:
    pos = 0
    for c in content:
        while pos < len(words) and not words[pos].startswith(c):
            pos += 1
        if pos == len(words):
            return False
        pos += 1
    return True


def build(chunks, link_graph, lexicon: Dict[str, List[str]], common: Iterable[str]) -> SuggestIndex:
    """Candidate suggestions with weights: common searches > topics (by PageRank) > corpus questions."""
    items: List[Tuple[str, float]] = [(c, 10.0) for c in common]
    max_pr = max(link_graph.pr.values(), default=1.0)
    for topic, name in link_graph.display.items():
        items.append((name[:1].upper() + name[1:], 2.0 + 5.0 * math.log1p(1000 * link_graph.pr.get(topic, 0.0) / max_pr) / math.log1p(1000)))
    for title in {c["question"] for c in chunks}:
        topic = link_graph.topic_by_title.get(title, "")
        items.append((tidy(title), 1.0 + 3.0 * math.log1p(1000 * link_graph.pr.get(topic, 0.0) / max_pr) / math.log1p(1000)))
    for phrase, english in lexicon.items():
        items.append((phrase, 3.0))
    return SuggestIndex(items)
