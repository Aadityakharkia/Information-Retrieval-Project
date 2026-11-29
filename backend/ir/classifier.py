"""
backend/ir/classifier.py
Text Classification Module for HealthNest.

Implements from scratch (pure Python + math):
1. Multinomial Naive Bayes Classifier (Lidstone/Laplace smoothing, alpha=1.0)
   — trains on health_qa 'category' labels + train.csv 'qtype' labels
   — classifies an incoming medical query into disease category or question type
2. Vector Space (Rocchio Centroid / KNN k=5) Classifier
   — class centroid = mean of TF-IDF lnc vectors for training docs
   — predicts class with highest cosine to query vector

Both classifiers expose a consistent .train(records) / .predict(query) API.
No scikit-learn used for the core logic.
"""

import math
import heapq
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import config
from backend.ir.text import tokenize


# ---------------------------------------------------------------------------
# Shared helper: log-TF IDF vector builder (lnc)
# ---------------------------------------------------------------------------
def _lnc_vector(text: str, tokens: Optional[List[str]] = None) -> Dict[str, float]:
    toks = tokens if tokens is not None else tokenize(text, use_stopwords=True, use_stemmer=True)
    if not toks:
        return {}
    tf: Dict[str, int] = defaultdict(int)
    for t in toks:
        tf[t] += 1
    vec = {t: 1.0 + math.log(c) for t, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        vec = {t: v / norm for t, v in vec.items()}
    return vec


def _cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(t, 0.0) for t, val in v1.items())


# ---------------------------------------------------------------------------
# 1. Multinomial Naive Bayes
# ---------------------------------------------------------------------------
class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes with Lidstone smoothing (alpha).
    Operates on stemmed / stop-filtered token sequences.
    P(c|d) ∝ log P(c) + Σ_t count(t,d) * log P(t|c)
    """

    def __init__(self, alpha: float = config.NB_ALPHA):
        self.alpha = alpha
        self.classes_: List[str] = []
        self._log_prior: Dict[str, float] = {}
        _t: Dict[str, Dict[str, int]]
        self._class_term_counts: Dict[str, Dict[str, int]] = {}
        self._class_total_tokens: Dict[str, int] = {}
        self._vocab: set = set()
        self._trained = False

    def train(self, records: List[Dict[str, Any]], text_field: str = "question", label_field: str = "category") -> "NaiveBayesClassifier":
        """Train on list of dicts {text_field: ..., label_field: ...}."""
        class_docs: Dict[str, List[str]] = defaultdict(list)
        for rec in records:
            label = str(rec.get(label_field, "") or "Unknown").strip()
            text = str(rec.get(text_field, "") or "").strip()
            if label and text:
                class_docs[label].append(text)

        total_docs = sum(len(d) for d in class_docs.values())
        self.classes_ = sorted(class_docs.keys())

        for cls in self.classes_:
            docs = class_docs[cls]
            self._log_prior[cls] = math.log(len(docs) / float(total_docs))
            term_counts: Dict[str, int] = defaultdict(int)
            for doc in docs:
                for tok in tokenize(doc, use_stopwords=True, use_stemmer=True):
                    term_counts[tok] += 1
                    self._vocab.add(tok)
            self._class_term_counts[cls] = dict(term_counts)
            self._class_total_tokens[cls] = sum(term_counts.values())

        self._trained = True
        return self

    def predict(self, query: str, top_n: int = 3) -> List[Dict[str, Any]]:
        """Returns top-n predicted classes with log-posterior scores.
        Includes OOV (out-of-vocabulary) detection: if the query shares
        fewer than 10% of its tokens with the trained vocabulary, the
        result is flagged as out-of-domain."""
        if not self._trained:
            return []
        q_tokens = tokenize(query, use_stopwords=True, use_stemmer=True)
        if not q_tokens:
            return [{"label": "Out-of-Domain", "log_score": 0.0, "probability": 1.0, "confidence": "none"}]

        vocab_size = len(self._vocab)

        # OOV overlap check
        overlap = sum(1 for t in q_tokens if t in self._vocab)
        overlap_ratio = overlap / len(q_tokens) if q_tokens else 0.0

        scores: Dict[str, float] = {}
        for cls in self.classes_:
            log_post = self._log_prior.get(cls, -20.0)
            tc = self._class_term_counts[cls]
            total = self._class_total_tokens[cls]
            denom = total + self.alpha * vocab_size
            for tok in q_tokens:
                numerator = tc.get(tok, 0) + self.alpha
                log_post += math.log(numerator / denom)
            scores[cls] = log_post

        # Softmax-normalise for display probabilities
        max_sc = max(scores.values())
        exp_sc = {c: math.exp(s - max_sc) for c, s in scores.items()}
        total_exp = sum(exp_sc.values())
        probs = {c: v / total_exp for c, v in exp_sc.items()}

        ranked = heapq.nlargest(top_n, scores.items(), key=lambda x: x[1])

        # Confidence gating
        top_prob = probs[ranked[0][0]] if ranked else 0.0
        if overlap_ratio < 0.1:
            confidence = "out-of-domain"
        elif top_prob > 0.7:
            confidence = "high"
        elif top_prob > 0.4:
            confidence = "medium"
        else:
            confidence = "low"

        results = [
            {"label": cls, "log_score": round(sc, 4), "probability": round(probs[cls], 4), "confidence": confidence}
            for cls, sc in ranked
        ]

        # If out-of-domain, prepend a clear signal
        if confidence == "out-of-domain":
            results.insert(0, {"label": "⚠ Not a Medical Query", "log_score": 0.0, "probability": round(1.0 - overlap_ratio, 4), "confidence": "out-of-domain"})

        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "NaiveBayesClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# 2. Vector Space (Centroid / KNN) Classifier
# ---------------------------------------------------------------------------
class VSMClassifier:
    """
    Rocchio centroid classifier (k=1) + optional KNN (k>1).
    class centroid = mean of lnc-normalized TF vectors for training documents.
    predict: cosine(q_lnc, class_centroid).
    """

    def __init__(self, k: int = config.KNN_K):
        self.k = k
        self.classes_: List[str] = []
        self._centroids: Dict[str, Dict[str, float]] = {}
        # For KNN: store (label, vector) for every training doc
        self._training_docs: List[Tuple[str, Dict[str, float]]] = []
        self._trained = False

    def train(self, records: List[Dict[str, Any]], text_field: str = "question", label_field: str = "category") -> "VSMClassifier":
        class_vecs: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        for rec in records:
            label = str(rec.get(label_field, "") or "Unknown").strip()
            text = str(rec.get(text_field, "") or "").strip()
            if label and text:
                vec = _lnc_vector(text)
                if vec:
                    class_vecs[label].append(vec)
                    self._training_docs.append((label, vec))

        self.classes_ = sorted(class_vecs.keys())
        for cls, vecs in class_vecs.items():
            centroid: Dict[str, float] = defaultdict(float)
            for v in vecs:
                for term, w in v.items():
                    centroid[term] += w
            inv_n = 1.0 / len(vecs)
            self._centroids[cls] = {t: w * inv_n for t, w in centroid.items()}

        self._trained = True
        return self

    def predict(self, query: str, top_n: int = 3) -> List[Dict[str, Any]]:
        if not self._trained:
            return []
        q_tokens = tokenize(query, use_stopwords=True, use_stemmer=True)
        if not q_tokens:
            return [{"label": "Out-of-Domain", "cosine": 0.0, "probability": 1.0, "confidence": "none"}]

        q_vec = _lnc_vector(query)

        # OOV overlap: check how many query terms appear in any centroid
        all_centroid_terms = set()
        for cen in self._centroids.values():
            all_centroid_terms.update(cen.keys())
        overlap = sum(1 for t in q_tokens if t in all_centroid_terms)
        overlap_ratio = overlap / len(q_tokens) if q_tokens else 0.0

        if self.k == 1 or not self._training_docs:
            scores = {cls: _cosine(q_vec, cen) for cls, cen in self._centroids.items()}
        else:
            # KNN: find k nearest training docs
            neighbor_scores: List[Tuple[float, str]] = [
                (_cosine(q_vec, v), lbl)
                for lbl, v in self._training_docs
            ]
            top_k = heapq.nlargest(self.k, neighbor_scores, key=lambda x: x[0])
            vote: Dict[str, float] = defaultdict(float)
            for sim, lbl in top_k:
                vote[lbl] += sim
            scores = dict(vote)

        total = sum(max(0.0, s) for s in scores.values()) or 1.0
        ranked = heapq.nlargest(top_n, scores.items(), key=lambda x: x[1])

        top_prob = (max(0.0, ranked[0][1]) / total) if ranked else 0.0
        if overlap_ratio < 0.1:
            confidence = "out-of-domain"
        elif top_prob > 0.5:
            confidence = "high"
        elif top_prob > 0.3:
            confidence = "medium"
        else:
            confidence = "low"

        results = [
            {"label": cls, "cosine": round(sc, 4), "probability": round(max(0.0, sc) / total, 4), "confidence": confidence}
            for cls, sc in ranked
        ]

        if confidence == "out-of-domain":
            results.insert(0, {"label": "⚠ Not a Medical Query", "cosine": 0.0, "probability": round(1.0 - overlap_ratio, 4), "confidence": "out-of-domain"})

        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "VSMClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Public builder + cache
# ---------------------------------------------------------------------------
def build_and_cache_classifiers(
    records: List[Dict[str, Any]],
    cache_path: Path = config.CLASSIFIER_CACHE_PATH,
) -> Tuple[NaiveBayesClassifier, VSMClassifier, NaiveBayesClassifier]:
    """Trains all three classifiers using enriched multi-source data and pickles them."""
    import csv

    # ----- Enrich with medquad.csv focus_area as medical categories -----
    medquad_path = config.RAW_DATA_DIR / "medquad.csv"
    category_records: List[Dict[str, Any]] = []

    if medquad_path.exists():
        with open(medquad_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = (row.get("question") or "").strip()
                fa = (row.get("focus_area") or "").strip()
                if q and fa:
                    category_records.append({"question": q, "category": fa})

    # Also include health_qa.csv records (from the already-loaded records)
    for rec in records:
        cat = (rec.get("category") or "").strip()
        q = (rec.get("question") or "").strip()
        if cat and q and cat != "General Health":
            category_records.append({"question": q, "category": cat})

    # Fallback: if no enriched records, use original records
    if not category_records:
        category_records = records

    # Category classifiers (medquad focus_areas: Breast Cancer, Stroke, Alzheimer's…)
    nb_cat = NaiveBayesClassifier(alpha=config.NB_ALPHA).train(category_records, text_field="question", label_field="category")
    vsm_cat = VSMClassifier(k=config.KNN_K).train(category_records, text_field="question", label_field="category")

    # ----- Question-type classifier from train.csv (16k+ questions) -----
    qtype_records: List[Dict[str, Any]] = []
    train_path = config.RAW_DATA_DIR / "train.csv"
    if train_path.exists():
        with open(train_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = (row.get("Question") or row.get("question") or "").strip()
                qt = (row.get("qtype") or "").strip()
                if q and qt:
                    qtype_records.append({"question": q, "qtype": qt})

    if not qtype_records:
        qtype_records = records

    nb_qtype = NaiveBayesClassifier(alpha=config.NB_ALPHA).train(qtype_records, text_field="question", label_field="qtype")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump((nb_cat, vsm_cat, nb_qtype), f)
    return nb_cat, vsm_cat, nb_qtype


def load_classifiers(
    cache_path: Path = config.CLASSIFIER_CACHE_PATH,
) -> Optional[Tuple[NaiveBayesClassifier, VSMClassifier, NaiveBayesClassifier]]:
    if not cache_path.exists():
        return None
    with open(cache_path, "rb") as f:
        return pickle.load(f)
