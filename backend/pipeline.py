"""
backend/pipeline.py
Unified HealthNest End-to-End Pipeline Controller.
Connects safety check -> language guess -> Hinglish expansion -> multi-retriever ->
abstention decision -> LLM generator -> sentence fact checker -> assembled response payload.
"""

import re
import time
import logging
from typing import Dict, Any, List, Optional, Tuple
import config

from backend.rag.safety import check_safety_guards
from backend.ir.text import ALL_STOP_WORDS, detect_language, tokenize
from backend.ir.hinglish import HinglishExpander
from backend.ir.inverted_index import InvertedIndex
from backend.ir.tfidf import TfIdfRetriever
from backend.ir.bm25 import BM25Retriever
from backend.ir.dense import DenseRetriever
from backend.ir.hybrid import HybridRetriever
from backend.ir.rrf import LexicalRRF
from backend.ir.linkgraph import LinkGraph, topic_of
from backend.ir import rocchio
from backend.ir.spelling import SpellingCorrector
from backend.rag.abstain import calculate_query_term_coverage, evaluate_abstention
from backend.rag.scope import HealthScope
from backend.rag.generator import generate_answer
from backend.rag.llm_client import used_model
from backend.rag.checker import verify_all_sentences
from backend.rag.translate import translate_sentences
from backend.rag.summary import summarise
from backend.data.loader import load_dataset
from backend.data.chunker import chunk_dataset
from backend.memory import prescription, report
from backend.memory import profile as health_profile
from backend.ir.classifier import build_and_cache_classifiers, load_classifiers
from backend.ir.clustering import hac_cluster, kmeans_cluster
from backend.web import wikipedia

logger = logging.getLogger(__name__)

RETRIEVER_TYPES = ("sparse", "bm25", "dense", "hybrid", "rrf")
MAX_TOP_K = 10


class HealthNestPipeline:
    def __init__(self):
        self.index: Optional[InvertedIndex] = None
        self.dense_retriever: Optional[DenseRetriever] = None
        self.hinglish_expander = HinglishExpander()
        self.chunks: List[Dict[str, Any]] = []
        self.link_graph: Optional[LinkGraph] = None
        # Query understanding (IR Explorer): Naive Bayes + vector-space kNN, trained on MedQuAD focus areas
        # and question types. Built once in a background thread, then cached in data/processed/.
        self.nb_cat = None
        self.vsm_cat = None
        self.nb_qtype = None
        self._clf_thread = None
        self.is_initialized = False

    def initialize(self):
        """Loads cached indexes or builds them if missing."""
        if self.is_initialized:
            return

        logger.info("Initializing HealthNest Pipeline...")

        # 1. Try loading inverted index
        if config.INDEX_CACHE_PATH.exists():
            self.index = InvertedIndex.load(config.INDEX_CACHE_PATH)
            self.chunks = list(self.index.chunks_map.values())
        else:
            logger.info("Index cache missing. Building on the fly...")
            records, _ = load_dataset()
            self.chunks = chunk_dataset(records, strategy=config.DEFAULT_CHUNKER_STRATEGY)
            self.index = InvertedIndex()
            self.index.index_chunks(self.chunks)
            self.index.save(config.INDEX_CACHE_PATH)

        # 2. Init Dense Retriever
        self.dense_retriever = DenseRetriever()
        if not self.dense_retriever.load_cache(self.chunks):
            logger.info("Dense embeddings cache missing. Building on the fly...")
            self.dense_retriever.build_and_cache(self.chunks)

        # 3. Topic link graph + PageRank (about a second to build, so it is not cached)
        self.link_graph = LinkGraph(self.chunks)
        # 4. Spelling correction vocabulary (words of the indexed passages); Hinglish lexicon words are protected
        lexicon_words = {w for k, vals in self.hinglish_expander.term_map.items() for w in (k + " " + " ".join(vals)).split()}
        # 5. Health-scope check: non-health questions get "out of scope" and no Wikipedia offer
        self.scope = HealthScope(self.dense_retriever, self.hinglish_expander.term_map)
        self.speller = SpellingCorrector((f"{c['question']} {c['text']}" for c in self.chunks), protected=lexicon_words)
        logger.info("Link graph: %d topics, %d links", len(self.link_graph.nodes), self.link_graph.n_edges)

        self._load_classifiers()
        self._attach_crosslingual()
        self.is_initialized = True
        logger.info("HealthNest Pipeline Initialization Complete!")

    # ------------------------------------------------------------------
    # Query understanding + clustering (the former IR Explorer, now part of every search)
    # ------------------------------------------------------------------
    def _load_classifiers(self) -> None:
        try:
            cached = load_classifiers()
        except Exception as exc:  # stale pickle from another version: rebuild
            logger.warning("Classifier cache unreadable (%s); rebuilding.", exc)
            cached = None
        if cached:
            self.nb_cat, self.vsm_cat, self.nb_qtype = cached
            return
        import threading

        def build():
            try:
                records, _ = load_dataset()
                self.nb_cat, self.vsm_cat, self.nb_qtype = build_and_cache_classifiers(records)
                logger.info("Query classifiers ready (%d categories, %d question types).",
                            len(self.nb_cat.classes_), len(self.nb_qtype.classes_))
            except Exception:
                logger.exception("Building query classifiers failed")
        logger.info("Classifier cache missing; training in the background...")
        self._clf_thread = threading.Thread(target=build, daemon=True, name="clf-builder")
        self._clf_thread.start()

    def _attach_crosslingual(self) -> None:
        """Hindi words missing from the lexicon -> closest English medical term (backend/ir/hinglish.py, CSLS).
        Built synchronously: the MiniLM model must never be used from two threads at once (the Apple MPS
        backend aborts the whole process). Vectors are cached in data/processed/, so later starts take ~0.1 s."""
        try:
            names = list(self.link_graph.nodes) + [t for ts in self.hinglish_expander.term_map.values() for t in ts]
            self.hinglish_expander.attach_model(self.dense_retriever._get_model(), names,
                                                cache_path=config.PROCESSED_DATA_DIR / "crosslingual_terms.npz")
        except Exception:
            logger.exception("Cross-lingual fallback could not be built; the lexicon still works")

    @property
    def classifiers_ready(self) -> bool:
        return self.nb_cat is not None and self.vsm_cat is not None and self.nb_qtype is not None

    def classify(self, query: str, top_n: int = 3) -> Dict[str, Any]:
        """Medical category (Naive Bayes and kNN vote) and question type (Naive Bayes) of a query."""
        self.initialize()
        lang = detect_language(query)
        understood = self.hinglish_expander.english_view(query) if lang != "english" else None
        if not self.classifiers_ready:
            return {"ready": False, "category_nb": [], "category_vsm": [], "qtype_nb": [], "agree": False,
                    "language": lang, "understood_as": understood}
        expanded, _ = self.hinglish_expander.expand_query(query)  # Hinglish words -> English medical terms
        nb, vsm, qt = (self.nb_cat.predict(expanded, top_n=max(top_n, 5)), self.vsm_cat.predict(expanded, top_n=max(top_n, 5)),
                       self.nb_qtype.predict(expanded, top_n=top_n))
        top = lambda preds: next((p["label"] for p in preds if p.get("confidence") != "out-of-domain"), None)
        ood = any(p.get("confidence") == "out-of-domain" for p in nb[:1])
        # Fused topic: kNN vote + Naive Bayes posterior + how much of the topic's name the query covers.
        # The coverage term breaks kNN ties between near-identical training questions
        # ("symptoms of diabetes" vs "symptoms of diabetic retinopathy" both stem to 'diabet').
        q_terms = set(tokenize(expanded))
        # words that say what is asked, not about what ("symptoms of X", "X treatment")
        generic = set(tokenize("symptoms signs treatment treat cure causes cause diagnosis prevention prevent risk outlook medicine "
                               "medicines remedy remedies relief what is are how problems problem issues disorders disease diseases "
                               "condition conditions health care living with"))
        q_core = q_terms - generic
        cands: Dict[str, Dict[str, float]] = {}
        for key, preds in (("vsm", vsm), ("nb", nb)):
            for p_ in preds:
                if p_.get("confidence") != "out-of-domain":
                    cands.setdefault(p_["label"], {"vsm": 0.0, "nb": 0.0})[key] = p_["probability"]
        topics = []
        for label, sc in cands.items():
            lt = set(tokenize(label)) - generic or set(tokenize(label))  # "Problems with Taste" is about taste
            coverage = len(lt & q_terms) / len(lt) if lt else 0.0
            exact = bool(lt) and lt == q_core  # "kidney stones" -> "Kidney Stones", not "Kidney Stones in Children"
            topics.append({"label": label, "vsm": sc["vsm"], "nb": sc["nb"], "coverage": round(coverage, 2),
                           "score": sc["vsm"] + 0.5 * sc["nb"] + 0.8 * coverage + 0.4 * exact})
        topics.sort(key=lambda t: -t["score"])
        total = sum(t["score"] for t in topics) or 1.0
        for t in topics:
            t["probability"] = round(t["score"] / total, 4)
            t["score"] = round(t["score"], 4)
        # Only name a topic when the query covers at least half of its name: kNN on 2-3 words is easily fooled
        # by a shared stem ("pimples on face" -> "Facing the Challenges of Chronic Kidney Disease").
        confident = bool(topics) and topics[0]["coverage"] >= 0.5 and not ood
        return {"ready": True, "category_nb": nb[:top_n], "category_vsm": vsm[:top_n], "qtype_nb": qt, "out_of_domain": ood,
                "language": lang, "understood_as": understood,
                "topics": topics[:top_n], "confident": confident, "category": topics[0]["label"] if confident else None, "qtype": top(qt),
                "agree": bool(top(nb)) and top(nb) == top(vsm)}

    def cluster(self, query: str, retriever_type: str = "hybrid", k: int = config.KMEANS_DEFAULT_K,
                method: str = "kmeans", pool: int = config.CLUSTER_POOL) -> Dict[str, Any]:
        """Groups the top retrieved passages into k topical clusters (K-Means++ or average-link HAC)."""
        results = self.search(query, retriever_type=retriever_type, top_k=pool)
        out = hac_cluster(results, k=k) if method == "hac" else kmeans_cluster(results, k=k)
        rank = {r["chunk_id"]: i for i, r in enumerate(results, 1)}
        # Centroid terms are Porter stems ("diseas"); show the most frequent word that produced each stem.
        surface: Dict[str, Dict[str, int]] = {}
        for r in results:
            for w in re.findall(r"[A-Za-z][A-Za-z-]+", f"{r['chunk']['question']} {r['chunk']['text']}"):
                for st in tokenize(w):
                    surface.setdefault(st, {}).setdefault(w.lower(), 0)
                    surface[st][w.lower()] += 1
        readable = lambda st: max(surface[st].items(), key=lambda kv: kv[1])[0] if st in surface else st
        # Label each cluster by what sets it apart: drop the query's own words and words every cluster shares.
        q_stems = set(tokenize(self.hinglish_expander.expand_query(query)[0]))
        shared = set.intersection(*(set(c["top_terms"][:8]) for c in out["clusters"])) if len(out["clusters"]) > 1 else set()
        for c in out["clusters"]:
            distinct = [t for t in c["top_terms"] if t not in q_stems and t not in shared and len(t) > 2]
            c["top_terms"] = list(dict.fromkeys(readable(t) for t in (distinct or c["top_terms"])))[:5]
            c["label"] = ", ".join(c["top_terms"][:3])
            for item in c["items"]:
                item["rank"] = rank.get(item["chunk_id"])
            c["items"].sort(key=lambda it: it["rank"] or 99)
        out["clusters"].sort(key=lambda c: min((it["rank"] or 99) for it in c["items"]) if c["items"] else 99)
        out.update(method=method, retriever=retriever_type, total_docs=len(results))
        out.pop("assignments", None)
        return out

    # ------------------------------------------------------------------
    # Retrieval helpers
    # ------------------------------------------------------------------
    def _search(self, expanded_q: str, retriever_type: str, depth: int, fuse_depth: int, use_champion_lists: bool,
                q_weights: Optional[Dict[str, float]] = None, q_vec=None, dense_q: Optional[str] = None) -> Tuple[list, list, list, list]:
        """One retrieval pass. q_weights / q_vec, when given, replace the query string (Rocchio feedback)."""
        tfidf = TfIdfRetriever(self.index)

        def sparse(k):
            return tfidf.search_weighted(q_weights, top_k=k) if q_weights else tfidf.search(expanded_q, top_k=k, use_champion_lists=use_champion_lists)

        def dense(k):
            return self.dense_retriever.search_vector(q_vec, top_k=k) if q_vec is not None else self.dense_retriever.search(dense_q or expanded_q, top_k=k)

        if retriever_type == "sparse":
            res = sparse(depth)
            return res, [], res, []
        if retriever_type == "bm25":
            bm25 = BM25Retriever(self.index)
            res = bm25.search_weighted(q_weights, depth) if q_weights is not None else bm25.search(expanded_q, top_k=depth)
            return res, [], res, res
        if retriever_type == "dense":
            res = dense(depth)
            return [], res, res, []
        if retriever_type == "rrf":
            candidates = max(fuse_depth, config.RRF_CANDIDATE_K)
            tfidf_res = sparse(candidates)
            bm25_res = BM25Retriever(self.index).search(expanded_q, top_k=candidates)
            return tfidf_res, [], LexicalRRF().fuse(tfidf_res, bm25_res, top_k=depth), bm25_res
        sparse_res, dense_res = sparse(fuse_depth), dense(fuse_depth)
        return sparse_res, dense_res, HybridRetriever().fuse(sparse_res, dense_res, top_k=depth, fusion_method="rrf"), []

    def _pseudo_seeds(self, results, query, query_vector, concept_groups):
        """Prefer first-pass passages covering more original concepts, preserving rank on ties."""
        candidates = []
        for row in results:
            vector = self.dense_retriever.vector_of(row["chunk_id"])
            if vector is None or float(query_vector @ vector) < config.ROCCHIO_PRF_MIN_DENSE:
                continue
            coverage = calculate_query_term_coverage(query, [row], concept_groups=concept_groups)
            if coverage >= config.ABSTAIN_QUERY_COVERAGE_THRESHOLD:
                candidates.append((coverage, row["chunk_id"]))
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        return [cid for _, cid in candidates[:config.ROCCHIO_PRF_DOCS]]

    def _retrieve(self, expanded_q: str, retriever_type: str, top_k: int, link_mode: str,
                  use_champion_lists: bool = False, feedback: Optional[Dict[str, Any]] = None,
                  profile: Optional[Dict[str, Any]] = None, dense_q: Optional[str] = None,
                  concept_groups=None) -> Tuple[list, list, list, dict, dict]:
        """
        Returns (results, sparse_results, dense_results, link_info, feedback_info).
        Results are (optionally) Rocchio re-searched, link re-ranked and cut to top_k.

        feedback = {"relevant": [chunk ids], "non_relevant": [chunk ids]}  explicit marks from the user, or
                   {"pseudo": True}  assume the first search's top results are relevant (only if it was confident).
        feedback_info["first_dense_top"] is the best dense cosine of the FIRST search: the off-topic check
        uses it, so feedback can never turn a weak search into a confident-looking one.
        """
        depth = top_k if link_mode == "off" else max(config.LINK_POOL, top_k)
        fuse_depth = max(top_k * 2, depth)
        sparse_res, dense_res, results, bm25_res = self._search(expanded_q, retriever_type, depth, fuse_depth, use_champion_lists, dense_q=dense_q)
        info: Dict[str, Any] = {"applied": False, "first_dense_top": dense_res[0]["score"] if dense_res else None}
        if feedback:
            relevant, non_relevant = list(feedback.get("relevant", [])), list(feedback.get("non_relevant", []))
            info["mode"] = "explicit" if (relevant or non_relevant) else "pseudo"
            query_vector = None
            if info["mode"] == "pseudo":
                if results:
                    query_vector = self.dense_retriever.encode_query(dense_q or expanded_q)
                    relevant = self._pseudo_seeds(results, expanded_q, query_vector, concept_groups)
                if not relevant:
                    info["reason"] = "None of the initial passages matched the question closely enough to use for refinement."
            if relevant or non_relevant:
                text = lambda cid: f"{self.index.chunks_map[cid]['question']} {self.index.chunks_map[cid]['text']}"
                q_weights, q_vec, added = None, None, []
                if retriever_type != "dense":
                    q_weights, added = rocchio.sparse_query(expanded_q, [text(c) for c in relevant], [text(c) for c in non_relevant], self.index)
                if retriever_type in ("dense", "hybrid"):
                    vec = lambda ids: [v for v in (self.dense_retriever.vector_of(c) for c in ids) if v is not None]
                    if query_vector is None:
                        query_vector = self.dense_retriever.encode_query(dense_q or expanded_q)
                    q_vec = rocchio.dense_query(query_vector, vec(relevant), vec(non_relevant))
                new_sparse, new_dense, refined, new_bm25 = self._search(
                    expanded_q, retriever_type, depth + len(non_relevant), fuse_depth + len(non_relevant),
                    use_champion_lists, q_weights, q_vec)
                if info["mode"] == "pseudo":
                    # New terms can attract pages that have little to do with the original question.
                    refined = [row for row in refined if calculate_query_term_coverage(
                        expanded_q, [row], concept_groups=concept_groups) >= config.ABSTAIN_QUERY_COVERAGE_THRESHOLD]
                if info["mode"] == "pseudo" and not refined:
                    info["reason"] = "The expanded search found no close matches for the original question."
                else:
                    drop = set(non_relevant)
                    results = [r for r in refined if r["chunk_id"] not in drop][:depth]
                    sparse_res, dense_res, bm25_res = new_sparse, new_dense, new_bm25
                    info.update(applied=True, relevant=relevant, non_relevant=non_relevant, added_terms=added)
                if retriever_type == "rrf" and info["applied"]:
                    info["scope"] = "Rocchio updates TF-IDF; BM25 keeps the original query. Non-relevant passages are removed after fusion."
        info["bm25_top5"] = [r["chunk_id"] for r in bm25_res[:5]]
        if retriever_type == "rrf":
            info["fusion"] = {"method": "rrf", "rank_constant": config.RRF_K, "branches": ["tfidf", "bm25"], "candidate_k": max(fuse_depth, config.RRF_CANDIDATE_K)}
        results, link_info = self.link_graph.rerank(results, link_mode)
        if profile:
            results, moves = health_profile.rerank(results, profile, expanded_q)
            info["profile_moves"] = [m for m in moves if m["to"] <= top_k and m["because"]]  # only what changed the shown pages
            info["_pool"] = results  # deeper candidates: the "For you" panel may quote them (removed before the response)
        return results[:top_k], sparse_res, dense_res, link_info, info

    def _related(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Related topics shown under a database answer (method: LinkGraph.related in backend/ir/linkgraph.py).
        `results` are only the passages the answer cites, in citation order; each one's topic becomes a
        seed weighted 1/rank, so the first cited page counts most. Only called for answers from the
        HealthNest database: never for prescriptions/reports (private), Wikipedia (not in the graph),
        "I don't know" answers or crisis searches.
        """
        seeds: Dict[str, float] = {}
        for rank, r in enumerate(results, 1):
            t = self.link_graph.topic_by_title.get(r["chunk"]["question"])
            if t:
                seeds[t] = seeds.get(t, 0.0) + 1.0 / rank
        model = self.dense_retriever._get_model()

        # Meaning check used by LinkGraph.related: cosine between topic names with the same dense model
        # that search uses (multilingual MiniLM), so no extra model is loaded.
        def similarity(main: str, names: List[str]) -> List[float]:
            v = model.encode([main] + names, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            return [float(x @ v[0]) for x in v[1:]]
        related = self.link_graph.related(seeds, similarity=similarity)
        # Clicking a related topic asks this question; it matches the corpus' "What is (are) X ?" pages.
        for r in related:
            r["question"] = f"What is {r['name']}?"
        return related

    @staticmethod
    def _source(n: int, item: Dict[str, Any], origin: str = "database") -> Dict[str, Any]:
        chunk = item.get("chunk", item)
        return {
            "n": n,
            "origin": origin,
            "url": chunk.get("url"),
            "chunk_id": chunk.get("chunk_id"),
            "qa_id": chunk.get("qa_id"),
            "question": chunk.get("question"),
            "text": chunk.get("text"),
            "score": item.get("score", 0.0),
            "zone_scores": item.get("zone_scores", {}),
            "matched_terms": item.get("matched_terms", []),
            "sparse_rank": item.get("sparse_rank"),
            "dense_rank": item.get("dense_rank"),
            "tfidf_rank": item.get("tfidf_rank"),
            "bm25_rank": item.get("bm25_rank"),
            "tfidf_score": item.get("tfidf_score"),
            "bm25_score": item.get("bm25_score"),
            "rrf_score": item.get("rrf_score"),
            "rrf_rank": item.get("rrf_rank"),
            "link": item.get("link"),
        }

    def _out_of_scope(self, base: Dict[str, Any], reason: str, scope: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """HealthNest answers health questions only: no answer, no sources, no Wikipedia offer."""
        return {**base, "status": "out_of_scope", "sentences": [], "sources": [], "related": [], "wikipedia_offer": None,
                "scope": scope or {"in_scope": False, "reason": reason},
                "abstain": {"should_abstain": True, "reason": f"Out of scope: {reason}", "metrics": {}}}

    def _wikipedia_allowed(self, question: str, wiki_query: str, memory: Dict[str, Any], docs: List[Dict[str, Any]]) -> bool:
        """Server-side guard: Wikipedia only for health questions (or about the patient's own documents), and the
        approved words must themselves be about health unless they come from the question or the documents."""
        if not (memory["used"] or self.scope.check(question)["in_scope"]):
            return False
        known = {w.lower() for w in re.findall(r"[\w\u0900-\u097F]+", question + " " + " ".join(d["text"] for d in docs))}
        typed = {w.lower() for w in re.findall(r"[\w\u0900-\u097F]+", wiki_query)}
        return typed <= known or self.scope.check(wiki_query)["in_scope"]

    @staticmethod
    def _wikipedia_offer(term: str) -> Optional[Dict[str, str]]:
        """What the user is asked to approve. Nothing is sent to Wikipedia until they do."""
        term = " ".join(term.split())[:120]
        return {"query": term, "host": wikipedia.host_for(term)} if term else None

    @staticmethod
    def _search_term(question: str) -> str:
        """Readable default term for the permission prompt ('what is the capital of France?' -> 'capital of France')."""
        q = question.strip(" ?.!।")
        if detect_language(question) == "english":
            term = re.sub(r"^(?:please\s+)?(?:what|who|when|where|why|which|how|can|could|should|do|does|is|are|tell me about)\b"
                          r"(?:\s+(?:is|are|was|were|do|does|did|can|should|to|i|you|we|a|an|the))*\s+", "", q, flags=re.I)
            return term or q
        words = re.findall(r"[\w\u0900-\u097F'-]+", q)
        return " ".join([w for w in words if w.lower() not in ALL_STOP_WORDS] or words)

    def _generate(self, question: str, items: List[Dict[str, Any]], model: str, origin: str, offset: int = 0,
                  added_terms: Optional[List[str]] = None, enable_checker: bool = True,
                  local_only: bool = False) -> Tuple[Optional[list], str]:
        """Generate + verify. Returns (sentences or None when the generator finds no answer, provider).
        Citations are shifted by `offset` so that sources from several origins share one numbering."""
        gen = generate_answer(question, items, model=model, added_terms=added_terms, local_only=local_only)
        if gen["raw_answer"] == "I don't know based on the provided pages.":
            return None, gen["provider"]
        if enable_checker:
            sentences = verify_all_sentences(gen["sentences"], items)
        else:
            sentences = [dict(s, support={"supported": True, "badge": "supported", "reasons": ["Fact checker disabled."]}) for s in gen["sentences"]]
        for s in sentences:
            s["citations"] = [c + offset for c in s["citations"] if 1 <= c <= len(items)]
            s["origin"] = origin
        return sentences, gen["provider"]

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        retriever_type: str = "hybrid",  # "sparse", "dense", "hybrid", "bm25"
        top_k: int = 5,
        model: str = config.DEFAULT_MODEL,
        enable_abstain: bool = True,
        enable_checker: bool = True,
        use_champion_lists: bool = False,
        link_mode: str = config.LINK_DEFAULT_MODE,  # "off", "pagerank", "hits", "both"
        patient_docs: Optional[List[Dict[str, Any]]] = None,
        wiki_query: Optional[str] = None,  # set only after the user approved this exact term
        feedback: Optional[Dict[str, List[str]]] = None,  # explicit Rocchio marks {"relevant": [...], "non_relevant": [...]}
        pseudo_feedback: bool = config.PRF_DEFAULT,  # automatic Rocchio from the first search's top results
        spell_correct: bool = config.SPELL_CORRECT_DEFAULT,  # "Showing results for ..." on unknown words
        profile: Optional[Dict[str, Any]] = None,  # the patient's health profile (age, gender, BMI) for personalised ranking
        translate: bool = True,  # Hindi / Hinglish question -> verified English answer also shown in that language
        summary: bool = config.SUMMARY_DEFAULT,  # overview paragraph(s) from all retrieved pages
    ) -> Dict[str, Any]:
        """
        Executes the complete RAG Q&A pipeline:
        safety -> patient's prescription -> HealthNest database -> (with permission) Wikipedia.
        """
        start_time = time.time()
        self.initialize()

        if retriever_type not in RETRIEVER_TYPES:
            raise ValueError(f"Unknown retriever_type '{retriever_type}'. Choose from {RETRIEVER_TYPES}.")
        if link_mode not in config.LINK_MODES:
            raise ValueError(f"Unknown link_mode '{link_mode}'. Choose from {config.LINK_MODES}.")
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        timings = {}

        def lap(name, since):
            timings[name] = round((time.time() - since) * 1000, 2)

        t0 = time.time()
        safety = check_safety_guards(question)
        lap("safety_ms", t0)
        base = {
            "question": question,
            "disclaimer": config.DISCLAIMER_TEXT,
            "emergency_banner": safety["emergency_banner"],
            "self_harm_message": None,
            "sentences": [],
            "sources": [],
            "timings": timings,
            "retriever": retriever_type,
            "link_mode": link_mode,
            "model": model,
            "memory_used": False,
            "wikipedia_offer": None,
            "related": [],
            "personal": None,
        }

        if safety["is_self_harm"]:
            return {**base, "status": "self_harm", "self_harm_message": safety["self_harm_message"], "emergency_banner": None,
                    "abstain": {"should_abstain": False, "reason": "Self-harm safety protocol triggered."}}

        answered = "emergency" if safety["is_emergency"] else "answered"
        t0 = time.time()
        # Spelling: unknown words are replaced by the closest common corpus word, and the page says so
        # ("Showing results for ..."), with a link to search for the original words instead.
        # The patient's own documents are checked FIRST, with the words exactly as typed: medicine brand names
        # ("MONTRAL") are not English words and must never be "corrected" (it once became "montreal").
        base["spelling"] = None
        memory = prescription.analyse(question, patient_docs or [])
        if spell_correct and not wiki_query and not memory["used"]:
            doc_words = {w.lower() for d in (patient_docs or []) for w in re.findall(r"[A-Za-z]+", d["text"])}
            corrected, changes = self.speller.correct(question, keep=doc_words)
            if changes:
                base["spelling"] = {"original": question, "corrected": corrected, "changes": [{"from": a, "to": b} for a, b in changes]}
                question = corrected
                memory = prescription.analyse(question, patient_docs or [])  # e.g. "my heomoglobin" -> report line
        base["language"] = detect_language(question)
        # Hindi / Hinglish: show how the question was understood in English ("मधुमेह के लक्षण" -> "diabetes symptoms")
        base["understood_as"] = self.hinglish_expander.english_view(question) if base["language"] != "english" else None
        base["memory_used"] = memory["used"]
        base["local_only"] = memory["used"] and not config.SEND_DOCUMENTS_TO_LLM
        lap("preproc_ms", t0)

        if wiki_query and not self._wikipedia_allowed(question, wiki_query, memory, patient_docs or []):
            result = self._out_of_scope(base, "Wikipedia is searched only for health questions.")
        elif wiki_query:
            result = self._ask_wikipedia(question, wiki_query, base, answered, model, top_k, enable_checker, base["local_only"])
        elif memory["used"]:
            result = self._ask_memory(question, memory, base, answered, retriever_type, model, link_mode, enable_checker)
        else:
            fb = feedback if (feedback and (feedback.get("relevant") or feedback.get("non_relevant"))) else ({"pseudo": True} if pseudo_feedback else None)
            result = self._ask_database(question, base, answered, retriever_type, top_k, model, link_mode,
                                        enable_abstain, enable_checker, use_champion_lists, lap, fb, profile)
        t0 = time.time()
        pool = result.pop("_pool", [])
        if result["status"] not in ("self_harm", "out_of_scope"):
            result["classification"] = self.classify(question)
            if profile or patient_docs:
                result["personal"] = health_profile.personal_notes(question, result, profile, patient_docs or [], pool)
        lap("explore_ms", t0)
        t0 = time.time()
        # Overview from ALL retrieved pages, written by the same model; only when a model wrote the answer.
        result["summary"] = None
        if (summary and result["status"] in ("answered", "emergency") and result.get("sources")
                and result.get("generator") not in (None, "mock", "verbatim")):
            result["summary"] = summarise(question, result["sources"], model=model,
                                          local_only=bool(result.get("local_only")), enable_checker=enable_checker)
        lap("summary_ms", t0)
        t0 = time.time()
        result["translation"] = None
        lang = result.get("language")
        todo = [s_ for s_ in result.get("sentences") or [] if s_.get("origin") in ("database", "combined", "wikipedia")]
        if translate and lang in ("hindi", "hinglish") and todo:
            out, provider = translate_sentences([s_["text"] for s_ in todo], lang, model=model, local_only=bool(result.get("local_only")))
            if out:
                for s_, t in zip(todo, out):
                    s_["translation"] = t
                result["translation"] = {"language": lang, "provider": provider}
            summ = [s_ for para in (result["summary"] or {}).get("paragraphs", []) for s_ in para]
            if summ and out:
                out_s, _ = translate_sentences([s_["text"] for s_ in summ], lang, model=model, local_only=bool(result.get("local_only")))
                for s_, t in zip(summ, out_s or []):
                    s_["translation"] = t
        lap("translation_ms", t0)
        # The model that actually wrote the answer (differs from `model` when the requested one was unavailable).
        result["model_used"] = used_model(result.get("generator"), model)
        lap("total_ms", start_time)
        return result

    def _ask_database(self, question, base, answered, retriever_type, top_k, model, link_mode,
                      enable_abstain, enable_checker, use_champion_lists, lap, feedback=None, profile=None) -> Dict[str, Any]:
        expanded_q, added_terms = self.hinglish_expander.expand_query(question)
        concept_groups = self.hinglish_expander.get_concept_groups(question)

        t0 = time.time()
        # Roman-script Hindi ("mujhe khansi hai") is outside what the multilingual model learned, so for Hindi /
        # Hinglish questions the dense side searches with the English reading too ("cough").
        dense_q = f"{question} {base['understood_as']}" if base.get("understood_as") else None
        if dense_q and base.get("language") == "hinglish":
            dense_q = base["understood_as"]
        results, sparse_res, dense_res, link_info, fb_info = self._retrieve(expanded_q, retriever_type, top_k, link_mode,
                                                                            use_champion_lists, feedback, profile, dense_q, concept_groups)
        lap("retrieval_ms", t0)
        pool = fb_info.pop("_pool", None)
        sources = [self._source(i, item) for i, item in enumerate(results, 1)]
        out = {
            **base,
            "_pool": pool or [],
            "expanded_query": expanded_q,
            "added_synonyms": added_terms,
            "sources": sources,
            "inspector": {
                "sparse_top5": [s["chunk"]["chunk_id"] for s in sparse_res[:5]],
                "dense_top5": [d["chunk"]["chunk_id"] for d in dense_res[:5]],
                "bm25_top5": fb_info.pop("bm25_top5", []),
                "fusion": fb_info.pop("fusion", None),
                "fused_top5": [s["chunk_id"] for s in sources[:5]],
                "link_analysis": link_info,
                "feedback": fb_info,
            },
        }

        t0 = time.time()
        decision = evaluate_abstention(question, results, added_terms=added_terms, concept_groups=concept_groups,
                                       dense_top_score=fb_info["first_dense_top"])
        lap("abstain_ms", t0)
        out["abstain"] = decision
        if enable_abstain and decision["should_abstain"]:
            # Not answerable from the database: offer Wikipedia only if the question is about health at all.
            scope = self.scope.check(question, fb_info["first_dense_top"])
            if not scope["in_scope"]:
                return self._out_of_scope(out, scope["reason"], scope)
            return {**out, "status": "abstained", "wikipedia_offer": self._wikipedia_offer(self._search_term(question))}
        offer = self._wikipedia_offer(self._search_term(question))

        t0 = time.time()
        sentences, provider = self._generate(question, results, model, "database", added_terms=added_terms, enable_checker=enable_checker)
        lap("generation_ms", t0)
        out["generator"] = provider
        if sentences is None:
            out["abstain"] = {**decision, "should_abstain": True, "reason": "LLM indicated insufficient reference evidence."}
            return {**out, "status": "abstained", "wikipedia_offer": offer}
        t0 = time.time()
        cited = sorted({c for sent in sentences for c in sent["citations"] if 1 <= c <= len(results)})
        related = self._related([results[c - 1] for c in cited])  # only what the answer actually used
        lap("related_ms", t0)
        return {**out, "status": answered, "sentences": sentences, "related": related}

    def _ask_memory(self, question, memory, base, answered, retriever_type, model, link_mode, enable_checker) -> Dict[str, Any]:
        """Prescription lines verbatim, then (if general knowledge is asked for) what the database knows about each medicine."""
        sources, sentences = [], []
        for doc in memory["sources"]:
            n = len(sources) + 1
            label = "report" if doc["kind"] == "report" else "prescription"
            text = "\n".join(line["text"] for line in doc["lines"])
            if doc["hidden"]:
                text += f"\n({doc['hidden']} more lines in this PDF are not shown)"
            sources.append({"n": n, "origin": doc["kind"], "url": None, "chunk_id": f"{label}_{doc['doc_id']}", "qa_id": None,
                            "question": f"Your {label}: {doc['filename']}" + (f" (added {time.strftime('%d %b %Y', time.localtime(doc['created']))})" if doc.get("created") else ""),
                            "text": text, "score": None,
                            "zone_scores": {}, "matched_terms": [], "sparse_rank": None, "dense_rank": None, "link": None})
            for line in doc["lines"]:
                sentences.append({"sentence_id": len(sentences) + 1, "text": line["text"], "raw_text": line["text"], "citations": [n],
                                  "is_valid_citation": True, "origin": doc["kind"], "note": line["note"],
                                  "support": {"supported": True, "badge": "verbatim", "reasons": ["Copied word for word from your PDF."]}})

        missing, provider, link_info = [], None, {}
        if memory["knowledge"] and config.SEND_DOCUMENTS_TO_LLM:
            return self._ask_memory_llm(question, memory, base, answered, retriever_type, model, link_mode, enable_checker,
                                        sources, sentences)
        if memory["knowledge"]:
            for med in memory["topics"][:5]:
                stems = set(tokenize(med))
                is_test = memory["topic_kind"] == "test"
                lookup = med if is_test else prescription.lookup_query(question, med)
                expanded, _ = self.hinglish_expander.expand_query(lookup)
                results, _, _, med_links, _ = self._retrieve(expanded, retriever_type, MAX_TOP_K, link_mode)
                # A passage counts only if it actually names this medicine or test.
                hits_ = [r for r in results if stems & set(tokenize(f"{r['chunk']['question']} {r['chunk']['text']}"))]
                if is_test:
                    hits_ = [r for r in hits_ if report.page_is_about(med, topic_of(r["chunk"]["question"]))]
                hits_ = hits_[:2]
                found = None
                if hits_:
                    found, provider = self._generate(lookup, hits_, model, "database", offset=len(sources),
                                                     enable_checker=enable_checker, local_only=True)
                if found:
                    link_info = med_links
                    for r in hits_:
                        sources.append(self._source(len(sources) + 1, r))
                    sentences.extend(found)
                else:
                    missing.append(med)

        offer = None
        if missing:
            offer = self._wikipedia_offer(missing[0] if memory["topic_kind"] == "test" else prescription.lookup_query(question, missing[0]))
        return {**base, "status": answered, "sentences": sentences, "sources": sources, "generator": provider or "verbatim",
                "missing_medicines": missing, "remarks": memory.get("remarks", []), "wikipedia_offer": offer, "expanded_query": question, "added_synonyms": [],
                "inspector": {"sparse_top5": [], "dense_top5": [], "fused_top5": [s["chunk_id"] for s in sources][:5], "link_analysis": link_info},
                "abstain": {"should_abstain": False, "reason": "Answered from the patient's own documents.", "metrics": {}}}

    def _memory_hits(self, question, memory, retriever_type, link_mode):
        """Database pages about each medicine / test the question is about. Returns (hits, missing, link_info)."""
        hits, missing, link_info, seen = [], [], {}, set()
        is_test = memory["topic_kind"] == "test"
        for med in memory["topics"][:5]:
            stems = set(tokenize(med))
            lookup = med if is_test else prescription.lookup_query(question, med)
            expanded, _ = self.hinglish_expander.expand_query(lookup)
            results, _, _, med_links, _ = self._retrieve(expanded, retriever_type, MAX_TOP_K, link_mode)
            # A passage counts only if it actually names this medicine or test.
            found = [r for r in results if stems & set(tokenize(f"{r['chunk']['question']} {r['chunk']['text']}"))]
            if is_test:
                found = [r for r in found if report.page_is_about(med, topic_of(r["chunk"]["question"]))]
            found = [r for r in found if r["chunk"]["chunk_id"] not in seen][:2]
            if not found:
                missing.append(med)
                continue
            seen.update(r["chunk"]["chunk_id"] for r in found)
            hits.extend(found)
            link_info = link_info or med_links
        return hits, missing, link_info

    def _ask_memory_llm(self, question, memory, base, answered, retriever_type, model, link_mode, enable_checker,
                        sources, sentences) -> Dict[str, Any]:
        """One grounded answer from the patient's own PDF lines [1..D] plus database pages [D+1..] (SEND_DOCUMENTS_TO_LLM).
        The PDF lines are still shown word for word first; the model's sentences follow and are fact-checked against
        the same pages, so a sentence about the patient's own value must match their PDF."""
        doc_items = [{"chunk": {"chunk_id": s["chunk_id"], "question": s["question"], "text": s["text"]}} for s in sources]
        hits, missing, link_info = self._memory_hits(question, memory, retriever_type, link_mode)
        provider = None
        if hits:
            found, provider = self._generate(question, doc_items + hits, model, "combined", enable_checker=enable_checker)
            if found:
                for r in hits:
                    sources.append(self._source(len(sources) + 1, r))
                sentences.extend(found)
            else:
                missing = list(dict.fromkeys(missing + memory["topics"][:5]))
        offer = None
        if missing:
            offer = self._wikipedia_offer(missing[0] if memory["topic_kind"] == "test" else prescription.lookup_query(question, missing[0]))
        return {**base, "status": answered, "sentences": sentences, "sources": sources, "generator": provider or "verbatim",
                "missing_medicines": missing, "remarks": memory.get("remarks", []), "wikipedia_offer": offer, "expanded_query": question, "added_synonyms": [],
                "inspector": {"sparse_top5": [], "dense_top5": [], "fused_top5": [s["chunk_id"] for s in sources][:5], "link_analysis": link_info},
                "abstain": {"should_abstain": False, "reason": "Answered from the patient's own documents and the HealthNest database.", "metrics": {}}}

    def _ask_wikipedia(self, question, wiki_query, base, answered, model, top_k, enable_checker, local_only) -> Dict[str, Any]:
        expanded, added = self.hinglish_expander.expand_query(wiki_query)
        out = {**base, "expanded_query": expanded, "added_synonyms": added, "wikipedia_query": wiki_query,
               "inspector": {"sparse_top5": [], "dense_top5": [], "fused_top5": [], "link_analysis": {}}}
        try:
            found = wikipedia.search(wiki_query, expanded, top_k)
        except wikipedia.WikipediaError as exc:
            return {**out, "status": "abstained", "abstain": {"should_abstain": True, "reason": str(exc), "metrics": {}}}
        results = found["results"]
        if found.get("suggestion"):
            out["wikipedia_suggestion"] = found["suggestion"]
            wiki_query = f"{wiki_query} {found['suggestion']}"  # the coverage check below uses the corrected words too
        sources = [self._source(i, r, "wikipedia") for i, r in enumerate(results, 1)]
        out.update(sources=sources, wikipedia_pages=found["pages"])
        out["inspector"]["fused_top5"] = [s["chunk_id"] for s in sources[:5]]
        # BM25 scores over a handful of pages are tiny (every page mentions the topic), so the corpus score
        # threshold does not apply here; term coverage still does.
        decision = evaluate_abstention(wiki_query, results, score_threshold=0.0,
                                       concept_groups=self.hinglish_expander.get_concept_groups(wiki_query))
        out["abstain"] = decision
        if decision["should_abstain"]:
            return {**out, "status": "abstained"}
        # With a prescription involved only the approved term is used, never the personal question.
        sentences, provider = self._generate(wiki_query if local_only else question, results, model, "wikipedia",
                                             added_terms=added, enable_checker=enable_checker, local_only=local_only)
        out["generator"] = provider
        if sentences is None:
            out["abstain"] = {**decision, "should_abstain": True, "reason": "The Wikipedia pages do not answer this question."}
            return {**out, "status": "abstained"}
        return {**out, "status": answered, "sentences": sentences}

    def search(self, query: str, retriever_type: str = "hybrid", top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieval-only search (no generation / abstention)."""
        self.initialize()
        if retriever_type not in RETRIEVER_TYPES:
            raise ValueError(f"Unknown retriever_type '{retriever_type}'. Choose from {RETRIEVER_TYPES}.")
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        expanded_q, _ = self.hinglish_expander.expand_query(query)
        lang = detect_language(query)
        view = self.hinglish_expander.english_view(query) if lang != "english" else None
        dense_q = (view if lang == "hinglish" else f"{query} {view}") if view else expanded_q

        if retriever_type == "sparse":
            return TfIdfRetriever(self.index).search(expanded_q, top_k=top_k)
        if retriever_type == "bm25":
            return BM25Retriever(self.index).search(expanded_q, top_k=top_k)
        if retriever_type == "dense":
            return self.dense_retriever.search(dense_q, top_k=top_k)
        if retriever_type == "rrf":
            candidates = max(top_k * 2, config.RRF_CANDIDATE_K)
            tfidf_res = TfIdfRetriever(self.index).search(expanded_q, top_k=candidates)
            bm25_res = BM25Retriever(self.index).search(expanded_q, top_k=candidates)
            return LexicalRRF().fuse(tfidf_res, bm25_res, top_k=top_k)
        sparse_res = TfIdfRetriever(self.index).search(expanded_q, top_k=top_k * 2)
        dense_res = self.dense_retriever.search(dense_q, top_k=top_k * 2)
        return HybridRetriever().fuse(sparse_res, dense_res, top_k=top_k, fusion_method="rrf")


    # Common searches shown first when they match (also make sense for patients typing one word).
    COMMON_SEARCHES = [
        "diabetes symptoms", "diabetes treatment and diet", "what is diabetes", "fever remedies and treatment",
        "stomach ache and acidity remedies", "headache relief and causes", "high blood pressure management",
        "insomnia and sleep remedies", "skin rash and itching relief", "paracetamol dosage", "amoxicillin side effects",
        "asthma symptoms and treatment", "stroke warning signs", "back pain relief", "knee pain causes",
        "thyroid symptoms", "anemia symptoms", "cholesterol diet", "kidney stones prevention", "migraine treatment",
        "dengue symptoms", "malaria symptoms", "pregnancy diet", "vitamin d deficiency", "heart attack symptoms",
    ]

    def suggest_queries(self, prefix: str, limit: int = 8) -> List[str]:
        """
        Type-ahead suggestions for the search box (backend/ir/suggest.py): every typed word must start a word
        of the suggestion, so whole sentences work ("what is dia", "back pa"); typos fall back to the closest
        spelling ("heomo"). Built once, then a few milliseconds per keystroke.
        """
        if not prefix or not prefix.strip():
            return []
        self.initialize()
        if getattr(self, "_suggest_index", None) is None:
            from backend.ir import suggest
            self._suggest_index = suggest.build(self.chunks, self.link_graph, self.hinglish_expander.term_map, self.COMMON_SEARCHES)
        return self._suggest_index.suggest(prefix, limit=limit, speller=self.speller)


# Singleton pipeline instance
_pipeline_instance = HealthNestPipeline()


def get_pipeline() -> HealthNestPipeline:
    return _pipeline_instance


def suggest(prefix: str, limit: int = 6) -> List[str]:
    return _pipeline_instance.suggest_queries(prefix, limit=limit)
