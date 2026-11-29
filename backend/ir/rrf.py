"""Reciprocal Rank Fusion of TF-IDF cosine and BM25 result lists.

Cormack, Clarke & Buettcher (SIGIR 2009): score(d) = sum(1 / (c + rank(d))).
Ranks are one-based; a missing document contributes zero. Raw scores are kept
for inspection, never added or averaged. The rank constant c is not top_k.
"""
import config


class LexicalRRF:
    def __init__(self, rank_constant=None):
        self.rank_constant = config.RRF_K if rank_constant is None else rank_constant
        if self.rank_constant < 0:
            raise ValueError("RRF rank constant must be non-negative")

    def fuse(self, tfidf_results, bm25_results, top_k=5):
        documents = {}
        for name, results in (("tfidf", tfidf_results), ("bm25", bm25_results)):
            seen = set()
            for rank, item in enumerate(results, 1):
                cid = item["chunk_id"]
                if cid in seen:
                    continue
                seen.add(cid)
                entry = documents.setdefault(cid, {
                    "chunk_id": cid, "chunk": item["chunk"], "rrf_score": 0.0,
                    "tfidf_rank": None, "bm25_rank": None, "tfidf_score": None, "bm25_score": None,
                    "matched_terms": set(),
                })
                entry[f"{name}_rank"] = rank
                entry[f"{name}_score"] = item["score"]
                entry["rrf_score"] += 1.0 / (self.rank_constant + rank)
                entry["matched_terms"].update(item.get("matched_terms", []))
        ordered = sorted(documents.values(), key=lambda d: (-d["rrf_score"], min(d["tfidf_rank"] or float("inf"), d["bm25_rank"] or float("inf")), d["chunk_id"]))
        output = []
        for rank, entry in enumerate(ordered[:max(0, top_k)], 1):
            output.append({**entry, "rank": rank, "rrf_rank": rank, "score": entry["rrf_score"],
                           "sparse_rank": entry["tfidf_rank"], "dense_rank": None,
                           "matched_terms": sorted(entry["matched_terms"]),
                           "zone_scores": {"tfidf": entry["tfidf_score"], "bm25": entry["bm25_score"]}})
        return output
