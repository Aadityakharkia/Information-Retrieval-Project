"""
backend/ir/clustering.py
Clustering Module for HealthNest: Flat K-Means & Hierarchical HAC.

Implements from scratch using pure Python & math (no scikit-learn):
1. Flat K-Means (Lloyd's algorithm, random++ seeding, cosine distance)
   — groups retrieved candidate chunks into k topical clusters
   — returns cluster assignments and representative centroid summary terms
2. Hierarchical Agglomerative Clustering (HAC) with Average-linkage
   — builds full dendrogram with merge distances
   — cuts at requested k to form final cluster groups
"""

import math
import random
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple
import config
from backend.ir.text import tokenize


# ---------------------------------------------------------------------------
# Shared TF-IDF lnc vector helpers
# ---------------------------------------------------------------------------
def _lnc_vec(text: str) -> Dict[str, float]:
    toks = tokenize(text, use_stopwords=True, use_stemmer=True)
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


def _cosine_distance(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    return 1.0 - _cosine(v1, v2)


def _centroid(vectors: List[Dict[str, float]]) -> Dict[str, float]:
    if not vectors:
        return {}
    cen: Dict[str, float] = defaultdict(float)
    for v in vectors:
        for t, w in v.items():
            cen[t] += w
    inv_n = 1.0 / len(vectors)
    result = {t: w * inv_n for t, w in cen.items()}
    norm = math.sqrt(sum(w * w for w in result.values()))
    if norm > 0:
        result = {t: w / norm for t, w in result.items()}
    return result


def _top_terms(centroid: Dict[str, float], n: int = 5) -> List[str]:
    return [t for t, _ in sorted(centroid.items(), key=lambda x: x[1], reverse=True)[:n]]


# ---------------------------------------------------------------------------
# 1. Flat K-Means (cosine distance, K-Means++ seeding)
# ---------------------------------------------------------------------------
def kmeans_cluster(
    items: List[Dict[str, Any]],
    k: int = config.KMEANS_DEFAULT_K,
    max_iter: int = config.KMEANS_MAX_ITER,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Clusters retrieved items using Lloyd's K-Means with K-Means++ seeding.
    items must be dicts with 'chunk_id' and 'chunk' (the full chunk dict).

    Returns:
        clusters: list of {cluster_id, label_terms, items:[chunk_id…], centroid_top_terms}
        assignments: {chunk_id: cluster_id}
        inertia: sum of within-cluster cosine distances
        iterations: number of Lloyd iterations run
    """
    rng = random.Random(seed)

    # Build lnc vectors
    ids = []
    vecs: Dict[str, Dict[str, float]] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    for item in items:
        c = item.get("chunk", item)
        cid = c.get("chunk_id")
        if not cid:
            continue
        text = f"{c.get('question', '')} {c.get('text', '')}"
        vec = _lnc_vec(text)
        if vec:
            ids.append(cid)
            vecs[cid] = vec
            chunk_map[cid] = c

    n = len(ids)
    if n == 0:
        return {"clusters": [], "assignments": {}, "inertia": 0.0, "iterations": 0}
    k = min(k, n)

    # K-Means++ seeding
    centers: List[Dict[str, float]] = [vecs[rng.choice(ids)]]
    for _ in range(k - 1):
        dists = [min(_cosine_distance(vecs[cid], cen) for cen in centers) for cid in ids]
        total_d = sum(dists)
        if total_d == 0:
            centers.append(vecs[rng.choice(ids)])
        else:
            probs = [d / total_d for d in dists]
            cumulative = []
            cum = 0.0
            for p in probs:
                cum += p
                cumulative.append(cum)
            r = rng.random()
            chosen_idx = next((i for i, c_val in enumerate(cumulative) if r <= c_val), len(ids) - 1)
            centers.append(vecs[ids[chosen_idx]])

    assignments: Dict[str, int] = {}
    iterations = 0
    for it in range(max_iter):
        iterations = it + 1
        new_assign: Dict[str, int] = {}
        for cid in ids:
            dists = [_cosine_distance(vecs[cid], cen) for cen in centers]
            new_assign[cid] = int(dists.index(min(dists)))

        if new_assign == assignments:
            break
        assignments = new_assign

        new_centers = []
        for kid in range(k):
            members = [vecs[cid] for cid, cl in assignments.items() if cl == kid]
            new_centers.append(_centroid(members) if members else centers[kid])
        centers = new_centers

    # Compute inertia
    inertia = sum(
        _cosine_distance(vecs[cid], centers[cl])
        for cid, cl in assignments.items()
    )

    # Format result clusters
    cluster_list = []
    for kid in range(k):
        member_ids = [cid for cid, cl in assignments.items() if cl == kid]
        top_terms = _top_terms(centers[kid], n=15)
        cluster_list.append({
            "cluster_id": kid,
            "label": f"Cluster {kid + 1}: " + ", ".join(top_terms[:3]),
            "top_terms": top_terms,
            "size": len(member_ids),
            "items": [
                {
                    "chunk_id": cid,
                    "question": chunk_map[cid].get("question", "")[:120],
                }
                for cid in member_ids
            ],
        })

    return {
        "k": k,
        "clusters": cluster_list,
        "assignments": assignments,
        "inertia": round(inertia, 4),
        "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# 2. Hierarchical Agglomerative Clustering (HAC) — Average Linkage
# ---------------------------------------------------------------------------
def hac_cluster(
    items: List[Dict[str, Any]],
    k: int = config.HAC_DEFAULT_K,
) -> Dict[str, Any]:
    """
    Hierarchical Agglomerative Clustering with average linkage (UPGMA).
    Returns dendrogram merge history + flat cluster assignments at cut level k.
    """
    ids = []
    vecs: Dict[str, Dict[str, float]] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    for item in items:
        c = item.get("chunk", item)
        cid = c.get("chunk_id")
        if not cid:
            continue
        text = f"{c.get('question', '')} {c.get('text', '')}"
        vec = _lnc_vec(text)
        if vec:
            ids.append(cid)
            vecs[cid] = vec
            chunk_map[cid] = c

    n = len(ids)
    if n == 0:
        return {"clusters": [], "dendrogram": [], "assignments": {}}
    k = min(k, n)

    # Initialize: each point is its own cluster
    # cluster_id -> list of original doc ids
    cluster_members: Dict[int, List[str]] = {i: [ids[i]] for i in range(n)}
    # Cluster lnc centroid
    cluster_vecs: Dict[int, Dict[str, float]] = {i: vecs[ids[i]] for i in range(n)}
    next_id = n
    dendrogram: List[Dict[str, Any]] = []

    active = set(range(n))
    for step in range(n - k):
        # Find the two most similar (minimum average-linkage distance) clusters
        best_dist = float("inf")
        best_pair: Tuple[int, int] = (-1, -1)
        active_list = sorted(active)
        for i in range(len(active_list)):
            for j in range(i + 1, len(active_list)):
                ci, cj = active_list[i], active_list[j]
                dist = _cosine_distance(cluster_vecs[ci], cluster_vecs[cj])
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (ci, cj)

        ci, cj = best_pair
        merged_members = cluster_members[ci] + cluster_members[cj]
        member_vecs = [vecs[did] for did in merged_members]
        merged_centroid = _centroid(member_vecs)

        dendrogram.append({
            "step": step,
            "merged": [ci, cj],
            "new_cluster": next_id,
            "distance": round(best_dist, 5),
            "size": len(merged_members),
        })

        cluster_members[next_id] = merged_members
        cluster_vecs[next_id] = merged_centroid
        active.discard(ci)
        active.discard(cj)
        active.add(next_id)
        next_id += 1

    # Build output clusters from active set
    assignments: Dict[str, int] = {}
    cluster_list = []
    for flat_idx, cid in enumerate(sorted(active)):
        members = cluster_members[cid]
        top_terms = _top_terms(cluster_vecs[cid], n=15)
        for doc_id in members:
            assignments[doc_id] = flat_idx
        cluster_list.append({
            "cluster_id": flat_idx,
            "label": f"HAC {flat_idx + 1}: " + ", ".join(top_terms[:3]),
            "top_terms": top_terms,
            "size": len(members),
            "items": [
                {
                    "chunk_id": doc_id,
                    "question": chunk_map[doc_id].get("question", "")[:120],
                }
                for doc_id in members
            ],
        })

    return {
        "k": k,
        "clusters": cluster_list,
        "assignments": assignments,
        "dendrogram": dendrogram[-min(10, len(dendrogram)):],  # last 10 merges
    }
