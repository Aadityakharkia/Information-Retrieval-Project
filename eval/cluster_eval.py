"""
eval/cluster_eval.py
K-Means++ vs. average-link HAC for the "Topic clusters" panel (backend/ir/clustering.py).

Run from the project root:  .venv/bin/python -m eval.cluster_eval
Writes eval/results/cluster_eval.json.

Setup (identical to the app): for each of the 120 BEIR queries (40 needs x English/Hinglish/Hindi,
eval/model_comparison/queries.json), the top 10 passages of Hybrid search (HealthNestPipeline.search) are
clustered with k = 2..5. K-Means uses the app's seed (42) for the main comparison and seeds 0..9 for stability.

Tests
  1. External agreement with MedQuAD question types read from passage titles ("What are the symptoms of X ?"
     -> symptoms): purity, NMI, ARI. Also ARI against the source answer (qa_id). A random baseline with the
     same cluster sizes shows what chance gives.
  2. Cluster hypothesis with the BEIR relevance labels: precision of the cluster holding the most relevant
     passages vs. precision of the whole top 10, and the share of relevant passages that cluster holds.
  3. Internal quality: silhouette with cosine distance on the same lnc vectors the clusterers use.
  4. Shape: singleton clusters, largest-cluster share, queries whose displayed labels repeat.
  5. Stability: mean pairwise ARI over K-Means seeds 0..9; ARI between the k=3 and k=4 partitions.
  7. Speed: clustering time per query (retrieval excluded).
  8. Tests 1-2 per language.
  (Test 6, a human rating of cluster labels, needs two raters and is not automated.)

Statistics: paired Wilcoxon signed-rank test over queries. The main metric, fixed before running, is NMI
against question type at the app's default k = 3; the other p-values are reported with a Bonferroni note.
"""

import itertools
import json
import random
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

import config
from backend.ir.clustering import _cosine, _lnc_vec, hac_cluster, kmeans_cluster
from eval.beir_benchmark import DEFAULT_QUERIES, build_dataset

OUTPUT = config.EVAL_RESULTS_DIR / "cluster_eval.json"
KS = (2, 3, 4, 5)
MAIN_K = config.KMEANS_DEFAULT_K
POOL = config.CLUSTER_POOL
SEEDS = range(10)
APP_SEED = 42

# MedQuAD title templates -> question type. Order matters (first match wins).
QTYPE_PATTERNS = [
    ("symptoms", r"^what are the (signs|symptoms)|symptom"),
    ("treatment", r"^what are the treatments|^how to treat|^what to do for|treatment|relief|remed"),
    ("genetics", r"genetic changes|inherited"),
    ("frequency", r"^how many people are affected"),
    ("research", r"^what research"),
    ("stages", r"^what are the stages"),
    ("risk", r"^who is at risk|\brisk\b"),
    ("outlook", r"^what is the outlook"),
    ("complications", r"^what are the complications"),
    ("diagnosis", r"^how to diagnose|diagnos"),
    ("prevention", r"^how to prevent|prevent"),
    ("causes", r"^what causes|\bcause"),
    ("information", r"^do you have information"),
    ("definition", r"^what is \(are\)|^what is "),
]


def question_type(title):
    t = title.strip().lower()
    for label, pattern in QTYPE_PATTERNS:
        if re.search(pattern, t):
            return label
    return "other"


def purity(clusters, labels):
    """Share of passages whose label is the majority label of their cluster."""
    groups = {}
    for c, l in zip(clusters, labels):
        groups.setdefault(c, []).append(l)
    return sum(Counter(g).most_common(1)[0][1] for g in groups.values()) / len(labels)


def best_cluster(clusters, relevant):
    """The cluster with the most relevant passages (ties: higher precision). Returns (precision, share of relevant)."""
    groups = {}
    for c, r in zip(clusters, relevant):
        groups.setdefault(c, []).append(r)
    n_rel = sum(relevant)
    best = max(groups.values(), key=lambda g: (sum(g), sum(g) / len(g)))
    return sum(best) / len(best), sum(best) / n_rel


def silhouette(vectors, clusters):
    k = len(set(clusters))
    if k < 2 or k >= len(clusters):
        return None
    n = len(vectors)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = max(0.0, 1.0 - _cosine(vectors[i], vectors[j]))
    return float(silhouette_score(dist, clusters, metric="precomputed"))


def partition(result, ids):
    """Cluster id per passage, in the order of `ids`."""
    a = result.get("assignments") or {}
    if not a:  # fall back to the cluster item lists
        for c in result.get("clusters", []):
            for it in c.get("items", []):
                a[it["chunk_id"] if isinstance(it, dict) else it] = c.get("cluster_id")
    return [a.get(i, -1) for i in ids]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.pstdev(xs), 4) if len(xs) > 1 else None


def paired(a, b):
    """Wilcoxon signed-rank on paired per-query values (None pairs dropped)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    diffs = [x - y for x, y in pairs]
    if len(pairs) < 6 or not any(diffs):
        return {"n": len(pairs), "p": None, "kmeans_better": sum(d > 0 for d in diffs), "hac_better": sum(d < 0 for d in diffs)}
    res = wilcoxon([x for x, _ in pairs], [y for _, y in pairs])
    return {"n": len(pairs), "p": float(res.pvalue), "kmeans_better": sum(d > 0 for d in diffs),
            "hac_better": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs)}


def run(pipeline=None):
    from backend.pipeline import get_pipeline

    pipeline = pipeline or get_pipeline()
    pipeline.initialize()
    needs = json.loads(DEFAULT_QUERIES.read_text())["answerable"]
    _, queries, qrels, meta = build_dataset(pipeline.chunks, needs)
    rng = random.Random(0)
    rows, label_coverage = [], Counter()

    for qid, text in queries.items():
        results = pipeline.search(text, retriever_type="hybrid", top_k=POOL)
        items = [r for r in results if _lnc_vec(f"{r['chunk']['question']} {r['chunk']['text']}")]
        ids = [r["chunk_id"] for r in items]
        if len(ids) < 3:
            continue
        titles = [r["chunk"]["question"] for r in items]
        qtypes = [question_type(t) for t in titles]
        label_coverage.update(qtypes)
        answers = [r["chunk"].get("qa_id") or r["chunk_id"] for r in items]
        relevant = [1 if qrels[qid].get(i, 0) >= 1 else 0 for i in ids]
        vectors = [_lnc_vec(f"{r['chunk']['question']} {r['chunk']['text']}") for r in items]
        row = {"qid": qid, "language": meta[qid]["language"], "n": len(ids), "relevant_in_top": sum(relevant),
               "top_precision": sum(relevant) / len(ids), "qtypes_in_top": len(set(qtypes)), "by_k": {}}

        for k in KS:
            entry = {}
            for method in ("kmeans", "hac"):
                t0 = time.perf_counter()
                out = kmeans_cluster(items, k=k, seed=APP_SEED) if method == "kmeans" else hac_cluster(items, k=k)
                ms = (time.perf_counter() - t0) * 1000
                part = partition(out, ids)
                sizes = Counter(part)
                m = {
                    "purity": purity(part, qtypes),
                    "nmi": normalized_mutual_info_score(qtypes, part),
                    "ari": adjusted_rand_score(qtypes, part),
                    "ari_answer": adjusted_rand_score(answers, part),
                    "silhouette": silhouette(vectors, part),
                    "singletons": sum(1 for s in sizes.values() if s == 1),
                    "largest_share": max(sizes.values()) / len(part),
                    "ms": ms,
                }
                if sum(relevant):
                    m["best_precision"], m["best_recall_share"] = best_cluster(part, relevant)
                if k == MAIN_K and method == "kmeans":
                    runs = [partition(kmeans_cluster(items, k=k, seed=s), ids) for s in SEEDS]
                    m["seed_stability_ari"] = statistics.fmean(adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2))
                entry[method] = m
                entry.setdefault("_parts", {})[method] = part
            # Random baseline: K-Means' cluster sizes, shuffled assignment.
            shuffled = entry["_parts"]["kmeans"][:]
            rng.shuffle(shuffled)
            entry["random"] = {"purity": purity(shuffled, qtypes), "nmi": normalized_mutual_info_score(qtypes, shuffled),
                               "ari": adjusted_rand_score(qtypes, shuffled)}
            if sum(relevant):
                entry["random"]["best_precision"], entry["random"]["best_recall_share"] = best_cluster(shuffled, relevant)
            row["by_k"][k] = entry

        for method in ("kmeans", "hac"):  # robustness to k: how much do k=3 and k=4 agree?
            row["by_k"][MAIN_K][method]["k3_k4_ari"] = adjusted_rand_score(
                row["by_k"][3]["_parts"][method], row["by_k"][4]["_parts"][method])
        for k in KS:
            row["by_k"][k].pop("_parts")

        # Displayed labels (what the panel shows), at the default k.
        for method in ("kmeans", "hac"):
            shown = pipeline.cluster(text, retriever_type="hybrid", k=MAIN_K, method=method)
            labels = [c["label"] for c in shown["clusters"]]
            row["by_k"][MAIN_K][method]["duplicate_labels"] = len(labels) != len(set(labels))
            row["by_k"][MAIN_K][method]["empty_labels"] = sum(1 for l in labels if not l.strip())
        rows.append(row)

    return summarise(rows, label_coverage)


def summarise(rows, label_coverage):
    def col(k, method, metric, subset=rows):
        return [r["by_k"][k][method].get(metric) for r in subset]

    metrics = ["purity", "nmi", "ari", "ari_answer", "silhouette", "singletons", "largest_share", "best_precision",
               "best_recall_share", "ms"]
    by_k = {}
    for k in KS:
        by_k[k] = {}
        for method in ("kmeans", "hac", "random"):
            by_k[k][method] = {m: {"mean": mean(col(k, method, m)), "sd": sd(col(k, method, m))}
                               for m in metrics if any(v is not None for v in col(k, method, m))}
        by_k[k]["wilcoxon"] = {m: paired(col(k, "kmeans", m), col(k, "hac", m))
                               for m in ["purity", "nmi", "ari", "ari_answer", "silhouette", "best_precision", "best_recall_share"]}
        # Picking the "best" cluster inflates precision even for random clusters, so each method is also
        # tested against the random baseline with the same cluster sizes.
        by_k[k]["vs_random"] = {meth: {m: paired(col(k, meth, m), col(k, "random", m))
                                       for m in ["nmi", "ari", "best_precision", "best_recall_share"]}
                                for meth in ("kmeans", "hac")}

    main = by_k[MAIN_K]
    with_rel = [r for r in rows if r["relevant_in_top"]]
    extra = {
        "top10_precision_mean": mean([r["top_precision"] for r in with_rel]),
        "queries_with_relevant_in_top10": len(with_rel),
        "kmeans_seed_stability_ari": {"mean": mean(col(MAIN_K, "kmeans", "seed_stability_ari")),
                                      "sd": sd(col(MAIN_K, "kmeans", "seed_stability_ari"))},
        "k3_k4_ari": {m: mean(col(MAIN_K, m, "k3_k4_ari")) for m in ("kmeans", "hac")},
        "duplicate_label_queries": {m: sum(bool(x) for x in col(MAIN_K, m, "duplicate_labels")) for m in ("kmeans", "hac")},
        "empty_labels": {m: sum(col(MAIN_K, m, "empty_labels")) for m in ("kmeans", "hac")},
    }
    languages = {}
    for lang in ("en", "hinglish", "hindi"):
        sub = [r for r in rows if r["language"] == lang]
        languages[lang] = {"n": len(sub)}
        for m in ("nmi", "ari", "best_precision"):
            languages[lang][m] = {meth: mean(col(MAIN_K, meth, m, sub)) for meth in ("kmeans", "hac", "random")}
            languages[lang][m]["p"] = paired(col(MAIN_K, "kmeans", m, sub), col(MAIN_K, "hac", m, sub))["p"]
    tests_run = 7  # purity, nmi, ari, ari_answer, silhouette, best_precision, best_recall_share at the main k
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "setup": {"queries": len(rows), "retriever": "hybrid", "pool": POOL, "ks": list(KS), "main_k": MAIN_K,
                  "kmeans_app_seed": APP_SEED, "stability_seeds": len(SEEDS), "representation": "lnc vectors of title + text (as in the app)",
                  "main_metric": "NMI against MedQuAD question type at k = 3 (fixed before running)",
                  "bonferroni_alpha": round(0.05 / tests_run, 4),
                  "not_automated": "Test 6 (human rating of cluster labels) needs two raters."},
        "question_type_label_coverage": dict(label_coverage.most_common()),
        "by_k": by_k,
        "main": {"k": MAIN_K, **main},
        "extra": extra,
        "languages": languages,
        "per_query_main": [{"qid": r["qid"], "language": r["language"], "relevant_in_top": r["relevant_in_top"],
                            "qtypes_in_top": r["qtypes_in_top"],
                            "kmeans_nmi": round(r["by_k"][MAIN_K]["kmeans"]["nmi"], 4),
                            "hac_nmi": round(r["by_k"][MAIN_K]["hac"]["nmi"], 4)} for r in rows],
    }


def main():
    import logging
    import os
    import sys
    # Python randomises string hashing per process, which reorders ties (set/dict iteration) in retrieval and
    # clustering and moves the results slightly between runs. Re-run once with a fixed hash seed.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "eval.cluster_eval", *sys.argv[1:]], {**os.environ, "PYTHONHASHSEED": "0"})
    logging.disable(logging.WARNING)
    summary = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    m = summary["main"]
    print(f"{summary['setup']['queries']} queries, k = {m['k']}  ->  {OUTPUT}")
    for metric in ("purity", "nmi", "ari", "best_precision", "silhouette", "singletons", "ms"):
        row = [m[meth].get(metric, {}).get("mean") for meth in ("kmeans", "hac", "random")]
        p = m["wilcoxon"].get(metric, {}).get("p")
        print(f"  {metric:16} kmeans={row[0]}  hac={row[1]}  random={row[2]}  p={p}")


if __name__ == "__main__":
    main()
