"""Evaluate HealthNest rankings using the official BEIR evaluation library.

python -m eval.beir_benchmark --stage all
Stages: prepare (export inputs), collect (also save rankings), evaluate (saved runs).
Neither preparing nor collecting substitutes custom metrics for BEIR.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import math
from pathlib import Path
import time

import config

LANGUAGES = ("en", "hinglish", "hindi")
RETRIEVERS = ("sparse", "bm25", "dense", "hybrid", "rrf")
DEFAULT_OUTPUT = config.EVAL_DIR / "beir"
DEFAULT_QUERIES = config.EVAL_DIR / "model_comparison" / "queries.json"
SUMMARY_PATH = config.EVAL_RESULTS_DIR / "beir_summary.json"
LOG = logging.getLogger(__name__)
LIMITATIONS = [
    "This is a HealthNest corpus benchmark evaluated with BEIR, not a score on an official external BEIR dataset.",
    "Queries were AI-assisted; relevance grades are title-derived proxies: 2 = matching condition and intent; 1 = condition only. Human review is needed.",
    "Every chunk of a judged title inherits its grade; individual passages may not contain the answer. Recall is passage-level, not title-level.",
    "Only answerable queries are evaluated. These metrics do not measure answer truth, citation quality, abstention, or clinical safety.",
    "Bare retrieval is compared; patient data, LLMs, web search, Rocchio feedback and PageRank/HITS reranking are not used.",
    "nDCG/MAP follow BEIR/trec_eval conventions; these scores are not interchangeable with the previous custom exponential-gain nDCG report.",
]


class BenchmarkError(ValueError):
    pass


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_id(value):
    return isinstance(value, str) and bool(value) and not any(c.isspace() for c in value)


def build_dataset(chunks, needs, languages=LANGUAGES):
    """Convert existing title judgments to BEIR passage qrels without relabeling."""
    corpus, by_title = {}, {}
    for chunk in chunks:
        cid = chunk.get("chunk_id")
        if not _valid_id(cid) or cid in corpus:
            raise BenchmarkError("Corpus document IDs must be unique, nonempty strings without whitespace.")
        title, text = chunk.get("question"), chunk.get("text")
        if not isinstance(title, str) or not isinstance(text, str):
            raise BenchmarkError(f"Document {cid} is missing its title/text.")
        corpus[cid] = {"title": title, "text": text}
        by_title.setdefault(title, []).append(cid)
    if not corpus or not needs:
        raise BenchmarkError("Benchmark corpus and answerable queries must not be empty.")
    queries, qrels, metadata = {}, {}, {}
    for need in needs:
        judgments = need.get("relevant_titles")
        if not _valid_id(need.get("id")) or not isinstance(judgments, dict):
            raise BenchmarkError("Every need must have an ID and relevant_titles judgments.")
        relevant = {}
        for title, grade in judgments.items():
            if type(grade) is not int or grade < 0:
                raise BenchmarkError("Relevance grades must be nonnegative integers.")
            if grade == 0:
                continue
            if title not in by_title:
                raise BenchmarkError(f"Judged title not found in current corpus: {title}")
            relevant.update({cid: grade for cid in by_title[title]})
        if not relevant:
            raise BenchmarkError(f"Query need {need['id']} has no relevant corpus passages.")
        for language in languages:
            qid = f"q:{need['id']}:{language}"
            text = need.get(language)
            if qid in queries or not isinstance(text, str) or not text.strip():
                raise BenchmarkError(f"Duplicate query ID or missing {language} query for {need['id']}.")
            queries[qid], qrels[qid] = text.strip(), dict(relevant)
            metadata[qid] = {"need_id": need["id"], "language": language, "intent": need.get("intent")}
    return corpus, queries, qrels, metadata


def export_dataset(directory, corpus, queries, qrels, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    files = {"corpus": directory / "corpus.jsonl", "queries": directory / "queries.jsonl", "qrels": directory / "qrels" / "test.tsv"}
    for name, values in (("corpus", corpus), ("queries", queries)):
        with files[name].open("w", encoding="utf-8") as handle:
            for identifier, value in values.items():
                row = {"_id": identifier, **value} if name == "corpus" else {"_id": identifier, "text": value}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    files["qrels"].parent.mkdir(exist_ok=True)
    with files["qrels"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["query-id", "corpus-id", "score"])
        for qid, rels in qrels.items():
            writer.writerows((qid, cid, grade) for cid, grade in rels.items())
    _write_json(directory / "query_metadata.json", metadata)
    normalized_titles = {" ".join(d["title"].split()).casefold() for d in corpus.values()}
    manifest = {"dataset": "healthnest_multilingual_graded", "corpus_size": len(corpus), "query_count": len(queries),
                "queries_by_language": {lang: sum(m["language"] == lang for m in metadata.values()) for lang in LANGUAGES},
                "queries_identical_to_corpus_title": sum(" ".join(q.split()).casefold() in normalized_titles for q in queries.values()),
                "sha256": {name: _hash(path) for name, path in files.items()}, "limitations": LIMITATIONS}
    _write_json(directory / "manifest.json", manifest)
    return manifest


class HealthNestSearch:
    """BEIR's search(corpus, queries, top_k, score_function) interface for the app."""
    def __init__(self, pipeline, retriever):
        if retriever not in RETRIEVERS:
            raise BenchmarkError(f"Unknown retriever: {retriever}")
        self.pipeline, self.retriever = pipeline, retriever

    def search(self, corpus, queries, top_k, score_function=None, **kwargs):
        if not 1 <= top_k <= 10:
            raise BenchmarkError("HealthNest exposes up to 10 results. Choose cutoffs between 1 and 10.")
        results, durations = {}, []
        for index, (qid, query) in enumerate(queries.items(), 1):
            started = time.perf_counter()
            hits = self.pipeline.search(query, retriever_type=self.retriever, top_k=top_k)
            durations.append((time.perf_counter() - started) * 1000)
            seen = set()
            results[qid] = {}
            for hit in hits:
                cid = hit["chunk_id"]
                if cid not in corpus:
                    raise BenchmarkError(f"Retriever returned a document outside the benchmark corpus: {cid}")
                if cid in seen:
                    continue
                seen.add(cid)
                # Strict ordinal scores preserve app tie order under trec_eval's own tie-breaking.
                results[qid][cid] = float(top_k - len(results[qid]))
            if len(results[qid]) > top_k:
                raise BenchmarkError("Retriever returned more documents than requested.")
            if index % 20 == 0 or index == len(queries):
                LOG.info("%s: %d/%d queries", self.retriever, index, len(queries))
        ordered = sorted(durations)
        self.timings = {"mean_ms": round(sum(durations) / len(durations), 3),
                        "p50_ms": round(ordered[len(ordered) // 2], 3), "max_ms": round(max(durations), 3)} if durations else {}
        return results


def load_beir():
    try:
        from beir.retrieval.evaluation import EvaluateRetrieval
        return EvaluateRetrieval
    except ImportError as exc:
        raise BenchmarkError("BEIR evaluation dependencies are unavailable. Run `make benchmark-install`, then `make benchmark-evaluate`. No BEIR metrics have been calculated.") from exc


def validate_runs(qrels, runs, corpus_ids=None):
    if set(runs) != set(qrels):
        raise BenchmarkError("A saved run must contain every judged query, including queries with no hits.")
    for qid, hits in runs.items():
        if not isinstance(hits, dict) or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in hits.values()):
            raise BenchmarkError(f"Invalid scores in saved run for {qid}.")
        if corpus_ids is not None and not set(hits) <= corpus_ids:
            raise BenchmarkError(f"Unknown document ID in saved run for {qid}.")


def beir_metrics(evaluator, qrels, results, cutoffs):
    """Official BEIR metrics, with zero-hit queries kept in the denominator."""
    validate_runs(qrels, results)
    keys = [f"{name}@{k}" for name in ("NDCG", "MAP", "Recall", "P", "MRR") for k in cutoffs]
    nonempty = {qid: results[qid] for qid in qrels if results[qid]}
    if not nonempty:
        return {key: 0.0 for key in keys}
    selected = {qid: qrels[qid] for qid in nonempty}
    standard = evaluator.evaluate(selected, {qid: dict(hits) for qid, hits in nonempty.items()}, cutoffs, ignore_identical_ids=False)
    reciprocal = evaluator.evaluate_custom(selected, nonempty, cutoffs, metric="mrr")
    metrics = {key: value for group in (*standard, reciprocal) for key, value in group.items()}
    if not set(keys) <= metrics.keys():
        raise BenchmarkError("The installed BEIR version returned an unexpected metric schema.")
    weight = len(nonempty) / len(qrels)
    return {key: round(float(metrics[key]) * weight, 5) for key in keys}


def _package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def retrieval_settings():
    return {"dense_model": config.DENSE_MODEL_NAME, "rrf_rank_constant": config.RRF_K,
            "lexical_rrf_candidate_k": config.RRF_CANDIDATE_K, "bm25_k1": config.BM25_K1,
            "bm25_b": config.BM25_B, "zone_weights": config.ZONE_WEIGHTS,
            "stemming": config.USE_PORTER_STEMMER, "stop_words": config.USE_STOP_WORDS,
            "pipeline": "HealthNestPipeline.search", "link_analysis": False,
            "profile": False, "feedback": False}


def evaluate_saved(output, cutoffs, retrievers, summary_path):
    evaluator = load_beir()
    dataset = output / "dataset"
    manifest = json.loads((dataset / "manifest.json").read_text())
    paths = {"corpus": dataset / "corpus.jsonl", "queries": dataset / "queries.jsonl", "qrels": dataset / "qrels" / "test.tsv"}
    if any(_hash(path) != manifest["sha256"][name] for name, path in paths.items()):
        raise BenchmarkError("Dataset fingerprint changed. Recollect runs before evaluating.")
    corpus_ids = {json.loads(line)["_id"] for line in paths["corpus"].read_text().splitlines()}
    metadata = json.loads((dataset / "query_metadata.json").read_text())
    qrels = {}
    with paths["qrels"].open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    summary = {"status": "complete", "framework": "BEIR", "beir_version": _package_version("beir"),
               "pytrec_eval_version": _package_version("pytrec-eval-terrier"), "created_at": datetime.now(timezone.utc).isoformat(),
               "dataset": manifest, "cutoffs": cutoffs, "retrieval_eval": {}}
    for retriever in retrievers:
        saved = json.loads((output / "runs" / f"{retriever}.json").read_text())
        if saved["dataset_sha256"] != manifest["sha256"] or max(cutoffs) > saved["depth"]:
            raise BenchmarkError(f"Saved {retriever} run has different inputs or insufficient depth. Recollect it.")
        runs = saved["results"]
        validate_runs(qrels, runs, corpus_ids)
        metrics = {"overall": beir_metrics(evaluator, qrels, runs, cutoffs)}
        for lang in LANGUAGES:
            selected = {qid: rels for qid, rels in qrels.items() if metadata[qid]["language"] == lang}
            if selected:
                metrics[lang] = beir_metrics(evaluator, selected, {qid: runs[qid] for qid in selected}, cutoffs)
        metrics.update(queries_without_hits=sum(not r for r in runs.values()), latency=saved["latency"],
                       retrieval_settings=saved.get("retrieval_settings", {}))
        summary["retrieval_eval"][retriever] = metrics
    _write_json(output / "summary.json", summary)
    columns = ["NDCG@10", "MAP@10", "Recall@10", "P@10", "MRR@10"] if 10 in cutoffs else list(next(iter(summary["retrieval_eval"].values()))["overall"])
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["retriever", "language", *columns])
        for retriever, groups in summary["retrieval_eval"].items():
            for lang in ("overall", *LANGUAGES):
                if lang in groups:
                    writer.writerow([retriever, lang, *(groups[lang][key] for key in columns)])
    lines = ["# HealthNest BEIR evaluation", "", f"{manifest['query_count']} queries · {manifest['corpus_size']} passages", "",
             "| Retriever | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for retriever, values in summary["retrieval_eval"].items():
        lines.append("| " + retriever + " | " + " | ".join(f"{values['overall'][key]:.5f}" for key in columns) + " |")
    lines.extend(["", "## Protocol and limitations", "", *("- " + line for line in LIMITATIONS)])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(summary_path, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "collect", "evaluate"), default="all")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3, 5, 10])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cutoffs = sorted(set(args.k_values))
    if not cutoffs or cutoffs[0] < 1 or cutoffs[-1] > 10:
        parser.error("Cutoffs must be between 1 and 10 (HealthNest's retrieval limit).")
    try:
        if args.stage in ("all", "prepare", "collect"):
            if args.stage == "all":
                load_beir()  # fail before expensive retrieval when evaluation dependencies are missing
            from backend.pipeline import HealthNestPipeline
            pipeline = HealthNestPipeline()
            pipeline.initialize()
            data = json.loads(args.queries.read_text(encoding="utf-8"))
            corpus, queries, qrels, metadata = build_dataset(pipeline.chunks, data["answerable"])
            manifest = export_dataset(args.output / "dataset", corpus, queries, qrels, metadata)
            LOG.info("Exported %d queries and %d passages", len(queries), len(corpus))
            if args.stage != "prepare":
                for retriever in dict.fromkeys(args.retrievers):
                    adapter = HealthNestSearch(pipeline, retriever)
                    runs = adapter.search(corpus, queries, max(cutoffs))
                    _write_json(args.output / "runs" / f"{retriever}.json", {"retriever": retriever, "depth": max(cutoffs),
                                "dataset_sha256": manifest["sha256"], "retrieval_settings": retrieval_settings(),
                                "score_semantics": "strict ordinal scores preserving app ranking", "latency": adapter.timings, "results": runs})
                    LOG.info("Saved %s rankings", retriever)
                if args.stage == "collect":
                    _write_json(args.output / "collection.json", {"status": "rankings_collected_metrics_pending", "framework": "BEIR", "dataset": manifest, "retrievers": args.retrievers, "cutoffs": cutoffs})
        if args.stage in ("all", "evaluate"):
            summary = evaluate_saved(args.output, cutoffs, args.retrievers, args.summary)
            LOG.info("BEIR evaluation complete: %s", args.summary)
            for name, scores in summary["retrieval_eval"].items():
                LOG.info("%s: %s", name, scores["overall"])
    except (BenchmarkError, OSError, KeyError, json.JSONDecodeError) as exc:
        LOG.error("Benchmark did not finish: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
