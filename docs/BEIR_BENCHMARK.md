# BEIR benchmarking

This integration uses the official [BEIR](https://github.com/beir-cellar/beir)
`EvaluateRetrieval.evaluate` and `evaluate_custom(..., metric="mrr")` APIs.
The existing benchmark and historical numbers remain available unchanged. No UI
change or claim-verification counter is involved: retrieval quality is a different
measurement from whether a web claim is supported.

## Run

From the project root:

```sh
make benchmark-install
make benchmark
```

The optional `requirements-benchmark.txt` pins BEIR 2.2.0, which brings its
`pytrec-eval-terrier` metric backend. This dependency is not required to serve
HealthNest. Package downloads require network access. There is no substitute
metric implementation silently used when BEIR cannot be imported.

When model files are already cached, set `HF_HUB_OFFLINE=1` to avoid model-network
lookups. No LLM key, Google, SearXNG, or patient memory is used by this benchmark.

If BEIR cannot yet be installed, `make benchmark-collect` exports the dataset and
saves all five retrieval runs without reporting metric scores. After installation,
`make benchmark-evaluate` evaluates those saved runs without repeating retrieval.
Only a successful evaluation publishes `eval/results/beir_summary.json`.

Useful options:

```sh
.venv/bin/python -m eval.beir_benchmark --stage prepare
.venv/bin/python -m eval.beir_benchmark --retrievers sparse bm25 rrf
.venv/bin/python -m eval.beir_benchmark --k-values 1 5 10
.venv/bin/python -m eval.beir_benchmark --output /tmp/healthnest-beir --summary /tmp/healthnest-beir-summary.json
```

Cutoffs must be from 1 to 10, matching the application's retrieval limit. Use the
same cutoff selection when collecting and evaluating. The default is 1, 3, 5, 10.

## Data and retrieval protocol

The default is the project's existing `eval/model_comparison/queries.json`:
40 health needs × English/Hinglish/Hindi = 120 answerable queries. Each `relevant_titles`
grade is expanded to all indexed chunks of that title. Grade 2 means the condition
and intent match; grade 1 means the condition matches with another intent. Missing
judged titles or queries fail validation instead of silently dropping judgments.

The exported BEIR data layout is:

- `eval/beir/dataset/corpus.jsonl`: `_id`, `title`, `text`.
- `eval/beir/dataset/queries.jsonl`: `_id`, `text`.
- `eval/beir/dataset/qrels/test.tsv`: `query-id`, `corpus-id`, `score`.
- `query_metadata.json` and `manifest.json`: language, need, dataset size, exact
  query/title overlaps, limitations and SHA-256 fingerprints.

The BEIR search adapter calls `HealthNestPipeline.search` for TF-IDF, BM25, Dense,
Hybrid (TF-IDF + MiniLM RRF), and lexical RRF (TF-IDF + BM25). This preserves the
app's language processing, candidate pools, fusion, and final rank order. It uses
the current corpus and cached embedding model, not a separate reimplementation.
PageRank/HITS, profiles, relevance feedback and answer generation are excluded.

Saved runs use strictly descending ordinal scores, because BEIR/trec_eval may break
ties differently from the app when raw scores are equal. Rank-based metrics depend
on the resulting order, not the magnitude of a cosine or BM25 score. Latencies
measure each retrieval call with a warm initialized pipeline and include query
processing; the first dense call may additionally load the cached model. They are
diagnostic, not a controlled speed comparison.

## Metrics and reports

For every retriever, report overall and per-language:

- `NDCG@k`: graded ranking quality using BEIR/trec_eval's gain convention.
- `MAP@k`: mean average precision, truncated at k.
- `Recall@k`: relevant retrieved passages / all judged relevant passages.
- `P@k`: relevant passages in the first k / k.
- `MRR@k`: reciprocal rank of the first positive-grade passage, up to k.

Queries with no returned passages count as zero in every metric and remain in the
denominator. Query IDs are prefixed, document IDs are unchanged, and identical-ID
removal is explicitly disabled. All run query IDs and corpus IDs are validated.
Input fingerprints and retrieval depth are checked before scoring saved runs.

A completed run writes `eval/beir/summary.json`, `metrics.csv`, `report.md`, the
per-retriever run JSON files, and `eval/results/beir_summary.json`.
`GET /api/eval/beir` returns the last completed summary, or a pending response when
none exists. It does not overwrite `/api/eval/summary` or old report figures.

## Interpretation

This is **HealthNest data evaluated with BEIR**, not an evaluation on external BEIR
collections such as SciFact or TREC-COVID. The queries were AI-assisted and the
labels are title-derived proxies, not human passage judgments. All chunks of a
relevant title may be counted even when they do not contain the answer. An exact
query/title-overlap count is included; no claim of held-out generalisation is made.

The 20 unanswerable questions are excluded from retrieval metrics, not treated as
positive qrels. These measurements do not establish answer truth, clinical safety,
citation accuracy or abstention performance. The previous custom nDCG uses a
different gain convention, so its values should not be compared directly to BEIR
scores as if the metric definition were unchanged.

Run `.venv/bin/python -m pytest tests/test_beir_benchmark.py`. The upstream metric
cross-check runs when BEIR is installed; otherwise that test explicitly skips.
