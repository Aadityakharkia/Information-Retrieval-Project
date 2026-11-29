# HealthNest

Evidence-grounded health Q&A built on classic Information Retrieval.
Every answer sentence is traced to a retrieved passage, verified against it,
and the system says *"I don't know"* when the evidence is weak.

```
question ─► safety guard ─► patient's own prescription? ─► Hinglish expansion ─► retrieval (TF-IDF · BM25 · dense · hybrid RRF)
         ─► (Rocchio feedback re-search) ─► PageRank + HITS re-ranking ─► related topics (topic-sensitive PageRank)
         ─► abstention gate ─► LLM answer with [n] citations ─► sentence-level fact check ─► UI
              └─► no evidence: ask permission ─► Wikipedia
```

## Quick start

```bash
make install            # venv + dependencies
cp .env.example .env    # optional: add OPENAI_API_KEY (or GROQ_API_KEY) for hosted LLM answers
make serve              # http://127.0.0.1:5001  (UI + API on one origin)
```

The first start builds the indexes from `data/raw/health_qa.csv` (a few seconds) and caches them
in `data/processed/` (git-ignored). `make build` forces a rebuild.

### LLM providers (first that works wins)

Retrieval always runs first: the top pages from the HealthNest database go into a strict grounding prompt
(`backend/rag/prompt.py`), and the model only writes an answer with `[n]` citations from them, which is then fact-checked.

| Priority | Provider | When |
|---|---|---|
| 1 | OpenAI (`gpt-4o-mini` default) | `OPENAI_API_KEY` set; models from `OPENAI_MODELS` |
| 2 | Groq (`openai/gpt-oss-120b`) | `GROQ_API_KEY` set; also the fallback if OpenAI fails |
| 3 | Ollama (`llama3.2:1b` …) | local server at `OLLAMA_BASE_URL` |
| 4 | Offline extractive generator | always available; no network needed |

The provider follows the model id: ids in `OPENAI_MODELS` go to OpenAI, ids with `/` to Groq, tags with `:` to Ollama.
The answer page shows which engine actually produced the answer.

## Project layout

```
backend/
  app.py            Flask server: REST API + static frontend
  pipeline.py       End-to-end orchestration (HealthNestPipeline)
  data/             loader.py (CSV → records) · chunker.py (sentence-window chunks)
  ir/               text.py · inverted_index.py · tfidf.py (lnc.ltc) · bm25.py · dense.py · hybrid.py (RRF) · linkgraph.py (PageRank, HITS) · hinglish.py
  rag/              safety.py · abstain.py · prompt.py · llm_client.py · generator.py · checker.py
  memory/           store.py (SQLite patient memory) · prescription.py (PDF reading, verbatim answers) · report.py (test reports)
  web/              wikipedia.py (permission-based fallback)
frontend/           index · answer · library · my  (+ js/, css/, assets/)
data/               raw/health_qa.csv · lexicon_hinglish_health.tsv · processed/ (generated cache)
eval/               make_testset.py · run_retrieval_eval.py · results/
tests/              test_ir_core.py (IR maths) · test_api.py (API contract)
docs/               IR_CONCEPT_MAP.md · AI_USAGE_LOG.md
config.py           all tunable parameters and paths
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/ask` | `{question, retriever?, top_k?, model?, enable_abstain?, enable_checker?, link_mode?, use_memory?, allow_wikipedia?, wikipedia_query?, feedback?, pseudo_feedback?, save_history?}` → answer, sentences + citations + support badges, sources, retrieval inspector, timings |
| GET | `/api/suggest?q=` | type-ahead suggestions |
| GET | `/api/search?q=&retriever=&top_k=` | retrieval only |
| GET | `/api/classify?q=` | query understanding: medical topic (Naive Bayes + kNN, fused) and question type (Naive Bayes) |
| GET | `/api/cluster?q=&retriever=&method=kmeans\|hac&k=` | topic clusters of the top 10 retrieved pages |
| GET · PUT · DELETE | `/api/profile` | health profile `{name, gender, age, height_cm, weight_kg}` → BMI + WHO band |
| GET | `/api/library?page=&limit=&search=` | browse the indexed corpus |
| GET | `/api/models` | selectable models + server default |
| GET | `/api/eval/summary` | retrieval benchmark report card |
| GET | `/api/health` | index status |
| GET · POST | `/api/documents` | list / upload prescription PDFs (`DELETE /api/documents/<id>`) |
| GET · DELETE | `/api/history` | list / clear search history (`DELETE /api/history/<id>`) |
| DELETE | `/api/me` | delete everything stored for this patient |

`retriever` ∈ `sparse` · `bm25` · `dense` · `hybrid` (default) · `rrf`. Invalid input returns `400 {"error": …}`.

### TF-IDF + BM25 RRF

The fifth home-search option, **RRF · TF-IDF + BM25**, combines two lexical result
lists. TF-IDF ranks passages by SMART lnc.ltc cosine similarity; BM25 ranks them
independently. From at least 20 candidates per branch, it merges their union with
`RRF(d) = 1/(60 + tfidf_rank(d)) + 1/(60 + bm25_rank(d))`; a missing rank contributes
zero. Raw cosine and BM25 scores are retained for inspection but never added.
The constant 60 is separate from the requested output `top_k` (1–10).

The existing **Hybrid** option continues to fuse TF-IDF with dense MiniLM results.
Both modes subsequently apply the configured PageRank/HITS and profile ranking.
RRF source cards show each branch's rank and the pre-link fusion score; the Retrieval
Models inspector shows TF-IDF, BM25 and the final order. Rocchio feedback in lexical
RRF changes the TF-IDF branch and keeps BM25's original query.

Reference: [Cormack, Clarke & Büttcher, SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).
This implementation does not claim improved retrieval quality without a new benchmark.

### Web claim checks and age-group evidence

Public main searches also load a separate **Web evidence response** on the answer
page, with citations and the same claim bar for its answer statements. It runs
after the main answer is ready, reuses the existing verification rules, and saves
its checks to private report history. The homepage contains only the main search;
the separate verification search and aggregate counter are removed. Document-based and safety responses skip
this automatic web check; unavailable evidence does not interrupt the main answer.
Run `make claim-search` in a separate terminal to install/start official SearXNG
with Google, Yahoo, Mojeek, Brave, DuckDuckGo and JSON enabled. Restart HealthNest after backend changes. Full setup,
limitations and privacy details are in [docs/CLAIM_VERIFICATION.md](docs/CLAIM_VERIFICATION.md).

The answer page can independently look up the most affected age group from public
health sources via SearXNG. Only a clear quoted prevalence/incidence comparison is
shown, with a source link and population context on hover. Only the classified topic
label is searched, never the question, profile, or patient document text. The badge
remains unavailable when evidence, search, or the model is unavailable; it is not a
patient-specific risk assessment. The model badge, ranking selector, summary provider
attribution and answer-page footer have been removed.
`/api/ask` also accepts `use_profile` (default true) and returns `classification` and `personal` (the "For you" panel).
It also accepts `summary` (default true, `SUMMARY=false` in `.env` turns it off) and returns `summary`: an overview of one or two
paragraphs that the model writes from **all** retrieved pages (`backend/rag/summary.py`). Every sentence cites its page and is
fact-checked like the answer; the page shows it above the verified answer with "N of M sentences supported". There is no
overview when no model is reachable (offline generator).

## Explore every search (former IR Explorer)

- **In the search bar:** pick the retrieval model (Hybrid · BM25 · TF-IDF · Dense) inside the bar; while typing, a live
  *Understanding* strip shows the predicted medical topic and question type (`backend/ir/classifier.py`, trained once and cached in `data/processed/classifiers.pkl`).
- **On every answer:** topic and intent tags, plus an *Explore this search* panel with Understanding (classifier probabilities and votes),
  Topic clusters (K-Means++ or average-link HAC, `backend/ir/clustering.py`, k = 2-5), Retrieval models, PageRank & HITS, and Feedback
  (explicit Rocchio marks or one-click pseudo feedback).

## Hindi and Hinglish

- **Understanding:** a lexicon of ~380 Hindi (Devanagari) and Hinglish phrases (`data/lexicon_hinglish_health.tsv`), matched on whole
  words, longest phrase first. Devanagari words it does not know are mapped to English topic names with the multilingual MiniLM
  model, scored with CSLS to avoid "hub" false matches (`backend/ir/hinglish.py`); unclear words are left untranslated.
  The page shows "Understood your Hindi question as *diabetes symptoms*".
- **Retrieval:** sparse search uses the expanded query; dense search also uses the English reading (Roman-script Hindi is outside
  what MiniLM learned). nDCG@10 on `eval/model_comparison/queries.json` (40 questions × 3 languages, hybrid):
  English 0.313 → 0.328, Hinglish 0.284 → 0.422, Hindi 0.222 → 0.471.
- **Answers:** generated and fact-checked in English, then each verified sentence is translated into Hindi or Hinglish
  (`backend/rag/translate.py`); the English sentence stays underneath and the badges refer to it. A translation that changes any
  number is discarded. Prescription and report lines are never translated. With the offline generator answers stay in English.

## Health profile and blood reports

- **Profile** (My Health → Health profile): name, gender, age, height, weight → BMI with the WHO band (Asia-Pacific note from 23).
  Searches are personalised on retrieval only (`backend/memory/profile.py`): pages about the patient's groups (age band, sex, BMI)
  move up by at most 2 places, and a *For you* panel quotes those sentences verbatim, states the BMI, and lists out-of-range values
  from the patient's reports that relate to the question. The profile is never put in an LLM prompt. A question naming another group
  ("fever in children") switches that kind of personalisation off.
- **Blood test analysis** (`report.analyse`): every value with a printed range → unit, % outside the range, range bar, panel summary
  (blood count, diabetes, lipids, kidney, liver, thyroid, vitamins, electrolytes) and a donut of in-range share. Lines with separate
  male/female ranges are compared using the profile's gender. Out-of-range values show commonly associated conditions, medicines
  doctors commonly use (education only, never doses) and everyday advice from `backend/memory/lab_knowledge.py`.
- Try it with `data/samples/sample_blood_report.pdf` (demo data, fictional patient).

`link_mode` ∈ `off` · `pagerank` · `hits` · `both` (default).

## Private patient memory

- **No login.** A random token in an HttpOnly, SameSite=Strict cookie identifies the browser; only its hash is stored. People sharing a browser share one memory, and clearing cookies loses it.
- **Text PDFs only** (10 MB, 30 pages, 10 files). Scanned or handwritten prescriptions are refused with a message.
- **Test reports** (blood tests, scans) work too. Lines are quoted exactly; a value is compared only with the range printed on the same line, and unclear lines are never compared.
- The PDF is not kept, only its text, in `data/private/` (git-ignored, not encrypted).
- **Prescription lines are shown word for word** first, never rewritten by a model. For "why / what is" questions the matching PDF lines
  and the database pages about each medicine or test go to the selected model (OpenAI by default), which writes one cited
  answer; every sentence is fact-checked against those pages. Set `SEND_DOCUMENTS_TO_LLM=false` to answer these questions on
  this computer only (local Ollama or the offline generator). The health profile is never sent to a model.
- **Wikipedia** is contacted only after the user approves the exact words. Pages are not added to the corpus.
- History keeps the last 100 searches; self-harm searches are not saved.

## IR components

- **Link analysis**: topics link to the topics their text mentions (4,774 topics, 36,791 links). PageRank is global; HITS runs on a query-specific base set. On held-out questions nDCG@10 went from 0.316 to 0.330 (p = 0.11, not significant); see `eval/model_comparison/link_results.json`.
- **Spelling correction**: unknown words in English questions are replaced by the closest corpus word (character-bigram k-gram index + Damerau-Levenshtein distance, first letter kept), shown as "Showing results for ...". Hinglish/Hindi questions and words from the patient's own documents (medicine brands) are never changed. Wikipedia searches fall back to Wikipedia's own suggestion.
- **Type-ahead suggestions**: every typed word must start a word of the suggestion (sorted-vocabulary prefix search, intersection of postings), so sentences like "what is dia" or "back pa" work in a few milliseconds; ranked by match quality and topic PageRank; keyboard navigation.
- **Rocchio relevance feedback**: "More like this / Not relevant" on each source re-runs the search with `q' = q + 0.75·mean(relevant) − 0.15·mean(not relevant)`, in both the TF-IDF and the dense space; passages marked not relevant are hidden. Simulated on the evaluation questions (residual collection) it raised nDCG@10 from 0.274 to 0.365 (p < 0.001, all three languages). Automatic pseudo-relevance feedback is implemented but **off**: +0.007, not significant, and it caused 2 extra "I don't know" answers in English. See `eval/model_comparison/rocchio_results.json`.
- **Related topics**: up to three links under each database answer. Topic-sensitive (personalised) PageRank restarts at the topics of the *cited* passages; candidates are ranked by lift over global PageRank, mutual links come first, generic hubs (top 1% in-degree) and crisis topics are excluded, and a dense-similarity check drops loose links. Chosen by inspecting real queries, not by a benchmark.

- **Sparse**: inverted index with positional-free postings, SMART `lnc.ltc` cosine scoring, optional champion lists.
- **BM25**: Okapi BM25 (`k1=1.2`, `b=0.75`) over the same index.
- **Dense**: `paraphrase-multilingual-MiniLM-L12-v2` embeddings (handles Hindi/Devanagari).
- **Hybrid**: Reciprocal Rank Fusion (`k=60`) of sparse + dense.
- **Hinglish**: lexicon-based query expansion (`pet dard` → stomach pain).
- **Abstention**: refuses when top score or query-term coverage is too low.
- **Fact checker**: per-sentence support via TF-IDF cosine + key-term coverage against the cited chunk.
- **Safety**: emergency banner and self-harm support message before any retrieval.

See [docs/IR_CONCEPT_MAP.md](docs/IR_CONCEPT_MAP.md) for the mapping to course concepts.

## Development

```bash
make test    # IR maths + API contract tests
make eval    # P@k / Recall@5 / MRR for all retrievers → eval/results/
make benchmark-install  # optional official BEIR dependencies
make benchmark          # BEIR nDCG / MAP / Recall / Precision / MRR for all five modes
```

The BEIR benchmark compares the existing 120 multilingual graded queries against
the HealthNest corpus, saves reproducible runs and reports per-language metrics.
See [docs/BEIR_BENCHMARK.md](docs/BEIR_BENCHMARK.md) for setup, exports, the
collection-only workflow and relevance-label limitations. A completed summary is
available at `/api/eval/beir`; historical `/api/eval/summary` results are preserved.

> **Corpus size.** `data/raw/health_qa.csv` is a small curated set (27 Q&As → 54 passages).
> Evaluation queries are the corpus questions themselves, so the scores
> measure self-retrieval, not generalisation. Replace the CSV with a larger dataset
> (columns `qa_id, question, answer, category, source` — other common names are auto-detected)
> and run `make build eval` for meaningful numbers.

> Information from a Q&A dataset, not medical advice.
