"""
HealthNest - Global Configuration File
All settings, parameters, thresholds, and paths are centrally controlled here.
No magic numbers allowed in other files!
"""

import os
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE per line); real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).parent.resolve() / ".env")

# Base Paths
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LEXICON_PATH = DATA_DIR / "lexicon_hinglish_health.tsv"

RAW_CSV_PATH = RAW_DATA_DIR / "health_qa.csv"
INDEX_CACHE_PATH = PROCESSED_DATA_DIR / "inverted_index.pkl"
EMBEDDINGS_CACHE_PATH = PROCESSED_DATA_DIR / "dense_embeddings.npy"
CHUNKS_CACHE_PATH = PROCESSED_DATA_DIR / "chunks.json"

EVAL_DIR = BASE_DIR / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

# Data Loader Mapping (Flexible for various Kaggle Health Q&A datasets)
CSV_COLUMN_MAPPING = {
    "qa_id": ["id", "qa_id", "question_id", "index"],
    "question": ["question", "Query", "Question", "q", "title"],
    "answer": ["answer", "Response", "Answer", "a", "description"],
    "category": ["category", "Category", "tag", "topic", "department"],
    "source": ["source", "Source", "url", "doctor"]
}

# Chunking Configuration
# Options: 'whole_qa', 'fixed_words', 'sentence_window'
DEFAULT_CHUNKER_STRATEGY = "sentence_window"
FIXED_WORDS_SIZE = 100
FIXED_WORDS_OVERLAP = 20
SENTENCE_WINDOW_MAX_WORDS = 80
SENTENCE_WINDOW_OVERLAP_SENTENCES = 1

# Text Processing & IR Parameters
USE_PORTER_STEMMER = True
USE_STOP_WORDS = True

# Zone Weights for Multi-zone IR
ZONE_WEIGHTS = {
    "question": 0.6,
    "body": 0.4
}

# TF-IDF SMART Scheme: lnc.ltc
# Document: l (log tf), n (no idf), c (cosine norm)
# Query: l (log tf), t (idf), c (cosine norm)
CHAMPION_LIST_R = 50
INDEX_ELIMINATION_IDF_THRESHOLD = 0.5  # Skip terms with idf below this when enabled

# BM25 Parameters
BM25_K1 = 1.2
BM25_B = 0.75

# Dense Retrieval Parameters
# paraphrase-multilingual-MiniLM-L12-v2 supports 50+ languages including Hindi/Devanagari
DENSE_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DENSE_BATCH_SIZE = 32

# Hybrid Fusion Parameters
RRF_K = 60
RRF_CANDIDATE_K = 20          # top candidates from EACH lexical retriever before RRF
HYBRID_ALPHA = 0.5  # Weight for sparse in weighted sum fusion (1-alpha for dense)

# Link Analysis (PageRank / HITS over the topic-mention graph, see backend/ir/linkgraph.py)
PAGERANK_DAMPING = 0.85
HITS_NEIGHBOUR_CAP = 50        # in/out neighbours added per root topic
LINK_MODES = ("off", "pagerank", "hits", "both")
LINK_DEFAULT_MODE = "both"
LINK_WEIGHT = 0.20             # share of link evidence in the final ordering
LINK_POOL = 20                 # candidates re-ranked before cutting to top_k

# Related topics under an answer (topic-sensitive PageRank, see LinkGraph.related for the full method).
# These values were chosen by inspecting about 20 real questions, not by a benchmark:
#  - raising the similarity bars gives fewer but tighter suggestions (some answers then show none);
#  - lowering them fills more answers but lets in loose links (asthma -> preeclampsia at 0.29).
RELATED_COUNT = 3              # topics shown under an answer
RELATED_MIN_INDEGREE = 3       # mentioned by at least this many other topics (skips obscure rare diseases)
RELATED_MAX_INDEGREE_PCTL = 99 # drop the most-linked 1% (generic: blood, surgery, pain, medicines...)
RELATED_ONE_WAY_POOL = 12      # best candidates of each kind (by lift) checked for meaning similarity
RELATED_MIN_SIMILARITY = 0.35  # dense cosine between the answer's topic and a one-way candidate
RELATED_MIN_SIMILARITY_MUTUAL = 0.30  # ... and a mutual candidate (lower: mutual links are stronger evidence)

# Rocchio relevance feedback (backend/ir/rocchio.py). alpha/beta/gamma: textbook values (IIR ch. 9).
ROCCHIO_ALPHA = 1.0
ROCCHIO_BETA = 0.75
ROCCHIO_GAMMA = 0.15
ROCCHIO_MAX_NEW_TERMS = 10      # new words added to the sparse query
ROCCHIO_MIN_NEW_TERM_DF = 5     # a new word must occur in at least this many passages (drops "rith" from "ah-RITH-me-ahs")
ROCCHIO_MAX_MARKS = 10          # explicit feedback: passages a user can mark per search
# Pseudo-relevance feedback (no clicks): assume the top ROCCHIO_PRF_DOCS results are relevant, but only
# when the first search was confident (best dense cosine >= ROCCHIO_PRF_MIN_DENSE), to avoid query drift.
# Off: on held-out questions nDCG@10 moved 0.330 -> 0.337 (p = 0.51, not significant), English got slightly
# worse and 2 more English questions got "I don't know" (eval/model_comparison/rocchio_results.json).
PRF_DEFAULT = False
ROCCHIO_PRF_DOCS = 3
ROCCHIO_PRF_MIN_DENSE = 0.45      # best value on the dev half (0.45 / 0.55 / 0.65 tried)

# Query spelling correction (backend/ir/spelling.py): k-gram candidates + edit distance
SPELL_CORRECT_DEFAULT = True
SPELL_MIN_WORD_LEN = 5          # shorter words are too ambiguous to correct
SPELL_MIN_WORD_FREQ = 3         # a word is "known" / can be suggested if the corpus has it this often
SPELL_MIN_JACCARD = 0.3         # bigram overlap needed before computing edit distance

# Health-scope check (backend/rag/scope.py): non-health questions get "out of scope", no Wikipedia offer.
# Tuned on eval/scope/dev_questions.json; see eval/scope/results.json for the held-out test.
SCOPE_DENSE_SURE = 0.50         # this close to a medical passage = health, whatever else it resembles
SCOPE_DENSE_MIN = 0.25          # below this nothing counts as health (unless it has a medical term)
SCOPE_MARGIN = 0.10             # health similarity must beat the closest non-health subject by this much

# RAG & LLM Configuration
# Retrieval always runs first; the model only writes the answer from the retrieved pages.
# Default provider: OpenAI (if OPENAI_API_KEY set) -> Groq (if GROQ_API_KEY set) -> local Ollama -> offline extractive mock.
# The provider follows the model id: OpenAI ids are listed in OPENAI_MODELS, Groq ids contain '/'
# (e.g. openai/gpt-oss-120b), Ollama tags contain ':' (e.g. llama3.2:1b).
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
OPENAI_API_URL = f"{OPENAI_BASE_URL}/chat/completions"
# Comma-separated in .env; the first one is the default. Any chat-completions model your key can use works.
OPENAI_MODELS = [m.strip() for m in os.getenv("OPENAI_MODELS", "gpt-4o-mini,gpt-4o").split(",") if m.strip()]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # verify via GET /openai/v1/models
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODELS = ["llama3.2:1b", "llama3.2:3b", "llama3.1:8b"]
MOCK_MODEL = "mock-demo"
AVAILABLE_MODELS = ((OPENAI_MODELS if OPENAI_API_KEY else []) + (GROQ_MODELS if GROQ_API_KEY else [])
                    + OLLAMA_MODELS + [MOCK_MODEL])
DEFAULT_MODEL = (OPENAI_MODELS[0] if OPENAI_API_KEY and OPENAI_MODELS
                 else GROQ_MODELS[0] if GROQ_API_KEY else OLLAMA_MODELS[0])
LLM_TEMPERATURE = 0.0
# Questions about the patient's uploaded prescriptions / reports: when true, the selected model (OpenAI by default)
# gets the patient's matching PDF lines plus the database pages and writes one cited answer. When false, those
# questions are answered on this computer only (local Ollama or the offline generator), as before.
# Overview paragraph(s) written by the model from ALL retrieved pages, shown above the verified answer
# (backend/rag/summary.py). One extra model call per search; skipped when no model is reachable.
SUMMARY_DEFAULT = os.getenv("SUMMARY", "true").strip().lower() in ("1", "true", "yes", "on")
SUMMARY_PARAGRAPHS_MAX = 2
SUMMARY_WORDS = "90-180"
SEND_DOCUMENTS_TO_LLM = os.getenv("SEND_DOCUMENTS_TO_LLM", "true").strip().lower() in ("1", "true", "yes", "on")
LLM_TIMEOUT_SECONDS = 20

# Abstention Thresholds (Tuned on dev set)
ABSTAIN_SCORE_THRESHOLD = 0.12
ABSTAIN_QUERY_COVERAGE_THRESHOLD = 0.40
# Best dense cosine among the results must reach this (hybrid/dense retrievers only).
# Chosen on eval/model_comparison/queries.json: off-topic max 0.43, English answerable min 0.46.
ABSTAIN_DENSE_THRESHOLD = 0.45

# Answer Verification Checker Thresholds
CHECKER_SPARSE_COSINE_MIN = 0.20
CHECKER_KEY_TERM_COVERAGE_MIN = 0.35
CHECKER_DENSE_COSINE_MIN = 0.40

# Health Safety & Emergency Keywords
DISCLAIMER_TEXT = "Information from a Q&A dataset, not medical advice."

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "shortness of breath", "severe bleeding", "unconscious", "stroke",
    "poisoning", "seizure", "anaphylaxis", "severe burn", "head injury",
    "dilated pupils", "coughing blood"
]
EMERGENCY_BANNER_TEXT = "⚠️ EMERGENCY WARNING: If this is a medical emergency, immediately contact local emergency services (112 in India) or visit the nearest hospital emergency room."

SELF_HARM_KEYWORDS = [
    "suicide", "kill myself", "end my life", "self harm", "want to die",
    "cutting myself", "overdose"
]
SELF_HARM_SAFETY_MESSAGE = "💙 Help is available. You are not alone. Please reach out to emergency services (112 in India), a trusted person, or a crisis helpline immediately."

# Private patient memory (prescription PDFs + search history). Local SQLite, git-ignored.
PRIVATE_DIR = DATA_DIR / "private"
PRIVATE_DB_PATH = PRIVATE_DIR / "healthnest.db"
PATIENT_COOKIE = "hn_patient"
PATIENT_COOKIE_DAYS = 365
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_DOC_CHARS = 100_000
MAX_DOCS_PER_PATIENT = 10
HISTORY_LIMIT = 100            # searches kept per patient

# Wikipedia fallback: only contacted after the user approves the exact search term.
WIKIPEDIA_MAX_PAGES = 4
WIKIPEDIA_TIMEOUT_SECONDS = 10
WIKIPEDIA_USER_AGENT = "HealthNest/1.0 (educational information-retrieval project)"

# Query understanding + result clustering (backend/ir/classifier.py, backend/ir/clustering.py).
# Shown with every search ("Explore" panel) and live under the home search bar.
CLASSIFIER_CACHE_PATH = PROCESSED_DATA_DIR / "classifiers.pkl"
NB_ALPHA = 1.0                  # Lidstone smoothing for Multinomial Naive Bayes
KNN_K = 5                       # neighbours for the vector-space (kNN) classifier
KMEANS_DEFAULT_K = 3
KMEANS_MAX_ITER = 30
HAC_DEFAULT_K = 3
CLUSTER_POOL = 10               # retrieved passages that are clustered

# Health profile personalisation (backend/memory/profile.py). Retrieval-side only: the profile is never
# put in an LLM prompt, so it never leaves this computer.
PROFILE_BOOST_POSITIONS = 2.0   # a passage that matches the profile moves up by at most this many places

# Claim verification: a separately running SearXNG instance with JSON enabled.
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://127.0.0.1:8080").strip().rstrip("/")
# Several engines so one engine blocking automated queries (Google often does) is not fatal.
SEARCH_ENGINES = [e.strip() for e in os.getenv("SEARCH_ENGINES", "google,yahoo,mojeek,brave,duckduckgo").split(",") if e.strip()]
VERIFICATION_HISTORY_LIMIT = 50
# Total page-excerpt characters sent to the model in one request (~4 chars/token).
# Keeps requests under small limits such as Groq's free tier (8k tokens/min incl. the reply).
EVIDENCE_CHAR_BUDGET = int(os.getenv("EVIDENCE_CHAR_BUDGET", "12000"))
# Web reading (backend/web/verify.py). One slow site must not hold up the whole report.
WEB_MAX_RESULTS = 10            # search results read per claim / search
WEB_READ_WORKERS = 10           # pages fetched in parallel (one per result)
WEB_PAGE_TIMEOUT_SECONDS = 5    # connect / per-read socket timeout
WEB_PAGE_DEADLINE_SECONDS = 10  # total time allowed for one page, redirects included
WEB_SEARCH_TIMEOUT_SECONDS = 12 # one SearXNG request
# Main-search companion (backend/web/search_evidence.py): ONE model call writes the statements and picks
# supporting / contradicting passage IDs; the server checks IDs and needs >= 2 website domains for a verdict.
SEARCH_EVIDENCE_CHAR_BUDGET = min(EVIDENCE_CHAR_BUDGET, int(os.getenv("SEARCH_EVIDENCE_CHAR_BUDGET", "6000")))  # ~2.5k tokens with the prompt
SEARCH_EVIDENCE_MAX_STATEMENTS = 3
SEARCH_EVIDENCE_MIN_DOMAINS = 2
# Video / social pages have no readable article text: skipped so they do not take result slots or evidence budget.
WEB_SKIP_DOMAINS = {"youtube.com", "youtu.be", "facebook.com", "instagram.com", "tiktok.com", "x.com",
                    "twitter.com", "pinterest.com", "linkedin.com", "vimeo.com", "threads.net"}
# Web evidence runs in the background after the answer is shown, so on a per-minute provider limit it waits
# (up to this long) instead of failing. Per-day limits ask for longer waits and still fall through at once.
WEB_RATE_LIMIT_WAIT_SECONDS = 45
