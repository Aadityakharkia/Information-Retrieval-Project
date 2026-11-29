"""Independent, cited web companion for a public main-search question.

Search and read once, then ONE model call writes up to three factual answer statements and,
for each, selects server-owned passage IDs that support or contradict it. The server resolves
the IDs to exact quotations (the model never copies quotes) and applies the manual-check rule:
a verdict needs validated passages from at least two separate website domains.

One call instead of "write, then assess" halves tokens and latency and keeps free-tier
providers (Groq: 8k tokens/minute, shared with the main answer) from rate-limiting the check.
"""
from datetime import datetime, timezone
import re

import config
from backend.web import verify as evidence

_INSTRUCTION = (
    'Answer the supplied health question only from these web pages. Write up to {n} concise factual answer statements, '
    'in the language of the question. Preserve dates, scope and qualifications. Never give individual diagnoses or dosing instructions. '
    'For each statement list supporting_ids: EVERY passage ID, from as many different pages as possible, that directly states the fact '
    '(a passage on the same topic that does not state the fact is not support). List contradicting_ids: passage IDs that directly state the opposite. '
    'Use IDs exactly as supplied. Do not copy, translate, rewrite or invent quotations or IDs. '
    'Do not treat a question as a true/false claim. If the pages cannot answer it return {{"statements":[]}}. '
    'Otherwise return {{"statements":[{{"text":"one factual answer sentence, at most 500 characters", '
    '"supporting_ids":["p1-1","p3-2"], "contradicting_ids":[]}}]}}.'
)


def _passages(pages):
    """Server-owned quote IDs avoid asking the model to copy or translate quotations."""
    bank = {}
    for page in pages:
        pieces = re.split(r"\n+|(?<=[.!?])\s+", page["excerpt"])
        quotes = []
        for piece in pieces:
            piece = piece.strip()
            while len(piece) > 600:
                end = piece.rfind(" ", 40, 600)
                if end < 40:
                    end = 600
                quotes.append(piece[:end])
                piece = piece[end:].strip()
            if len(piece) >= 40:
                quotes.append(piece)
        for i, quote in enumerate(quotes, 1):
            bank[f"p{page['rank']}-{i}"] = {"rank": page["rank"], "quote": quote}
    return bank


def _norm(text):
    return " ".join(text.split()).casefold()


def _resolve(ids, bank, by_rank):
    """Passage IDs (or legacy {rank, quote} citations) -> validated quotations, at most one per page."""
    out, cited = [], set()
    for item in (ids if isinstance(ids, list) else [])[:10]:
        citation = bank.get(item) if isinstance(item, str) else item
        if not isinstance(citation, dict) or type(citation.get("rank")) is not int:
            continue
        rank, quote = citation["rank"], citation.get("quote")
        page = by_rank.get(rank)
        if (page and rank not in cited and isinstance(quote, str) and 40 <= len(quote) <= 600
                and _norm(quote) in _norm(page["excerpt"])):
            out.append({"rank": rank, "quote": quote})
            cited.add(rank)
    return out


def _check(text, supports, contradicts, pages, model):
    """Per-statement check in the same shape as a manual claim check."""
    stance = {c["rank"]: ("supports", c["quote"]) for c in supports}
    for c in contradicts:
        stance.setdefault(c["rank"], ("contradicts", c["quote"]))
    sources = []
    for page in pages:
        row = {k: v for k, v in page.items() if k not in ("excerpt", "passages")}
        if page["readable"] and page.get("excerpt"):
            kind, quote = stance.get(page["rank"], ("insufficient", ""))
            row.update(stance=kind, quote=quote, reason=(
                "This passage directly states the statement." if kind == "supports" else
                "This passage directly states the opposite." if kind == "contradicts" else
                "No passage on this page was selected as direct evidence."))
        sources.append(row)
    check = {"claim": text, "verdict": "inconclusive", "sources": sources, "explanation": "", "model": model}
    return evidence.conclude(check, sources, config.SEARCH_EVIDENCE_MIN_DOMAINS)


def _failure_message(answer, diagnostic):
    if answer is not None:
        return "No direct answer with valid supporting evidence was found. Retrieved source passages are available below."
    failures = diagnostic.get("failures", [])
    if any(f.get("reason") == "rate_limited" for f in failures):
        return "The AI provider is rate-limiting requests. Retrieved source passages are available below; retry after the provider limit resets."
    if diagnostic.get("stage") == "json_parse":
        return "The AI provider returned an invalid structured response. Retrieved source passages are available below."
    if failures:
        last = failures[-1]
        detail = {"timeout": "timed out", "authentication_or_access": "rejected API access",
                  "connection_failed": "could not be reached"}.get(last.get("reason"), "failed to generate an answer")
        return f"The {last.get('provider', 'AI')} provider {detail}. Retrieved source passages are available below."
    return "The analysis model is currently unavailable. You can review the retrieved source passages below."


def search_evidence(question):
    report = {"input": question, "kind": "search", "checked_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Independent web response to this search. The bar checks its answer statements against retrieved web evidence; it does not certify the database answer or establish medical advice.",
              "checks": [], "web_answer": [], "sources": [], "status": "unavailable", "model": None}
    try:
        results = evidence.web_results(question)
    except evidence.VerificationError as exc:
        return {**report, "message": str(exc), "search_unavailable": True}
    pages = evidence.read_sources(results, question)
    readable = [page for page in pages if page["readable"] and page.get("excerpt")]
    if not readable:
        report["sources"] = [{k: v for k, v in page.items() if k != "excerpt"} for page in pages]
        return {**report, "message": "No readable web evidence was available for this search. Search snippets are not treated as an answer."}
    evidence.fit_excerpts(readable, question, budget=config.SEARCH_EVIDENCE_CHAR_BUDGET)
    bank = _passages(readable)
    report["sources"] = [{k: v for k, v in page.items() if k != "excerpt"} for page in pages]
    for source in report["sources"]:
        source["passages"] = [entry["quote"] for entry in bank.values() if entry["rank"] == source["rank"]][:2]

    answer, model = evidence._json_model(
        _INSTRUCTION.format(n=config.SEARCH_EVIDENCE_MAX_STATEMENTS),
        {"question": question, "checked_at": report["checked_at"],
         "pages": [{"rank": page["rank"], "url": page["url"],
                    "passages": [{"id": key, "text": entry["quote"]} for key, entry in bank.items() if entry["rank"] == page["rank"]]}
                   for page in readable]},
    )
    report["model"] = model
    report["generation_diagnostic"] = evidence.json_model_diagnostic() if answer is None else None
    statements = answer.get("statements", []) if isinstance(answer, dict) else []
    by_rank = {page["rank"]: page for page in readable}
    seen = set()
    for statement in statements if isinstance(statements, list) else []:
        if len(report["web_answer"]) == config.SEARCH_EVIDENCE_MAX_STATEMENTS:
            break
        if not isinstance(statement, dict):
            continue
        text = statement.get("text")
        if not isinstance(text, str) or not 10 <= len(text.strip()) <= 500 or _norm(text) in seen:
            continue
        ids = statement.get("supporting_ids") or statement.get("evidence_ids") or statement.get("citations")
        supports = _resolve(ids, bank, by_rank)
        if not supports:
            continue  # a statement is only shown with at least one real quotation behind it
        contradicts = [c for c in _resolve(statement.get("contradicting_ids"), bank, by_rank)
                       if c["rank"] not in {s["rank"] for s in supports}]
        seen.add(_norm(text))
        check = _check(text.strip(), supports, contradicts, pages, model)
        report["checks"].append(check)
        report["web_answer"].append({"text": text.strip(), "citations": supports, "verdict": check["verdict"]})

    if not report["web_answer"]:
        reason = "model_unavailable_or_invalid_json" if answer is None else "no_valid_answer_evidence"
        return {**report, "checks": [], "failure_reason": reason,
                "message": _failure_message(answer, report.get("generation_diagnostic") or {})}
    return {**report, "status": "complete", "message": "Web response and evidence checks are ready."}
