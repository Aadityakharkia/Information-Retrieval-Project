"""Find a sourced age-prevalence statement for a medical topic through SearXNG.

This is supplementary epidemiology, never a prediction about the current patient.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from backend.web.verify import VerificationError, _json_model, _read_source, fit_excerpts, web_results

_cache = {}
DOMAINS = ("who.int", "cdc.gov", "nih.gov", "nhs.uk", "nice.org.uk", "mayoclinic.org", "cancer.org", "diabetes.org")


def _trusted(url):
    host = (urlsplit(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in DOMAINS)


def affected_age_group(topic):
    cached = _cache.get(topic)
    if cached and time.monotonic() - cached[0] < 3600:
        return cached[1]
    empty = {"status": "unavailable", "age_group": None, "reason": "No clear, cited age-prevalence evidence was found."}
    try:
        sources = web_results(f"{topic} highest prevalence most affected age group (site:who.int OR site:cdc.gov OR site:nih.gov OR site:nhs.uk OR site:mayoclinic.org)")
    except VerificationError:
        return {**empty, "reason": "Web evidence is unavailable while the search service is offline."}
    trusted = [s for s in sources if _trusted(s["url"])]
    with ThreadPoolExecutor(max_workers=5) as pool:
        pages = list(pool.map(lambda s: _read_source(s, f"{topic} age prevalence incidence highest", None), trusted))
    pages = [s for s in pages if s["readable"] and s.get("excerpt") and _trusted(s["url"])]
    if not pages:
        return empty
    fit_excerpts(pages, f"{topic} age prevalence incidence highest")
    value, model = _json_model(
        'Identify the age group with the HIGHEST prevalence or incidence of the exact medical condition in the supplied evidence. '
        'A page merely mentioning an age or increased risk is insufficient. Do not confuse severity, risk of complications, recommended screening age or a study recruitment range with the most affected group. '
        'Use a current explicit comparison and state its population/geography and metric. If there is no clear comparison or sources disagree return {"age_group":null}. '
        'Otherwise return {"age_group":"exact age phrase copied from the quotation", "source_rank":integer, "quote":"one exact contiguous quotation, 40–600 characters", "population":"population, geography and prevalence/incidence context, including date if reported"}.',
        {"topic": topic, "pages": [{"rank": s["rank"], "url": s["url"], "text": s["excerpt"]} for s in pages]},
    )
    if not isinstance(value, dict) or not isinstance(value.get("age_group"), str):
        return empty
    group, quote = value["age_group"].strip(), value.get("quote", "")
    page = next((s for s in pages if type(value.get("source_rank")) is int and s["rank"] == value["source_rank"]), None)
    norm = lambda s: " ".join(s.split()).casefold()
    if (not page or not isinstance(quote, str) or not 40 <= len(quote) <= 600 or not 2 <= len(group) <= 100
            or norm(quote) not in norm(page["excerpt"]) or norm(group) not in norm(quote)):
        return empty
    result = {"status": "found", "age_group": group, "quote": quote, "source_url": page["url"], "source_title": page["title"],
              "population": str(value.get("population", ""))[:400], "model": model}
    if len(_cache) >= 128:
        _cache.pop(next(iter(_cache)))
    _cache[topic] = (time.monotonic(), result)
    return result
