# Claim verification

On a public answer page, choose **Search the web** for additional evidence. Its bar
uses green for supported, red for contradicted, grey for unresolved. Click it to
view the evidence for that response. The homepage's separate verification input
and global counter have been removed. Manual claim/URL verification and retained
reports remain available through the API; private patient data is unchanged.

## Start the search service

In a separate terminal run `make claim-search`. This downloads the official
[SearXNG source](https://github.com/searxng/searxng), installs its dependencies in
an isolated `.searxng/venv`, enables Google, Yahoo, Mojeek, Brave and DuckDuckGo plus the JSON search API, and serves
the private instance on `127.0.0.1:8080`. It requires Python 3.12 or later,
Git, and network access to GitHub and PyPI. It does not install Docker or change
system packages. First installation may take several minutes. Stop it with Ctrl-C;
subsequent runs reuse the installation. SearXNG runs separately under its AGPL-3.0
license; no SearXNG source is copied into HealthNest.

An existing self-hosted instance can be used by setting `SEARXNG_URL` in `.env`.
Enable `json` under `search.formats` and the engines listed in `SEARCH_ENGINES`
(default `google,yahoo,mojeek,brave,duckduckgo`; Mojeek is inactive in SearXNG's
defaults and must be set `inactive: false`). Bing is excluded: its scraped results
were frequently unrelated to the query. The service URL is
trusted operator configuration and is never accepted from browser input.
See the official [search API](https://docs.searxng.org/dev/search_api.html).

Restart HealthNest (`make serve`) after changing `.env` or backend code. An existing
OpenAI/Groq configuration or a working Ollama model is required for assessment.
The offline extractive generator never supplies a truth verdict.

## Evidence and verdicts

- Query SearXNG with all `SEARCH_ENGINES` at once, preserving SearXNG's merged order;
  deduplicate up to 10 results, paginating at most twice. Google often blocks automated
  queries (HTTP 403, suspended by SearXNG for a few minutes), so the other engines keep
  search working; it fails only when every configured engine is unavailable. Each
  source records which engines returned it. Results without a valid host (for
  example unresolved Brave redirect links) are dropped.
- Read bounded HTML/text pages concurrently. Search snippets do not count as evidence.
  PDFs, JavaScript-only, inaccessible, and overly large pages are shown as unreadable.
- For URLs, extract up to three central factual claims, check each separately and
  exclude the submitted site's domain, including redirects back to it. This is not
  an exhaustive website audit or a safety/reputation rating. Extraction uses up to
  the first 18,000 characters of readable text. Reports show the extracted claims.
- Assess each page excerpt with the configured model. Require a contiguous quotation
  of 40–600 characters actually present in the excerpt before counting support or
  contradiction. This validates quotation existence, not semantic entailment.
- Assign supported/contradicted only with at least two website domains and no opposing
  evidence. Opposing evidence yields mixed. Other cases remain inconclusive.
  Domain grouping is a conservative common-suffix heuristic, not a publisher ownership
  or full Public Suffix List analysis; different domains can have the same owner.
- Ranking and domain counts do not establish truth. The model assesses reliability
  and context, but its interpretation can be wrong. Reports provide original links,
  quotes, source accessibility, coverage counts, model name and timestamps for review.
  Results may differ from a user's personalised search pages.

## Storage and privacy

The submitted text, extracted public website text and evidence excerpts go to
SearXNG, its search engines and the configured model provider as needed. Patient profiles and
uploaded documents are not included. Reports are stored in the existing private
SQLite database, scoped to the browser's hashed identity cookie. The latest 50
attempts are retained, including inconclusive search/model outages. The UI supports
individual deletion and downloading a text report; `DELETE /api/me` also removes
verification history. Anyone sharing the browser shares this history.

Website fetches allow only public HTTP(S) on standard ports. DNS answers are checked
and connections pinned to the verified address; every redirect is checked again.
Private/loopback/link-local addresses and credentials are refused. Page/model text
is rendered through text nodes, never inserted as executable HTML.

## API

### Optional main-search evidence

The answer page offers web search for public questions, including when the local
corpus has insufficient evidence. Selecting **Search the web** starts the evidence
request. The age-group badge separately looks up the classified topic in the
background as soon as an eligible answer appears. The main answer remains usable throughout either lookup. The companion searches
up to ten configured-engine results, reads the available pages once, and generates
up to three brief factual response statements. A statement is shown only when at
least one of its supplied quotations exists in a retrieved excerpt. In the same
model call each statement lists supporting and contradicting passage IDs; the server
applies the manual claim-checking rule to them (validated passages from at least two
separate website domains), so one quotation alone is insufficient for the green
supported verdict. Video and social pages (YouTube, Instagram, Facebook, ...) are
skipped because they carry no readable article text.

The answer-page bar summarizes these **web response statements**, not the database
answer or the question itself. Click it for evidence, sources and per-claim reasons.
Reports and actual checked statements contribute to private stored history and
aggregate backend totals. If no statement can be checked, the attempt is saved but no fake claim is
added to the totals. A failed web check can be retried. Refining the same public question preserves its in-page web result.

Generation selects server-assigned passage IDs rather than copying quotations;
IDs resolve only to text actually read from a source. Models may wrap complete JSON
in a preamble or think block; these wrappers are handled without repairing missing
JSON or inventing evidence. If synthesis is unavailable or no valid statement can
be grounded, the card exposes retrieved links and source passages without showing
an unsupported answer or assigning a positive verdict.

Evidence calls explicitly request JSON output from OpenAI/Groq (and JSON format
from Ollama). The companion uses at most 6,000 source characters and ONE model
call for writing and checking all statements (previously two), which keeps it within
free-tier per-minute limits shared with the main answer. Groq limits are per model, so
a rate-limited Groq model falls through to the next one; the evidence call, which runs
in the background, waits up to 45 s for a per-minute limit to reset. Provider diagnostics retain only
provider names, HTTP statuses and failure categories, never credentials, prompts
or raw response bodies. The card distinguishes rate limits, access failures,
timeouts and invalid JSON when those categories are available.

To check the model independently of the running Flask process, run:

```sh
.venv/bin/python -m scripts.check_evidence_model
```

This sends a tiny non-personal JSON probe to the configured model. Restart the
backend after code updates to use the new request format and diagnostic messages.

Only the original public question is submitted; retrieved database passages,
profiles and uploaded document text are excluded. Document-based, self-harm,
emergency and out-of-scope answers do not receive a web-check token.
The companion endpoint requires a browser-bound signed token issued by `/api/ask`,
valid for ten minutes; a server restart invalidates existing tokens. Models and
external pages can still misinterpret evidence, so the response exposes quotations
and labels rather than claiming guaranteed truth.

- `POST /api/search-evidence` with `{"token": "..."}` returns a saved companion
  report and updated site totals. Invalid, expired or other-browser tokens fail
  before any external request.

- `POST /api/verify` with `{"input": "claim or URL"}` returns a saved report (`201`).
  Invalid input returns `400`, unreadable/unsafe submitted URLs return `422`.
- `GET /api/verifications` lists the current browser's retained reports.
- `DELETE /api/verifications/<id>` deletes only a report belonging to this browser.

Run `.venv/bin/python -m pytest tests/test_verification.py` for network-free tests.
