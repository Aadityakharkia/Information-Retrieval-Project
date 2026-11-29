const LABELS = { supported: "Supported", contradicted: "Contradicted", mixed: "Mixed evidence", inconclusive: "Unresolved", supports: "Supports", contradicts: "Contradicts", insufficient: "Insufficient evidence", unassessed: "Not assessed" };

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function sourceLink(source, text) {
  try {
    const url = new URL(source.url);
    if (!["https:", "http:"].includes(url.protocol)) throw new Error("Invalid URL");
    const a = el("a", "claim-source-link", text);
    a.href = url.href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.referrerPolicy = "no-referrer";
    return a;
  } catch { return el("span", "", text); }
}

function renderReport(content, report) {
  content.replaceChildren();
  const checks = report.checks || [];
  const sources = new Map((report.sources || []).map(s => [s.rank, s]));
  (report.web_answer || []).forEach(statement => {
    const p = el("p", "web-evidence-statement", statement.text + " ");
    (statement.citations || []).forEach(citation => {
      const source = sources.get(citation.rank);
      if (source) p.append(sourceLink(source, `[${citation.rank}]`), document.createTextNode(" "));
    });
    p.append(el("span", `claim-badge ${statement.verdict}`, LABELS[statement.verdict] || "Unresolved"));
    content.append(p);
  });
  if (!checks.length) {
    if (sources.size) {
      const details = el("details", "claim-evidence");
      details.append(el("summary", "", `Retrieved sources (${sources.size})`));
      sources.forEach(source => {
        const row = el("article", "claim-source");
        row.append(sourceLink(source, `${source.rank}. ${source.title || source.url} ↗`));
        (source.passages || []).forEach(quote => row.append(el("blockquote", "", quote)));
        if (!source.readable && source.reason) row.append(el("p", "claim-hint", source.reason));
        details.append(row);
      });
      content.append(details);
    }
    return;
  }

  const counts = { supported: 0, contradicted: 0, unresolved: 0 };
  checks.forEach(check => {
    if (check.verdict === "supported" || check.verdict === "contradicted") counts[check.verdict]++;
    else counts.unresolved++;
  });
  const details = el("details", "web-evidence-details");
  const toggle = el("summary", "claim-totals-toggle");
  const heading = el("span", "claim-total-heading");
  heading.append(el("span", "", "Web claims checked"), el("strong", "", checks.length));
  const meter = el("span", "claim-meter");
  meter.setAttribute("role", "img");
  meter.setAttribute("aria-label", `${checks.length} claims: ${counts.supported} supported, ${counts.contradicted} contradicted, ${counts.unresolved} unresolved`);
  [["claim-meter-true", counts.supported], ["claim-meter-false", counts.contradicted], ["claim-meter-unknown", counts.unresolved]].forEach(([cls, n]) => {
    const segment = el("span", cls);
    segment.style.width = `${n / checks.length * 100}%`;
    meter.append(segment);
  });
  const labels = el("span", "claim-meter-labels");
  const positive = el("span", "claim-true-label");
  positive.append(el("span", "claim-dot"), document.createTextNode(`${counts.supported} supported`));
  const negative = el("span", "claim-false-label");
  negative.append(el("span", "claim-dot"), document.createTextNode(`${counts.contradicted} contradicted`));
  labels.append(positive, negative);
  if (counts.unresolved) labels.append(el("span", "", `${counts.unresolved} unresolved`));
  toggle.append(heading, meter, labels, el("span", "claim-hint", "View evidence and sources"));
  details.append(toggle);
  checks.forEach(check => {
    const card = el("article", "claim-check");
    card.append(el("h3", "", check.claim), el("span", `claim-badge ${check.verdict}`, LABELS[check.verdict] || "Unresolved"), el("p", "claim-explanation", check.explanation));
    const evidence = el("details", "claim-evidence");
    evidence.append(el("summary", "", "Source quotations"));
    (check.sources || []).forEach(source => {
      const row = el("div", "claim-source");
      row.append(sourceLink(source, `${source.rank}. ${source.title || source.url} ↗`));
      row.append(el("span", `claim-badge ${source.stance}`, source.readable ? LABELS[source.stance] || "Not assessed" : "Unreadable"));
      if (source.quote) row.append(el("blockquote", "", source.quote));
      if (source.reason) row.append(el("p", "claim-hint", source.reason));
      evidence.append(row);
    });
    card.append(evidence);
    details.append(card);
  });
  content.append(details);
  content.append(el("p", "claim-hint", `${(report.sources || []).length}/10 web results retrieved · ${(report.sources || []).filter(s => s.readable).length} pages read.`));
}

export function createSearchEvidencePanel() {
  const card = document.getElementById("webEvidenceCard");
  const content = document.getElementById("webEvidenceContent");
  const message = document.getElementById("webEvidenceMessage");
  const button = document.getElementById("webEvidenceSearch");
  const dismiss = document.getElementById("webEvidenceDismiss");
  let current = null;

  function update(data) {
    const eligible = data.web_evidence_token && !data.memory_used && ["answered", "abstained"].includes(data.status);
    if (eligible && current?.question === data.question) {
      current.token = data.web_evidence_token;
      return;
    }
    current = eligible ? { question: data.question, token: data.web_evidence_token } : null;
    card.hidden = !eligible;
    card.setAttribute("aria-busy", "false");
    content.replaceChildren();
    message.textContent = "";
    button.disabled = false;
    button.hidden = false;
    dismiss.hidden = false;
    button.textContent = "Search the web";
  }

  dismiss.addEventListener("click", () => { card.hidden = true; });
  button.addEventListener("click", async () => {
    const search = current;
    if (!search || button.disabled || button.hidden) return;
    button.disabled = true;
    dismiss.hidden = true;
    card.setAttribute("aria-busy", "true");
    message.textContent = "Searching the web and checking sources…";
    try {
      const response = await fetch("/api/search-evidence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: search.token }),
      });
      const report = await response.json().catch(() => null);
      if (current !== search) return;
      if (response.status === 410 || response.status === 403) {
        button.hidden = true;
        message.textContent = "Refresh this answer to request a new web search.";
        return;
      }
      if (!response.ok || !report) throw new Error(report?.error || "Web evidence is currently unavailable.");
      renderReport(content, report);
      message.textContent = report.message;
      button.hidden = report.status === "complete";
    } catch (error) {
      if (current !== search) return;
      message.textContent = error.message;
    } finally {
      if (current === search) {
        card.setAttribute("aria-busy", "false");
        button.textContent = "Retry web search";
        button.disabled = false;
      }
    }
  });
  return { update };
}
