// Claim reports are rendered as text nodes: external pages and model output never become HTML.
const form = document.getElementById("claimForm");
const input = document.getElementById("claimInput");
const list = document.getElementById("claimReportList");
const message = document.getElementById("claimMessage");
const section = document.getElementById("claimReports");
const exportButton = document.getElementById("exportClaims");
const labels = { supported: "Supported", contradicted: "Contradicted", mixed: "Mixed evidence", inconclusive: "Inconclusive", supports: "Supports", contradicts: "Contradicts", insufficient: "Insufficient evidence", unassessed: "Not assessed" };
let reports = [];
let stats = { total: 0, supported: 0, contradicted: 0, mixed: 0, inconclusive: 0 };
const history = document.getElementById("claimHistory");
const totalsToggle = document.getElementById("claimTotalsToggle");

totalsToggle.addEventListener("click", () => {
  history.hidden = !history.hidden;
  totalsToggle.setAttribute("aria-expanded", String(!history.hidden));
});

function renderMeter() {
  document.getElementById("claimTotal").textContent = stats.total;
  const unknown = stats.mixed + stats.inconclusive;
  document.getElementById("claimTrueCount").textContent = `${stats.supported} supported`;
  document.getElementById("claimFalseCount").textContent = `${stats.contradicted} contradicted`;
  document.getElementById("claimUnknownCount").textContent = `${unknown} unresolved`;
  document.getElementById("claimUnknownCount").hidden = !unknown;
  [["claimTrueBar", stats.supported], ["claimFalseBar", stats.contradicted], ["claimUnknownBar", unknown]].forEach(([id, count]) => {
    document.getElementById(id).style.width = `${stats.total ? count / stats.total * 100 : 0}%`;
  });
  document.getElementById("claimMeter").setAttribute("aria-label", `${stats.total} claims checked: ${stats.supported} supported, ${stats.contradicted} contradicted, ${unknown} unresolved. Website totals; saved reports are private to this browser.`);
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || `Request failed (HTTP ${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function link(url, text) {
  const a = el("a", "claim-source-link", text);
  try {
    const parsed = new URL(url);
    if (!["https:", "http:"].includes(parsed.protocol)) return el("span", "", text);
    a.href = parsed.href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.referrerPolicy = "no-referrer";
  } catch { return el("span", "", text); }
  return a;
}

function render() {
  renderMeter();
  list.replaceChildren();
  exportButton.hidden = !reports.length;
  if (!reports.length) {
    list.append(el("p", "claim-empty", "No saved reports."));
    return;
  }
  reports.forEach((report, index) => {
    const card = el("details", "claim-report");
    card.open = index === 0;
    const summary = el("summary", "claim-report-title");
    summary.append(el("span", "", report.input));
    const verdicts = new Set(report.checks.map(c => c.verdict));
    const verdict = verdicts.size === 0 ? "inconclusive" : verdicts.size === 1 ? [...verdicts][0] : "mixed";
    summary.append(el("span", `claim-badge ${verdict}`, labels[verdict] || "Inconclusive"));
    card.append(summary);
    card.append(el("p", "claim-hint", `${new Date(report.checked_at).toLocaleString()} · ${report.kind === "search" ? "Main search evidence" : report.kind === "website" ? "Website claims" : "Claim check"}`));
    card.append(el("p", "claim-hint", report.scope));
    if (report.message && !report.checks.length) card.append(el("p", "claim-explanation", report.message));
    if (report.website) card.append(link(report.website, "Submitted website ↗"));
    report.checks.forEach(check => {
      const body = el("div", "claim-check");
      body.append(el("h3", "", check.claim));
      body.append(el("span", `claim-badge ${check.verdict}`, labels[check.verdict] || "Inconclusive"));
      body.append(el("p", "claim-explanation", check.explanation));
      const readable = check.sources.filter(s => s.readable).length;
      body.append(el("p", "claim-hint", `${check.sources.length}/10 web results retrieved · ${readable} pages read${check.model ? ` · Assessed by ${check.model}` : ""}`));
      if (check.sources.length < 10) body.append(el("p", "claim-hint", "Coverage is limited: fewer than 10 independent results were available."));
      if (check.sources.length) {
        const evidence = el("details", "claim-evidence");
        evidence.append(el("summary", "", "Evidence & sources"));
        check.sources.forEach(source => {
          const row = el("article", "claim-source");
          row.append(link(source.url, `${source.rank}. ${source.title || source.url} ↗`));
          row.append(el("span", `claim-badge ${source.stance}`, source.readable ? (labels[source.stance] || "Not assessed") : "Unreadable"));
          if (source.quote) row.append(el("blockquote", "", source.quote));
          if (source.reason) row.append(el("p", "claim-hint", source.reason));
          evidence.append(row);
        });
        body.append(evidence);
      }
      card.append(body);
    });
    const remove = el("button", "claim-text-button", "Delete this report");
    remove.type = "button";
    remove.addEventListener("click", async () => {
      if (!confirm("Delete this saved verification report?")) return;
      remove.disabled = true;
      try {
        await request(`/api/verifications/${report.id}`, { method: "DELETE" });
        reports = reports.filter(r => r.id !== report.id);
        render();
      } catch (error) { message.textContent = error.message; remove.disabled = false; }
    });
    card.append(remove);
    list.append(card);
  });
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const value = input.value.trim();
  if (!value || form.dataset.busy) return;
  form.dataset.busy = "true";
  form.querySelector("button").disabled = true;
  input.readOnly = true;
  section.setAttribute("aria-busy", "true");
  message.classList.remove("error");
  message.textContent = "Searching the web and collecting evidence… Website checks can take a few minutes.";
  section.scrollIntoView({ behavior: "smooth", block: "nearest" });
  try {
    const report = await request("/api/verify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ input: value }) });
    stats = report.stats;
    reports = [report, ...reports].slice(0, 50);
    render();
    history.hidden = false;
    totalsToggle.setAttribute("aria-expanded", "true");
    message.textContent = report.checks.some(c => c.search_unavailable) ? "Web search is offline. This attempt was saved as inconclusive; retry when the search service is available." : "Report saved. Review the evidence below.";
    input.value = "";
  } catch (error) {
    message.classList.add("error");
    message.textContent = error.message;
  } finally {
    delete form.dataset.busy;
    form.querySelector("button").disabled = false;
    input.readOnly = false;
    section.setAttribute("aria-busy", "false");
  }
});

exportButton.addEventListener("click", () => {
  const lines = ["HealthNest — Claim Verification Report", new Date().toLocaleString(), "", "Evidence assessments, not guarantees of truth. Up to 50 checks are retained in this browser's history.", ""];
  reports.forEach(report => {
    lines.push(`INPUT: ${report.input}`, `Checked: ${report.checked_at}`, report.scope, "");
    report.checks.forEach(check => {
      lines.push(`CLAIM: ${check.claim}`, `VERDICT: ${labels[check.verdict]}`, check.explanation, `Web results: ${check.sources.length}/10`, "");
      check.sources.forEach(s => lines.push(`[${s.rank}] ${s.title}`, s.url, s.readable ? (labels[s.stance] || "Not assessed") : "Unreadable", s.quote ? `Quotation: ${s.quote}` : "", s.reason || "", ""));
    });
    lines.push("────────────────────────", "");
  });
  const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "HealthNest_Claim_Report.txt";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

request("/api/verifications").then(data => { reports = data.reports; stats = data.stats; render(); }).catch(error => {
  document.getElementById("claimTotal").textContent = "—";
  document.getElementById("claimTrueCount").textContent = "Supported";
  document.getElementById("claimFalseCount").textContent = "Contradicted";
  document.getElementById("claimMeter").setAttribute("aria-label", "Claim totals are unavailable");
  message.textContent = error.status === 404 ? "Restart HealthNest to enable claim verification." : `Saved reports could not be loaded. ${error.message}`;
});
