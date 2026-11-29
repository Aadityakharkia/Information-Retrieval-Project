/** My Health: health profile, prescriptions and blood test analysis, and search history. */
import {
  clearHistory, deleteDocument, deleteEverything, deleteProfile, deleteSearch, fetchDocuments, fetchHistory, fetchProfile,
  openAnswer, saveProfile, uploadDocument
} from "./api.js";

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text; // textContent: names, questions and PDF text are user input
  return node;
}

function say(text, isError = false) {
  $("pageMessage").textContent = text;
  $("pageMessage").classList.toggle("error", isError);
}

const when = (seconds) => new Date(seconds * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

async function run(action, done) {
  try {
    await action();
    if (done) say(done);
  } catch (err) {
    say(err.message, true);
  }
}

// ---------------------------------------------------------------------------
// Health profile + BMI
// ---------------------------------------------------------------------------
let currentProfile = null;
const form = $("profileForm");

function bmiOf(h, w, age) {
  if (!h || !w) return null;
  const value = Math.round((w / (h / 100) ** 2) * 10) / 10;
  if (!isFinite(value)) return null;
  if (age && age < 18) return { value, category: null, note: "Adult BMI bands do not apply under 18; doctors use BMI-for-age charts." };
  const [category, range] = value < 18.5 ? ["Underweight", "below 18.5"] : value < 25 ? ["Normal", "18.5 - 24.9"] : value < 30 ? ["Overweight", "25 - 29.9"] : ["Obese", "30 or more"];
  const note = value >= 23 && value < 25 ? "For South Asian adults, health risk already rises from a BMI of 23 (WHO Asia-Pacific)." : `WHO band: ${range}.`;
  return { value, category, note };
}

function drawBmi() {
  const v = (name) => parseFloat(form.elements[name].value);
  const b = bmiOf(v("height_cm"), v("weight_kg"), v("age"));
  const marker = $("bmiMarker");
  $("bmiValue").textContent = b ? b.value.toFixed(1) : "–";
  $("bmiCategory").textContent = b && b.category ? b.category : "";
  $("bmiCategory").dataset.cat = b && b.category ? b.category.toLowerCase() : "";
  $("bmiNote").textContent = b ? b.note : "Enter height and weight to calculate BMI = weight (kg) / height (m)².";
  marker.hidden = !b;
  if (b) marker.style.left = `${Math.max(1, Math.min(99, ((b.value - 15) / 25) * 100))}%`;
}

function fillForm(p) {
  ["name", "gender", "age", "height_cm", "weight_kg"].forEach((k) => {
    form.elements[k].value = p && p[k] !== null && p[k] !== undefined ? p[k] : "";
  });
  $("btnClearProfile").hidden = !p;
  const first = p && p.name ? p.name.split(" ")[0] : null;
  $("myTitle").textContent = first ? `${first}'s Health` : "My Health";
  drawBmi();
}

async function showProfile() {
  const data = await fetchProfile();
  currentProfile = data.profile;
  fillForm(currentProfile);
}

form.addEventListener("input", drawBmi);
form.addEventListener("submit", (e) => {
  e.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
  run(async () => {
    const data = await saveProfile(values);
    currentProfile = data.profile;
    fillForm(currentProfile);
    await showDocuments(); // gender-specific report ranges may change
  }, "Profile saved. Your searches are now personalised.");
});
$("btnClearProfile").addEventListener("click", () => {
  if (!window.confirm("Remove your health profile? Your documents and history are kept.")) return;
  run(async () => {
    await deleteProfile();
    currentProfile = null;
    fillForm(null);
    await showDocuments();
  }, "Profile removed.");
});
const useProfile = $("useProfile");
useProfile.checked = localStorage.getItem("hn_use_profile") !== "false";
useProfile.addEventListener("change", () => {
  localStorage.setItem("hn_use_profile", String(useProfile.checked));
  say(useProfile.checked ? "Searches will use your profile." : "Searches will not use your profile.");
});

// ---------------------------------------------------------------------------
// Blood test report dashboard
// ---------------------------------------------------------------------------
const STATUS = { above: { label: "High", arrow: "↑" }, below: { label: "Low", arrow: "↓" }, within: { label: "Normal", arrow: "✓" } };
const plainMedicine = (m) => m.split(/[(/]/)[0].replace(/\b(oral|for an episode|if advised)\b/gi, "").trim();

function donut(summary) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 120 120");
  svg.setAttribute("class", "donut");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${summary.within} of ${summary.compared} values in range`);
  const r = 48, c = 2 * Math.PI * r;
  let offset = 0;
  const ring = (cls, n) => {
    if (!n) return;
    const seg = document.createElementNS(NS, "circle");
    Object.entries({ cx: 60, cy: 60, r, fill: "none", "stroke-width": 14, class: cls, "stroke-dasharray": `${(n / summary.compared) * c} ${c}`,
      "stroke-dashoffset": -offset, transform: "rotate(-90 60 60)" }).forEach(([k, v]) => seg.setAttribute(k, v));
    svg.append(seg);
    offset += (n / summary.compared) * c;
  };
  const bg = document.createElementNS(NS, "circle");
  Object.entries({ cx: 60, cy: 60, r, fill: "none", "stroke-width": 14, class: "seg-bg" }).forEach(([k, v]) => bg.setAttribute(k, v));
  svg.append(bg);
  ring("seg-within", summary.within);
  ring("seg-above", summary.above);
  ring("seg-below", summary.below);
  const t = document.createElementNS(NS, "text");
  Object.entries({ x: 60, y: 58, "text-anchor": "middle", class: "donut-num" }).forEach(([k, v]) => t.setAttribute(k, v));
  t.textContent = summary.within_pct === null ? "–" : `${summary.within_pct}%`;
  const t2 = document.createElementNS(NS, "text");
  Object.entries({ x: 60, y: 76, "text-anchor": "middle", class: "donut-sub" }).forEach(([k, v]) => t2.setAttribute(k, v));
  t2.textContent = "in range";
  svg.append(t, t2);
  return svg;
}

function tile(label, value, cls) {
  const t = el("div", `stat-tile ${cls || ""}`);
  t.append(el("span", "stat-num", String(value)), el("span", "stat-label", label));
  return t;
}

function rangeBar(test) {
  const wrap = el("div", "range-bar");
  if (!test.bar) {
    wrap.classList.add("empty");
    wrap.title = "This line could not be compared safely";
    return wrap;
  }
  const zone = el("span", "range-zone");
  zone.style.left = `${test.bar.zone_start}%`;
  zone.style.width = `${Math.max(1, test.bar.zone_end - test.bar.zone_start)}%`;
  const mark = el("span", `range-mark ${test.status}`);
  mark.style.left = `${test.bar.marker}%`;
  mark.title = `${test.value}${test.unit ? " " + test.unit : ""}`;
  wrap.append(zone, mark);
  return wrap;
}

function reportDashboard(doc) {
  const a = doc.analysis;
  const box = el("div", "report-dash");
  if (!a || !a.tests.length) {
    box.append(el("p", "text-subtitle", "No test values with a printed range were recognised. You can still ask about this report."));
    return box;
  }
  const s = a.summary;

  // patient details printed on the report -> offer to fill the profile
  const pd = a.patient || {};
  const missing = ["name", "age", "gender"].filter((k) => pd[k] && (!currentProfile || !currentProfile[k]));
  if (missing.length) {
    const offer = el("div", "report-offer");
    const desc = [pd.name, pd.age ? `${pd.age} years` : null, pd.gender].filter(Boolean).join(", ");
    offer.append(el("span", "", `This report is for ${desc}.`));
    const btn = el("button", "btn-pill btn-outline btn-small", "Use in my profile");
    btn.type = "button";
    btn.addEventListener("click", () => run(async () => {
      const merged = { ...(currentProfile || {}) };
      missing.forEach((k) => (merged[k] = pd[k]));
      const data = await saveProfile(merged);
      currentProfile = data.profile;
      fillForm(currentProfile);
      await showDocuments();
    }, "Profile updated from the report."));
    offer.append(btn);
    box.append(offer);
  }

  // 1. Summary: donut + tiles + panel bars
  const top = el("div", "report-summary");
  top.append(donut(s));
  const tiles = el("div", "stat-tiles");
  tiles.append(tile("Tests found", s.found), tile("In range", s.within, "ok"), tile("High", s.above, "hi"), tile("Low", s.below, "lo"));
  if (s.not_compared) tiles.append(tile("Not compared", s.not_compared, "muted"));
  const panels = el("div", "panel-bars");
  a.panels.forEach((p) => {
    const total = p.within + p.above + p.below;
    const row = el("div", "panel-bar-row");
    const bar = el("div", "panel-bar");
    [["within", p.within], ["above", p.above], ["below", p.below]].forEach(([k, n]) => {
      if (!n) return;
      const seg = el("span", `pb-${k}`);
      seg.style.width = `${(n / total) * 100}%`;
      seg.title = `${n} ${STATUS[k].label.toLowerCase()}`;
      bar.append(seg);
    });
    const abnormal = p.above + p.below;
    row.append(el("span", "panel-name", p.panel), bar, el("span", "panel-count", abnormal ? `${abnormal}/${total} out of range` : `${total}/${total} normal`));
    panels.append(row);
  });
  const right = el("div", "report-summary-right");
  right.append(tiles, panels);
  top.append(right);
  box.append(top);

  // 2. Results table grouped by panel
  const table = el("div", "result-table");
  const head = el("div", "result-row result-head");
  ["Test", "Result", "Where it falls", "Reference", "Status"].forEach((h) => head.append(el("span", "", h)));
  table.append(head);
  const byPanel = new Map();
  a.tests.forEach((t) => {
    if (!byPanel.has(t.panel)) byPanel.set(t.panel, []);
    byPanel.get(t.panel).push(t);
  });
  const order = a.panels.map((p) => p.panel);
  [...byPanel.keys()].sort((x, y) => (order.indexOf(x) + 1 || 99) - (order.indexOf(y) + 1 || 99)).forEach((panel) => {
    table.append(el("div", "result-group", panel));
    byPanel.get(panel).forEach((t) => {
      const row = el("div", `result-row ${t.status || "unknown"}`);
      const name = el("span", "result-name");
      name.append(el("strong", "", t.name));
      if (t.about) name.append(el("small", "", t.about));
      const val = el("span", "result-val");
      val.append(el("strong", "", t.value), el("small", "", t.unit || ""));
      const ref = el("span", "result-ref", t.range);
      if (t.range_note) ref.append(el("small", "", t.range_note));
      const st = el("span", "result-status");
      if (t.status) {
        st.append(el("span", `status-chip ${t.status}`, `${STATUS[t.status].arrow} ${STATUS[t.status].label}`));
        if (t.deviation_pct) st.append(el("small", "", `${t.deviation_pct}% ${t.status === "above" ? "above" : "below"} range`));
      } else {
        st.append(el("span", "status-chip unknown", "Not compared"));
      }
      row.append(name, val, rangeBar(t), ref, st);
      table.append(row);
    });
  });
  box.append(table);

  // 3. What the out-of-range values may mean, and medicines doctors commonly use
  const flagged = a.tests.filter((t) => t.status === "above" || t.status === "below");
  if (flagged.length) {
    const sec = el("div", "insight-section");
    sec.append(el("h3", "insight-title", `Needs attention (${flagged.length})`));
    const grid = el("div", "insight-grid");
    flagged.sort((x, y) => (y.deviation_pct || 0) - (x.deviation_pct || 0)).forEach((t) => {
      const card = el("article", `insight-card ${t.status}`);
      const h = el("div", "insight-head");
      h.append(el("span", `status-chip ${t.status}`, `${STATUS[t.status].arrow} ${STATUS[t.status].label}`), el("strong", "", t.display_name || t.name));
      card.append(h, el("p", "insight-value", `${t.value}${t.unit ? " " + t.unit : ""} · range ${t.range}` + (t.deviation_pct ? ` · ${t.deviation_pct}% ${t.status} the limit` : "")));
      const g = t.guidance;
      if (g && g.conditions.length) {
        card.append(el("h4", "", "Commonly associated with"));
        const ul = el("ul", "insight-list");
        g.conditions.forEach((c) => ul.append(el("li", "", c)));
        card.append(ul);
      }
      if (g && g.medicines.length) {
        card.append(el("h4", "", "Medicines doctors commonly use"));
        const chips = el("div", "med-chips");
        g.medicines.forEach((m) => {
          const name = plainMedicine(m);
          const b = el("button", "med-chip", m);
          b.type = "button";
          b.title = `Read about ${name} in HealthNest`;
          b.addEventListener("click", () => openAnswer(`What is ${name} used for and what are its side effects?`));
          chips.append(b);
        });
        card.append(chips);
      }
      if (g && g.advice.length) {
        card.append(el("h4", "", "What usually helps"));
        const ul = el("ul", "insight-list");
        g.advice.forEach((c) => ul.append(el("li", "", c)));
        card.append(ul);
      }
      if (!g) card.append(el("p", "private-meta", "HealthNest has no reference notes for this test yet."));
      const ask = el("button", "btn-pill btn-outline btn-small insight-ask", `Ask: why is my ${t.display_name || t.name} ${t.status === "above" ? "high" : "low"}?`);
      ask.type = "button";
      ask.addEventListener("click", () => openAnswer(`Why is my ${t.name} ${t.status === "above" ? "high" : "low"}? What does it mean?`));
      card.append(ask);
      grid.append(card);
    });
    sec.append(grid);
    sec.append(el("p", "report-disclaimer",
      "Medicines are listed for education only: they are what doctors commonly use for these conditions, not a prescription for you. " +
      "Never start, stop or change a medicine without your doctor. A value outside the printed range is not a diagnosis; ranges differ between laboratories."));
    box.append(sec);
  } else if (s.compared) {
    box.append(el("p", "report-allgood", `All ${s.compared} compared values are inside the ranges printed on your report.` +
      (s.not_compared ? ` ${s.not_compared} line(s) could not be compared; check them on the report.` : "")));
  }
  return box;
}

async function showDocuments() {
  const docs = await fetchDocuments();
  const list = $("documentList");
  list.replaceChildren();
  if (!docs.length) list.append(el("p", "text-subtitle", "No documents yet."));
  docs.forEach((doc) => {
    const card = el("article", "private-card");
    const row = el("div", "private-row");
    const title = el("div", "private-grow");
    const nameLine = el("div", "doc-title");
    nameLine.append(el("span", `doc-kind ${doc.kind}`, doc.kind === "report" ? "Report" : "Prescription"), el("strong", "", doc.filename));
    title.append(nameLine, el("p", "private-meta", `${doc.pages} page${doc.pages === 1 ? "" : "s"}, added ${when(doc.created)}`));
    const remove = el("button", "btn-pill btn-outline btn-small", "Delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${doc.filename}`);
    remove.addEventListener("click", () => run(async () => {
      await deleteDocument(doc.id);
      await showDocuments();
    }, `${doc.filename} deleted.`));
    row.append(title, remove);
    card.append(row);
    if (doc.kind === "report") {
      card.append(reportDashboard(doc));
    }
    if (doc.medicines.length) card.append(el("p", "", `Medicines found: ${doc.medicines.join(", ")}`));
    if (doc.kind !== "report" && !doc.medicines.length) card.append(el("p", "", "No medicines or test values recognised. You can still ask about this document."));
    const details = el("details", "");
    details.append(el("summary", "", "Show the text HealthNest read"), el("pre", "private-text", doc.text));
    card.append(details);
    list.append(card);
  });
}

async function showHistory() {
  const items = await fetchHistory();
  const list = $("historyList");
  list.replaceChildren();
  $("btnClearHistory").hidden = !items.length;
  if (!items.length) list.append(el("li", "text-subtitle", "No searches yet."));
  items.forEach((item) => {
    const row = el("li", "private-row");
    const ask = el("button", "link-btn", item.query);
    ask.type = "button";
    ask.addEventListener("click", () => openAnswer(item.query));
    const remove = el("button", "btn-pill btn-outline btn-small", "Remove");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove search: ${item.query}`);
    remove.addEventListener("click", () => run(async () => {
      await deleteSearch(item.id);
      await showHistory();
    }));
    const left = el("div", "private-grow");
    left.append(ask, el("p", "private-meta", when(item.created)));
    row.append(left, remove);
    list.append(row);
  });
}

$("pdfInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  say(`Reading ${file.name}…`);
  await run(async () => {
    const doc = await uploadDocument(file);
    await showDocuments();
    const s = doc.analysis && doc.analysis.summary;
    say(s && s.found
      ? `${doc.filename} analysed: ${s.found} test values, ${s.above} high, ${s.below} low. Please check that the text was read correctly.`
      : `${doc.filename} added. Please check that the text was read correctly.`);
  });
  e.target.value = "";
});

$("btnClearHistory").addEventListener("click", () => {
  if (!window.confirm("Clear your whole search history? This cannot be undone.")) return;
  run(async () => { await clearHistory(); await showHistory(); }, "Search history cleared.");
});

$("btnDeleteAll").addEventListener("click", () => {
  if (!window.confirm("Delete your profile, all your documents and search history? This cannot be undone.")) return;
  run(async () => {
    await deleteEverything();
    sessionStorage.removeItem("hn_question");
    currentProfile = null;
    fillForm(null);
    await Promise.all([showDocuments(), showHistory()]);
  }, "All your data was deleted.");
});

run(async () => {
  await showProfile();
  await Promise.all([showDocuments(), showHistory()]);
});
