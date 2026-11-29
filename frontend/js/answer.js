/**
 * Dedicated Answer Page Logic (answer.js).
 */

import { askQuestion, fetchClusters, openAnswer, prettyQtype } from "./api.js";
import { createSearchEvidencePanel } from "./search-evidence.js";

const escapeHtml = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

const GENERATOR_LABELS = { openai: "OpenAI", groq: "Groq", ollama: "Ollama", mock: "Offline extractive", verbatim: "Word for word" };
const ORIGIN_LABELS = { prescription: "From your prescription", report: "From your report", database: "From the HealthNest database", combined: "Answer from your documents and the HealthNest database", wikipedia: "From Wikipedia" };
const SUPPORT_LABELS = { verbatim: "Word for word", supported: "Supported" };

document.addEventListener("DOMContentLoaded", async () => {
  const urlParams = new URLSearchParams(window.location.search);
  const question = urlParams.get("q") || sessionStorage.getItem("hn_question");

  const queryTitle = document.getElementById("queryTitle");
  const tagRetriever = document.getElementById("tagRetriever");
  const tagStatus = document.getElementById("tagStatus");
  const skeletonLoader = document.getElementById("skeletonLoader");
  const resultsSection = document.getElementById("resultsSection");
  const emergencyBanner = document.getElementById("emergencyBanner");
  const answerStatusBadge = document.getElementById("answerStatusBadge");
  const sentencesContainer = document.getElementById("sentencesContainer");
  const sourcesContainer = document.getElementById("sourcesContainer");
  const webEvidence = createSearchEvidencePanel();

  if (!question) {
    queryTitle.textContent = "No question specified.";
    skeletonLoader.classList.remove("active");
    return;
  }

  queryTitle.textContent = question;

  // Retrieve options from localStorage
  const retriever = localStorage.getItem("hn_retriever") || "hybrid";
  const topK = parseInt(localStorage.getItem("hn_topK") || "5", 10);
  const model = localStorage.getItem("hn_model") || null; // null -> server default
  const enableAbstain = localStorage.getItem("hn_abstain") !== "false";
  const enableChecker = localStorage.getItem("hn_checker") !== "false";

  const tagMemory = document.getElementById("tagMemory");
  const permissionContainer = document.getElementById("permissionContainer");
  const savedMode = localStorage.getItem("hn_link");
  const linkMode = ["both", "pagerank", "hits", "off"].includes(savedMode) ? savedMode : "both";
  const ageCache = new Map();
  let ageTopic = null;
  let ageRequest = 0;

  // Rocchio feedback marks for the sources on screen: chunk_id -> "relevant" | "non_relevant".
  // Declared before the first answer is drawn, because renderAnswerData() resets it.
  const marks = new Map();
  const pseudoButton = document.getElementById("btnPseudo");
  const feedbackMessage = document.getElementById("inspectorFeedback");
  let displayedAnswer = null;
  // Explore panel state (also declared before the first render)
  let searchedFor = question;
  const tabs = [...document.querySelectorAll(".explore-tab")];
  const pct = (p) => `${Math.round((p || 0) * 100)}%`;
  let clusterMethod = "kmeans";
  let clusterK = 3;
  const clusterCache = new Map();

  const payload = {
    question,
    retriever,
    top_k: topK,
    model,
    enable_abstain: enableAbstain,
    enable_checker: enableChecker,
    link_mode: linkMode,
    use_profile: localStorage.getItem("hn_use_profile") !== "false"
  };

  tagRetriever.textContent = `Retriever: ${retriever.toUpperCase()}`;

  const skeletonStatusText = document.getElementById("skeletonStatusText");
  const skeletonStatusSub = document.getElementById("skeletonStatusSub");
  const stepNode1 = document.getElementById("stepNode1");
  const stepNode2 = document.getElementById("stepNode2");
  const stepNode3 = document.getElementById("stepNode3");
  const trackFill1 = document.getElementById("trackFill1");
  const trackFill2 = document.getElementById("trackFill2");

  // Multi-phase progress pipeline step simulation
  const step2Timer = setTimeout(() => {
    if (skeletonStatusText) skeletonStatusText.textContent = "Phase 2: Reciprocal Rank Fusion (RRF k=60)...";
    if (skeletonStatusSub) skeletonStatusSub.textContent = retriever === "rrf" ? "Combining TF-IDF cosine and BM25 rank positions..." : "Merging sparse keyword rankings and dense vector cosine similarities...";
    if (trackFill1) trackFill1.style.width = "100%";
    if (stepNode2) stepNode2.classList.add("active");
  }, 550);

  const step3Timer = setTimeout(() => {
    if (skeletonStatusText) skeletonStatusText.textContent = "Phase 3: Clinical Evidence Grounding & Verification...";
    if (skeletonStatusSub) skeletonStatusSub.textContent = "Validating sentence claims against retrieved medical evidence...";
    if (trackFill2) trackFill2.style.width = "100%";
    if (stepNode3) stepNode3.classList.add("active");
  }, 1150);

  try {
    const data = await askQuestion(payload);

    renderAnswerData(data);
  } catch (err) {
    queryTitle.textContent = "Error Loading Answer";
    sentencesContainer.innerHTML = `<p style="color:#c5221f; font-weight:700;">${escapeHtml(err.message)}</p>`;
  } finally {
    clearTimeout(step2Timer);
    clearTimeout(step3Timer);
    // Smooth transition from skeleton to results
    skeletonLoader.classList.add("fade-out");
    setTimeout(() => {
      skeletonLoader.classList.remove("active");
      skeletonLoader.style.display = "none";
      resultsSection.style.display = "block";
      // Force reflow for smooth opacity/translate transition
      void resultsSection.offsetHeight;
      resultsSection.classList.add("visible");
    }, 400);
  }

  function renderSummary(data) {
    const card = document.getElementById("summaryCard");
    const body = document.getElementById("summaryBody");
    const s = data.summary;
    card.hidden = !(s && s.paragraphs && s.paragraphs.length);
    body.innerHTML = "";
    if (card.hidden) return;
    const translated = s.paragraphs.some((p) => p.some((x) => x.translation));
    const lang = data.translation && data.translation.language === "hindi" ? "hi" : "hi-Latn";
    const cites = (x) => (x.citations || []).map((c) => `<a href="#source_${c}" class="citation-tag" data-source="${c}">[${c}]</a>`).join("");
    const sentence = (x, text) => `<span class="${x.supported ? "" : "summary-unsupported"}"${x.supported ? "" : ' title="Not found in the cited page"'}>${escapeHtml(text)}</span>${cites(x)}`;
    s.paragraphs.forEach((para) => {
      const p = document.createElement("p");
      if (translated) p.lang = lang;
      p.innerHTML = para.map((x) => sentence(x, x.translation || x.text)).join(" ");
      body.appendChild(p);
      if (translated) {
        const en = document.createElement("p");
        en.className = "summary-english";
        en.lang = "en";
        en.innerHTML = "English: " + para.map((x) => sentence(x, x.text)).join(" ");
        body.appendChild(en);
      }
    });
    const badge = document.getElementById("summaryBadge");
    const all = s.supported === s.total;
    badge.className = `answer-badge summary-badge ${all ? "badge-supported" : "badge-partial"}`;
    badge.textContent = `${s.supported} of ${s.total} sentences supported`;
  }

  function renderAnswerData(data) {
    displayedAnswer = data;
    renderSummary(data);
    webEvidence.update(data);
    tagStatus.textContent = `Status: ${data.status.toUpperCase()}`;
    updateAgeGroup(data);
    tagMemory.hidden = !data.memory_used;
    tagMemory.textContent = data.local_only ? "Used your documents · stayed on this computer"
      : `Used your documents · sent to ${GENERATOR_LABELS[data.generator] || "the AI model"} to write the answer`;
    renderSpelling(data);
    const fb = (data.inspector && data.inspector.feedback) || {};
    const feedbackTag = document.getElementById("tagFeedback");
    feedbackTag.hidden = !fb.applied;
    feedbackTag.textContent = fb.mode === "pseudo" ? "Auto-refined" : "Refined with your feedback";
    const canRefine = ["answered", "abstained"].includes(data.status) && !data.memory_used
      && data.sources?.some(source => source.origin === "database") && !data.wikipedia_query;
    pseudoButton.disabled = !canRefine || (fb.applied && fb.mode === "pseudo");
    feedbackMessage.textContent = fb.applied
      ? (fb.mode === "pseudo" ? `Auto-refined using ${fb.relevant.length} matching ${fb.relevant.length === 1 ? "passage" : "passages"}.` :
        `Used your feedback on ${fb.relevant.length} relevant and ${fb.non_relevant.length} non-relevant passages.`) +
        (fb.added_terms?.length ? ` Added search terms: ${fb.added_terms.join(", ")}.` : "")
      : canRefine ? "" : "Auto-refine is available for answers with HealthNest database sources.";
    marks.clear();
    updateFeedbackBar();
    renderRelated(data.related || []);
    renderPermission(data);
    renderUnderstanding(data.classification);
    renderPersonal(data.personal);
    searchedFor = (data.spelling && data.spelling.corrected) || question;
    resetClusters();

    // Emergency Banner
    if (data.emergency_banner) {
      emergencyBanner.style.display = "block";
      emergencyBanner.textContent = data.emergency_banner;
      emergencyBanner.classList.add("stagger-item");
    } else {
      emergencyBanner.style.display = "none";
    }

    // Answer Badge
    if (data.status === "out_of_scope") {
      answerStatusBadge.className = "answer-badge badge-not-found";
      answerStatusBadge.textContent = "Out of scope";
    } else if (data.status === "abstained") {
      answerStatusBadge.className = "answer-badge badge-not-found";
      answerStatusBadge.textContent = "Abstained (I don't know)";
    } else if (data.status === "self_harm") {
      answerStatusBadge.className = "answer-badge badge-not-found";
      answerStatusBadge.textContent = "Safety Protocol";
    } else {
      answerStatusBadge.className = "answer-badge badge-supported";
      answerStatusBadge.textContent = "Answer Verified";
    }

    sentencesContainer.innerHTML = "";

    if (data.status === "self_harm") {
      sentencesContainer.innerHTML = `
        <div class="stagger-item" style="background:#fff5f5; padding:24px; border-radius:20px; border:1px solid #feb2b2;">
          <p style="color:#d63031; font-weight:700; font-size:1.15rem; line-height:1.6;">${escapeHtml(data.self_harm_message)}</p>
        </div>
      `;
      sourcesContainer.innerHTML = "<p class='stagger-item text-subtitle'>No reference context needed for safety guidance.</p>";
      return;
    }

    if (data.status === "out_of_scope") {
      sentencesContainer.innerHTML = `
        <div class="stagger-item" style="background:#f9f9fb; padding:28px; border-radius:20px; border:1px solid var(--border-light);">
          <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
            <i class="fa-solid fa-circle-info" style="color:#888888; font-size:1.2rem;"></i>
            <h3 style="color:var(--text-pure); font-size:1.35rem; font-weight:800; letter-spacing:-0.02em;">This question is outside HealthNest's scope.</h3>
          </div>
          <p style="font-size:0.95rem; color:var(--text-muted); line-height:1.6;">
            HealthNest answers health and medical questions only, such as symptoms, conditions, medicines, tests and treatments.
          </p>
        </div>`;
      sourcesContainer.innerHTML = "<p class='stagger-item text-subtitle'>No medical pages were used.</p>";
      return;
    }

    if (data.status === "abstained") {
      const reason = data.abstain ? data.abstain.reason : "Insufficient evidence strength.";
      sentencesContainer.innerHTML = `
        <div class="stagger-item" style="background:#f9f9fb; padding:28px; border-radius:20px; border:1px solid var(--border-light);">
          <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
            <i class="fa-solid fa-circle-info" style="color:#888888; font-size:1.2rem;"></i>
            <h3 style="color:var(--text-pure); font-size:1.35rem; font-weight:800; letter-spacing:-0.02em;">I don't know based on the provided pages.</h3>
          </div>
          <p style="font-size:0.95rem; color:var(--text-muted); line-height:1.6;">
            <strong>Abstention Reason:</strong> ${escapeHtml(reason)}
          </p>
          <div style="margin-top:14px; font-size:0.85rem; color:#888888;">
            ${data.wikipedia_query ? "The Wikipedia pages found do not answer this question." : "The indexed medical pages do not contain verified factual support for this specific inquiry."}
          </div>
        </div>
      `;
    } else {
      if (data.memory_used) {
        const lines = [...(data.remarks || [])];
        if (data.sentences.some((s) => s.note)) lines.push("HealthNest compares a value only with the range printed beside it. It is not a diagnosis. A doctor must interpret your report.");
        lines.forEach((text) => {
          const p = document.createElement("p");
          p.className = "report-remark";
          p.textContent = text;
          sentencesContainer.appendChild(p);
        });
      }
      if (data.translation) {
        const t = document.createElement("p");
        t.className = "report-remark translation-remark";
        t.textContent = `${data.translation.language === "hindi" ? "हिंदी में" : "Hinglish mein"}: translated from the verified English answer below each line. ` +
          "The badges and citations refer to the English sentence.";
        sentencesContainer.appendChild(t);
      }
      let lastOrigin = null;
      data.sentences.forEach((s, idx) => {
        if (s.origin && s.origin !== lastOrigin) {
          lastOrigin = s.origin;
          const h = document.createElement("h3");
          h.className = "origin-heading";
          h.textContent = ORIGIN_LABELS[s.origin] || "";
          sentencesContainer.appendChild(h);
        }
        const sDiv = document.createElement("div");
        sDiv.className = "sentence-item stagger-item";
        sDiv.style.animationDelay = `${(idx * 0.08).toFixed(2)}s`;

        const badgeClass = s.support && s.support.supported ? "badge-supported" : "badge-not-found";
        const badgeText = s.support && s.support.supported ? (SUPPORT_LABELS[s.support.badge] || "Supported") : "Not Found In Source";

        let citationHTML = "";
        if (s.citations && s.citations.length > 0) {
          s.citations.forEach((cid) => {
            citationHTML += `<a href="#source_${cid}" class="citation-tag" data-source="${cid}">[${cid}]</a>`;
          });
        }

        sDiv.innerHTML = `
          <span${s.translation ? ' lang="' + (data.translation.language === "hindi" ? "hi" : "hi-Latn") + '" class="sentence-translated"' : ""}>${escapeHtml(s.translation || s.text)}</span>
          ${citationHTML}
          <span class="answer-badge ${badgeClass}" style="margin-left:12px; font-size:11px;">${badgeText}</span>
          ${s.note ? `<p class="report-note">${escapeHtml(s.note)}</p>` : ""}
          ${s.translation ? `<p class="sentence-english" lang="en">English (verified): ${escapeHtml(s.text)}</p>` : ""}
        `;

        sentencesContainer.appendChild(sDiv);
      });
    }

    // Citation click handler for smooth scrolling & highlighting
    document.querySelectorAll(".citation-tag").forEach((tag) => {
      tag.addEventListener("click", (e) => {
        e.preventDefault();
        const cid = tag.dataset.source;
        const targetSource = document.getElementById(`source_${cid}`);
        if (targetSource) {
          document.querySelectorAll(".source-card").forEach((sc) => sc.classList.remove("highlighted"));
          void targetSource.offsetWidth;
          targetSource.classList.add("highlighted");
          targetSource.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      });
    });

    // Render Sources with cascading delay
    sourcesContainer.innerHTML = "";
    if (data.sources && data.sources.length > 0) {
      data.sources.forEach((src, idx) => {
        const srcDiv = document.createElement("div");
        srcDiv.className = "source-card stagger-item";
        srcDiv.style.animationDelay = `${(0.15 + idx * 0.08).toFixed(2)}s`;
        srcDiv.id = `source_${src.n}`;

        srcDiv.innerHTML = `
          <div style="margin-bottom:10px;">
            <span style="font-weight:900; color:#111111; font-size:18px; margin-right:8px;">[${src.n}]</span>
            <strong style="font-size:18px; color:#111111;">${escapeHtml(src.question)}</strong>
            <span class="origin-tag">${escapeHtml(ORIGIN_LABELS[src.origin] || "")}</span>
          </div>
          <p class="source-text" style="font-size:15px; color:#475569; line-height:1.7;">${escapeHtml(src.text)}</p>
          ${src.url && src.url.startsWith("https://") ? `<p style="font-size:13px; margin-top:8px;"><a href="${escapeHtml(src.url)}" target="_blank" rel="noopener noreferrer">Read on Wikipedia</a> (CC BY-SA)</p>` : ""}
          ${src.origin === "prescription" || src.origin === "report" ? "" : `<div style="margin-top:14px; font-size:13px; color:#64748b; display:flex; gap:20px; flex-wrap:wrap;">
            <span>Retrieval Score: <strong>${escapeHtml(src.score)}</strong></span>
            ${src.rrf_score != null ? `<span>TF-IDF rank: <strong>${escapeHtml(src.tfidf_rank ?? "—")}</strong></span><span>BM25 rank: <strong>${escapeHtml(src.bm25_rank ?? "—")}</strong></span><span>RRF: <strong>${escapeHtml(src.rrf_score.toFixed(6))}</strong></span>` : ""}
            ${src.link ? `${src.link.pagerank !== undefined ? `<span>PageRank: <strong>${escapeHtml(src.link.pagerank)}</strong></span>` : ""}
            <span>HITS authority / hub: <strong>${escapeHtml(src.link.authority)} / ${escapeHtml(src.link.hub)}</strong></span>` : ""}
            <span>Matched Terms: ${src.matched_terms && src.matched_terms.length ? escapeHtml(src.matched_terms.join(", ")) : "N/A"}</span>
          </div>`}
        `;
        if (src.origin === "database" && src.chunk_id) srcDiv.appendChild(feedbackButtons(src.chunk_id));
        sourcesContainer.appendChild(srcDiv);
      });
    }

    // Render IR Inspector with smooth delays
    if (data.inspector) {
      const lexical = data.retriever === "rrf";
      document.getElementById("inspectorSparseHeading").textContent = data.retriever === "bm25" ? "BM25 Top-5" : "TF-IDF Cosine Top-5";
      document.getElementById("inspectorSecondHeading").textContent = lexical ? "BM25 Top-5" : "Dense Top-5 (MiniLM)";
      document.getElementById("inspectorFinalHeading").textContent = "Final Top-5";
      document.getElementById("inspectorFusionNote").textContent = lexical
        ? "RRF combines TF-IDF cosine and BM25 ranks: 1/(60 + TF-IDF rank) + 1/(60 + BM25 rank). Missing ranks contribute zero. The final order also reflects enabled link analysis and profile personalisation."
        : "Compare keyword and semantic retrieval rankings with the final results. Hybrid uses RRF to combine TF-IDF and Dense.";
      document.getElementById("inspectorSparseList").innerHTML = (data.inspector.sparse_top5 || []).map((id) => `<li>${escapeHtml(id)}</li>`).join("");
      document.getElementById("inspectorDenseList").innerHTML = ((lexical ? data.inspector.bm25_top5 : data.inspector.dense_top5) || []).map((id) => `<li>${escapeHtml(id)}</li>`).join("");
      document.getElementById("inspectorFusedList").innerHTML = (data.inspector.fused_top5 || []).map((id) => `<li>${escapeHtml(id)}</li>`).join("");
      const links = data.inspector.link_analysis || {};
      const pages = data.wikipedia_pages || [];
      const rows = (items) => items.length ? items.map((t) => `<li>${escapeHtml(t.topic)} <strong>${escapeHtml(t.score)}</strong></li>`).join("") : "<li>Not used for this answer</li>";
      const wiki = (key) => pages.filter((p) => p[key] > 0).sort((x, y) => y[key] - x[key]).map((p) => ({ topic: p.title, score: p[key] }));
      document.getElementById("inspectorPageRankList").innerHTML = rows(links.top_pagerank || []);
      document.getElementById("inspectorAuthorityList").innerHTML = rows(links.top_authorities || wiki("authority"));
      document.getElementById("inspectorHubList").innerHTML = rows(links.top_hubs || wiki("hub"));
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Explore this search (the former IR Explorer, now attached to every search)
  // ---------------------------------------------------------------------------------------------
  function openTab(name) {
    tabs.forEach((t) => {
      const on = t.dataset.tab === name;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", String(on));
      const pane = document.getElementById(`xp-${t.dataset.tab}`);
      pane.hidden = !on;
      pane.classList.toggle("active", on);
    });
    if (name === "clusters") loadClusters();
  }
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => openTab(t.dataset.tab));
    t.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      openTab(next.dataset.tab);
    });
  });

  function probRows(container, items, labelOf) {
    container.replaceChildren();
    if (!items || !items.length) {
      container.append(Object.assign(document.createElement("p"), { className: "private-meta", textContent: "No prediction." }));
      return;
    }
    const max = Math.max(...items.map((x) => x.probability || 0), 0.0001);
    items.forEach((item, i) => {
      const row = document.createElement("div");
      row.className = `prob-row${i === 0 ? " top" : ""}`;
      const label = document.createElement("span");
      label.className = "prob-label";
      label.textContent = labelOf(item);
      const track = document.createElement("span");
      track.className = "prob-track";
      const fill = document.createElement("span");
      fill.className = "prob-fill";
      fill.style.width = `${Math.max(3, ((item.probability || 0) / max) * 100)}%`;
      track.append(fill);
      const val = document.createElement("span");
      val.className = "prob-val";
      val.textContent = pct(item.probability);
      row.append(label, track, val);
      container.append(row);
    });
  }

  function renderUnderstanding(c) {
    const tagTopic = document.getElementById("tagTopic");
    tagTopic.hidden = true;
    const topics = document.getElementById("xpTopics");
    const qtype = document.getElementById("xpQtype");
    const votes = document.getElementById("xpVotes");
    if (!c || !c.ready) {
      const msg = c ? "The query classifiers are still training; try again in a moment." : "Not classified for this kind of answer.";
      [topics, qtype].forEach((el) => (el.textContent = msg));
      votes.replaceChildren();
      return;
    }
    if (c.category && !c.out_of_domain) {
      tagTopic.textContent = `Topic: ${c.category}`;
      tagTopic.hidden = false;
    }
    probRows(topics, c.topics, (t) => t.label);
    if (!c.category && !c.out_of_domain) {
      topics.prepend(Object.assign(document.createElement("p"), { className: "private-meta", textContent: "No confident topic: the words match too little of any topic name. Retrieval below does not depend on this." }));
    }
    probRows(qtype, c.qtype_nb, (t) => prettyQtype(t.label));
    votes.innerHTML = `<table><thead><tr><th>Classifier</th><th>Top topic</th><th>p</th></tr></thead><tbody></tbody></table>
      <p class="vote-verdict"></p>`;
    const body = votes.querySelector("tbody");
    [["Naive Bayes", c.category_nb], ["kNN (VSM)", c.category_vsm]].forEach(([name, preds]) => {
      const top = (preds || [])[0];
      const tr = document.createElement("tr");
      [name, top ? top.label : "—", top ? pct(top.probability) : ""].forEach((v) => tr.append(Object.assign(document.createElement("td"), { textContent: v })));
      body.append(tr);
    });
    const verdict = votes.querySelector(".vote-verdict");
    verdict.textContent = c.out_of_domain ? "Few words of this question appear in the medical training questions." : c.agree ? "Both classifiers agree." : "The classifiers disagree; the fused topic decides.";
    verdict.classList.toggle("agree", !!c.agree && !c.out_of_domain);
  }

  function updateAgeGroup(data) {
    const tag = document.getElementById("tagAgeGroup");
    const category = data.web_evidence_token && !data.memory_used && !data.emergency_banner && ["answered", "abstained"].includes(data.status)
      ? data.classification?.category : null;
    if (category === ageTopic) return;
    ageTopic = category;
    const requestId = ++ageRequest;
    tag.replaceChildren();
    tag.title = "";
    tag.hidden = !category;
    if (!category) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "link-btn";
    button.textContent = "Retry age-group lookup";
    button.addEventListener("click", () => loadAgeGroup(category, tag, requestId, button));
    loadAgeGroup(category, tag, requestId, button);
  }

  async function loadAgeGroup(category, tag, requestId, button) {
    tag.textContent = "Age group: checking evidence…";
    try {
      let info = ageCache.get(category);
      if (!info) {
        const response = await fetch(`/api/age-group?topic=${encodeURIComponent(category.slice(0, 150))}`);
        if (!response.ok) throw new Error("Age-group evidence is currently unavailable.");
        info = await response.json();
        if (info.status === "found") ageCache.set(category, info);
      }
      if (requestId !== ageRequest) return;
      if (info.status !== "found") {
        tag.textContent = "Age group: not established";
        tag.title = info.reason || "No clear source identifies a most-affected age group.";
        tag.append(" · ", button);
        return;
      }
      const url = new URL(info.source_url);
      if (!["https:", "http:"].includes(url.protocol)) throw new Error("No valid evidence link.");
      const source = document.createElement("a");
      source.href = url.href;
      source.target = "_blank";
      source.rel = "noopener noreferrer";
      source.referrerPolicy = "no-referrer";
      source.textContent = `Most affected: ${info.age_group} ↗`;
      source.title = `${info.population || ""}\n${info.quote}\n${info.source_title}`;
      tag.replaceChildren(source);
      tag.title = "Age-group evidence for the condition, not a prediction about you.";
    } catch (error) {
      if (requestId !== ageRequest) return;
      tag.textContent = "Age group: unavailable";
      tag.title = error.message;
      tag.append(" · ", button);
    }
  }

  function resetClusters() {
    clusterCache.clear();
    if (document.getElementById("xp-clusters").classList.contains("active")) loadClusters();
  }
  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.method) clusterMethod = b.dataset.method;
    if (b.dataset.k) clusterK = parseInt(b.dataset.k, 10);
    document.querySelectorAll(".seg-btn[data-method]").forEach((x) => x.classList.toggle("active", x.dataset.method === clusterMethod));
    document.querySelectorAll(".seg-btn[data-k]").forEach((x) => x.classList.toggle("active", parseInt(x.dataset.k, 10) === clusterK));
    loadClusters();
  }));
  async function loadClusters() {
    const grid = document.getElementById("clusterGrid");
    const meta = document.getElementById("clusterMeta");
    const key = `${clusterMethod}:${clusterK}`;
    let data = clusterCache.get(key);
    if (!data) {
      grid.innerHTML = `<div class="cluster-loading"><span class="mini-spinner"></span> Clustering the top pages with ${clusterMethod === "hac" ? "HAC" : "K-Means"} (k=${clusterK})…</div>`;
      try {
        data = await fetchClusters(searchedFor, { retriever, method: clusterMethod, k: clusterK });
        clusterCache.set(key, data);
      } catch (err) {
        grid.innerHTML = "";
        grid.append(Object.assign(document.createElement("p"), { className: "private-message error", textContent: err.message }));
        return;
      }
    }
    meta.textContent = `${data.total_docs} pages · ${data.clusters.length} clusters` +
      (data.iterations ? ` · ${data.iterations} Lloyd iterations` : "") + (data.inertia !== undefined ? ` · inertia ${data.inertia}` : "");
    grid.replaceChildren();
    data.clusters.forEach((cl, i) => {
      const card = document.createElement("article");
      card.className = "cluster-x";
      card.style.setProperty("--tone", `${[0, 150, 215, 30, 280, 345][i % 6]}`);
      const head = document.createElement("div");
      head.className = "cluster-x-head";
      head.append(Object.assign(document.createElement("span"), { className: "cluster-x-num", textContent: `Cluster ${i + 1}` }),
        Object.assign(document.createElement("span"), { className: "cluster-x-size", textContent: `${cl.size} page${cl.size === 1 ? "" : "s"}` }));
      const terms = document.createElement("div");
      terms.className = "cluster-x-terms";
      (cl.top_terms || []).slice(0, 5).forEach((t) => terms.append(Object.assign(document.createElement("span"), { textContent: t })));
      const list = document.createElement("ol");
      list.className = "cluster-x-list";
      (cl.items || []).forEach((it) => {
        const li = document.createElement("li");
        const rank = Object.assign(document.createElement("span"), { className: "cluster-x-rank", textContent: it.rank ? `#${it.rank}` : "" });
        const btn = Object.assign(document.createElement("button"), { type: "button", className: "link-btn", textContent: it.question });
        btn.title = "Ask this question";
        btn.addEventListener("click", () => openAnswer(it.question));
        li.append(rank, btn);
        list.append(li);
      });
      card.append(head, terms, list);
      grid.append(card);
    });
  }

  // Pseudo (blind) relevance feedback, from the Feedback tab
  pseudoButton.addEventListener("click", async () => {
    const previous = displayedAnswer;
    pseudoButton.disabled = true;
    feedbackMessage.textContent = "Checking the initial passages and refining the search…";
    try {
      const data = await askQuestion({ ...payload, pseudo_feedback: true, save_history: false });
      if (displayedAnswer !== previous) return;
      const fb = data.inspector?.feedback;
      if (!fb?.applied) {
        feedbackMessage.textContent = fb?.reason || "No passages qualified for pseudo feedback.";
        return;
      }
      const sameRanking = previous.sources.length === data.sources.length &&
        previous.sources.every((source, i) => source.chunk_id === data.sources[i].chunk_id);
      renderAnswerData(data);
      feedbackMessage.textContent += sameRanking ? " The same sources kept their ranks." : " The displayed source ranking changed.";
    } catch (err) {
      if (displayedAnswer === previous) feedbackMessage.textContent = err.message;
    } finally {
      if (displayedAnswer === previous) pseudoButton.disabled = false;
    }
  });

  // ---------------------------------------------------------------------------------------------
  // "For you": personalised by the health profile and the patient's own reports (all computed locally)
  // ---------------------------------------------------------------------------------------------
  function renderPersonal(p) {
    const card = document.getElementById("personalCard");
    const tag = document.getElementById("tagProfile");
    card.replaceChildren();
    tag.hidden = !(p && p.summary);
    if (p && p.summary) tag.textContent = `Personalised: ${p.summary}`;
    if (!p || (!p.has_content && !(p.groups && p.groups.length))) {
      card.hidden = true;
      return;
    }
    if (!p.has_content) {  // checked, nothing specific: say so in one quiet line
      card.className = "personal-card compact";
      const line = document.createElement("p");
      const who = p.groups.join(" or ");
      line.append(Object.assign(document.createElement("strong"), { textContent: p.name ? `For you, ${p.name.split(" ")[0]}: ` : "For you: " }),
        `these pages say nothing specific to ${who}, so the answer applies to you as written.`);
      card.append(line);
      card.hidden = false;
      return;
    }
    card.className = "personal-card";
    const head = document.createElement("div");
    head.className = "personal-head";
    const h = document.createElement("h2");
    h.id = "personalTitle";
    h.textContent = p.name ? `For you, ${p.name.split(" ")[0]}` : "For you";
    const sub = document.createElement("p");
    sub.className = "private-meta";
    sub.textContent = [p.summary, "Computed on this computer; your profile is never sent to an AI service."].filter(Boolean).join(" · ");
    const edit = Object.assign(document.createElement("a"), { href: "/my#profile", className: "btn-pill btn-outline btn-small", textContent: "Edit profile" });
    const left = document.createElement("div");
    left.append(h, sub);
    head.append(left, edit);
    card.append(head);

    if (p.bmi_note) card.append(Object.assign(document.createElement("p"), { className: "personal-bmi", textContent: p.bmi_note }));

    if (p.report_flags && p.report_flags.length) {
      const box = document.createElement("div");
      box.className = "personal-block";
      box.append(Object.assign(document.createElement("h3"), { textContent: "From your reports" }));
      const list = document.createElement("div");
      list.className = "flag-list";
      p.report_flags.forEach((f) => {
        const row = document.createElement("div");
        row.className = `flag-row ${f.status}`;
        const arrow = f.status === "above" ? "↑ High" : "↓ Low";
        row.append(Object.assign(document.createElement("span"), { className: "flag-badge", textContent: arrow }),
          Object.assign(document.createElement("strong"), { textContent: f.name }),
          Object.assign(document.createElement("span"), { textContent: `${f.value}${f.unit ? " " + f.unit : ""} (range ${f.range})` }),
          Object.assign(document.createElement("span"), { className: "flag-dev", textContent: f.deviation_pct ? `${f.deviation_pct}% ${f.status} range` : "" }),
          Object.assign(document.createElement("span"), { className: "private-meta", textContent: f.filename }));
        list.append(row);
      });
      box.append(list);
      card.append(box);
    }

    if (p.highlights && p.highlights.length) {
      const box = document.createElement("div");
      box.className = "personal-block";
      box.append(Object.assign(document.createElement("h3"), { textContent: `What these pages say about ${[...new Set(p.highlights.flatMap((hl) => hl.because))].join(", ") || "people like you"}` }));
      p.highlights.forEach((hl) => {
        const q = document.createElement("blockquote");
        q.className = "personal-quote";
        q.append(hl.text + " ");
        if (hl.n) {
          const cite = Object.assign(document.createElement("a"), { href: `#source_${hl.n}`, className: "citation-tag", textContent: `[${hl.n}]` });
          cite.addEventListener("click", (e) => {
            e.preventDefault();
            const t = document.getElementById(`source_${hl.n}`);
            if (t) { t.classList.add("highlighted"); t.scrollIntoView({ behavior: "smooth", block: "center" }); }
          });
          q.append(cite);
        } else if (hl.title) {
          const from = Object.assign(document.createElement("button"), { type: "button", className: "quote-from", textContent: `From: ${hl.title}` });
          from.title = "Ask this question";
          from.addEventListener("click", () => openAnswer(hl.title));
          q.append(from);
        }
        box.append(q);
      });
      card.append(box);
    }

    if (p.moves && p.moves.length) {
      const why = [...new Set(p.moves.flatMap((m) => m.because))];
      const up = p.moves.filter((m) => m.to < m.from).length;
      if (up) card.append(Object.assign(document.createElement("p"), { className: "private-meta personal-moves",
        textContent: `Ranking: ${up} page${up === 1 ? "" : "s"} moved up because ${up === 1 ? "it mentions" : "they mention"} ${why.join(", ") || "your profile"} (profile-aware re-ranking, at most 2 places).` }));
    }
    card.append(Object.assign(document.createElement("p"), { className: "personal-disclaimer", textContent: "This is general information matched to your profile, not a diagnosis. Please discuss your results with a doctor." }));
    card.hidden = false;
  }

  /**
   * Rocchio relevance feedback ("More like this" / "Not relevant" on each database source).
   * Marks are kept only in this page; "Refine results" asks the same question again with them, and the
   * server moves the query towards the marked-relevant passages and away from the others
   * (backend/ir/rocchio.py). Passages marked "Not relevant" are not shown again. Nothing is stored,
   * and the refined search is not added to the search history a second time.
   * Simulated on the evaluation questions this raised nDCG@10 on unseen results from 0.27 to 0.38
   * (eval/model_comparison/rocchio_results.json).
   */

  function feedbackButtons(chunkId) {
    const row = document.createElement("div");
    row.className = "feedback-row";
    [["relevant", "More like this"], ["non_relevant", "Not relevant"]].forEach(([kind, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "feedback-btn";
      b.textContent = label;
      b.dataset.kind = kind;
      b.setAttribute("aria-pressed", "false");
      b.addEventListener("click", () => {
        if (marks.get(chunkId) === kind) marks.delete(chunkId);
        else marks.set(chunkId, kind);
        row.querySelectorAll(".feedback-btn").forEach((x) => x.setAttribute("aria-pressed", String(marks.get(chunkId) === x.dataset.kind)));
        updateFeedbackBar();
      });
      row.appendChild(b);
    });
    return row;
  }

  function updateFeedbackBar() {
    const bar = document.getElementById("feedbackBar");
    bar.hidden = marks.size === 0;
    const rel = [...marks.values()].filter((k) => k === "relevant").length;
    document.getElementById("feedbackCount").textContent =
      `${rel} marked useful, ${marks.size - rel} marked not relevant`;
  }

  document.getElementById("btnClearMarks").addEventListener("click", () => {
    marks.clear();
    document.querySelectorAll(".feedback-btn").forEach((x) => x.setAttribute("aria-pressed", "false"));
    updateFeedbackBar();
  });

  document.getElementById("btnRefine").addEventListener("click", async (e) => {
    const feedback = { relevant: [], non_relevant: [] };
    marks.forEach((kind, id) => feedback[kind].push(id));
    e.target.disabled = true;
    e.target.textContent = "Refining…";
    try {
      renderAnswerData(await askQuestion({ ...payload, feedback, save_history: false }));
      document.getElementById("answerCard").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      document.getElementById("feedbackCount").textContent = err.message;
    } finally {
      e.target.disabled = false;
      e.target.textContent = "Refine results";
    }
  });

  /**
   * "Showing results for hemoglobin · Search instead for heomoglobin" when the server corrected a spelling
   * (backend/ir/spelling.py), and "Wikipedia suggested ..." when Wikipedia's own suggestion was used.
   */
  function renderSpelling(data) {
    const note = document.getElementById("spellingNote");
    note.replaceChildren();
    if (data.spelling) {
      const strong = document.createElement("strong");
      strong.textContent = data.spelling.corrected;
      const again = document.createElement("button");
      again.type = "button";
      again.className = "link-btn";
      again.textContent = data.spelling.original;
      again.addEventListener("click", async () => {
        again.disabled = true;
        try {
          const data = await askQuestion({ ...payload, spell_correct: false, save_history: false });
          payload.spell_correct = false;
          renderAnswerData(data);
        } catch (err) {
          note.textContent = err.message;
        }
      });
      note.append("Showing results for ", strong, ". Search instead for ", again);
    } else if (data.understood_as) {
      const strong = document.createElement("strong");
      strong.textContent = data.understood_as;
      note.append(`Understood your ${data.language === "hindi" ? "Hindi" : "Hinglish"} question as `, strong, ".");
    } else if (data.wikipedia_suggestion) {
      const strong = document.createElement("strong");
      strong.textContent = data.wikipedia_suggestion;
      note.append("Wikipedia found nothing for the words as typed, so it searched for ", strong, ".");
    }
    note.hidden = !note.childNodes.length;
  }

  /**
   * One quiet line of related topics under the answer ("Related: A · B · C").
   * The server picks them with topic-sensitive PageRank over the topic link graph (backend/ir/linkgraph.py).
   * Hovering a topic shows which answer topic it was linked from. Clicking asks "What is <topic>?"
   * through sessionStorage, so the question does not appear in the address bar.
   * The IR Inspector gets one extra line explaining each choice (mutual or one-way link, lift score).
   * Nothing is shown when the server returns no topics.
   */
  function renderRelated(related) {
    const nav = document.getElementById("relatedTopics");
    const note = document.getElementById("inspectorRelated");
    nav.replaceChildren();
    nav.hidden = !related.length;
    note.textContent = related.length
      ? `Related topics (topic-sensitive PageRank): ${related.map((r) => `${r.name} – ${r.link === "mutual" ? "pages mention each other" : "mentioned by this answer's page"}, lift ${r.lift}`).join("; ")}`
      : "";
    if (!related.length) return;
    nav.append("Related: ");
    related.forEach((r, i) => {
      if (i) nav.append(" · ");
      const a = document.createElement("a");
      a.href = "/answer";
      a.textContent = r.name;
      a.title = r.via.length ? `Linked from ${r.via.join(" and ")}` : "Linked topic";
      a.addEventListener("click", (e) => {
        e.preventDefault();
        openAnswer(r.question);
      });
      nav.append(a);
    });
  }

  /** Asks before anything is sent to Wikipedia; the user sees and can edit the exact words. */
  function renderPermission(data) {
    permissionContainer.replaceChildren();
    const offer = data.wikipedia_offer;
    if (!offer) return;
    const box = document.createElement("div");
    box.className = "permission-box";
    box.innerHTML = `
      <h3>Search Wikipedia instead?</h3>
      <p id="permissionWhy"></p>
      <input id="permissionQuery" type="text" maxlength="120" aria-label="Words to send to Wikipedia">
      <p class="private-meta">Only these words go to Wikipedia. Your documents are not sent. Wikipedia is not medically reviewed.</p>
      <div class="permission-actions" style="margin-top:0.8rem;">
        <button type="button" class="btn-pill btn-outline" id="permissionYes">Yes, search Wikipedia</button>
        <button type="button" class="btn-pill btn-white" id="permissionNo">No</button>
      </div>
      <p id="permissionMessage" class="private-message" role="status" aria-live="polite"></p>`;
    permissionContainer.appendChild(box);
    const missing = data.missing_medicines || [];
    box.querySelector("#permissionWhy").textContent = missing.length
      ? `HealthNest has no information that answers this for: ${missing.join(", ")}.`
      : "HealthNest's database does not answer this question.";
    const input = box.querySelector("#permissionQuery");
    const message = box.querySelector("#permissionMessage");
    const yes = box.querySelector("#permissionYes");
    input.value = offer.query;
    box.querySelector("#permissionNo").addEventListener("click", () => permissionContainer.replaceChildren());
    yes.addEventListener("click", async () => {
      const term = input.value.trim();
      if (!term) {
        message.textContent = "Enter the words to search for.";
        return;
      }
      yes.disabled = true;
      message.textContent = "Searching Wikipedia…";
      try {
        renderAnswerData(await askQuestion({ ...payload, allow_wikipedia: true, wikipedia_query: term }));
      } catch (err) {
        yes.disabled = false;
        message.textContent = err.message;
        message.classList.add("error");
      }
    });
  }
});
