/**
 * HealthNest Home Page Interactive Logic (home.js).
 * Bento Box Design System (Dr. Preeti layout) + Live IR Typeahead & Answer Page Navigation.
 */

import { classifyQuery, clearHistory, fetchHistory, fetchProfile, fetchSuggestions, openAnswer, prettyQtype } from "./api.js";

document.addEventListener("DOMContentLoaded", () => {
  // 1. Elite Preloader
  const loader = document.getElementById("loader");
  if (loader) {
    setTimeout(() => {
      loader.classList.add("hidden");
      setTimeout(() => {
        loader.style.display = "none";
      }, 700);
    }, 1300);
  }

  // 2. Scroll Reveal Animations
  const revealElements = document.querySelectorAll(".reveal");
  if (revealElements.length > 0) {
    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("active");
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -40px 0px" }
    );

    revealElements.forEach((el) => revealObserver.observe(el));
  }

  // 3. Menu Overlay Toggle
  const openMenuBtn = document.getElementById("openMenuBtn");
  const closeMenuBtn = document.getElementById("closeMenuBtn");
  const menuOverlay = document.getElementById("menuOverlay");
  const menuLinks = document.querySelectorAll(".menu-link-item");

  if (openMenuBtn && closeMenuBtn && menuOverlay) {
    openMenuBtn.addEventListener("click", (e) => {
      e.preventDefault();
      menuOverlay.classList.add("active");
      document.body.style.overflow = "hidden";
    });

    closeMenuBtn.addEventListener("click", () => {
      menuOverlay.classList.remove("active");
      document.body.style.overflow = "auto";
    });

    menuLinks.forEach((link) => {
      link.addEventListener("click", () => {
        menuOverlay.classList.remove("active");
        document.body.style.overflow = "auto";
      });
    });
  }

  // 4. Info Modal Logic
  const clickableCards = document.querySelectorAll(".clickable-card");
  const infoModal = document.getElementById("infoModal");
  const closeInfoModalBtn = document.getElementById("closeInfoModalBtn");
  const infoModalTitle = document.getElementById("infoModalTitle");
  const infoModalDesc = document.getElementById("infoModalDesc");

  if (infoModal && closeInfoModalBtn) {
    clickableCards.forEach((card) => {
      card.addEventListener("click", (e) => {
        // Prevent click if clicking search bar or chip buttons inside card
        if (e.target.closest("#searchContainer") || e.target.closest("#suggestDropdown") || e.target.closest(".chip-btn")) return;

        const title = card.getAttribute("data-info-title");
        const desc = card.getAttribute("data-info-desc");

        if (title && desc) {
          infoModalTitle.textContent = title;
          infoModalDesc.textContent = desc;
          infoModal.classList.add("active");
          document.body.style.overflow = "hidden";
        }
      });
    });

    closeInfoModalBtn.addEventListener("click", () => {
      infoModal.classList.remove("active");
      document.body.style.overflow = "auto";
    });

    infoModal.addEventListener("click", (e) => {
      if (e.target === infoModal) {
        infoModal.classList.remove("active");
        document.body.style.overflow = "auto";
      }
    });
  }

  // 5. Search Submission & Navigation to Dedicated Answer Page
  const searchInput = document.getElementById("searchInput");
  const btnSearchSubmit = document.getElementById("btnSearchSubmit");
  const suggestDropdown = document.getElementById("suggestDropdown");

  function triggerSearch(queryText) {
    const q = queryText || (searchInput ? searchInput.value.trim() : "");
    if (!q) return;

    if (btnSearchSubmit) {
      btnSearchSubmit.innerHTML = `<i class="fa-solid fa-spinner fa-spin" style="font-size:16px;"></i>`;
    }
    document.body.classList.add("page-exit");
    setTimeout(() => {
      openAnswer(q);
    }, 280);
  }

  if (btnSearchSubmit) {
    btnSearchSubmit.addEventListener("click", (e) => {
      e.stopPropagation();
      triggerSearch();
    });
  }

  if (searchInput) {
    searchInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") {
        e.stopPropagation();
        triggerSearch();
      }
    });

    // 6. Recent searches (on focus) + live IR typeahead (while typing)
    let debounceTimer = null;
    let requestNo = 0; // ignore replies that arrive after a newer keystroke
    if (suggestDropdown) {
      const SEARCH_ICON = `<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>`;
      const CLOCK_ICON = `<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/>`;
      let active = -1; // index of the keyboard-highlighted suggestion
      const hide = () => {
        suggestDropdown.classList.remove("active");
        suggestDropdown.replaceChildren();
        active = -1;
      };

      // Bold the start of every word that matches what was typed ("back pa" -> **Back** **Pa**in).
      const highlight = (span, text, typed) => {
        const words = typed.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
        text.split(/(\s+)/).forEach((part) => {
          const w = words.find((t) => part.toLowerCase().startsWith(t));
          if (w) {
            const b = document.createElement("strong");
            b.textContent = part.slice(0, w.length);
            span.append(b, part.slice(w.length));
          } else {
            span.append(part);
          }
        });
      };

      const addItem = (text, icon) => {
        const div = document.createElement("div");
        div.className = "suggest-item";
        div.setAttribute("role", "option");
        div.innerHTML = `<svg class="suggest-item-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">${icon}</svg><span></span>`;
        highlight(div.querySelector("span"), text, searchInput.value); // text nodes only: searches are user input
        div.dataset.value = text;
        div.addEventListener("click", (evt) => {
          evt.stopPropagation();
          searchInput.value = text;
          hide();
          triggerSearch(text);
        });
        suggestDropdown.appendChild(div);
      };

      const addRecentHead = () => {
        const head = document.createElement("div");
        head.className = "suggest-head";
        head.innerHTML = `<span>Recent searches</span><button type="button">Clear history</button>`;
        head.querySelector("button").addEventListener("click", async (evt) => {
          evt.stopPropagation();
          if (!window.confirm("Clear your whole search history? This cannot be undone.")) return;
          try {
            await clearHistory();
            hide();
          } catch (err) {
            console.error("Clear history error:", err);
          }
        });
        suggestDropdown.appendChild(head);
      };

      const refresh = async () => {
        const mine = ++requestNo;
        const val = searchInput.value.trim();
        const history = await fetchHistory().catch(() => []);
        if (mine !== requestNo) return;
        const recent = history.map((h) => h.query).filter((q) => q.toLowerCase().includes(val.toLowerCase())).slice(0, val ? 3 : 5);
        const show = (suggestions) => {
          const fresh = suggestions.filter((s) => !recent.some((r) => r.toLowerCase() === s.toLowerCase()));
          hide();
          if (recent.length) {
            addRecentHead();
            recent.forEach((q) => addItem(q, CLOCK_ICON));
          }
          fresh.forEach((q) => addItem(q, SEARCH_ICON));
          if (recent.length || fresh.length) suggestDropdown.classList.add("active");
        };
        show([]); // recent searches first; suggestions can take longer
        if (!val) return;
        try {
          const suggestions = await fetchSuggestions(val);
          if (mine === requestNo) show(suggestions);
        } catch (err) {
          console.error("Auto-suggest error:", err);
        }
      };

      searchInput.addEventListener("focus", refresh);
      searchInput.addEventListener("input", () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(refresh, 100);
      });
      // Keyboard: arrows move through suggestions, Enter picks the highlighted one, Escape closes.
      const items = () => [...suggestDropdown.querySelectorAll(".suggest-item")];
      const setActive = (i) => {
        const list = items();
        active = list.length ? (i + list.length) % list.length : -1;
        list.forEach((el, j) => el.classList.toggle("is-active", j === active));
        if (active >= 0) list[active].scrollIntoView({ block: "nearest" });
      };
      searchInput.addEventListener("keydown", (e) => {
        const open = suggestDropdown.classList.contains("active");
        if (e.key === "Escape") {
          hide();
        } else if (open && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
          e.preventDefault();
          setActive(active + (e.key === "ArrowDown" ? 1 : -1));
        } else if (open && e.key === "Enter" && active >= 0) {
          e.preventDefault(); // stops the plain Enter search of the typed text
          const value = items()[active].dataset.value;
          searchInput.value = value;
          hide();
          triggerSearch(value);
        }
      });

      document.addEventListener("click", (e) => {
        if (!suggestDropdown.contains(e.target) && e.target !== searchInput) hide();
      });
    }
  }

  // 6b. Retrieval model picker inside the search bar (read by the answer page)
  const engineSelect = document.getElementById("engineSelect");
  if (engineSelect) {
    const saved = localStorage.getItem("hn_retriever");
    if ([...engineSelect.options].some((o) => o.value === saved)) engineSelect.value = saved;
    engineSelect.addEventListener("change", () => {
      localStorage.setItem("hn_retriever", engineSelect.value);
      searchInput && searchInput.focus();
    });
  }

  // 6c. Live query understanding: what the classifiers think the question is about, while typing.
  //     Medical topic = vector-space kNN vote (backed up by Naive Bayes), intent = Naive Bayes question type.
  const lens = document.getElementById("queryLens");
  if (lens && searchInput) {
    let lensTimer = null;
    let lensCtrl = null;
    const pct = (p) => `${Math.round((p || 0) * 100)}%`;
    const pill = (label, value, prob, title) => {
      const span = document.createElement("span");
      span.className = "lens-pill";
      span.title = title;
      const l = document.createElement("span");
      l.className = "lens-key";
      l.textContent = label;
      const v = document.createElement("strong");
      v.textContent = value;
      span.append(l, v);
      if (prob !== undefined) {
        const b = document.createElement("span");
        b.className = "lens-pct";
        b.textContent = pct(prob);
        span.append(b);
      }
      return span;
    };
    const renderLens = (data) => {
      lens.replaceChildren();
      if (!data.ready) {
        lens.append(Object.assign(document.createElement("span"), { className: "lens-muted", textContent: "Query classifiers are warming up…" }));
        lens.hidden = false;
        return;
      }
      const head = document.createElement("span");
      head.className = "lens-head";
      head.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles" aria-hidden="true"></i> Understanding`;
      lens.append(head);
      if (data.understood_as) {
        lens.append(pill(data.language === "hindi" ? "हिंदी →" : "Hinglish →", data.understood_as, undefined,
          "How the Hindi / Hinglish words were understood in English (lexicon + multilingual embeddings)"));
      }
      if (data.out_of_domain && !data.understood_as) {
        lens.append(pill("Scope", "Not clearly medical", undefined, "Few of these words appear in the medical training questions"));
      } else {
        const cat = data.category ? (data.topics || [])[0] : null;
        if (cat) lens.append(pill("Topic", cat.label, cat.probability, "Medical topic: kNN vote (vector space model) fused with Naive Bayes over 16k MedQuAD questions"));
        const qt = (data.qtype_nb || [])[0];
        if (qt) lens.append(pill("Asking about", prettyQtype(qt.label), qt.probability, "Question type: Multinomial Naive Bayes"));
        if (data.agree) {
          const ok = document.createElement("span");
          ok.className = "lens-agree";
          ok.title = "Naive Bayes and kNN predict the same topic";
          ok.innerHTML = `<i class="fa-solid fa-check" aria-hidden="true"></i> NB + kNN agree`;
          lens.append(ok);
        }
      }
      lens.hidden = false;
      requestAnimationFrame(() => lens.classList.add("visible"));
    };
    searchInput.addEventListener("input", () => {
      clearTimeout(lensTimer);
      const q = searchInput.value.trim();
      if (q.split(/\s+/).filter(Boolean).length < 1 || q.length < 4) {
        lens.classList.remove("visible");
        lens.hidden = true;
        return;
      }
      lensTimer = setTimeout(async () => {
        if (lensCtrl) lensCtrl.abort();
        lensCtrl = new AbortController();
        try {
          const data = await classifyQuery(q, { signal: lensCtrl.signal });
          if (searchInput.value.trim() === q) renderLens(data);
        } catch (err) {
          if (err.name !== "AbortError") console.warn("Classifier:", err.message);
        }
      }, 320);
    });
  }

  // 6d. Health profile chip: shows that searches are personalised (or invites to add a profile)
  const profileChip = document.getElementById("profileChip");
  if (profileChip) {
    fetchProfile().then((data) => {
      if (!data.profile) return;
      const name = data.profile.name ? data.profile.name.split(" ")[0] : "you";
      profileChip.replaceChildren();
      const dot = document.createElement("span");
      dot.className = "profile-dot";
      profileChip.append(dot, `Personalised for ${name}`);
      if (data.summary) profileChip.title = data.summary;
      profileChip.classList.add("chip-profile");
    }).catch(() => {});
  }

  // 7. Quick Chip Buttons
  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const q = btn.dataset.question;
      if (q) {
        if (searchInput) searchInput.value = q;
        triggerSearch(q);
      }
    });
  });
});
