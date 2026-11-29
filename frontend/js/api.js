/**
 * HealthNest Frontend API Client Module.
 * Encapsulates fetch calls to Flask backend endpoints.
 */

const API_BASE = (typeof window !== "undefined" && (window.location.protocol === "file:" || (window.location.hostname !== "127.0.0.1" && window.location.hostname !== "localhost")))
  ? "http://127.0.0.1:5001"
  : "";

export async function askQuestion(payload) {
  const response = await fetch(`${API_BASE}/api/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.error || `Server returned HTTP ${response.status}`);
  }

  return response.json();
}

export async function fetchSuggestions(prefix) {
  if (!prefix || prefix.trim().length === 0) return [];
  const response = await fetch(`${API_BASE}/api/suggest?q=${encodeURIComponent(prefix)}`);
  if (!response.ok) return [];
  const data = await response.json();
  return data.suggestions || [];
}

export async function fetchLibrary({ page = 1, limit = 12, search = "", category = "" } = {}) {
  const params = new URLSearchParams({ page, limit, search, category });
  const response = await fetch(`${API_BASE}/api/library?${params}`);
  if (!response.ok) {
    throw new Error(`Failed to load library: HTTP ${response.status}`);
  }
  return response.json();
}

export async function fetchModels() {
  const response = await fetch(`${API_BASE}/api/models`);
  if (!response.ok) {
    throw new Error(`Failed to load models: HTTP ${response.status}`);
  }
  return response.json();
}

export async function fetchEvalSummary() {
  const response = await fetch(`${API_BASE}/api/eval/summary`);
  if (!response.ok) {
    throw new Error(`Failed to load eval summary: HTTP ${response.status}`);
  }
  return response.json();
}

// ---------------------------------------------------------------------------
// Private patient memory. The browser's HttpOnly cookie identifies the patient.
// ---------------------------------------------------------------------------
async function privateCall(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Server returned HTTP ${response.status}`);
  return data;
}

export const fetchHistory = async (limit = 100) => (await privateCall(`/api/history?limit=${limit}`)).history;
export const clearHistory = () => privateCall("/api/history", { method: "DELETE" });
export const deleteSearch = (id) => privateCall(`/api/history/${id}`, { method: "DELETE" });
export const fetchDocuments = async () => (await privateCall("/api/documents")).documents;
export const deleteDocument = (id) => privateCall(`/api/documents/${id}`, { method: "DELETE" });
export const deleteEverything = () => privateCall("/api/me", { method: "DELETE" });
export const fetchProfile = () => privateCall("/api/profile");
export const saveProfile = (profile) => privateCall("/api/profile", {
  method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(profile)
});
export const deleteProfile = () => privateCall("/api/profile", { method: "DELETE" });

/** Query understanding: medical category + question type (Naive Bayes and kNN). */
export async function classifyQuery(q, { signal } = {}) {
  const response = await fetch(`${API_BASE}/api/classify?q=${encodeURIComponent(q)}`, { signal });
  if (!response.ok) throw new Error(`Classifier returned HTTP ${response.status}`);
  return response.json();
}

/** K-Means / HAC clusters of the passages retrieved for a query. */
export async function fetchClusters(q, { retriever = "hybrid", method = "kmeans", k = 3 } = {}) {
  const params = new URLSearchParams({ q, retriever, method, k });
  const response = await fetch(`${API_BASE}/api/cluster?${params}`);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Clustering failed: HTTP ${response.status}`);
  return data;
}

/** Display names for classifier labels ("susceptibility" -> "Who is at risk"). */
export const QTYPE_LABELS = {
  information: "What it is", symptoms: "Symptoms", treatment: "Treatment", causes: "Causes", susceptibility: "Who is at risk",
  exams_and_tests: "Diagnosis & tests", prevention: "Prevention", outlook: "Outlook", complications: "Complications",
  frequency: "How common", "genetic changes": "Genetics", "exams and tests": "Diagnosis & tests", inheritance: "Inheritance", stages: "Stages", research: "Research",
  considerations: "Considerations", support_groups: "Support", "storage and disposal": "Storage", "side effects": "Side effects",
  usage: "How to use", dosage: "Dosage", indication: "What it treats", interaction: "Interactions", "severe reaction": "Severe reactions",
};
export const prettyQtype = (q) => QTYPE_LABELS[q] || String(q || "").replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());

export function uploadDocument(file) {
  const body = new FormData();
  body.append("file", file);
  return privateCall("/api/documents", { method: "POST", body });
}

/** Opens the answer page. The question travels in sessionStorage, not the URL, so that
 *  health questions do not stay in the browser's own history after HealthNest history is cleared. */
export function openAnswer(question) {
  sessionStorage.setItem("hn_question", question);
  window.location.href = "/answer";
}
