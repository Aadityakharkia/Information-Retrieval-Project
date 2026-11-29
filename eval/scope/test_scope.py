"""Held-out test of the health-scope check. Run: python -m eval.scope.test_scope -> eval/scope/results.json"""
import json
from pathlib import Path

from backend.pipeline import get_pipeline
from backend.rag.scope import HealthScope

if __name__ == "__main__":
    p = get_pipeline(); p.initialize()
    hs = HealthScope(p.dense_retriever, p.hinglish_expander.term_map)
    data = json.loads(Path("eval/model_comparison/queries.json").read_text(encoding="utf-8"))
    rows = [(n[li], True, li) for n in data["answerable"] for li in ("en", "hinglish", "hindi")] + [(q, False, "off-topic") for q in data["unanswerable"]]
    out = {"note": "Thresholds tuned on eval/scope/dev_questions.json. The extra Hinglish/Hindi medical words in "
                   "backend/rag/scope.py were added after a first test run; without them 12 of 120 health questions were "
                   "refused instead of 1, so the Hinglish/Hindi result is optimistic.", "errors": []}
    for q, health, group in rows:
        top = p.dense_retriever.search(p.hinglish_expander.expand_query(q)[0], top_k=1)[0]["score"]
        r = hs.check(q, top)
        out.setdefault(group, {"n": 0, "in_scope": 0})
        out[group]["n"] += 1
        out[group]["in_scope"] += r["in_scope"]
        if r["in_scope"] != health:
            out["errors"].append({"question": q, "group": group, **r})
    for g in ("en", "hinglish", "hindi", "off-topic"):
        print(g, out[g])
    print("errors:", len(out["errors"]))
    for e in out["errors"]:
        print("  ", e)
    Path("eval/scope/results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
