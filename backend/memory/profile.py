"""
backend/memory/profile.py
The patient's health profile (name, gender, age, height, weight -> BMI) and how it personalises search.

Personalisation is RETRIEVAL-SIDE ONLY and fully explainable:
  1. Profile groups. Age, gender and BMI map to the words medical pages use for those people
     ("older adults", "women", "pregnancy", "overweight" ...).
  2. Re-ranking. After retrieval + link analysis, a passage that mentions one of the patient's groups moves
     up by at most PROFILE_BOOST_POSITIONS places; a passage only about the other sex moves down a little.
     A group is ignored when the question itself names a group of the same kind ("fever in children"
     asked by a 70-year-old is about children, not about older adults).
  3. "For you" notes. Sentences from the answer's own sources that mention the patient's groups are quoted
     VERBATIM with their [n] citation, the BMI is stated with its WHO band, and out-of-range values from the
     patient's own reports that relate to the question are listed. Nothing is generated.
The profile is never put in a language-model prompt, so it never leaves this computer.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import config
from backend.ir.text import tokenize

GENDERS = ("female", "male", "other")
LIMITS = {"age": (1, 120), "height_cm": (40.0, 250.0), "weight_kg": (2.0, 350.0)}
_FIELD = {"age": ("Age", "years"), "height_cm": ("Height", "cm"), "weight_kg": ("Weight", "kg")}


class ProfileError(ValueError):
    """Message is safe to show to the user."""


def clean(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validates a profile form. Empty fields are allowed (stored as None)."""
    if not isinstance(data, dict):
        raise ProfileError("Profile must be a JSON object.")
    out: Dict[str, Any] = {}
    name = data.get("name")
    name = " ".join(str(name).split())[:60] if name not in (None, "") else ""
    if name and not re.fullmatch(r"[\w .'\-ऀ-ॿ]+", name):
        raise ProfileError("Name may contain letters, spaces, dots, apostrophes and hyphens only.")
    out["name"] = name or None
    gender = (data.get("gender") or "").strip().lower()
    if gender and gender not in GENDERS:
        raise ProfileError(f"Gender must be one of {', '.join(GENDERS)}.")
    out["gender"] = gender or None
    for key, (lo, hi) in LIMITS.items():
        raw = data.get(key)
        if raw in (None, ""):
            out[key] = None
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ProfileError(f"{_FIELD[key][0]} must be a number.") from None
        if not lo <= val <= hi:
            raise ProfileError(f"{_FIELD[key][0]} must be between {lo:g} and {hi:g} {_FIELD[key][1]}.")
        out[key] = int(round(val)) if key == "age" else round(val, 1)
    return out


def bmi(p: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """BMI = weight (kg) / height (m)^2 with the WHO adult band. Children get the value without a band."""
    if not p or not p.get("height_cm") or not p.get("weight_kg"):
        return None
    value = round(p["weight_kg"] / (p["height_cm"] / 100) ** 2, 1)
    if p.get("age") is not None and p["age"] < 18:
        return {"value": value, "category": None, "range": None,
                "note": "Adult BMI bands do not apply under 18; doctors use BMI-for-age charts."}
    for upper, category, rng in ((18.5, "Underweight", "below 18.5"), (25.0, "Normal", "18.5 - 24.9"),
                                 (30.0, "Overweight", "25 - 29.9"), (float("inf"), "Obese", "30 or more")):
        if value < upper:
            break
    note = "For South Asian adults, health risk already rises from a BMI of 23 (WHO Asia-Pacific)." if 23 <= value < 25 else None
    return {"value": value, "category": category, "range": rng, "note": note}


def summary(p: Optional[Dict[str, Any]]) -> Optional[str]:
    if not p:
        return None
    parts = []
    if p.get("age") is not None:
        parts.append(f"{p['age']} y")
    if p.get("gender"):
        parts.append(p["gender"].capitalize())
    if p.get("height_cm"):
        parts.append(f"{p['height_cm']:g} cm")
    if p.get("weight_kg"):
        parts.append(f"{p['weight_kg']:g} kg")
    b = bmi(p)
    if b:
        parts.append(f"BMI {b['value']}" + (f" ({b['category']})" if b["category"] else ""))
    return " · ".join(parts) or None


# ---------------------------------------------------------------------------
# Profile groups: the words medical pages use for this kind of person
# ---------------------------------------------------------------------------
_WORDS = {
    "infant": ["infant", "infants", "baby", "babies", "newborn", "newborns"],
    "child": ["child", "children", "kids", "childhood", "pediatric", "paediatric"],
    "teen": ["teen", "teens", "teenager", "teenagers", "adolescent", "adolescents", "puberty"],
    "young": ["young adults", "young adult", "young people", "young women", "young men", "college students", "people in their 20s",
              "people in their twenties"],
    "older": ["older adults", "older people", "older women", "older men", "older person", "elderly", "seniors", "older age", "later life"],
    "midlife": ["middle-aged", "middle age", "midlife"],
    "female": ["women", "woman", "female", "females"],
    # Only words that are about women themselves. Pregnancy is NOT here: the profile does not say whether
    # someone is pregnant, so a sentence about pregnant women is not "about you" (it still counts as
    # "other sex" for men, see _OTHER_ONLY).
    "female_only": ["menstrual", "menstruation", "menstrual periods", "menopause", "postmenopausal", "ovaries", "ovarian", "uterus", "cervical cancer"],
    "male": ["men", "man", "male", "males"],
    "girl": ["girls", "girl", "daughters"],
    "boy": ["boys", "boy", "sons"],
    "male_only": ["prostate", "testicular", "testicles", "erectile"],
    "overweight": ["overweight", "obesity", "obese", "excess weight", "weight loss", "lose weight", "losing weight", "body weight", "bmi"],
    "underweight": ["underweight", "malnutrition", "malnourished", "weight gain", "gain weight"],
}
_OTHER_ONLY = {"female_only": _WORDS["female_only"] + ["pregnancy", "pregnant", "breastfeeding", "trimester"], "male_only": _WORDS["male_only"]}
_KIND = {"infant": "age", "child": "age", "teen": "age", "young": "age", "older": "age", "midlife": "age",
         "female": "sex", "female_only": "sex", "male": "sex", "male_only": "sex", "girl": "sex", "boy": "sex",
         "overweight": "weight", "underweight": "weight"}
_LABEL = {"infant": "infants", "child": "children", "teen": "teenagers", "young": "young adults", "older": "older adults",
          "midlife": "adults over 40", "female": "women", "female_only": "women", "male": "men", "male_only": "men", "girl": "girls", "boy": "boys",
          "overweight": "people with a higher BMI", "underweight": "people with a low BMI"}
_rx = lambda ws: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in ws) + r")\b", re.I)
_RX = {g: _rx(ws) for g, ws in _WORDS.items()}
_RX_OTHER = {g: _rx(ws) for g, ws in _OTHER_ONLY.items()}
_MENOPAUSE = re.compile(r"\b(menopaus\w*|postmenopausal)\b", re.I)
_PREGNANCY = re.compile(r"\b(pregnan\w*|trimester|breastfeeding|expecting mothers?)\b", re.I)
# "over 65", "after age 50", "aged 60 and older", "65+", "people older than 40"   /   "under 5", "younger than 12"
_AGE_MIN = re.compile(r"\b(?:over|after|older than|above|aged)\s+(?:the\s+)?(?:age\s+(?:of\s+)?)?(\d{1,2})\b(?!\s*(?:%|percent|mg|kg|days?|weeks?|months?|minutes?|hours?|times))"
                      r"|\b(\d{2})\s*(?:\+|(?:years?(?:\s+of\s+age)?\s+)?(?:and|or)\s+(?:older|over|above))", re.I)
_AGE_MAX = re.compile(r"\b(?:under|younger than|below)\s+(?:the\s+)?(?:age\s+(?:of\s+)?)?(\d{1,2})\b(?!\s*(?:%|percent|mg|kg|days?|weeks?|months?|minutes?|hours?|times))", re.I)
SEXES = (("female", "male"), ("male", "female"))


def groups(p: Optional[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """(groups the patient belongs to, groups that are only about the other sex)."""
    if not p:
        return [], []
    mine, other = [], []
    age = p.get("age")
    if age is not None:
        mine.append("infant" if age < 2 else "child" if age < 13 else "teen" if age < 18 else "young" if age < 30
                    else "older" if age >= 65 else "midlife" if age >= 40 else None)
    g = p.get("gender")
    minor = age is not None and age < 18
    if g == "female":
        mine += ["girl"] if minor else ["female", "female_only"]  # "women" / "menopause" pages are not about a 9-year-old
        other.append("male_only")
    elif g == "male":
        mine += ["boy"] if minor else ["male", "male_only"]
        other.append("female_only")
    b = bmi(p)
    if b and b["category"] in ("Overweight", "Obese"):
        mine.append("overweight")
    elif b and b["category"] == "Underweight":
        mine.append("underweight")
    return [x for x in mine if x], other


def _age_hit(text: str, age: Optional[int]) -> bool:
    """A numeric age phrase that includes the patient ('over 65' for a 70-year-old, 'under 5' for a 3-year-old)."""
    if age is None:
        return False
    for m in _AGE_MIN.finditer(text):
        n = int(m.group(1) or m.group(2))
        if 18 <= n <= age:
            return True
    return any(age < int(m.group(1)) <= 18 for m in _AGE_MAX.finditer(text))


def hits(text: str, mine: List[str], age: Optional[int] = None) -> List[str]:
    """Which of the patient's groups a text is specifically about.
    'men and women' / 'both sexes' is about everyone, so it is not a match for either sex, and a sentence about
    pregnant women is not counted as being about a woman whose profile does not say she is pregnant."""
    found = [g for g in mine if _RX[g].search(text)]
    # A sentence about another age ("especially older women", "after menopause" for a 20-year-old,
    # "in children" for an adult) is not about this patient, whatever else it matches.
    mins = [int(m.group(1) or m.group(2)) for m in _AGE_MIN.finditer(text)] if age is not None else []
    if age is not None and ((mins and min(mins) > age >= 18)  # "men age 85 and older" for a 72-year-old
                            or (age < 50 and (_RX["older"].search(text) or _MENOPAUSE.search(text)))
                            or (age >= 18 and (_RX["child"].search(text) or _RX["infant"].search(text) or _RX["teen"].search(text)))
                            or (age < 18 and _RX["older"].search(text))):
        found = [g for g in found if _KIND[g] == "age"]
    if {"female", "male"} & set(found) and _RX["female"].search(text) and _RX["male"].search(text):
        found = [g for g in found if g not in ("female", "male")]
    if "female" in found and _PREGNANCY.search(text):
        found.remove("female")
    if any(_KIND[g] == "age" for g in mine) and not any(_KIND[g] == "age" for g in found) and _age_hit(text, age):
        found.append(next(g for g in mine if _KIND[g] == "age"))
    return found


def _active(question: str, p: Optional[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """Profile groups that apply to this question: a kind is dropped when the question names any group of that kind."""
    mine, other = groups(p)
    asked = {_KIND[g] for g, rx in _RX.items() if rx.search(question)}
    if _AGE_MIN.search(question) or _AGE_MAX.search(question):
        asked.add("age")
    if _PREGNANCY.search(question):
        asked.add("sex")
    return [g for g in mine if _KIND[g] not in asked], [g for g in other if _KIND[g] not in asked]


def _text(item: Dict[str, Any]) -> str:
    c = item.get("chunk", item)
    return f"{c.get('question', '')} {c.get('text', '')}"


def rerank(results: List[Dict[str, Any]], p: Optional[Dict[str, Any]], question: str = "") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Moves passages about the patient's groups up (at most PROFILE_BOOST_POSITIONS places). Returns (results, moves)."""
    mine, other = _active(question, p)
    if not results or not (mine or other):
        return results, []
    keyed = []
    age = (p or {}).get("age")
    for i, r in enumerate(results):
        text = _text(r)
        hit = hits(text, mine, age)
        miss = [g for g in other if _RX_OTHER[g].search(text)]
        shift = config.PROFILE_BOOST_POSITIONS * min(1.0, 0.6 * len({_KIND[g] for g in hit})) - (config.PROFILE_BOOST_POSITIONS / 2 if miss and not hit else 0)
        keyed.append((i - shift, i, r, hit))
    keyed.sort(key=lambda x: (x[0], x[1]))
    moves = []
    for new, (_, old, r, hit) in enumerate(keyed):
        if new != old:
            moves.append({"chunk_id": r.get("chunk_id"), "from": old + 1, "to": new + 1,
                          "because": sorted({_LABEL[g] for g in hit})})
    return [r for _, _, r, _ in keyed], moves


# ---------------------------------------------------------------------------
# "For you" panel on the answer page
# ---------------------------------------------------------------------------
# Sentence ends, and bullet / column breaks that MedQuAD pages keep as runs of spaces or " - " markers.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|(?<=[.!?][)\"])\s+(?=[A-Z])|\s{3,}-?\s*|\s+-\s+(?=[A-Z])|\n+")
_WEIGHT_TOPICS = re.compile(r"diabet|sugar|blood pressure|hypertension|heart|cardio|cholesterol|lipid|stroke|joint|knee|arthritis|sleep apnea|"
                            r"fatty liver|liver|weight|obes|pcos|bmi|diet|exercise|cancer|gout|kidney|motapa|wajan|vajan", re.I)


# MedQuAD pages glue section headings onto the next sentence ("Depression in Older Adults Important life changes ...").
# Three Title-case words close together after the first word are a heading, not a sentence.
_HEADING = re.compile(r"(?<!^)(?<!\. )\b[A-Z][a-z]+(?:\s+(?:and|in|of|the|for|to|with|&)){0,1}\s+[A-Z][a-z]+(?:\s+(?:and|in|of|the|for|to|with|&)){0,1}\s+[A-Z][a-z]+\b")


def _group_sentence(text: str, mine: List[str], age: Optional[int]) -> Optional[Tuple[str, List[str]]]:
    for sent in _SENT.split(text or ""):
        sent = (sent or "").strip(" -•*\t")
        hit = hits(sent, mine, age)
        # a real sentence: long enough, starts like one, ends like one (skips headings and list fragments)
        if (hit and 40 <= len(sent) <= 400 and len(sent.split()) >= 7 and sent[0].isupper() and sent[-1] in ".!?"
                and not _HEADING.search(sent)):
            return sent, sorted({_LABEL[g] for g in hit})
    return None


def _dupe(sentence: str, seen: set) -> bool:
    """Same sentence, or one contained in another (pages often repeat their lead sentence)."""
    low = sentence.lower()
    return any(low in s_ or s_ in low for s_ in seen)


def personal_notes(question: str, result: Dict[str, Any], p: Optional[Dict[str, Any]], docs: List[Dict[str, Any]],
                   pool: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    from backend.memory import lab_knowledge, report  # local import: report imports nothing from here

    mine, _ = _active(question, p)
    out: Dict[str, Any] = {"name": (p or {}).get("name"), "summary": summary(p), "bmi": bmi(p),
                           "groups": sorted({_LABEL[g] for g in mine}), "highlights": [], "bmi_note": None,
                           "report_flags": [], "moves": (result.get("inspector") or {}).get("feedback", {}).get("profile_moves", [])}
    # 1. Verbatim sentences about the patient's groups: first from this answer's sources (cited [n]), then from
    #    the next retrieved candidates ON THE SAME TOPIC (cited by their page title): for "fever" a page on
    #    Valley fever is a different disease and is never quoted. One sentence per page keeps the panel short.
    from backend.ir.linkgraph import topic_of

    age = (p or {}).get("age")
    seen: set = set()
    shown, topics = set(), set()
    for src in result.get("sources") or []:
        shown.add(src.get("chunk_id"))
        if src.get("origin") not in ("database", "wikipedia"):
            continue
        topics.add(topic_of(src.get("question") or ""))
        found = _group_sentence(src.get("text"), mine, age) if len(out["highlights"]) < 3 else None
        if found and not _dupe(found[0], seen):
            seen.add(found[0].lower())
            out["highlights"].append({"text": found[0], "n": src["n"], "because": found[1]})
    for item in pool or []:
        if len(out["highlights"]) >= 3:
            break
        c = item.get("chunk", item)
        if c.get("chunk_id") in shown or topic_of(c.get("question") or "") not in topics:
            continue
        found = _group_sentence(c.get("text"), mine, age)
        if found and not _dupe(found[0], seen):
            seen.add(found[0].lower())
            out["highlights"].append({"text": found[0], "n": None, "title": c.get("question"), "because": found[1]})
    # 2. BMI, stated as a fact with its WHO band, when the question is about a weight-related topic
    b = out["bmi"]
    if b and b["category"] and _WEIGHT_TOPICS.search(question):
        out["bmi_note"] = f"Your BMI is {b['value']}, in the WHO '{b['category'].lower()}' band ({b['range']})." + (f" {b['note']}" if b.get("note") else "")
    # 3. Out-of-range values from the patient's own reports that relate to this question
    if not result.get("memory_used"):
        wanted = lab_knowledge.keys_for_question(question)
        terms = report.query_terms(question)
        for d in docs:
            if not report.is_report(d["text"]):
                continue
            for t in report.analyse(d["text"], gender=(p or {}).get("gender"))["tests"]:
                if t["status"] not in ("above", "below"):
                    continue
                if (t.get("key") and t["key"] in wanted) or (terms & set(tokenize(t["name"]))):
                    out["report_flags"].append({k: t[k] for k in ("name", "value", "unit", "range", "status", "deviation_pct")} | {"filename": d["filename"]})
        out["report_flags"] = out["report_flags"][:6]
    out["has_content"] = bool(out["highlights"] or out["bmi_note"] or out["report_flags"] or out["moves"])
    return out
