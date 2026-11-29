"""
backend/memory/report.py
Reads medical test reports (blood tests, scans) from the patient's PDFs.

Lines are shown VERBATIM. The only thing calculated is whether a value lies inside the reference range
printed on the same line of the same report. Anything ambiguous (two ranges, two values, unclear
units, words instead of numbers) is left without a comparison rather than guessed.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from backend.ir.text import normalize_text, tokenize

_NUM = r"\d+(?:,\d{2,3})*(?:\.\d+)?"
# a-b (not part of a date, time, phone number or longer dash chain)
_BETWEEN = re.compile(rf"(?<![\d.,:/-])({_NUM})\s*(?:-|–|—|\bto\b)\s*({_NUM})(?![\d:/]|\s*[-–—]\s*\d|[.,]\d)", re.I)
_LIMIT = re.compile(rf"(<=|>=|≤|≥|<|>|\bup\s*to\b|\bless than\b|\bmore than\b|\bgreater than\b)\s*({_NUM})", re.I)
_VALUE = re.compile(rf"(?<!\S)\*?({_NUM})\*?(?!\S)")
_FLAG = re.compile(r"(?<!\S)\(?(H|L|High|Low)\)?(?!\S)", re.I)
_NOT_A_TEST = re.compile(r"\b(age|date|phone|mobile|tel|page|patient|sample|collected|reported|received|printed|time|bill|reg|registration|id|no|"
                         r"address|pin|doctor|dr|ref(?:erred)? by|test|result)\b", re.I)
_SCALED_UNIT = re.compile(r"lakh|lac\b|million|thousand|10\s*\^|10\*|x\s*10|×\s*10", re.I)
_DOSE = re.compile(r"\b(?:tab(?:let)?s?|cap(?:sule)?s?|syp|syrup|inj(?:ection)?)\b|\b(?:once|twice|thrice|daily|after food|before food)\b", re.I)


def _f(x: str) -> float:
    return float(x.replace(",", ""))


def parse_row(line: str) -> Optional[Dict[str, Any]]:
    """One table line -> {line, name, value, range, status}. status is None when no safe comparison is possible."""
    if _DOSE.search(line):
        return None
    ranges = list(_BETWEEN.finditer(line)) or list(_LIMIT.finditer(line))
    if not ranges:
        return None
    rng = ranges[0]
    before, after = line[:rng.start()], line[rng.end():]
    values = list(_VALUE.finditer(before))
    if not values:
        return None
    name = re.sub(r"[\s:.\-*]+$", "", before[:values[0].start()]).strip()
    if len(re.findall(r"[A-Za-z]", name)) < 2 or _NOT_A_TEST.search(name):
        return None
    row = {"line": line, "name": name, "value": values[0].group(1), "range": rng.group(0).strip(), "status": None}
    # exactly one value, one range, and no other number after the range
    if len(values) != 1 or len(ranges) != 1 or _VALUE.search(after) or _LIMIT.search(after):
        return row
    v = _f(values[0].group(1))
    if rng.re is _BETWEEN:
        if re.search(r"[<>≤≥]", line):  # "< 10 - 20": malformed, do not guess
            return row
        lo, hi = _f(rng.group(1)), _f(rng.group(2))
        if lo >= hi:
            return row
        status = "below" if v < lo else "above" if v > hi else "within"
    else:
        op, lim = rng.group(1).lower(), _f(rng.group(2))
        lo = hi = lim
        if op in ("<", "less than"):
            status = "within" if v < lim else "above"
        elif op in (">", "more than", "greater than"):
            status = "within" if v > lim else "below"
        elif op in (">=", "≥"):
            status = "within" if v >= lim else "below"
        else:  # <=, ≤, up to
            status = "within" if v <= lim else "above"
    # "2.1 lakh" against "150000 - 450000": value and range are in different scales
    if _SCALED_UNIT.search(line) and not (lo / 20 <= v <= hi * 20):
        return row
    # never contradict the laboratory's own High/Low mark
    flag = _FLAG.search(line[values[0].end():])
    if flag and {"h": "above", "l": "below"}[flag.group(1)[0].lower()] != status:
        return row
    row["status"] = status
    return row


def rows(text: str) -> List[Dict[str, Any]]:
    return [r for r in map(parse_row, text.splitlines()) if r]


_REPORT_TEXT = re.compile(r"\b(reference (?:range|interval|value)s?|biological ref|normal (?:range|value)s?|impression|findings|diagnostics?|patholog\w+|"
                          r"laborator\w+|specimen|ultrasound|usg|x-?ray|mri|ct scan|ecg|echo(?:cardiogra\w+)?|biopsy|blood count|lipid profile|imaging)\b", re.I)


def is_report(text: str) -> bool:
    return len(rows(text)) >= 2 or len({m.lower() for m in _REPORT_TEXT.findall(text)}) >= 2


def note(row: Dict[str, Any]) -> Optional[str]:
    if row["status"] is None:
        return None
    word = {"below": "Below", "above": "Above", "within": "Within"}[row["status"]]
    return f"{word} the range printed on your report ({row['range']})"


# Everyday words -> words that appear as test names on reports (English, Hinglish, Hindi)
ALIASES = {
    "sugar": "glucose sugar hba1c fbs rbs ppbs", "glucose": "glucose sugar fbs rbs ppbs", "diabetes": "glucose sugar hba1c", "शुगर": "glucose sugar hba1c",
    "a1c": "hba1c", "hba1c": "hba1c a1c", "hemoglobin": "hemoglobin haemoglobin hb", "haemoglobin": "hemoglobin haemoglobin hb", "hb": "hemoglobin haemoglobin hb",
    "khoon": "hemoglobin haemoglobin hb", "खून": "hemoglobin haemoglobin hb",
    "cholesterol": "cholesterol ldl hdl triglycerides", "lipid": "cholesterol ldl hdl triglycerides vldl", "कोलेस्ट्रॉल": "cholesterol ldl hdl triglycerides",
    "thyroid": "tsh t3 t4 ft3 ft4", "थायराइड": "tsh t3 t4", "kidney": "creatinine urea bun egfr", "gurda": "creatinine urea egfr",
    "liver": "sgot sgpt alt ast bilirubin alp liver", "platelets": "platelet", "platelet": "platelet", "wbc": "wbc leucocyte leukocyte",
    "vitamin": "vitamin", "uric": "uric",
}
_STOP = {"blood", "urin", "report", "result", "test", "level", "valu", "count", "total", "serum", "scan", "show", "normal", "abnorm", "high", "low", "lab", "explain", "mean",
         "kitna", "kitni", "kitn", "batao", "lower", "reduc", "improv", "say"}


def query_terms(question: str) -> set:
    words = re.findall(r"[\w\u0900-\u097F]+", normalize_text(question))
    terms = set()
    for w in words:
        for t in tokenize(w):
            if t not in _STOP and len(t) > 1:
                terms.add(t)
        for alias in ALIASES.get(w, "").split():
            terms.update(tokenize(alias))
    return terms


def matching_lines(question: str, text: str) -> List[str]:
    """Report lines that mention what the question is about, in document order."""
    terms = query_terms(question)
    lines = text.splitlines()
    parsed = {r["line"]: r for r in rows(text)}
    out = []
    for ln in lines:
        target = parsed[ln]["name"] if ln in parsed else ln
        if ln not in parsed and re.match(r"(?i)\s*(patient|name|age|date|address|test\s+result)", ln):
            continue
        if terms & set(tokenize(target)):
            out.append(ln)
    return out


def topic_of_row(row: Dict[str, Any]) -> str:
    """Searchable name of a test: 'Total Cholesterol' -> 'Cholesterol'."""
    name = re.sub(r"\(.*?\)", " ", row["name"])
    words = [w for w in re.findall(r"[A-Za-z][\w-]*", name) if w.lower() not in ("total", "serum", "count", "level", "fasting", "random", "plasma", "blood", "direct")]
    return " ".join(words) or row["name"]


_GENERIC_TITLE_WORDS = {"high", "low", "blood", "test", "tests", "level", "levels", "count", "deficiency", "a", "the"}


def page_is_about(test: str, page_topic: str) -> bool:
    """True only if a page is about the test itself ('high blood cholesterol' for Cholesterol).
    'hemoglobin e disease' for Hemoglobin is rejected: a result must never suggest an unrelated disease."""
    want = set(tokenize(test))
    words = [w for w in page_topic.split() if w not in _GENERIC_TITLE_WORDS]
    have = {t for w in words for t in tokenize(w)}
    return bool(have) and have <= want


# ---------------------------------------------------------------------------
# Statistical view of a whole report (My Health page): every comparable value with its range,
# how far outside the range it is (%), where it sits on a range bar, and reference guidance.
# Comparisons are exactly those of parse_row(); the only extra rule is that a line printing separate
# male and female ranges is compared with the range for the gender saved in the patient's profile.
# ---------------------------------------------------------------------------
_UNIT_TOKEN = re.compile(r"^(?:%|[a-zA-Zµμ/][\w/^.µμ%*]*|10\^\d+/\w+)$")
_NOT_UNIT = {"h", "l", "high", "low", "to", "up", "less", "than", "more", "greater", "m", "f", "male", "female", "normal", "range", "ref"}
_SEX_LABEL = re.compile(r"\b(male|men|m|female|women|f)\s*[:\-]?\s*$", re.I)


def _unit(line: str, value_end: int, rng_start: int, rng_end: int) -> Optional[str]:
    for segment in (line[value_end:rng_start], line[rng_end:]):
        for tok in re.sub(r"[()\[\],*]", " ", segment).split():
            if tok.lower() not in _NOT_UNIT and _UNIT_TOKEN.match(tok) and re.search(r"[a-zA-Zµμ%]", tok):
                return tok
    return None


def _bounds(rng_text: str) -> Tuple[Optional[float], Optional[float]]:
    m = _BETWEEN.search(rng_text)
    if m:
        return _f(m.group(1)), _f(m.group(2))
    m = _LIMIT.search(rng_text)
    if not m:
        return None, None
    op, lim = m.group(1).lower(), _f(m.group(2))
    return (lim, None) if op in (">", ">=", "≥", "more than", "greater than") else (None, lim)


def _gender_row(line: str, gender: Optional[str]) -> Optional[Dict[str, Any]]:
    """'Hemoglobin 10.2 g/dL M: 13.0 - 17.0 F: 12.0 - 15.0' compared with the patient's own range."""
    if gender not in ("male", "female"):
        return None
    ranges = list(_BETWEEN.finditer(line))
    if len(ranges) != 2:
        return None
    labels = []
    for r in ranges:
        m = _SEX_LABEL.search(line[max(0, r.start() - 10):r.start()])
        labels.append(None if not m else "female" if m.group(1).lower() in ("female", "women", "f") else "male")
    if sorted(filter(None, labels)) != ["female", "male"]:
        return None
    rng = ranges[labels.index(gender)]
    first = min(r.start() for r in ranges)
    single = f"{line[:first]} {rng.group(0)}"
    row = parse_row(single)
    if not row or row["status"] is None:
        return None
    row["line"], row["range_note"] = line, f"Range for {gender}s"
    return row


_NORMAL_BAND = re.compile(r"\b(?:normal|desirable|optimal|non[\s-]?diabetic)\s*(?:range|level)?\s*[:=\-]?\s*"
                          rf"((?:<=|>=|≤|≥|<|>|up\s*to|less than|more than)\s*{_NUM}|{_NUM}\s*(?:-|–|—|to)\s*{_NUM})", re.I)


def _normal_band_row(line: str) -> Optional[Dict[str, Any]]:
    """'HbA1c 6.8 % Normal: <5.7 Prediabetes: 5.7-6.4 Diabetes: >=6.5' -> compared with the band labelled Normal."""
    bands = _NORMAL_BAND.findall(line)
    if len(bands) != 1:
        return None
    m = _NORMAL_BAND.search(line)
    row = parse_row(f"{line[:m.start()]} {bands[0]}")
    if not row or row["status"] is None:
        return None
    row["line"], row["range_note"] = line, "Band labelled 'normal' on your report"
    return row


def analyse(text: str, gender: Optional[str] = None) -> Dict[str, Any]:
    from backend.memory import lab_knowledge  # local import keeps this module importable on its own

    tests: List[Dict[str, Any]] = []
    for line in text.splitlines():
        row = parse_row(line)
        if not row:
            continue
        if row["status"] is None:
            row = _gender_row(line, gender) or _normal_band_row(line) or row
        if row["status"] is None:  # show everything the report printed, not just the first range
            m_v = re.search(rf"(?<!\S)\*?{re.escape(row['value'])}\*?(?!\S)", line)
            rest = line[m_v.end():].strip() if m_v else row["range"]
            row = {**row, "range": re.sub(r"^(?=\S*[A-Za-zµμ%])[\w/%^.*³²µμ]+\s+(?=\S)", "", rest, count=1) if rest else row["range"]}
        lo, hi = _bounds(row["range"])
        val = _f(row["value"])
        m_val = re.search(rf"(?<!\S)\*?{re.escape(row['value'])}\*?(?!\S)", line)
        m_rng = line.find(row["range"]) if row["range"] in line else -1
        unit = _unit(line, m_val.end() if m_val else 0, m_rng if m_rng >= 0 else len(line),
                     (m_rng + len(row["range"])) if m_rng >= 0 else len(line))
        entry = lab_knowledge.lookup(row["name"])
        t = {"name": row["name"], "value": row["value"], "number": val, "unit": unit, "range": row["range"],
             "low": lo, "high": hi, "status": row["status"], "range_note": row.get("range_note"),
             "key": entry["key"] if entry else None, "display_name": entry["name"] if entry else row["name"],
             "panel": entry["panel"] if entry else "Other", "about": entry["about"] if entry else None,
             "deviation_pct": None, "bar": None, "guidance": lab_knowledge.guidance(entry, row["status"]), "line": line}
        if row["status"] is not None:
            if row["status"] == "above" and hi:
                t["deviation_pct"] = round((val - hi) / hi * 100, 1)
            elif row["status"] == "below" and lo:
                t["deviation_pct"] = round((lo - val) / lo * 100, 1)
            else:
                t["deviation_pct"] = 0.0
            t["bar"] = _bar(val, lo, hi)
        tests.append(t)
    compared = [t for t in tests if t["status"]]
    counts = {s: sum(t["status"] == s for t in compared) for s in ("within", "above", "below")}
    panels: Dict[str, Dict[str, int]] = {}
    for t in compared:
        p = panels.setdefault(t["panel"], {"within": 0, "above": 0, "below": 0})
        p[t["status"]] += 1
    order = {p: i for i, p in enumerate(lab_knowledge.PANEL_ORDER)}
    return {
        "tests": tests,
        "summary": {"found": len(tests), "compared": len(compared), "not_compared": len(tests) - len(compared), **counts,
                    "within_pct": round(counts["within"] / len(compared) * 100) if compared else None},
        "panels": [{"panel": k, **v} for k, v in sorted(panels.items(), key=lambda kv: order.get(kv[0], 99))],
        "patient": patient_details(text),
    }


def _bar(v: float, lo: Optional[float], hi: Optional[float]) -> Dict[str, float]:
    """Positions (0-100 %) of the normal zone and the value on a range bar."""
    if lo is not None and hi is not None:
        span = hi - lo
        dmin, dmax = max(0.0, lo - span * 0.6), hi + span * 0.6
    elif hi is not None:  # "< 200"
        dmin, dmax, lo = 0.0, hi * 1.6, 0.0
    else:  # "> 40"
        dmin, dmax, hi = 0.0, lo * 2.0, lo * 2.0
    dmin, dmax = min(dmin, v * 0.92), max(dmax, v * 1.06)
    pos = lambda x: round(max(0.0, min(100.0, (x - dmin) / (dmax - dmin) * 100)), 1) if dmax > dmin else 50.0
    return {"zone_start": pos(lo), "zone_end": pos(hi), "marker": max(1.5, min(98.5, pos(v))), "min": round(dmin, 2), "max": round(dmax, 2)}


_P_NAME = re.compile(r"(?:patient(?:'s)?\s*name|name\s*of\s*patient|^name|\bname)\s*[:\-]\s*((?:mr|mrs|ms|miss|dr|master|baby)?\.?\s*[A-Za-z][A-Za-z. ]{1,40}?)"
                     r"(?=\s{2,}|\s+(?:age|sex|gender|dob|uhid|id|ref|mr\.? no|lab|sample|reg)\b|$)", re.I | re.M)
_P_AGE = re.compile(r"\bage\s*(?:/\s*(?:sex|gender))?\s*[:\-]?\s*(\d{1,3})\s*(?:y(?:ea)?r?s?|y)?\b", re.I)
_P_SEX = re.compile(r"\b(?:sex|gender)\s*[:\-]?\s*(male|female|m|f)\b|\bage\s*/\s*(?:sex|gender)\s*[:\-]?\s*\d{1,3}\s*\w*\s*/\s*(male|female|m|f)\b|"
                    r"\b\d{1,3}\s*(?:y(?:ea)?rs?|y)\s*/\s*(male|female|m|f)\b", re.I)


def patient_details(text: str) -> Dict[str, Any]:
    """Name, age and sex printed on the report header (used only to offer filling the profile)."""
    head = "\n".join(text.splitlines()[:25])
    out: Dict[str, Any] = {"name": None, "age": None, "gender": None}
    m = _P_NAME.search(head)
    if m:
        out["name"] = " ".join(m.group(1).split()).strip(" .") or None
    m = _P_AGE.search(head)
    if m and 0 < int(m.group(1)) <= 120:
        out["age"] = int(m.group(1))
    m = _P_SEX.search(head)
    if m:
        g = next(x for x in m.groups() if x).lower()
        out["gender"] = "female" if g.startswith("f") else "male"
    return out
