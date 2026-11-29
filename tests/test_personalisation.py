"""Health profile, profile-aware ranking, blood report analysis, and the Explore endpoints (classify / cluster)."""
import pytest

from backend.memory import lab_knowledge, profile, report
from test_patient_memory import ask, client, make_pdf, net  # noqa: F401 (fixtures)

LAB = ["Sunrise Diagnostics", "Patient Name: Test Person Age: 40 Years Sex: Female", "COMPLETE BLOOD COUNT",
       "Hemoglobin 10.2 g/dL 12.0 - 15.0", "WBC Count 7,800 /cumm 4000 - 11000", "Total Cholesterol 242 mg/dL < 200",
       "HbA1c 7.4 % 4.0 - 5.6", "HDL Cholesterol 35 mg/dL > 40", "TSH 3.2 uIU/mL (0.4 to 4.2)"]


# --- profile + BMI -----------------------------------------------------------
@pytest.mark.parametrize("data,msg", [({"age": 500}, "Age"), ({"gender": "robot"}, "Gender"), ({"name": "<b>"}, "Name"),
                                      ({"height_cm": "tall"}, "Height"), ("not a dict", "object")])
def test_invalid_profiles_are_refused(data, msg):
    with pytest.raises(profile.ProfileError, match=msg):
        profile.clean(data)


@pytest.mark.parametrize("h,w,age,value,cat", [(170, 60, 30, 20.8, "Normal"), (158, 68, 46, 27.2, "Overweight"),
                                              (160, 45, 30, 17.6, "Underweight"), (170, 95, 30, 32.9, "Obese"), (140, 40, 12, 20.4, None)])
def test_bmi_bands(h, w, age, value, cat):
    b = profile.bmi({"height_cm": h, "weight_kg": w, "age": age})
    assert b["value"] == value and b["category"] == cat


def test_groups_follow_the_profile():
    mine, other = profile.groups({"age": 70, "gender": "female", "height_cm": 160, "weight_kg": 80})
    assert {"older", "female", "overweight"} <= set(mine) and other == ["male_only"]


def _r(cid, text):
    return {"chunk_id": cid, "chunk": {"chunk_id": cid, "question": "", "text": text}}


def test_profile_rerank_moves_matching_pages_up_a_little():
    results = [_r(f"c{i}", "General information about the condition.") for i in range(5)] + [_r("w", "Symptoms in women can differ.")]
    ranked, moves = profile.rerank(results, {"gender": "female"}, "heart attack symptoms")
    assert [r["chunk_id"] for r in ranked].index("w") == 4  # moved up, but by at most PROFILE_BOOST_POSITIONS
    assert any(m["chunk_id"] == "w" and m["because"] == ["women"] for m in moves)


def test_question_about_another_group_switches_that_kind_off():
    results = [_r("a", "Fever is common."), _r("b", "Older adults may not have a high fever.")]
    ranked, moves = profile.rerank(results, {"age": 75}, "fever in children")
    assert [r["chunk_id"] for r in ranked] == ["a", "b"] and moves == []


# --- report analysis -----------------------------------------------------------
def test_report_analysis_statistics():
    a = report.analyse("\n".join(LAB))
    s = a["summary"]
    assert (s["found"], s["compared"], s["within"], s["above"], s["below"]) == (6, 6, 2, 2, 2)
    hb = next(t for t in a["tests"] if t["key"] == "hemoglobin")
    assert hb["status"] == "below" and hb["unit"] == "g/dL" and hb["deviation_pct"] == 15.0
    assert 0 <= hb["bar"]["marker"] < hb["bar"]["zone_start"] < hb["bar"]["zone_end"] <= 100
    assert hb["guidance"]["medicines"] and any("Anaemia" in c for c in hb["guidance"]["conditions"])
    assert a["patient"] == {"name": "Test Person", "age": 40, "gender": "female"}


def test_in_range_values_get_no_medicines():
    a = report.analyse("\n".join(LAB))
    assert next(t for t in a["tests"] if t["key"] == "wbc")["guidance"] is None


def test_gender_specific_ranges_use_the_profile_only():
    line = "Hemoglobin 12.5 g/dL M: 13.0 - 17.0 F: 12.0 - 15.0"
    assert report.parse_row(line)["status"] is None  # never guessed without a gender
    assert report.analyse(line, gender="female")["tests"][0]["status"] == "within"
    assert report.analyse(line, gender="male")["tests"][0]["status"] == "below"
    assert report.analyse(line)["tests"][0]["status"] is None


@pytest.mark.parametrize("name,key", [("Haemoglobin (Hb)", "hemoglobin"), ("Glycated Hemoglobin", "hba1c"), ("Mean Corpuscular Hemoglobin", "mch"),
                                      ("MCHC", "mchc"), ("VLDL Cholesterol", "vldl"), ("Non-HDL Cholesterol", "non_hdl"),
                                      ("Glucose Fasting", "glucose_fasting"), ("Glucose PP", "glucose_pp"), ("SGPT (ALT)", "alt"),
                                      ("Free T4", "t4"), ("Vitamin D (25-OH)", "vitamin_d"), ("Sodium (Random urine)", "sodium")])
def test_knowledge_lookup(name, key):
    assert lab_knowledge.lookup(name)["key"] == key


# --- API ------------------------------------------------------------------------
def test_profile_api_round_trip_and_delete_me(client):
    assert client.get("/api/profile").get_json()["profile"] is None
    r = client.put("/api/profile", json={"name": "Asha", "gender": "female", "age": "46", "height_cm": "158", "weight_kg": "68"})
    assert r.status_code == 200 and r.get_json()["bmi"]["value"] == 27.2
    assert client.put("/api/profile", json={"age": 0}).status_code == 400
    assert client.get("/api/profile").get_json()["profile"]["age"] == 46
    client.delete("/api/me")
    assert client.get("/api/profile").get_json()["profile"] is None


def test_report_upload_returns_analysis_and_personal_flags(client, net):  # noqa: F811
    client.put("/api/profile", json={"gender": "female", "age": 40})
    r = client.post("/api/documents", data={"file": (__import__("io").BytesIO(make_pdf(LAB)), "lab.pdf")})
    body = r.get_json()
    assert r.status_code == 201 and body["kind"] == "report" and body["analysis"]["summary"]["above"] == 2
    out = ask(client, "what foods help with anaemia", save_history=False)
    assert out["personal"]["report_flags"] and out["personal"]["report_flags"][0]["name"] == "Hemoglobin"
    assert not any("api.groq" in u for u, _ in net["post"])  # the profile / report never reach a hosted model here


def test_profile_can_be_switched_off(client):
    client.put("/api/profile", json={"gender": "female", "age": 70})
    on = ask(client, "osteoporosis prevention", save_history=False)
    off = ask(client, "osteoporosis prevention", save_history=False, use_profile=False)
    assert on["personal"]["summary"] and off["personal"] is None


def test_classify_and_cluster_endpoints(client):
    assert client.get("/api/classify").status_code == 400
    c = client.get("/api/classify?q=what are the symptoms of diabetes").get_json()
    if c["ready"]:
        assert c["category"] == "Diabetes" and c["qtype"] == "symptoms"
    assert client.get("/api/cluster?q=asthma&method=bogus").status_code == 400
    cl = client.get("/api/cluster?q=asthma treatment&k=3").get_json()
    assert cl["total_docs"] == 10 and len(cl["clusters"]) == 3 and sum(c["size"] for c in cl["clusters"]) == 10
    assert all(c["top_terms"] for c in cl["clusters"])


# --- regressions found by testing many queries and profiles ----------------------------------------
@pytest.mark.parametrize("text,prof,expected", [
    ("Heart attacks are a leading killer of both men and women.", {"gender": "female", "age": 30}, []),      # both sexes: not specific
    ("Coxiella burnetii can persist for long periods of time.", {"gender": "female", "age": 30}, []),       # 'periods' is not menstrual
    ("Women in their third trimester of pregnancy are at risk.", {"gender": "female", "age": 20}, []),      # profile does not say pregnant
    ("It is most common in white men age 85 and older.", {"gender": "male", "age": 8}, []),                 # a boy is not 'men'
    ("Fever in boys under 5 is common.", {"gender": "male", "age": 3}, ["boy", "child"]),
    ("It is most common in men after age 50.", {"gender": "female", "age": 45}, []),                         # age 50 excludes a 45-year-old
    ("Bone loss is common in people over 65 years.", {"gender": "male", "age": 72}, ["older"]),
])
def test_group_matching(text, prof, expected):
    mine, _ = profile.groups(prof)
    assert sorted(profile.hits(text, mine, prof.get("age"))) == sorted(expected)


def test_for_you_never_quotes_another_disease():
    result = {"sources": [{"n": 1, "origin": "database", "chunk_id": "a", "question": "What is (are) Fever ?", "text": "Fever is a rise in body temperature."}]}
    pool = [_r("b", "Valley fever is most common in women who live in the desert regions of the country.") | {"chunk": {"chunk_id": "b", "question": "What is (are) Valley Fever ?",
             "text": "Valley fever is most common in women who live in the desert regions of the country."}},
            {"chunk_id": "c", "chunk": {"chunk_id": "c", "question": "What causes Fever ?", "text": "Older women often have a lower fever than younger people do."}}]
    notes = profile.personal_notes("fever", result, {"gender": "female", "age": 70}, [], pool)
    assert [h.get("title") for h in notes["highlights"]] == ["What causes Fever ?"]


def test_glued_headings_are_not_quoted():
    assert profile._group_sentence("Test Depression and Suicide Though it is believed suicide affects young people more.", ["young"], 22) is None


def test_normal_band_is_used_when_report_prints_several():
    t = report.analyse("HbA1c 6.8 % Normal: <5.7 Prediabetes: 5.7-6.4 Diabetes: >=6.5")["tests"][0]
    assert t["status"] == "above" and t["range"] == "<5.7" and "normal" in t["range_note"]
    u = report.analyse("Hemoglobin 10.2 9.8 g/dL 13.0 - 17.0")["tests"][0]
    assert u["status"] is None and "13.0 - 17.0" in u["range"]


@pytest.mark.parametrize("q,topic", [("kidney stones", "Kidney Stones"), ("cancer", "Cancer"), ("symptoms of diabetes", "Diabetes"),
                                     ("pimples on face", "Acne"), ("face swelling", None), ("covid vaccine", None)])
def test_topic_is_named_only_when_confident(client, q, topic):
    c = client.get(f"/api/classify?q={q}").get_json()
    if c["ready"]:
        assert c["category"] == topic


@pytest.mark.parametrize("text,prof", [
    ("Osteoporosis is most common among older people, especially older women.", {"gender": "female", "age": 20}),
    ("In most women, bone loss speeds up for several years after menopause.", {"gender": "female", "age": 25}),
    ("Girls and boys in childhood may get this infection from other children.", {"gender": "male", "age": 40}),
])
def test_sentences_about_another_age_are_not_about_you(text, prof):
    mine, _ = profile.groups(prof)
    assert profile.hits(text, mine, prof["age"]) == []


def test_matching_age_still_counts():
    mine, _ = profile.groups({"gender": "female", "age": 58})
    assert "female" in profile.hits("In most women, bone loss speeds up for several years after menopause.", mine, 58)


@pytest.mark.parametrize("text,prof,expected", [
    ("The second phase of growth begins around age 25 and lasts most of life.", {"gender": "female", "age": 45}, []),
    ("In fact, white men age 85 and older have the highest suicide rate.", {"gender": "male", "age": 72}, []),
    ("Adults 65 and older should get this vaccine every year.", {"gender": "male", "age": 72}, ["older"]),
])
def test_explicit_ages(text, prof, expected):
    mine, _ = profile.groups(prof)
    assert sorted(profile.hits(text, mine, prof["age"])) == expected


def test_sentence_split_after_closing_parenthesis():
    s = profile._group_sentence("Press Escape on your keyboard.) Men can get breast cancer too, although it is rare in them.", ["male"], 60)
    assert s and s[0].startswith("Men can get")
