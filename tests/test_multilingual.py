"""Hindi (Devanagari) and Hinglish questions: lexicon matching, cross-lingual fallback, retrieval, and translated answers."""
import json

import pytest

import backend.rag.translate as translate_mod
from backend.ir.hinglish import HinglishExpander
from backend.ir.text import detect_language
from backend.pipeline import get_pipeline
from backend.rag.translate import translate_sentences
from test_patient_memory import ask, client  # noqa: F401 (fixtures)

hx = HinglishExpander()


@pytest.fixture(scope="module")
def pipeline():
    p = get_pipeline()
    p.initialize()
    return p


# --- lexicon -------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,understood", [
    ("मधुमेह के लक्षण", "diabetes symptoms"), ("उच्च रक्तचाप", "high blood pressure"), ("दिल का दौरा के लक्षण", "heart attack symptoms"),
    ("खांसी और जुकाम", "cough common cold"), ("गुर्दे की पथरी का इलाज", "kidney stones treatment"), ("kamar dard", "back pain"),
    ("बुखार का इलाज", "fever treatment"), ("नींद नहीं आती", "insomnia"), ("खाँसी", "cough"),  # chandrabindu variant
])
def test_hindi_and_hinglish_are_understood(q, understood):
    assert hx.english_view(q) == understood


@pytest.mark.parametrize("q", ["petrol pump", "sardi me kya kare", "dilip kumar", "what is diabetes"])
def test_lexicon_matches_whole_words_only(q):
    _, added = hx.expand_query(q)
    assert not {"stomach", "headache", "heart", "pyrexia"} & {w for t in added for w in t.split()}, added


def test_longest_phrase_wins():
    assert hx.english_view("sukhi khansi") == "dry cough"


def test_untranslated_hindi_words_are_not_required_terms():
    groups = hx.get_concept_groups("मधुमेह के लक्षण अमुकतमुक")  # last word is nonsense
    assert all(not any("ऀ" <= ch <= "ॿ" for t in g for ch in t) for g in groups)
    assert {"diabet"} in groups


@pytest.mark.parametrize("q,lang", [("please tell me about diabetes", "english"), ("jet lag remedies", "english"),
                                    ("mujhe khansi hai", "hinglish"), ("बुखार", "hindi")])
def test_language_detection(q, lang):
    assert detect_language(q) == lang


# --- cross-lingual fallback (multilingual MiniLM + CSLS) -----------------------------------------
@pytest.mark.parametrize("word,english", [("मधुमेह रोग", "diabetes"), ("एड्स", "hiv aids"), ("नमस्ते", None), ("क्रिकेट", None),
                                          ("पानी", None), ("गाड़ी", None)])
def test_fallback_translates_only_when_clearly_medical(pipeline, word, english):
    assert pipeline.hinglish_expander.translate(word) == english


# --- end to end ------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,topic_word", [("मधुमेह के लक्षण", "diabetes"), ("उच्च रक्तचाप", "blood pressure"), ("दिल का दौरा के लक्षण", "heart attack"),
                                          ("mujhe khansi hai kya karu", "cough"), ("कमर दर्द", "back pain"), ("गुर्दे की पथरी का इलाज", "kidney stones")])
def test_hindi_questions_retrieve_the_right_pages(client, q, topic_word):  # noqa: F811
    out = ask(client, q, save_history=False)
    assert out["status"] in ("answered", "emergency"), out.get("abstain")
    assert topic_word in out["sources"][0]["question"].lower()
    assert out["understood_as"]


def test_non_health_hindi_is_out_of_scope(client):  # noqa: F811
    assert ask(client, "क्रिकेट का स्कोर", save_history=False)["status"] == "out_of_scope"


# --- translation of the verified answer ------------------------------------------------------------
def _fake(reply):
    return lambda messages, **kw: (json.dumps(reply(json.loads(messages[1]["content"])), ensure_ascii=False), "groq")


def test_translation_is_aligned_and_keeps_numbers(monkeypatch):
    monkeypatch.setattr(translate_mod, "generate_llm_response", _fake(lambda xs: [f"हिंदी {x}" for x in xs]))
    out, _ = translate_sentences(["Fever above 103 F needs care.", "Drink water."], "hindi")
    assert out == ["हिंदी Fever above 103 F needs care.", "हिंदी Drink water."]


@pytest.mark.parametrize("reply", [lambda xs: ["only one"], lambda xs: "not json", lambda xs: [x.replace("103", "104") for x in xs]])
def test_bad_translations_fall_back_to_english(monkeypatch, reply):
    monkeypatch.setattr(translate_mod, "generate_llm_response", lambda m, **kw: (json.dumps(reply(json.loads(m[1]["content"])), ensure_ascii=False), "groq"))
    assert translate_sentences(["Fever above 103 F needs care.", "Drink water."], "hindi")[0] is None


def test_offline_generator_never_translates(client):  # noqa: F811
    out = ask(client, "बुखार का इलाज", save_history=False)
    assert out["translation"] is None and all("translation" not in s for s in out["sentences"])


def test_answer_is_translated_when_a_model_is_available(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(translate_mod, "generate_llm_response", _fake(lambda xs: [f"[hi] {x}" for x in xs]))
    out = ask(client, "बुखार का इलाज", save_history=False)
    assert out["translation"]["language"] == "hindi"
    assert all(s["translation"] == f"[hi] {s['text']}" for s in out["sentences"] if s["origin"] == "database")


def test_generation_prompt_asks_for_english():
    from backend.rag.prompt import format_rag_prompt
    msgs = format_rag_prompt("मधुमेह के लक्षण", [{"chunk_id": "x", "question": "q", "text": "t"}])
    assert "ENGLISH" in msgs[0]["content"] and "IN ENGLISH" in msgs[1]["content"]
