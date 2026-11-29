"""Query spelling correction: k-gram candidates + edit distance, English only."""
import pytest

from backend.ir.spelling import SpellingCorrector, bigrams, edit_distance

TEXT = ("Hemoglobin carries oxygen. Hemoglobin levels fall in anemia. Hemoglobin is measured in blood tests. "
        "Diabetes raises blood sugar. Diabetes needs care. Diabetes symptoms include thirst. "
        "Symptoms of asthma include wheezing. Asthma symptoms. Symptoms vary. Asthma attacks. "
        "Sickle cell disease. Sickle cells. Sickle shape.")


@pytest.fixture(scope="module")
def sp():
    return SpellingCorrector([TEXT], protected={"bukhar", "dard"})


def test_bigrams_and_edit_distance():
    assert bigrams("ab") == {"$a", "ab", "b$"}
    assert edit_distance("heomoglobin", "hemoglobin") == 1
    assert edit_distance("symtoms", "symptoms") == 1
    assert edit_distance("ab", "ba") == 1  # neighbour swap counts once (Damerau)
    assert edit_distance("kitten", "sitting", limit=1) == 2  # stops early, returns limit + 1


@pytest.mark.parametrize("query,fixed", [("heomoglobin", "hemoglobin"), ("what is heomoglobin", "what is hemoglobin"),
                                         ("diabetis symptoms", "diabetes symptoms"), ("symtoms of astma", "symptoms of asthma")])
def test_typos_are_corrected(sp, query, fixed):
    assert sp.correct(query)[0] == fixed


@pytest.mark.parametrize("query", ["hemoglobin", "bukhar ka ilaj", "sugar ki bimari ke lakshan", "pet dard",
                                   "how to get rid of a dry throat tickle", "खून की कमी", "Hb 12"])
def test_correct_hinglish_hindi_and_short_words_are_untouched(sp, query):
    assert sp.correct(query) == (query, [])  # "tickle" must not become "sickle": first letter differs


# --- type-ahead suggestions --------------------------------------------------------------
from backend.ir.suggest import SuggestIndex, tidy


@pytest.fixture(scope="module")
def sx():
    return SuggestIndex([("back pain relief", 10), ("Back Pain", 5), ("What is Diabetes?", 3), ("What is Diarrhea?", 2),
                         ("Diabetes Type 2", 4), ("pet dard ka ilaj", 3), ("Hemophilia", 2), ("Knee Injuries", 2)])


@pytest.mark.parametrize("typed,first", [("back pa", "back pain relief"), ("what is dia", "What is Diabetes?"),
                                         ("dia", "Diabetes Type 2"), ("pet d", "pet dard ka ilaj"), ("type 2 diab", "Diabetes Type 2")])
def test_sentences_and_unfinished_words(sx, typed, first):
    assert sx.suggest(typed)[0] == first


def test_every_content_word_must_match(sx):
    assert sx.suggest("knee diabetes") == [] and sx.suggest("") == []


def test_typo_falls_back_to_closest_word_start(sx, sp):
    assert sx.suggest("heomo", speller=sp) == ["Hemophilia"]


@pytest.mark.parametrize("raw,clean", [("What is (are) Glaucoma ?", "What is Glaucoma?"), ("Who is at risk for Stroke? ?", "Who is at risk for Stroke?"),
                                       ("Is Huntington disease inherited ?", "Is Huntington disease inherited?")])
def test_tidy_titles(raw, clean):
    assert tidy(raw) == clean
