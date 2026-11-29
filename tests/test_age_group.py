"""Age metadata must cite an actual phrase on a trusted public health page."""
import pytest

from backend.web import age_group as age
from backend.web.verify import VerificationError

QUOTE = "The highest incidence in the study population was among people aged 65 years and older during the survey."


@pytest.fixture(autouse=True)
def isolated_cache():
    age._cache.clear()
    yield
    age._cache.clear()


def setup_evidence(monkeypatch, group="65 years and older", quote=QUOTE):
    page = {"rank": 1, "url": "https://www.cdc.gov/test", "title": "Study", "readable": True, "excerpt": QUOTE}
    monkeypatch.setattr(age, "web_results", lambda q: [page])
    monkeypatch.setattr(age, "_read_source", lambda *a: page)
    monkeypatch.setattr(age, "_json_model", lambda *a: ({"age_group": group, "source_rank": 1, "quote": quote, "population": "Study population"}, "test-model"))


def test_quoted_age_is_shown_with_source(monkeypatch):
    setup_evidence(monkeypatch)
    result = age.affected_age_group("test condition")
    assert result["status"] == "found" and result["age_group"] == "65 years and older"
    assert result["source_url"] == "https://www.cdc.gov/test" and result["quote"] == QUOTE


def test_invented_age_or_quote_is_not_shown(monkeypatch):
    setup_evidence(monkeypatch, group="18 to 25 years")
    assert age.affected_age_group("test condition")["age_group"] is None
    setup_evidence(monkeypatch, quote="An entirely fabricated quote that is not present in the retrieved health page.")
    assert age.affected_age_group("test condition")["age_group"] is None


def test_untrusted_domains_cannot_supply_age_metadata(monkeypatch):
    monkeypatch.setattr(age, "web_results", lambda q: [{"url": "https://cdc.gov.attacker.org/", "rank": 1}])
    monkeypatch.setattr(age, "_read_source", lambda *a: pytest.fail("Untrusted domain was read"))
    assert age.affected_age_group("test condition")["age_group"] is None


def test_search_outage_has_no_age_guess(monkeypatch):
    def failed(*a):
        raise VerificationError("Search offline")
    monkeypatch.setattr(age, "web_results", failed)
    assert age.affected_age_group("test condition")["status"] == "unavailable"
