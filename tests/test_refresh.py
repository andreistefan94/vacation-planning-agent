import asyncio
import json

import httpx
import pytest
import respx

from vacation_agent.config import get_settings
from vacation_agent.rag import refresh
from vacation_agent.rag.catalog import city_from_url
from vacation_agent.rag.fetch import API_URL, guide_document, write_guide
from vacation_agent.rag.ingest import permalink

WIKIVOYAGE_URLS = {city_from_url(u): u for u in get_settings().corpus_page_list}


def test_permalink_points_to_the_indexed_revision():
    assert (
        permalink("https://en.wikivoyage.org/wiki/New_York_City", 42)
        == "https://en.wikivoyage.org/w/index.php?title=New_York_City&oldid=42"
    )
    assert permalink("https://en.wikivoyage.org/wiki/Rome", 0) == "https://en.wikivoyage.org/wiki/Rome"


async def test_seeded_state_means_no_refresh_at_startup(tmp_path, monkeypatch):
    """The image seeds the refresh state at build: a fresh container must not re-index the guides."""
    monkeypatch.setattr(get_settings(), "wikimedia_contact", "https://example.org/project")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_guide(corpus / "rome.json", guide_document("Rome", WIKIVOYAGE_URLS["Rome"], "Text.", "Rome", 77))
    state = refresh.seed_state(corpus)
    assert state["status"] == "ok" and state["revisions"] == {"Rome": 77}
    assert json.loads(refresh.state_path().read_text(encoding="utf-8"))["seeded"] is True

    calls, delays = [], []
    monkeypatch.setattr(refresh, "refresh_corpus", lambda *a, **k: calls.append(1))

    async def fake_sleep(delay):
        delays.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr(refresh.asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await refresh.refresh_loop()
    assert calls == [] and delays[0] > 100 * 86400  # next refresh ~120 days after the build


def _info_response(revisions: dict[str, int]) -> dict:
    return {
        "query": {
            "normalized": [{"from": "New_York_City", "to": "New York City"}],
            "redirects": [{"from": "Cairo", "to": "Cairo (Egypt)"}],
            "pages": [{"title": "Cairo (Egypt)" if c == "Cairo" else c, "lastrevid": r} for c, r in revisions.items()],
        }
    }


def test_refresh_downloads_and_reindexes_only_changed_guides(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "wikimedia_contact", "https://example.org/project")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    remote = {city: 100 for city in WIKIVOYAGE_URLS}
    for city, url in WIKIVOYAGE_URLS.items():  # local copies at the same revision...
        write_guide(
            corpus / f"{city.lower().replace(' ', '_')}.json", guide_document(city, url, "Old text.", city, 100)
        )
    remote["Rome"] = 101  # ...except Rome, which changed online
    remote["Cairo"] = 100  # renamed page (redirect) but unchanged revision

    reindexed: list[set] = []
    monkeypatch.setattr(refresh, "build_index", lambda corpus, cities: reindexed.append(cities))

    def api(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("prop") == "info":
            return httpx.Response(200, json=_info_response(remote))
        title = request.url.params["titles"]
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [{"title": title, "lastrevid": 101, "extract": "New text.\n== Get in ==\nBy plane."}]
                }
            },
        )

    with respx.mock() as router:
        fetches = router.get(API_URL).mock(side_effect=api)
        state = refresh.refresh_corpus(corpus)

    assert state["changed"] == ["Rome"] and state["status"] == "ok"
    assert reindexed == [{"Rome"}]
    assert fetches.call_count == 2  # one revision check for all pages + one download
    rome = json.loads((corpus / "rome.json").read_text(encoding="utf-8"))
    assert rome["revision_id"] == 101 and rome["sections"][-1]["path"] == "Get in"
    assert refresh.load_state()["revisions"]["Rome"] == 101


async def test_refresh_loop_is_disabled_without_contact(monkeypatch):
    monkeypatch.setattr(get_settings(), "wikimedia_contact", "")
    await refresh.refresh_loop()  # returns immediately instead of scheduling
