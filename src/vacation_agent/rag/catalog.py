"""Which guides the corpus holds, read from the corpus files instead of a list in the code.

Adding ``resources/corpus/vienna.json`` (e.g. with ``pdm run fetch-corpus`` after adding the page to
``CORPUS_PAGES``) is enough for Vienna to be searched, filtered and cited; nothing else changes.

- ``CORPUS_PAGES`` (settings) lists the Wikivoyage pages ``fetch-corpus`` downloads. It only matters when
  downloading; the refresh and the retriever follow the files that are actually in the corpus.
- ``corpus_catalog()`` maps each city found in the corpus to its guide (url, file).
- ``CITY_ALIASES`` holds only spellings that the name itself does not give (Romanian exonyms, "NYC").
  It never decides which cities are covered.
"""

from __future__ import annotations

import json
import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from vacation_agent.config import get_settings

log = logging.getLogger(__name__)

CITY_ALIASES = {
    "roma": "Rome",
    "londra": "London",
    "parisul": "Paris",
    "new york": "New York City",
    "nyc": "New York City",
    "tokio": "Tokyo",
}
SKIPPED_FILES = ("metadata", "manifest", "index")


@dataclass(frozen=True)
class Guide:
    city: str
    url: str
    path: Path


def _key(value: str) -> str:
    """Case-, accent- and separator-insensitive form of a city name ("New_York-City" -> "new york city")."""
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(text.lower().replace("_", " ").replace("-", " ").split())


def city_from_url(url: str) -> str:
    """'https://en.wikivoyage.org/wiki/New_York_City' -> 'New York City'."""
    return unquote(url.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")


def wikivoyage_url(city: str) -> str:
    """Default page of a guide that carries no url of its own ('New York City' -> .../wiki/New_York_City)."""
    return f"https://en.wikivoyage.org/wiki/{city.replace(' ', '_')}"


def city_name(value: str) -> str:
    """Display name for a city given by a record ("New York City") or a file stem ("new_york_city")."""
    raw = value.strip()
    key = _key(raw)
    if key in CITY_ALIASES:
        return CITY_ALIASES[key]
    return " ".join(w.capitalize() for w in key.split()) if raw == raw.lower() else raw


def _read_guide(path: Path) -> Guide | None:
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            record = data[0] if isinstance(data, list) and data else data
            if isinstance(record, dict):
                url = str(record.get("url") or "")
                city = record.get("city") or (city_from_url(url) if url else "") or path.stem
                return Guide(city_name(str(city)), url, path)
        elif path.suffix.lower() in (".md", ".txt", ".html", ".htm", ".jsonl"):
            return Guide(city_name(path.stem), "", path)
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Cannot read guide %s: %s", path, exc)
    return None


_cache: dict[Path, dict[str, Guide]] = {}


def corpus_catalog(corpus: Path | None = None) -> dict[str, Guide]:
    """City -> guide for every guide file in the corpus directory (read once per directory)."""
    corpus = (corpus or get_settings().corpus_dir).resolve()
    if corpus not in _cache:
        guides: dict[str, Guide] = {}
        if corpus.is_dir():
            for path in sorted(corpus.rglob("*")):
                if path.is_file() and not path.name.lower().startswith(SKIPPED_FILES):
                    guide = _read_guide(path)
                    if guide and guide.city not in guides:
                        guides[guide.city] = guide
        _cache[corpus] = guides
    return _cache[corpus]


def clear_catalog_cache() -> None:
    _cache.clear()


def corpus_cities(corpus: Path | None = None) -> list[str]:
    return list(corpus_catalog(corpus))


def canonical_city(value: str | None, corpus: Path | None = None) -> str | None:
    """The corpus city a name refers to ("Roma", "rome", "New York" -> the guide's city), or None if the
    corpus has no guide for it."""
    if not value or not value.strip():
        return None
    cities = corpus_cities(corpus)
    by_key = {_key(c): c for c in cities}
    key = _key(value)
    alias = CITY_ALIASES.get(key)
    for candidate in (key, _key(alias) if alias else None):
        if candidate and candidate in by_key:
            return by_key[candidate]
    # "Cairo, Egypt" or "New York City (Manhattan)": a corpus city named inside a longer string
    matches = [c for k, c in by_key.items() if f" {k} " in f" {key} "]
    return max(matches, key=len) if matches else None
