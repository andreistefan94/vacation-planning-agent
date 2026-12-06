"""Index the Wikivoyage corpus into Chroma.

Usage: ``pdm run ingest [--corpus resources/corpus] [--reset]``

The loader is tolerant to the corpus format: it accepts .md/.txt/.html files (city inferred from a
metadata file or from the file name) and .json/.jsonl files with text + metadata fields.
Chunks are split along the guide's section headings first, then by size, and every chunk keeps
``city``, ``section``, ``source_url``, ``title`` and ``license`` metadata for filtering and citation.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vacation_agent.config import get_settings
from vacation_agent.rag.catalog import city_from_url, city_name, wikivoyage_url

log = logging.getLogger(__name__)

LICENSE = "CC BY-SA (Wikivoyage)"
TEXT_KEYS = ("text", "content", "body", "page_content")
CITY_KEYS = ("city", "destination", "location", "name")
URL_KEYS = ("url", "source", "source_url", "link")

_HEADING = re.compile(r"^(#{1,6}\s+.+|={2,6}\s*[^=]+?\s*={2,6})\s*$", re.MULTILINE)


@dataclass
class RawDoc:
    text: str
    city: str
    url: str
    title: str
    sections: list[tuple[str, str]] | None = None  # pre-split (section path, body), e.g. from the JSON corpus
    revision_id: int = 0  # Wikivoyage revision the text comes from (0 = unknown)


def permalink(url: str, revision_id: int | None) -> str:
    """Link to the exact revision that was indexed (stable even if the page changes or is renamed)."""
    if not revision_id or "/wiki/" not in url:
        return url
    base, title = url.split("/wiki/", 1)
    return f"{base}/w/index.php?title={title}&oldid={revision_id}"


def _strip_html(text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(
        r"<h([1-6])[^>]*>(.*?)</h\1>",
        lambda m: "\n" + "#" * int(m.group(1)) + " " + m.group(2) + "\n",
        text,
        flags=re.S | re.I,
    )
    text = re.sub(r"<br\s*/?>|</p>|</li>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(re.sub(r"[ \t]+", " ", text))


def _load_metadata(corpus: Path) -> dict[str, dict]:
    """Optional metadata file mapping file name -> {city, url}."""
    meta: dict[str, dict] = {}
    for path in corpus.rglob("*"):
        if path.name.lower().startswith(("metadata", "manifest", "index")) and path.suffix in (".json", ".csv"):
            if path.suffix == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                items = data if isinstance(data, list) else data.get("documents", data)
                if isinstance(items, dict):
                    items = [{"file": k, **(v if isinstance(v, dict) else {"city": v})} for k, v in items.items()]
            else:
                with path.open(encoding="utf-8") as fh:
                    items = list(csv.DictReader(fh))
            for item in items:
                fname = item.get("file") or item.get("filename") or item.get("path") or item.get("id")
                if fname:
                    meta[Path(str(fname)).name] = item
    return meta


def _first(d: dict, keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if d.get(k):
            return str(d[k])
    return default


def load_corpus(corpus: Path) -> list[RawDoc]:
    meta = _load_metadata(corpus)
    docs: list[RawDoc] = []
    for path in sorted(corpus.rglob("*")):
        if not path.is_file():
            continue
        if path.name.lower().startswith(("metadata", "manifest", "index")):
            continue
        suffix = path.suffix.lower()
        if suffix in (".json", ".jsonl"):
            raw = path.read_text(encoding="utf-8")
            records = (
                [json.loads(line) for line in raw.splitlines() if line.strip()]
                if suffix == ".jsonl"
                else json.loads(raw)
            )
            if isinstance(records, dict):
                records = records.get("documents") or records.get("data") or [records]
            for rec in records:
                rec_meta = rec.get("metadata", {}) if isinstance(rec.get("metadata"), dict) else {}
                merged = {**rec, **rec_meta}
                url = _first(merged, URL_KEYS)
                city = city_name(_first(merged, CITY_KEYS) or (city_from_url(url) if url else "") or path.stem)
                url = url or wikivoyage_url(city)
                title = _first(merged, ("title",), city)
                if isinstance(rec.get("sections"), list):  # guide JSON written by rag/fetch.py
                    sections = [
                        (s.get("path") or s.get("heading") or "Overview", s.get("text", ""))
                        for s in rec["sections"]
                        if s.get("text", "").strip()
                    ]
                    revision = int(merged.get("revision_id") or 0)
                    docs.append(RawDoc("", city, url, title, sections=sections, revision_id=revision))
                elif text := _first(rec, TEXT_KEYS):
                    docs.append(RawDoc(text, city, url, title, revision_id=int(merged.get("revision_id") or 0)))
        elif suffix in (".md", ".txt", ".html", ".htm"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if suffix in (".html", ".htm"):
                text = _strip_html(text)
            m = meta.get(path.name, {})
            city = city_name(_first(m, CITY_KEYS) or path.stem)
            url = _first(m, URL_KEYS) or wikivoyage_url(city)
            docs.append(RawDoc(text, city, url, _first(m, ("title",), city)))
    return docs


def parse_sections(text: str) -> list[dict]:
    """Split a guide on markdown/wiki headings, keeping the heading level and full path.

    Returns ``[{"heading", "path", "level", "text"}]``; ``path`` joins the parent headings,
    e.g. ``"Get in > By plane"``. Text before the first heading is the ``Overview`` section.
    """
    matches = list(_HEADING.finditer(text))
    sections: list[dict] = []
    intro = text[: matches[0].start()] if matches else text
    if intro.strip():
        sections.append({"heading": "Overview", "path": "Overview", "level": 1, "text": intro.strip()})
    stack: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        marker = m.group(1).strip()
        level = len(marker) - len(marker.lstrip("#=")) if marker[0] in "#=" else 1
        if marker.startswith("#"):
            level += 1  # "# Title" is the page title in markdown; "##" ~ "=="
        heading = marker.strip("#= ").strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            path = " > ".join(h for _, h in stack)
            sections.append({"heading": heading, "path": path, "level": level, "text": body})
    return sections


def split_sections(text: str) -> list[tuple[str, str]]:
    """(section path, body) pairs of a plain-text/markdown guide."""
    return [(s["path"], s["text"]) for s in parse_sections(text)]


# No section is dropped for being short. A whole section, however short, is its own chunk: the heading
# path in the chunk text gives it its meaning (Cairo "Get in": "For more information on visa requirements,
# see the Egypt article." is the guide's only word on visas), and merging it into a longer neighbour
# would dilute its embedding. Two exceptions, both decided by the text rather than by a length cut-off:
# - the short tail the splitter leaves after a long section's last full piece joins the piece before it;
# - a section that only introduces what follows ("The main travel options in summary are:") has no content
#   of its own, so it is put in front of the next piece instead of taking a search slot alone;
# - a section that is only a link label left by the page extract ("Bangkok tourist information", "Rome
#   Tourism": no sentence, no number) is appended to the piece before it, for the same reason.
MIN_FRAGMENT_CHARS = 80
_SENTENCE_OR_NUMBER = re.compile(r"[.!?;:☏\d]")


def _fold_short_pieces(pieces: list[str]) -> list[str]:
    """Join each short piece the splitter cut from a long section to its neighbour in that section: a leading
    one ("The main travel options in summary are:") to the next piece, a trailing one to the previous."""
    if len(pieces) < 2:
        return pieces
    out: list[str] = []
    carry = ""
    for piece in pieces:
        piece = f"{carry}\n{piece}" if carry else piece
        carry = ""
        if len(piece) < MIN_FRAGMENT_CHARS:
            carry = piece
        else:
            out.append(piece)
    if carry:
        out = [*out[:-1], f"{out[-1]}\n{carry}"] if out else [carry]
    return out


def _is_intro(text: str) -> bool:
    return text.rstrip().endswith(":") and "\n" not in text.strip()


def _is_link_label(text: str) -> bool:
    return len(text) < MIN_FRAGMENT_CHARS and "\n" not in text.strip() and not _SENTENCE_OR_NUMBER.search(text)


def section_pieces(sections: list[tuple[str, str]], splitter) -> list[tuple[str, str]]:
    """(section path, text) pieces in document order, every word of every non-empty section kept."""
    units: list[tuple[str, str]] = []
    intro: tuple[str, str] | None = None  # (section, text) of an introduction waiting for what it introduces
    for section, body in sections:
        pieces = _fold_short_pieces(splitter.split_text(body.strip()))
        if len(pieces) == 1 and _is_intro(pieces[0]):
            intro = (section, pieces[0]) if intro is None else (intro[0], f"{intro[1]}\n{pieces[0]}")
            continue
        if len(pieces) == 1 and _is_link_label(pieces[0]) and units and not intro:
            units[-1] = (units[-1][0], f"{units[-1][1]}\n{section}: {pieces[0]}")
            continue
        for piece in pieces:
            if intro:
                if section.startswith(intro[0] + " > "):  # "Get around" + "Get around > By Tube" -> "Get around"
                    units.append((intro[0], f"{intro[1]}\n{section}:\n{piece}"))
                else:
                    units.append((section, f"{intro[0]}: {intro[1]}\n{piece}"))
                intro = None
            else:
                units.append((section, piece))
    if intro:
        units.append(intro)
    return units


def chunk_documents(docs: list[RawDoc], chunk_size: int = 1500, overlap: int = 200) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Document] = []
    for doc in docs:
        for i, (section, text) in enumerate(section_pieces(doc.sections or split_sections(doc.text), splitter)):
            chunks.append(
                Document(
                    page_content=f"{doc.city} — {section}\n{text}",
                    metadata={
                        "city": doc.city,
                        "section": section[:120],
                        "source_url": permalink(doc.url, doc.revision_id),
                        "page_url": doc.url,
                        "revision_id": doc.revision_id,
                        "title": doc.title,
                        "license": LICENSE,
                        "chunk": i,
                    },
                )
            )
    return chunks


def chunk_id(city: str, revision_id: int, n: int) -> str:
    return f"{city}|rev{revision_id}|{n}"


def index_documents(docs: list[RawDoc], batch: int = 64) -> int:
    """Add the documents' chunks, then drop older chunks of the same cities.

    New chunks are added before the old ones are deleted, so searches never see a city without
    content while it is being re-indexed.
    """
    from vacation_agent.rag.retriever import get_vectorstore

    store = get_vectorstore()
    total = 0
    for doc in docs:
        chunks = chunk_documents([doc])
        ids = [chunk_id(doc.city, doc.revision_id, n) for n in range(len(chunks))]
        for i in range(0, len(chunks), batch):
            store.add_documents(chunks[i : i + batch], ids=ids[i : i + batch])
        keep = set(ids)
        existing = store.get(where={"city": doc.city}, include=[])["ids"]
        stale = [i for i in existing if i not in keep]
        if stale:
            store.delete(ids=stale)
        total += len(chunks)
        log.info(
            "Indexed %s: %d chunks (revision %s), removed %d old", doc.city, len(chunks), doc.revision_id, len(stale)
        )
    return total


def build_index(corpus: Path, reset: bool = False, cities: set[str] | None = None) -> int:
    from vacation_agent.rag.retriever import reset_vectorstore

    docs = [d for d in load_corpus(corpus) if cities is None or d.city in cities]
    if not docs:
        raise SystemExit(f"No documents found in {corpus}")
    if reset:
        reset_vectorstore()
    return index_documents(docs)


def main() -> None:
    from vacation_agent.rag.snapshot import export_snapshot, load_snapshot

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=get_settings().corpus_dir)
    parser.add_argument("--reset", action="store_true", help="Drop the existing collection first.")
    parser.add_argument(
        "--from-snapshot",
        action="store_true",
        help="Load the committed snapshot instead of embedding the corpus (image build: no API key needed).",
    )
    args = parser.parse_args()
    if args.from_snapshot:
        n = load_snapshot(corpus=args.corpus)
        print(f"Loaded {n} chunks from {get_settings().rag_snapshot_file}")
        return
    n = build_index(args.corpus, reset=args.reset)
    written = export_snapshot(corpus=args.corpus)
    print(f"Indexed {n} chunks from {args.corpus}; snapshot of {written} chunks: {get_settings().rag_snapshot_file}")


if __name__ == "__main__":
    main()
