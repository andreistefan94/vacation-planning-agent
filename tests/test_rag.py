from langchain_core.embeddings import DeterministicFakeEmbedding

from vacation_agent.config import get_settings
from vacation_agent.rag import retriever
from vacation_agent.rag.ingest import chunk_documents, load_corpus, split_sections

GUIDE = (
    """Rome is the capital of Italy.

== Get in ==
Fiumicino airport is linked to Termini station by the Leonardo Express train every 15 minutes.
"""
    + "More details about trains and buses in the city. " * 10
    + """

== Districts ==
Trastevere is a lively district with narrow streets and many restaurants.
"""
    + "It is popular with visitors in the evening. " * 10
)


def test_split_sections_on_wiki_headings():
    sections = dict(split_sections(GUIDE))
    assert {"Overview", "Get in", "Districts"} <= set(sections)


async def test_ingest_and_filtered_search_with_citations(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "rome.txt").write_text(GUIDE, encoding="utf-8")
    (corpus / "paris.md").write_text(
        "# Paris\n\n## Get around\n" + "The metro covers the whole city. " * 10, encoding="utf-8"
    )
    docs = load_corpus(corpus)
    assert {d.city for d in docs} == {"Rome", "Paris"}
    chunks = chunk_documents(docs)
    assert all(c.metadata["license"].startswith("CC BY-SA") and c.metadata["source_url"] for c in chunks)

    from langchain_chroma import Chroma

    store = Chroma(
        collection_name="test_guides",
        embedding_function=DeterministicFakeEmbedding(size=32),
        persist_directory=str(tmp_path / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_documents(chunks)
    retriever.set_vectorstore(store)
    monkeypatch.setattr(retriever, "index_size", lambda: len(chunks))
    monkeypatch.setattr(get_settings(), "rag_max_distance", 2.0)

    res = await retriever.search_travel_guide("how to get from the airport", city="Roma")
    assert res["ok"] and res["results"]
    assert all(r["city"] == "Rome" for r in res["results"])  # metadata filter applied
    assert "wikivoyage.org/wiki/Rome" in retriever.format_citation(res["results"][0])


def test_json_guides_from_fetch_are_ingested_with_section_paths(tmp_path):
    from vacation_agent.rag.fetch import guide_document, write_guide

    doc = guide_document(
        "Rome", "https://en.wikivoyage.org/wiki/Rome", GUIDE + "\n=== By bus ===\n" + "Buses. " * 30, "Rome", 1
    )
    assert [s["path"] for s in doc["sections"]] == ["Overview", "Get in", "Districts", "Districts > By bus"]
    write_guide(tmp_path / "rome.json", doc)
    docs = load_corpus(tmp_path)
    assert docs[0].city == "Rome" and docs[0].sections
    sections = {c.metadata["section"] for c in chunk_documents(docs)}
    assert "Districts > By bus" in sections


async def test_city_outside_corpus_is_recognised():
    res = await retriever.search_travel_guide("what to see", city="Athens")
    assert res["ok"] and res["in_corpus"] is False and res["results"] == []


def test_no_section_is_dropped_for_being_short():
    from vacation_agent.rag.ingest import RawDoc

    pointer = "For more information on visa requirements, see the Egypt article."  # Cairo "Get in", 65 chars
    long_body = "Cairo International Airport is 15 km from the centre. " * 40
    doc = RawDoc(
        "",
        "Cairo",
        "https://en.wikivoyage.org/wiki/Cairo",
        "Cairo",
        sections=[
            ("Get in", pointer),
            ("Get in > By plane", long_body),
            ("Understand > Tourist information", "Ask at the kiosk."),
        ],
    )
    chunks = chunk_documents([doc])
    by_section = [c.metadata["section"] for c in chunks]
    # each whole section is its own chunk (not diluted into a neighbour), even a one-sentence one
    assert by_section[0] == "Get in" and chunks[0].page_content == f"Cairo — Get in\n{pointer}"
    assert by_section[-1] == "Understand > Tourist information"
    # every piece of a long section is long enough to stand alone: a short splitter tail joins the piece before
    assert all(len(c.page_content) > 80 for c in chunks if c.metadata["section"] == "Get in > By plane")


def test_only_cited_excerpts_are_listed_as_sources():
    from vacation_agent.graph.orchestrator import _cited_numbers

    results = [{}, {}, {}, {}]
    assert _cited_numbers("Ghidul trimite la articolul Egypt [1] și listează ambasade [3].", results) == [1, 3]
    assert _cited_numbers("Fără citare.", results) == [1, 2, 3, 4]  # sources stay mandatory
    assert _cited_numbers("Număr invalid [9].", results) == [1, 2, 3, 4]
    assert _cited_numbers("Orașul e sigur [2, 3]; atenție la trafic [4].", results) == [2, 3, 4]


def test_introductions_join_what_they_introduce():
    from vacation_agent.rag.ingest import RawDoc

    options = "By bus: the cheapest way to get around. " * 30 + "\n\n" + "By Tube: the fastest way across town. " * 30
    doc = RawDoc(
        "",
        "London",
        "https://en.wikivoyage.org/wiki/London",
        "London",
        sections=[
            ("Get around", "The main travel options in summary are:\n\n" + options),  # split at the blank line
            ("See", "Sights are listed below:"),  # a whole section that only introduces its subsections
            ("See > Museums", "The British Museum holds the Rosetta Stone. " * 5),
        ],
    )
    chunks = chunk_documents([doc])
    assert not any(c.page_content.endswith("are:") or c.page_content.endswith("below:") for c in chunks)
    assert "summary are:" in chunks[0].page_content and "By bus" in chunks[0].page_content
    museums = next(c for c in chunks if "Rosetta" in c.page_content)
    assert museums.metadata["section"] == "See" and "Sights are listed below:" in museums.page_content


def test_a_link_label_joins_the_previous_piece_but_a_short_sentence_stays_alone():
    from vacation_agent.rag.ingest import RawDoc

    doc = RawDoc(
        "",
        "Bangkok",
        "https://en.wikivoyage.org/wiki/Bangkok",
        "Bangkok",
        sections=[
            ("Understand", "Bangkok is the capital of Thailand and its largest city. " * 3),
            ("Understand > Tourist information", "Bangkok tourist information"),  # link label, no sentence
            ("Stay safe > Emergency services", "Police, ☏ 191. Tourist police, ☏ 1155."),  # short, but content
        ],
    )
    chunks = chunk_documents([doc])
    assert [c.metadata["section"] for c in chunks] == ["Understand", "Stay safe > Emergency services"]
    assert "Understand > Tourist information: Bangkok tourist information" in chunks[0].page_content


def test_a_short_leading_piece_joins_the_next_piece():
    from vacation_agent.rag.ingest import _fold_short_pieces

    long = "x" * 200
    assert _fold_short_pieces(["Options are:", long, long]) == [f"Options are:\n{long}", long]
    assert _fold_short_pieces([long, "tail"]) == [f"{long}\ntail"]
    assert _fold_short_pieces(["short"]) == ["short"]  # a whole short section is kept as it is


def test_covered_cities_come_from_the_corpus_files(tmp_path):
    from vacation_agent.rag.catalog import canonical_city, corpus_catalog, corpus_cities
    from vacation_agent.rag.fetch import guide_document, write_guide

    vienna = guide_document("Vienna", "https://en.wikivoyage.org/wiki/Vienna", "Text.", "Vienna", 5)
    write_guide(tmp_path / "vienna.json", vienna)
    write_guide(
        tmp_path / "new_york_city.json",
        guide_document("New York City", "https://en.wikivoyage.org/wiki/New_York_City", "Text.", "New York City", 6),
    )
    (tmp_path / "rome.txt").write_text("== Get in ==\nBy train.", encoding="utf-8")

    assert sorted(corpus_cities(tmp_path)) == ["New York City", "Rome", "Vienna"]
    assert corpus_catalog(tmp_path)["Vienna"].url.endswith("/wiki/Vienna")
    assert canonical_city("vienna", tmp_path) == "Vienna"  # a city added as a file needs no code change
    assert canonical_city("Roma", tmp_path) == "Rome"  # Romanian exonym through CITY_ALIASES
    assert canonical_city("new york", tmp_path) == "New York City"
    assert canonical_city("Manhattan, New York City", tmp_path) == "New York City"
    assert canonical_city("Paris", tmp_path) is None  # not in this corpus
    docs = load_corpus(tmp_path)
    assert {d.city for d in docs} == {"New York City", "Rome", "Vienna"}
    assert next(d for d in docs if d.city == "Rome").url == "https://en.wikivoyage.org/wiki/Rome"


def test_calibration_flags_overlap_and_suggests_a_threshold():
    from vacation_agent.rag.calibrate import Probe, standard_probes, suggest

    probes = standard_probes(["Rome"])
    assert {p.kind for p in probes} == {"relevant", "unrelated"} and all("Rome" in p.query for p in probes)

    separated = [Probe("Rome", "q", "relevant", [], 0.2), Probe("Rome", "q", "unrelated", [], 0.6)]
    report = suggest(separated)
    assert report["suggested_threshold"] == 0.4 and report["overlap"] is False

    overlapping = [Probe("Rome", "q", "relevant", [], 0.5), Probe("Rome", "q", "unrelated", [], 0.3)]
    report = suggest(overlapping)
    assert report["suggested_threshold"] is None and report["overlap"] is True
    assert report["unrelated_accepted_now"] == 1  # 0.3 <= the default 0.68
