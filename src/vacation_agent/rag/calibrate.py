"""Check the RAG distance threshold (RAG_MAX_DISTANCE) against the current index.

Usage: ``pdm run calibrate-rag [--probes extra.json] [--json]``

Run it after changing the corpus or EMBEDDING_MODEL (and re-running ``ingest``). For every city in the
corpus it asks questions every Wikivoyage guide answers in a standard section (getting in, getting around,
safety...) and questions no guide answers (cancellation policies, insurance, live prices). It reports:

- relevant: the distance of the best passage from the expected section (it must stay under the threshold)
  and whether that section is in the top-k at all (a retrieval problem no threshold can fix);
- unrelated: the distance of the closest passage (it must stay above the threshold);
- the threshold halfway between the two groups, or a warning when they overlap.

``--probes`` adds corpus-specific questions::

    {"relevant": [{"city": "Cairo", "query": "...", "sections": ["Get in"]}],
     "unrelated": [{"city": "Paris", "query": "..."}]}
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from vacation_agent.config import get_settings
from vacation_agent.rag.catalog import corpus_cities

# Questions every Wikivoyage city guide answers, with the top-level sections that answer them.
STANDARD_RELEVANT = [
    ("how to get from the airport to the city centre", ["Get in"]),
    ("getting around the city by public transport", ["Get around"]),
    ("safety advice, scams and dangers for tourists", ["Stay safe"]),
    ("main sights and landmarks to see", ["See"]),
    ("local food and where to eat", ["Eat"]),
]
# Questions no travel guide answers: the threshold must reject them.
STANDARD_UNRELATED = [
    "hotel cancellation policy and refund conditions",
    "which travel insurance does your agency recommend",
    "how to reset my email password",
    "the exchange rate of the euro today in the stock market",
]


@dataclass
class Probe:
    city: str
    query: str
    kind: str  # relevant | unrelated
    sections: list[str]
    distance: float | None = None  # relevant: best expected-section hit; unrelated: closest passage
    found: bool = True  # relevant: expected section in the top-k


def standard_probes(cities: list[str]) -> list[Probe]:
    probes = [Probe(c, f"{c}: {q}", "relevant", s) for c in cities for q, s in STANDARD_RELEVANT]
    return probes + [Probe(c, f"{c}: {q}", "unrelated", []) for c in cities for q in STANDARD_UNRELATED]


def load_probes(path: Path) -> list[Probe]:
    data = json.loads(path.read_text(encoding="utf-8"))
    probes = [Probe(p["city"], p["query"], "relevant", list(p.get("sections") or [])) for p in data.get("relevant", [])]
    return probes + [Probe(p["city"], p["query"], "unrelated", []) for p in data.get("unrelated", [])]


def _in_section(section: str, expected: list[str]) -> bool:
    return not expected or any(section == e or section.startswith(e + " > ") for e in expected)


def measure(probes: list[Probe], store, k: int) -> list[Probe]:
    for p in probes:
        hits = store.similarity_search_with_score(p.query, k=k, filter={"city": p.city})
        if p.kind == "unrelated":
            p.distance = min((float(d) for _, d in hits), default=None)
            continue
        matching = [float(d) for doc, d in hits if _in_section(doc.metadata.get("section", ""), p.sections)]
        p.found = bool(matching)
        p.distance = min(matching) if matching else None
    return probes


def suggest(probes: list[Probe]) -> dict:
    relevant = [p.distance for p in probes if p.kind == "relevant" and p.distance is not None]
    unrelated = [p.distance for p in probes if p.kind == "unrelated" and p.distance is not None]
    current = get_settings().rag_max_distance
    report = {
        "current_threshold": current,
        "relevant": len(relevant),
        "relevant_max": max(relevant, default=None),
        "relevant_median": statistics.median(relevant) if relevant else None,
        "relevant_missing_from_top_k": sum(1 for p in probes if p.kind == "relevant" and not p.found),
        "unrelated": len(unrelated),
        "unrelated_min": min(unrelated, default=None),
        "relevant_rejected_now": sum(1 for d in relevant if d > current),
        "unrelated_accepted_now": sum(1 for d in unrelated if d <= current),
    }
    if relevant and unrelated:
        hi, lo = max(relevant), min(unrelated)
        report["suggested_threshold"] = round((hi + lo) / 2, 3) if hi < lo else None
        report["overlap"] = hi >= lo
    return report


def main() -> None:
    from vacation_agent.rag.retriever import get_vectorstore

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probes", type=Path, help="Extra corpus-specific probes (JSON).")
    parser.add_argument("--json", action="store_true", help="Print every probe as JSON.")
    args = parser.parse_args()

    probes = standard_probes(corpus_cities()) + (load_probes(args.probes) if args.probes else [])
    measure(probes, get_vectorstore(), get_settings().rag_top_k)
    report = suggest(probes)
    if args.json:
        print(json.dumps({"report": report, "probes": [asdict(p) for p in probes]}, ensure_ascii=False, indent=2))
        return
    current = report["current_threshold"]
    for p in sorted(probes, key=lambda p: (p.kind, p.distance if p.distance is not None else 9)):
        flag = ""
        if p.kind == "relevant" and not p.found:
            flag = "  <- expected section not in top-k"
        elif p.distance is not None and (p.kind == "relevant") == (p.distance > current):
            flag = "  <- wrong side of the threshold"
        dist = f"{p.distance:.3f}" if p.distance is not None else "  -  "
        print(f"{p.kind:9} {dist}  {p.query}{flag}")
    print()
    for key, value in report.items():
        print(f"{key}: {value}")
    if report.get("overlap"):
        print("Relevant and unrelated distances overlap: no threshold separates them; improve the chunks or the model.")


if __name__ == "__main__":
    main()
