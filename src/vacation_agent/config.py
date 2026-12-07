"""Application settings, layered like Spring profiles.

Precedence, strongest first:
1. real environment variables (on the deploy platform: the secrets);
2. `.env` (not committed: local secrets and personal overrides);
3. `config/<APP_ENV>.env` (committed: the profile's non-secret settings; APP_ENV defaults to "local");
4. the defaults in `Settings`.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROFILE = "local"
SECRETS_FILE = Path(".env")


class UnknownProfile(RuntimeError):
    """APP_ENV names a profile with no config/<profile>.env file."""


def active_profile() -> str:
    return (os.getenv("APP_ENV") or DEFAULT_PROFILE).strip().lower()


def profile_file(profile: str | None = None) -> Path:
    """The committed settings file of a profile: CONFIG_DIR (default "config") / <profile>.env."""
    name = profile or active_profile()
    path = Path(os.getenv("CONFIG_DIR") or "config") / f"{name}.env"
    if not path.is_file():
        # A typo in APP_ENV must not silently start the service with the wrong settings.
        raise UnknownProfile(f"APP_ENV={name!r}: no settings file {path}")
    return path


class Settings(BaseSettings):
    # The env files are passed per instance (get_settings): the profile file depends on APP_ENV at load time.
    model_config = SettingsConfigDict(env_file_encoding="utf-8", extra="ignore")

    # LLM
    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: str = (
        "gemini-3.1-flash-lite,gemini-2.5-flash,gemini-3.5-flash,gemini-3.6-flash,gemini-3.8-flash,gemini-4-hydrogen"
    )
    llm_temperature: float = 0.7
    # Latency bounds. Gemini occasionally takes 10-50 s for a single call, and the judge's runner gives
    # each /chat turn 60 s (45 s counts as slow), so no single call or LLM phase may run unbounded.
    llm_timeout_s: float = 15.0
    llm_max_retries: int = 1
    search_llm_budget_s: float = 20.0  # all LLM steps of the trip-search tool loop
    variants_llm_budget_s: float = 10.0  # all LLM steps of the variant-composition tool loop
    itinerary_llm_budget_s: float = 25.0  # all attempts at writing the day-by-day programme

    # Mock travel APIs (primary + fallback mirror)
    mock_api_base_url: str = "https://lab-10000-6-3036-svc50-27zuw5t5ra-lm.a.run.app"
    mock_api_fallback_url: str = "https://mock-apis.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com"
    mock_client_id: str = "vacation-agent"
    mock_client_secret: str = "vacation-agent-secret"
    http_timeout_s: float = 20.0
    http_max_attempts: int = 3

    # "mock" (evaluation) or "real" (Open-Meteo for weather; other tools stay mock)
    tools_backend: str = "mock"

    # Shared, read-only work calendar. Availability = this calendar + the user's own calendar
    # (/calendars/{user_id}); trips are written only to the user's own calendar.
    calendar_id: str = "primary"

    # Persistence
    data_dir: Path = Path("data")
    corpus_dir: Path = Path("resources/corpus")
    ui_dir: Path = Path("resources/ui")  # course-provided chat UI, served at "/"
    # Shared Postgres for checkpoints, preferences and the conversation index (live runs several instances).
    # Empty: SQLite files in DATA_DIR. Secret: never log it.
    database_url: str = ""
    pg_pool_max: int = 10  # max connections per pool and instance (checkpointer and store each have one)

    # RAG
    # Wikivoyage pages that `fetch-corpus` downloads (comma-separated URLs). Only used when downloading: the
    # searchable cities are the guide files actually present in CORPUS_DIR (rag/catalog.py).
    corpus_pages: str = ",".join(
        f"https://en.wikivoyage.org/wiki/{t}"
        for t in (
            "Paris",
            "Rome",
            "Barcelona",
            "London",
            "New_York_City",
            "Tokyo",
            "Bangkok",
            "Dubai",
            "Sydney",
            "Cairo",
        )
    )
    wikimedia_contact: str = ""  # email or URL sent in the User-Agent when downloading the corpus
    corpus_refresh_days: float = 120.0  # background refresh of the guides (~4 months); 0 disables it
    # Gemini embedding model (same GOOGLE_API_KEY as the LLM). No model runs in the server's memory: a local
    # model plus torch took ~750 MiB and pushed the 1 GiB live instances over their limit.
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768  # reduced output size; part of the collection name
    embedding_attempts: int = 3  # attempts per embedding request (429 / 5xx / network errors)
    rag_collection: str = "wikivoyage"
    # Committed snapshot of the index (vectors included), loaded at image build without any API call: the
    # deploy platform gives the API key to the running container only.
    rag_snapshot_dir: Path = Path("rag_index")
    rag_top_k: int = 6  # the distance filters drop the noise, so 6 keeps useful runners-up (Heathrow Express)
    # Cosine distance above which the best passage means "the guides do not answer this". Re-check it with
    # `pdm run calibrate-rag` after changing the corpus or EMBEDDING_MODEL. Gemini (768): the official questions'
    # best passages are at 0.27-0.32, the out-of-corpus ones (cancellation, insurance) from 0.336.
    rag_max_distance: float = 0.33
    # Runners-up within this distance of the best passage are kept with it (see retriever.relevant_hits).
    rag_runner_up_margin: float = 0.04

    # Domain defaults
    default_currency: str = "EUR"

    @property
    def corpus_page_list(self) -> list[str]:
        return [u.strip() for u in self.corpus_pages.split(",") if u.strip()]

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        return [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def memory_db(self) -> Path:
        return self.data_dir / "memory.sqlite"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def collection_name(self) -> str:
        """One collection per embedding model and size: vectors from different models are not comparable."""
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", self.embedding_model.split("/")[-1]).strip("-").lower()
        return f"{self.rag_collection}-{slug}-{self.embedding_dimensions}"[:500]

    @property
    def rag_snapshot_file(self) -> Path:
        return self.rag_snapshot_dir / f"{self.collection_name}.json.gz"


@lru_cache
def get_settings() -> Settings:
    profile = profile_file()
    # Export both files into os.environ too: libraries configured only through environment variables
    # (LangSmith tracing: LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_AGENT_ENVIRONMENT) read them from
    # there. override=False keeps the first value seen, so load in precedence order: the real environment
    # wins, then .env, then the profile.
    load_dotenv(SECRETS_FILE, override=False)
    load_dotenv(profile, override=False)
    # For Settings itself, later files win and real environment variables beat both.
    settings = Settings(_env_file=(profile, SECRETS_FILE))
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
