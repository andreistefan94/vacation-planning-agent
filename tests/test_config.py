"""Settings profiles: real env > .env > config/<APP_ENV>.env > code defaults."""

import os

import pytest

from vacation_agent import config


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project dir with both profiles and a .env; the variables the files set start unset."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "local.env").write_text("GEMINI_MODEL=model-local\nLANGSMITH_AGENT_ENVIRONMENT=local\n")
    (tmp_path / "config" / "prod.env").write_text(
        "GEMINI_MODEL=model-prod\nRAG_TOP_K=3\nCORPUS_REFRESH_DAYS=0\nLANGSMITH_AGENT_ENVIRONMENT=prod\n"
    )
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=secret-from-dotenv\nRAG_TOP_K=4\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_DIR", raising=False)
    # delenv also restores these at teardown, so load_dotenv's writes to os.environ do not leak.
    for name in ("GEMINI_MODEL", "RAG_TOP_K", "CORPUS_REFRESH_DAYS", "LANGSMITH_AGENT_ENVIRONMENT", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config.get_settings.cache_clear()
    return tmp_path


def test_prod_profile_layers_under_dotenv_and_real_env(project, monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("CORPUS_REFRESH_DAYS", "7")  # set on the platform

    s = config.get_settings()

    assert s.gemini_model == "model-prod"  # profile
    assert s.rag_top_k == 4  # .env beats the profile
    assert s.google_api_key == "secret-from-dotenv"  # secret only in .env
    assert s.corpus_refresh_days == 7  # real env beats both files
    assert s.rag_max_distance == 0.33  # code default
    # Exported for libraries that read os.environ only (LangSmith)
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "prod"
    assert os.environ["CORPUS_REFRESH_DAYS"] == "7"


def test_local_is_the_default_profile(project, monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)

    assert config.active_profile() == "local"
    assert config.get_settings().gemini_model == "model-local"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"


def test_unknown_profile_stops_startup(project, monkeypatch):
    monkeypatch.setenv("APP_ENV", "prdo")

    with pytest.raises(config.UnknownProfile, match="prdo"):
        config.get_settings()


def test_committed_profiles_hold_no_secrets():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    secrets = {"GOOGLE_API_KEY", "DATABASE_URL", "LANGSMITH_API_KEY", "MOCK_CLIENT_SECRET"}
    for name in ("local", "prod"):
        with open(os.path.join(root, "config", f"{name}.env"), encoding="utf-8") as f:
            keys = {line.split("=", 1)[0].strip() for line in f if "=" in line and not line.lstrip().startswith("#")}
        assert keys, name
        assert not keys & secrets, (name, keys & secrets)
