import pytest

from qa_agent import config
from qa_agent.llm import PROVIDERS


def test_get_key(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret")
    assert config.get_key("SOME_KEY") == "secret"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        config.get_key("GEMINI_API_KEY")


def test_config_file_is_valid():
    settings = config.load_config()
    assert "/" in settings["repo"]
    assert settings["llm"]["provider"] in PROVIDERS
    assert settings["llm"]["provider"] in settings["llm"]["models"]
