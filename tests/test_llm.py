import pytest

from qa_agent import llm


def make_config(provider):
    return {
        "llm": {
            "provider": provider,
            "temperature": 0,
            "models": {"gemini": "gemini-test", "groq": "groq-test", "claude": "claude-test"},
        }
    }


@pytest.mark.parametrize("provider", ["gemini", "groq", "claude"])
def test_ask_llm_calls_configured_provider(monkeypatch, provider):
    calls = []

    def fake(prompt, model, temperature):
        calls.append((prompt, model, temperature))
        return "answer"

    monkeypatch.setitem(llm.PROVIDERS, provider, fake)

    assert llm.ask_llm("hello?", config=make_config(provider)) == "answer"
    assert calls == [("hello?", f"{provider}-test", 0)]


def test_api_errors_become_runtime_errors(monkeypatch):
    def busy(prompt, model, temperature):
        raise llm.genai_errors.ServerError(503, {"error": {"message": "high demand"}})

    monkeypatch.setitem(llm.PROVIDERS, "gemini", busy)

    with pytest.raises(RuntimeError, match="The gemini API call failed: 503"):
        llm.ask_llm("hello?", config=make_config("gemini"))


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown LLM provider 'openai'"):
        llm.ask_llm("hello?", config=make_config("openai"))
