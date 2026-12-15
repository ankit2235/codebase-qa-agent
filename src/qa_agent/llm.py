"""Single entry point for LLM calls. The provider is chosen in config.yaml."""

import anthropic
import groq
from google import genai
from google.genai import errors as genai_errors
from groq import Groq

from qa_agent.config import get_key, load_config


def _ask_gemini(prompt: str, model: str, temperature: float) -> str:
    client = genai.Client(api_key=get_key("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=model, contents=prompt, config={"temperature": temperature}
    )
    return response.text


def _ask_groq(prompt: str, model: str, temperature: float) -> str:
    # The free tier allows few tokens per minute and the agent sends several prompts in a row,
    # so wait out short rate-limit pauses instead of failing.
    client = Groq(api_key=get_key("GROQ_API_KEY"), max_retries=6)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content


def _ask_claude(prompt: str, model: str, temperature: float) -> str:
    # Current Claude models reject sampling parameters, so temperature is not sent.
    client = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"))
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        messages=[{"role": "user", "content": prompt}],
        # If the model declines a request, the API retries it on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to answer this prompt.")
    return "".join(block.text for block in response.content if block.type == "text")


PROVIDERS = {
    "gemini": _ask_gemini,
    "groq": _ask_groq,
    "claude": _ask_claude,
}

API_ERRORS = (genai_errors.APIError, groq.APIError, anthropic.APIError)


def ask_llm(prompt: str, config: dict | None = None) -> str:
    """Send a prompt to the configured provider and return the answer text."""
    settings = (config or load_config())["llm"]
    provider = settings["provider"]
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}")

    model = settings["models"][provider]
    try:
        return PROVIDERS[provider](prompt, model, settings.get("temperature", 0))
    except API_ERRORS as e:
        # Callers already turn RuntimeError into a one-line message, e.g. for a busy model or a bad key.
        raise RuntimeError(f"The {provider} API call failed: {e}") from e
