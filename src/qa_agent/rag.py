"""Retrieve-then-generate: answer a question from the indexed sources, with citations."""

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel, RunnablePassthrough

from qa_agent.config import load_config
from qa_agent.llm import ask_llm
from qa_agent.retrieve.vector import VectorRetriever

NOT_FOUND = "I could not find this in the sources."

PROMPT = PromptTemplate.from_template(
    """You answer questions about the {repo} codebase using only the numbered sources below.

Rules:
- Use only information from the sources, never outside knowledge.
- Cite every claim with its source number, like [1] or [2][3].
- Name the specific files, functions, issues or PRs involved.
- If the sources do not answer the question, reply exactly: "{not_found}"

Sources:
{sources}

Question: {question}

Answer:"""
)


def source_label(metadata: dict) -> str:
    """A short human-readable name for a source, used in the prompt and the citation list."""
    kind = metadata["source_type"]
    if kind in ("issue", "pr"):
        return f"{'PR' if kind == 'pr' else 'Issue'} #{metadata['number']}: {metadata['title']}"
    return f"{metadata['path']} (lines {metadata['start_line']}-{metadata['end_line']})"


def citation_list(metadatas: list[dict]) -> str:
    """The source list shown under an answer. Chunks of one issue or PR share an entry, like [1][3]."""
    numbers, labels = {}, {}
    for i, metadata in enumerate(metadatas, start=1):
        url = metadata["url"]
        numbers[url] = numbers.get(url, "") + f"[{i}]"
        labels[url] = source_label(metadata)
    return "\n".join(f"{numbers[url]} {labels[url]}\n    {url}" for url in numbers)


def format_sources(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] {source_label(doc.metadata)}\n{doc.page_content}" for i, doc in enumerate(docs, start=1)
    )


def generate(question: str, docs: list[Document], repo: str, config: dict | None = None) -> str:
    """Ask the LLM to answer the question from the numbered sources only."""
    prompt = PROMPT.invoke({
        "repo": repo,
        "not_found": NOT_FOUND,
        "question": question,
        "sources": format_sources(docs),
    })
    return ask_llm(prompt.to_string(), config)


def build_chain(retriever: BaseRetriever, repo: str) -> Runnable:
    """question -> retrieve -> prompt -> LLM. The result holds the answer and the sources used."""
    return RunnableParallel(question=RunnablePassthrough(), docs=retriever).assign(
        answer=RunnableLambda(lambda x: generate(x["question"], x["docs"], repo))
    )


def answer(question: str) -> dict:
    """Answer a question from the index. Returns {"question", "docs", "answer"}."""
    config = load_config()
    retriever = VectorRetriever(k=config["retrieve"]["top_k"])
    return build_chain(retriever, config["repo"]).invoke(question)
