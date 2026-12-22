"""LangGraph agent: route -> retrieve -> grade -> (rewrite -> retrieve)* -> generate."""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from qa_agent.agent import prompts
from qa_agent.config import load_config
from qa_agent.llm import ask_llm
from qa_agent.rag import format_sources, generate
from qa_agent.retrieve.hybrid import search

ROUTES = {
    "docs": ["doc"],
    "code": ["code"],
    "issues": ["issue", "pr"],
    "all": None,
}


class State(TypedDict, total=False):
    question: str
    route: str
    query: str
    chunks: list[dict]
    good: bool
    retries: int
    answer: str
    # Each node appends its step, so the path taken can be printed afterwards.
    path: Annotated[list[str], operator.add]


def _clean(word: str) -> str:
    return word.strip(".,:*\"'`")


def parse_route(reply: str) -> str:
    for word in reply.lower().split():
        if _clean(word) in ROUTES:
            return _clean(word)
    return "all"


def parse_grade(reply: str) -> bool:
    # Only the first word counts: a model that answers the question instead may still write "yes" somewhere.
    words = reply.lower().split()
    return bool(words) and _clean(words[0]) == "yes"


def to_documents(chunks: list[dict]) -> list[Document]:
    return [Document(page_content=chunk["text"], metadata=chunk["metadata"]) for chunk in chunks]


def build_graph(config: dict | None = None, with_answer: bool = True) -> CompiledStateGraph:
    """Build the agent. with_answer=False stops after retrieval, which the eval uses to skip generation."""
    config = config or load_config()
    repo = config["repo"]
    k = config["retrieve"]["top_k"]
    max_retries = config["agent"]["max_retries"]

    def route(state: State) -> State:
        choice = parse_route(ask_llm(prompts.ROUTE.format(repo=repo, question=state["question"]), config))
        return {"route": choice, "query": state["question"], "retries": 0, "path": [f"route:{choice}"]}

    def retrieve(state: State) -> State:
        chunks = search(state["query"], k, ROUTES[state["route"]])
        return {"chunks": chunks, "path": ["retrieve"]}

    def grade(state: State) -> State:
        sources = format_sources(to_documents(state["chunks"]))
        reply = ask_llm(prompts.GRADE.format(question=state["question"], sources=sources), config)
        good = parse_grade(reply)
        return {"good": good, "path": ["grade:good" if good else "grade:weak"]}

    def rewrite(state: State) -> State:
        reply = ask_llm(prompts.REWRITE.format(repo=repo, question=state["question"], query=state["query"]), config)
        return {"query": reply.strip(), "retries": state["retries"] + 1, "path": ["rewrite"]}

    def answer(state: State) -> State:
        text = generate(state["question"], to_documents(state["chunks"]), repo, config)
        if not state["good"]:
            text += f"\n\n{prompts.UNCERTAIN}"
        return {"answer": text, "path": ["generate"]}

    finish = "generate" if with_answer else END

    def after_grade(state: State) -> str:
        # The retry limit is what stops the agent from looping forever on a question it cannot answer.
        if state["good"] or state["retries"] >= max_retries:
            return finish
        return "rewrite"

    graph = StateGraph(State)
    graph.add_node("route", route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, [finish, "rewrite"])
    graph.add_edge("rewrite", "retrieve")
    if with_answer:
        graph.add_node("generate", answer)
        graph.add_edge("generate", END)
    return graph.compile()


def run(question: str) -> State:
    """Run the full agent on a question. The result holds the answer, the chunks used and the path taken."""
    return build_graph().invoke({"question": question})
