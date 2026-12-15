"""Measure retrieval hit rate on the hand-written questions.

Usage: python eval/run_eval.py [--agent] [--misses]
"""

import argparse
import json
import sys
from functools import cache
from pathlib import Path

from qa_agent.agent.graph import build_graph
from qa_agent.config import load_config
from qa_agent.index.search import search as vector_search
from qa_agent.retrieve.bm25 import search as bm25_search
from qa_agent.retrieve.hybrid import search as hybrid_search

QUESTIONS = Path(__file__).parent / "questions.jsonl"
METHODS = {
    "Vector only": vector_search,
    "Keyword (BM25) only": bm25_search,
    "Hybrid": hybrid_search,
}
GROUPS = ["code", "docs", "issues/PRs"]


@cache
def _retrieval_agent():
    return build_graph(with_answer=False)


def agent_search(question: str, k: int) -> list[dict]:
    # k comes from the same config the agent reads, so it is not passed on.
    return _retrieval_agent().invoke({"question": question})["chunks"]


def matches(source: str, metadata: dict) -> bool:
    if source.startswith("#"):
        return metadata.get("number") == int(source[1:])
    return metadata.get("path") == source


def is_hit(sources: list[str], results: list[dict]) -> bool:
    return any(matches(source, result["metadata"]) for source in sources for result in results)


def group_of(sources: list[str]) -> str:
    first = sources[0]
    if first.startswith("#"):
        return "issues/PRs"
    return "docs" if first.startswith("docs/") else "code"


def rate(hits: list[bool]) -> str:
    return f"{sum(hits) / len(hits):.0%} ({sum(hits)}/{len(hits)})" if hits else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent", action="store_true", help="also score the agent (2-6 LLM calls per question)"
    )
    parser.add_argument("--misses", action="store_true", help="list the questions each setup missed")
    args = parser.parse_args()

    k = load_config()["retrieve"]["top_k"]
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    methods = METHODS | ({"Agent": agent_search} if args.agent else {})

    rows, missed = [], {}
    for name, search in methods.items():
        hits = [is_hit(q["sources"], search(q["question"], k)) for q in questions]
        by_group = [[hit for hit, q in zip(hits, questions) if group_of(q["sources"]) == g] for g in GROUPS]
        rows.append(f"| {name} | {rate(hits)} | " + " | ".join(rate(g) for g in by_group) + " |")
        missed[name] = [q["question"] for hit, q in zip(hits, questions) if not hit]

    # A Markdown table, so it can be pasted straight into the README.
    print(f"| Setup | Hit rate @{k} | " + " | ".join(GROUPS) + " |")
    print("|---|---|" + "---|" * len(GROUPS))
    print("\n".join(rows))

    if args.misses:
        for name, questions_missed in missed.items():
            print(f"\nMissed by {name} ({len(questions_missed)}):")
            for question in questions_missed:
                print(f"  - {question}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"Error: {e}")
