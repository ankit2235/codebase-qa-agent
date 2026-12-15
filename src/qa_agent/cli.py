import argparse
import sys

from qa_agent.agent.graph import run
from qa_agent.index.store import get_collection
from qa_agent.rag import answer, citation_list


def ask(question: str, simple: bool) -> None:
    if get_collection().count() == 0:
        sys.exit("Error: the index is empty. Run python -m qa_agent.index first.")

    if simple:
        result = answer(question)
        sources = [doc.metadata for doc in result["docs"]]
    else:
        result = run(question)
        sources = [chunk["metadata"] for chunk in result["chunks"]]
        print(f"Path: {' -> '.join(result['path'])}\n")

    print(result["answer"])
    print(f"\nSources:\n{citation_list(sources)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m qa_agent")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask", help="answer a question about the codebase")
    ask_parser.add_argument("question")
    ask_parser.add_argument(
        "--simple", action="store_true", help="use the plain retrieve-and-answer chain instead of the agent"
    )
    args = parser.parse_args()

    try:
        ask(args.question, args.simple)
    except RuntimeError as e:
        sys.exit(f"Error: {e}")
