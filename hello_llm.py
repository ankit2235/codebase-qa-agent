"""Send one question to the configured LLM. Usage: python hello_llm.py ["question"]"""

import sys

from qa_agent.llm import ask_llm

question = sys.argv[1] if len(sys.argv) > 1 else "In one sentence, what is retrieval-augmented generation?"

try:
    print(ask_llm(question))
except RuntimeError as e:
    sys.exit(f"Error: {e}")
