from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from qa_agent.index.search import search


class VectorRetriever(BaseRetriever):
    """LangChain retriever over our Chroma index, so it can be used in chains."""

    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [Document(page_content=hit["text"], metadata=hit["metadata"]) for hit in search(query, self.k)]
