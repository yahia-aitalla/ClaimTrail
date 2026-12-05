from typing import Protocol

SearchResult = list[tuple[int, float]]

class Retriever(Protocol):
    """Common structural interface for document retrieval."""
    def search(self, query: str, top_k: int = 10) -> SearchResult: ...
