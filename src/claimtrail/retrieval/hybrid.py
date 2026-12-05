from collections import defaultdict
from .base import Retriever, SearchResult

def reciprocal_rank_fusion(
    rankings: list[list[int]],
    rank_constant: float = 60.0,
    top_k: int = 30
) -> list[tuple[int, float]]:
    """
    Combine multiple document rankings using RRF.
    """

    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    fused_scores = defaultdict(float)

    # Process each retrieval ranking.
    for ranking in rankings:

        if len(ranking) != len(set(ranking)):
            raise ValueError("Duplicate document IDs.")

        # Rankings start at position 1.
        for rank, doc_id in enumerate(ranking, start=1):

            fused_scores[doc_id] += (
                1.0 / (rank_constant + rank)
            )

    # Sort by decreasing RRF score.
    # Use document ID as a deterministic tie-breaker.
    ranked_documents = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked_documents[:top_k]


class HybridRetriever:
    def __init__(self, lexical: Retriever, dense: Retriever,
                 candidate_k: int = 100, rank_constant: float = 60.0):
        if candidate_k <= 0 or rank_constant < 0:
            raise ValueError("Invalid fusion configuration.")
        self.lexical, self.dense = lexical, dense
        self.candidate_k, self.rank_constant = candidate_k, rank_constant

    def search(self, query: str, top_k: int = 30) -> SearchResult:
        if not 0 < top_k <= self.candidate_k:
            raise ValueError("Invalid retrieval depth.")
        rankings = [[d for d, _ in engine.search(query, self.candidate_k)]
                    for engine in (self.lexical, self.dense)]
        return reciprocal_rank_fusion(rankings, self.rank_constant, top_k)
