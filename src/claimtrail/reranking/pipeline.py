"""Compose any existing ClaimTrail retriever with a reranker."""
class RerankedRetriever:
    def __init__(self, retriever, reranker, config):
        self.retriever = retriever
        self.reranker = reranker
        self.config = config

    def search(self, query, top_k=None):
        k = self.config.top_k if top_k is None else top_k
        if type(k) is not int or not 1 <= k <= self.config.candidate_k:
            raise ValueError("top_k must be between 1 and candidate_k")
        candidates = list(self.retriever.search(query, top_k=self.config.candidate_k))
        if len(candidates) > self.config.candidate_k:
            raise ValueError("Retriever returned more than candidate_k documents")
        ids = [doc_id for doc_id, _ in candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("Retriever returned duplicate documents")
        if self.config.method == "identity":
            return candidates[:k]  # preserve original retrieval scores
        ranked = self.reranker.rerank(query, ids)
        if len(ranked) != len(ids) or {doc_id for doc_id, _ in ranked} != set(ids):
            raise ValueError("Reranker changed candidate membership")
        return ranked[:k]
