import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .base import SearchResult

class TFIDFRetriever:
    def __init__(self, corpus: dict[int, str]) -> None:
        self.doc_ids = sorted(corpus)
        self.vectorizer = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 1), lowercase=True,
            stop_words=None, token_pattern=r"(?u)\b\w+\b", norm="l2",
            smooth_idf=True,
        )
        self.document_matrix = self.vectorizer.fit_transform(
            [corpus[d] for d in self.doc_ids]
        )

    def search(self, query: str, top_k: int = 10) -> SearchResult:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.document_matrix).ravel()
        rows = np.argsort(-scores, kind="stable")
        rows = rows[scores[rows] > 0][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in rows]
