import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from .base import SearchResult

class BM25Retriever:
    """Positive-IDF BM25 with the notebook's sparse CSC scoring."""
    def __init__(self, corpus: dict[int, str], k1: float = 1.2,
                 b: float = 0.75) -> None:
        if not np.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require k1 > 0 and 0 <= b <= 1.")
        self.k1, self.b = k1, b
        self.doc_ids = sorted(corpus)
        self.vectorizer = CountVectorizer(
            analyzer="word", ngram_range=(1, 1), lowercase=True,
            stop_words=None, token_pattern=r"(?u)\b\w+\b",
        )
        counts = self.vectorizer.fit_transform([corpus[d] for d in self.doc_ids])
        self.analyzer = self.vectorizer.build_analyzer()
        self.counts_csc = counts.tocsc()
        self.document_lengths = np.asarray(counts.sum(axis=1)).ravel()
        self.avgdl = self.document_lengths.mean()
        self.n_documents = counts.shape[0]
        df = np.diff(self.counts_csc.indptr)
        self.idf = np.log1p((self.n_documents - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> SearchResult:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        scores = np.zeros(self.n_documents, dtype=np.float64)
        length_factors = self.k1 * (
            1 - self.b + self.b * self.document_lengths / self.avgdl
        )
        for term in sorted(set(self.analyzer(query))):
            col = self.vectorizer.vocabulary_.get(term)
            if col is None:
                continue
            start, end = self.counts_csc.indptr[col:col + 2]
            rows = self.counts_csc.indices[start:end]
            tf = self.counts_csc.data[start:end]
            numerator = tf * (self.k1 + 1)
            denominator = tf + length_factors[rows]
            scores[rows] += self.idf[col] * numerator / denominator
        rows = np.argsort(-scores, kind="stable")
        rows = rows[scores[rows] > 0][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in rows]
