from pathlib import Path
from typing import Any
import numpy as np
from .base import SearchResult
from .cache import encode_with_cache, validate_embeddings
from .chunking import build_chunks, validate_chunk_lengths


def build_faiss_index(embeddings: np.ndarray):
    import faiss
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError("Expected a non-empty embedding matrix.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


class DenseRetriever:
    """Exact document or chunk-max retrieval in a single encoder space."""
    def __init__(self, corpus: dict[int, str], *, model_name: str,
                 cache_dir: Path, max_seq_length: int, dimension: int = 384,
                 representation: str = "document", query_prompt: str | None = None,
                 document_prompt: str | None = None, chunk_max_length: int = 240,
                 chunk_overlap: int = 48, batch_size: int = 32,
                 device: str | None = None, revision: str | None = None,
                 model: Any = None, embeddings: np.ndarray | None = None):
        if representation not in {"document", "chunk"}:
            raise ValueError("Unknown document representation.")
        if not corpus:
            raise ValueError("Empty corpus.")
        self.doc_ids = sorted(corpus)
        self.model_name = model_name
        self.dimension = dimension
        self.representation = representation
        self.query_prompt = query_prompt
        if model is None:
            from sentence_transformers import SentenceTransformer
            kwargs = {"device": device}
            if revision is not None:
                kwargs["revision"] = revision
            model = SentenceTransformer(model_name, **kwargs)
        self.model = model
        if self.model.max_seq_length != max_seq_length:
            raise ValueError("Encoder sequence limit differs from frozen configuration.")
        self.chunks = []
        self.chunk_to_document_row = None
        if representation == "chunk":
            self.chunks = build_chunks(corpus, model.tokenizer, chunk_max_length, chunk_overlap)
            validate_chunk_lengths(self.chunks, model.tokenizer, max_seq_length)
            rows = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}
            self.chunk_to_document_row = np.array([rows[c.doc_id] for c in self.chunks], dtype=np.int64)
            texts = [c.text for c in self.chunks]
            cache_name = "chunk_embeddings"
        else:
            texts = [corpus[d] for d in self.doc_ids]
            cache_name = "document_embeddings"
        if embeddings is None:
            embeddings = encode_with_cache(
                texts, model, model_name, cache_dir, cache_name, dimension,
                batch_size, document_prompt, revision,
            )
        validate_embeddings(embeddings, len(texts), dimension)
        self.index = build_faiss_index(embeddings)

    def encode_query(self, query: str) -> np.ndarray:
        options = {} if self.query_prompt is None else {"prompt": self.query_prompt}
        embedding = self.model.encode([query], normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False, **options)
        embedding = np.ascontiguousarray(embedding, dtype=np.float32)
        validate_embeddings(embedding, 1, self.dimension)
        return embedding

    def search(self, query: str, top_k: int = 10) -> SearchResult:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        q = self.encode_query(query)
        if self.representation == "document":
            scores, indices = self.index.search(q, min(top_k, self.index.ntotal))
            return [(self.doc_ids[int(i)], float(s))
                    for i, s in zip(indices[0], scores[0]) if i >= 0]
        # Preserve exact notebook aggregation over ALL chunks.
        scores, indices = self.index.search(q, self.index.ntotal)
        rows = self.chunk_to_document_row[indices[0]]
        doc_scores = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
        np.maximum.at(doc_scores, rows, scores[0])
        ranked = np.argsort(-doc_scores, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(doc_scores[i])) for i in ranked]
