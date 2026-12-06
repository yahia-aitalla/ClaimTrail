"""Build a selected reranker without loading unused models."""
from .config import load_reranking_config
from .cross_encoder import CrossEncoderReranker, TransformersScorer


class IdentityReranker:
    """Keep order. Scores are synthetic rank scores, not relevance logits."""
    def rerank(self, query, candidate_doc_ids):
        ids = list(candidate_doc_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate documents")
        return [(doc_id, float(len(ids) - i)) for i, doc_id in enumerate(ids)]

    def synchronize(self):
        pass


def build_reranker(corpus, config, root_dir, *, scorer=None):
    if config.method == "identity":
        return IdentityReranker()
    if scorer is None:
        scorer = TransformersScorer(config, root_dir)
    return CrossEncoderReranker(corpus, config, scorer)
