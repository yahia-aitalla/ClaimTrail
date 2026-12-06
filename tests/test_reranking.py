from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from claimtrail.reranking import RerankingConfig, load_reranking_config, build_reranker, RerankedRetriever
from claimtrail.reranking.chunking import build_document_chunks
from claimtrail.reranking.evaluation import run_reranking, compare_reference

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    is_fast = True
    def num_special_tokens_to_add(self, pair=True):
        return 3
    def __call__(self, text, **kwargs):
        import re
        tokens = list(re.finditer(r"\S+", text))
        return {"input_ids": list(range(len(tokens))),
                "offset_mapping": [(m.start(), m.end()) for m in tokens]}


class FakeScorer:
    tokenizer = FakeTokenizer()
    def score(self, query, documents, *, truncate=True):
        return np.array([float("target" in text) for text in documents])
    def synchronize(self):
        pass


@pytest.fixture
def corpus():
    return {1: "irrelevant", 2: "target evidence", 3: "target other evidence"}


@pytest.fixture
def config():
    return RerankingConfig(model_name_or_path="fake", candidate_k=3, top_k=2)


def test_default_profile():
    cfg = load_reranking_config(ROOT)
    assert cfg.local_checkpoint and cfg.candidate_k == 30
    assert "MiniLM-Random" in cfg.model_name_or_path


@pytest.mark.parametrize("profile", ["hybrid-only", "minilm-pretrained", "bge-reranker", "minilm-random", "minilm-hard", "minilm-chunk", "minilm-chunk-overlap"])
def test_profiles(profile):
    assert load_reranking_config(ROOT, profile).candidate_k == 30


def test_overrides():
    cfg = load_reranking_config(ROOT, "minilm-chunk-overlap", batch_size=8, candidate_k=50, top_k=10)
    assert (cfg.batch_size, cfg.candidate_k, cfg.top_k, cfg.overlap) == (8, 50, 10, 64)


@pytest.mark.parametrize("kwargs", [{"top_k": 31}, {"batch_size": 0}, {"overlap": 1}, {"method": "unknown"}, {"pooling": "mean"}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RerankingConfig(model_name_or_path="fake", **kwargs)


def test_stable_ranking(corpus, config):
    model = build_reranker(corpus, config, ROOT, scorer=FakeScorer())
    assert model.rerank("claim", [1, 3, 2]) == [(3, 1.), (2, 1.), (1, 0.)]
    assert model.rerank("claim", []) == []
    with pytest.raises(ValueError):
        model.rerank("claim", [1, 1])
    with pytest.raises(KeyError):
        model.rerank("claim", [999])


def test_invalid_scores(corpus, config):
    class BadScorer(FakeScorer):
        def score(self, query, documents, *, truncate=True):
            return np.array([np.nan] * len(documents))
    with pytest.raises(ValueError):
        build_reranker(corpus, config, ROOT, scorer=BadScorer()).rerank("claim", [1, 2])


def test_chunking_and_max_pooling(config):
    tok = FakeTokenizer()
    doc = "a b c d e f target h i"
    parts = build_document_chunks(doc, 1, tok, max_length=8, overlap=1)
    assert parts == ["a b c d", "d e f target", "target h i"]
    cfg = replace(config, representation="chunk", max_length=8, overlap=1)
    reranker = build_reranker({1: doc, 2: "a b c"}, cfg, ROOT, scorer=FakeScorer())
    assert reranker.rerank("claim", [2, 1]) == [(1, 1.), (2, 0.)]


def test_invalid_chunk_budget():
    with pytest.raises(ValueError):
        build_document_chunks("a b", 6, FakeTokenizer(), max_length=8)


class FakeRetriever:
    def search(self, query, top_k):
        return [(1, .9), (2, .8), (3, .7)][:top_k]


def test_pipeline(corpus, config):
    pipeline = RerankedRetriever(FakeRetriever(), build_reranker(corpus, config, ROOT, scorer=FakeScorer()), config)
    assert pipeline.search("claim") == [(2, 1.), (3, 1.)]
    assert len(pipeline.search("claim", top_k=3)) == 3
    with pytest.raises(ValueError):
        pipeline.search("claim", top_k=4)


def test_identity_preserves_retrieval_scores(corpus):
    cfg = RerankingConfig(method="identity", candidate_k=3, top_k=2)
    model = build_reranker(corpus, cfg, ROOT)
    assert RerankedRetriever(FakeRetriever(), model, cfg).search("claim") == [(1, .9), (2, .8)]
    assert [d for d, _ in model.rerank("claim", [3, 1, 2])] == [3, 1, 2]


def test_benchmark_membership_and_parity(corpus, config):
    model = build_reranker(corpus, config, ROOT, scorer=FakeScorer())
    rankings, scores, diagnostics = run_reranking(model, {1: "claim"}, {1: [1, 2, 3]}, 3)
    assert rankings == {1: [2, 3, 1]}
    assert len(diagnostics) == 1
    assert compare_reference(rankings, scores, rankings, scores) == 0
    with pytest.raises(AssertionError):
        compare_reference(rankings, scores, {1: [1, 2, 3]}, scores)
    with pytest.raises(ValueError):
        run_reranking(model, {1: "claim"}, {1: [1, 2]}, 3)


def test_bootstrap_constant_gain():
    from claimtrail.reranking.evaluation import paired_bootstrap
    result = paired_bootstrap([.1] * 5)
    assert result["mean_delta"] == pytest.approx(.1)
    assert result["ci_lower"] == pytest.approx(.1)
    assert result["ci_upper"] == pytest.approx(.1)
    assert result["improved"] == 5 and not result["contains_zero"]


def test_bootstrap_identical_models():
    from claimtrail.reranking.evaluation import paired_bootstrap
    result = paired_bootstrap([0.] * 3)
    assert result["contains_zero"] and result["unchanged"] == 3
