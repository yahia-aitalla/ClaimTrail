import hashlib
import json
import numpy as np
import pytest
from claimtrail.retrieval import TFIDFRetriever, BM25Retriever, HybridRetriever, reciprocal_rank_fusion
from claimtrail.retrieval.cache import encode_with_cache, validate_embeddings
from claimtrail.retrieval.dense import DenseRetriever
from claimtrail.retrieval.chunking import build_chunks

CORPUS = {3: "vitamin D supports bone health", 1: "vitamin vitamin D", 2: "cardiac health"}

@pytest.mark.parametrize("cls", [TFIDFRetriever, BM25Retriever])
def test_lexical_search(cls):
    engine = cls(CORPUS)
    hits = engine.search("vitamin", 3)
    assert [d for d, _ in hits] == [1, 3]
    assert engine.search("unseenword", 3) == []
    with pytest.raises(ValueError):
        engine.search("vitamin", 0)


def test_bm25_formula():
    engine = BM25Retriever(CORPUS, k1=.6, b=.75)
    expected = np.log1p((3 - 2 + .5) / (2 + .5)) * (2 * 1.6) / (
        2 + .6 * (1 - .75 + .75 * 3 / (10 / 3)))
    # Corpus lengths are 3, 2, 5 respectively.
    assert dict(engine.search("vitamin vitamin"))[1] == pytest.approx(expected)
    assert engine.search("vitamin vitamin") == engine.search("vitamin")


def test_rrf():
    result = reciprocal_rank_fusion([[105, 208, 342, 471, 632],
                                     [342, 731, 208, 105, 819]], top_k=7)
    assert result[0][0] == 342 and len(result) == 7
    assert result[0][1] == pytest.approx(1 / 63 + 1 / 61)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1, 1]])
    assert [d for d, _ in reciprocal_rank_fusion([[2], [1]])] == [1, 2]


def test_hybrid_candidate_depth():
    class Stub:
        def __init__(self, docs): self.docs = docs
        def search(self, query, top_k=10):
            assert top_k == 100
            return [(d, 1.) for d in self.docs]
    engine = HybridRetriever(Stub([1, 2]), Stub([2, 3]))
    assert engine.search("test", 1)[0][0] == 2
    with pytest.raises(ValueError):
        engine.search("test", 101)


class FakeModel:
    max_seq_length = 256
    calls = 0
    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(texts), 1))


@pytest.mark.parametrize("prompt", [None, ""])
def test_notebook_cache_compatibility(tmp_path, prompt):
    model = FakeModel()
    config = {"model": "fake", "max_seq_length": 256, "normalize_embeddings": True}
    if prompt is not None:
        config["prompt"] = prompt
    config["texts"] = ["a", "b"]
    fingerprint = hashlib.sha256(json.dumps(config, ensure_ascii=False).encode("utf-8")).hexdigest()
    vectors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    np.savez(tmp_path / "documents.npz", embeddings=vectors, fingerprint=np.array(fingerprint))
    loaded = encode_with_cache(["a", "b"], model, "fake", tmp_path, "documents", 2,
                               document_prompt=prompt)
    np.testing.assert_array_equal(loaded, vectors)
    assert model.calls == 0
    encode_with_cache(["b", "a"], model, "fake", tmp_path, "documents", 2,
                      document_prompt=prompt)
    assert model.calls == 1


def test_invalid_embeddings():
    with pytest.raises(ValueError):
        validate_embeddings(np.zeros((2, 2), dtype=np.float32), 2, 2)


class FakeTokenizer:
    is_fast = True
    def num_special_tokens_to_add(self, pair=False): return 2
    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [[1] * (len(t.split()) + 2) for t in text]}
        # Two overlapping character windows for the first document.
        if text == "aa bb cc":
            return {"offset_mapping": [[(0, 0), (0, 2), (3, 5), (0, 0)],
                                       [(0, 0), (3, 5), (6, 8), (0, 0)]]}
        return {"offset_mapping": [[(0, 0), (0, len(text)), (0, 0)]]}


def test_chunk_offsets():
    chunks = build_chunks({2: "dd", 1: "aa bb cc"}, FakeTokenizer(), 4, 1)
    assert [(c.doc_id, c.text) for c in chunks] == [(1, "aa bb"), (1, "bb cc"), (2, "dd")]
    assert [c.chunk_id for c in chunks] == [0, 1, 2]


def test_dense_document_and_chunk_max(tmp_path):
    pytest.importorskip("faiss")
    model = FakeModel()
    model.tokenizer = FakeTokenizer()
    corpus = {1: "aa bb cc", 2: "dd"}
    common = dict(model_name="fake", model=model, cache_dir=tmp_path,
                  max_seq_length=256, dimension=2)
    doc = DenseRetriever(corpus, **common, embeddings=np.array([[0., 1.], [1., 0.]], dtype=np.float32))
    assert [d for d, _ in doc.search("q")] == [2, 1]
    chunk = DenseRetriever(corpus, **common, representation="chunk", chunk_max_length=4,
                           chunk_overlap=1, embeddings=np.array([[0., 1.], [1., 0.], [.6, .8]], dtype=np.float32))
    result = chunk.search("q", 2)
    assert [d for d, _ in result] == [1, 2]
    assert result[0][1] == pytest.approx(1.)
