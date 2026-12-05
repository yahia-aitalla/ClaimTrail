import numpy as np
import pytest
from claimtrail.evaluation import compute_retrieval_metrics, evaluate_retrieval, run_retrieval


def test_query_metrics():
    result = compute_retrieval_metrics([342, 105, 208, 632, 471], {105, 208}, 3)
    assert result["recall"] == 1
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["reciprocal_rank"] == .5
    assert result["ndcg"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))


def test_macro_average_and_skip_nei():
    frame = evaluate_retrieval({1: [10], 2: [11], 3: [12]},
                               {1: {10: 1, 11: 1}, 2: {11: 1}, 3: {}}, (1,))
    assert frame.loc[1, "recall"] == .75
    assert frame.loc[1, "MRR"] == 1


def test_empty_and_invalid():
    assert compute_retrieval_metrics([], {1}, 5)["precision"] == 0
    with pytest.raises(ValueError):
        compute_retrieval_metrics([1, 1], {1}, 2)
    with pytest.raises(ValueError):
        compute_retrieval_metrics([1], set(), 1)
    with pytest.raises(KeyError):
        evaluate_retrieval({}, {1: {1: 1}}, (1,))


def test_run_retrieval():
    def search(query, top_k=10): return [(1, .9)] if query else []
    results, diagnostics = run_retrieval(search, {1: "claim", 2: ""}, 3)
    assert results == {1: [1], 2: []}
    assert diagnostics.n_retrieved_docs.tolist() == [1, 0]
    assert np.isnan(diagnostics.loc[1, "top_score"])
