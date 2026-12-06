"""Regression checks for reuse of existing ClaimTrail implementations."""
import json
import pytest
from claimtrail.data import loader, qrels, splitting
from claimtrail.reranking import datasets
from claimtrail.reranking import evaluation as rerank_eval
from claimtrail.reranking.training import sampling
from claimtrail.evaluation import beir_evaluation, evaluate_retrieval


def test_shared_functions():
    assert datasets.read_json is loader.load_json
    assert datasets.read_jsonl is loader.load_jsonl
    assert datasets.evidence_qrels is qrels.build_qrels
    assert sampling.normalize is splitting.normalize_claim
    assert datasets.load_beir_scifact is beir_evaluation.load_beir_scifact


def test_strict_json_adapter(tmp_path):
    path = tmp_path / 'new' / 'results.json'
    datasets.write_json(path, {'value': 1, 'claim': 'évidence'})
    assert loader.load_json(path) == {'value': 1, 'claim': 'évidence'}
    with pytest.raises(ValueError):
        datasets.write_json(tmp_path / 'bad.json', {'invalid': float('nan')})
    # Preserve the legacy public API.
    loader.save_json({'value': 2}, tmp_path / 'legacy.json')
    assert loader.load_json(tmp_path / 'legacy.json') == {'value': 2}


def test_beir_delegation(monkeypatch):
    seen = []
    def evaluate(rankings, qrels, ks):
        seen.append((rankings, qrels, ks))
        return {'NDCG@1': 1.0}
    monkeypatch.setattr(beir_evaluation, 'evaluate_beir', evaluate)
    assert rerank_eval.metric_dict('beir', {1:[7]}, {1:{7:1}}, [1]) == {'NDCG@1':1.0}
    assert seen == [({1:[7]}, {'1':{'7':1}}, (1,))]


def test_evidence_metrics_real_evaluator():
    ranks = {1:[8,7], 2:[7,8], 3:[8,7]}
    truth = {1:{7:1}, 2:{}, 3:{8:1,7:1}}
    expected = evaluate_retrieval(ranks, truth, (1,2))
    result = rerank_eval.metric_dict('official-dev', ranks, truth, (1,2))
    assert result['NDCG@2'] == expected.loc[2,'ndcg']
    assert result['Recall@1'] == expected.loc[1,'recall']
    assert set(rerank_eval.evidence_query_metrics(ranks,truth,(1,2))) == {1,3}
