"""Benchmark frozen candidate sets; keep evaluation separate from inference."""
from time import perf_counter
import numpy as np


def run_reranking(reranker, queries, candidates, candidate_k):
    if set(queries) != set(candidates):
        raise ValueError("Query and candidate IDs differ")
    if candidate_k < 1:
        raise ValueError("candidate_k must be positive")
    rankings, scores, diagnostics = {}, {}, []
    for claim_id, query in queries.items():
        ids = list(candidates[claim_id][:candidate_k])
        if len(ids) != candidate_k or len(set(ids)) != candidate_k:
            raise ValueError(f"Insufficient or duplicate candidates for claim {claim_id}")
        # Warm up on the first query, outside the measured interval.
        if not rankings:
            reranker.rerank(query, ids)
        reranker.synchronize()
        start = perf_counter()
        ranked = reranker.rerank(query, ids)
        reranker.synchronize()
        elapsed = (perf_counter() - start) * 1000
        ranked_ids = [doc_id for doc_id, _ in ranked]
        if len(ranked_ids) != len(ids) or set(ranked_ids) != set(ids):
            raise ValueError(f"Candidate membership changed: {claim_id}")
        rankings[claim_id] = ranked_ids
        scores[claim_id] = dict(ranked)
        diagnostics.append({"claim_id": claim_id, "n_candidates": len(ids), "latency_ms": elapsed})
    return rankings, scores, diagnostics


def evaluate_beir(rankings, qrels, k_values):
    """Adapt integer IDs to the existing official BEIR evaluator."""
    from claimtrail.evaluation.beir_evaluation import evaluate_beir as evaluate_official
    truth = {str(q): {str(d): int(r) for d, r in docs.items()}
             for q, docs in qrels.items()}
    return evaluate_official(rankings, truth, tuple(k_values))


def compare_reference(rankings, scores, expected_rankings, expected_scores, *, atol=1e-4, rtol=1e-5):
    """Strict rank parity, numerical score parity; fail rather than hide differences."""
    if set(rankings) != set(expected_rankings) or set(scores) != set(expected_scores) or set(rankings) != set(scores):
        raise AssertionError("Reference query IDs differ")
    max_error = 0.0
    for qid, ids in rankings.items():
        if ids != expected_rankings[qid]:
            raise AssertionError(f"Ranking mismatch for claim {qid}")
        if set(scores[qid]) != set(expected_scores[qid]) or set(scores[qid]) != set(ids):
            raise AssertionError(f"Score document IDs differ for claim {qid}")
        actual = np.asarray([scores[qid][doc] for doc in ids])
        expected = np.asarray([expected_scores[qid][doc] for doc in ids])
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol,
                                   err_msg=f"Score mismatch for claim {qid}")
        if len(ids):
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return max_error


def beir_query_metrics(rankings, qrels):
    """Query-level metrics matching the notebook's BEIR bootstrap analysis."""
    import pytrec_eval
    truth = {str(q): {str(d): int(r) for d, r in docs.items()} for q, docs in qrels.items()}
    run = {str(q): {str(d): float(len(ids) - i) for i, d in enumerate(ids)}
           for q, ids in rankings.items()}
    if set(truth) != set(run):
        raise ValueError("Query IDs differ")
    results = pytrec_eval.RelevanceEvaluator(truth, {"ndcg_cut.10", "recall.1,5"}).evaluate(run)
    output = {}
    for q in sorted(rankings):
        vals = results[str(q)]
        positives = {d for d, rel in qrels[q].items() if rel > 0}
        mrr = next((1 / i for i, d in enumerate(rankings[q][:10], 1) if d in positives), 0.0)
        output[q] = {"NDCG@10": vals["ndcg_cut_10"], "Recall@1": vals["recall_1"],
                     "Recall@5": vals["recall_5"], "MRR@10": mrr}
    return output


def paired_bootstrap(differences, n_bootstrap=10000, confidence=.95, seed=42):
    """Percentile CI, conditional on the fixed checkpoints (not corrected for multiplicity)."""
    diffs = np.asarray(differences, dtype=np.float64)
    if diffs.ndim != 1 or not len(diffs) or not np.isfinite(diffs).all():
        raise ValueError("Expected finite paired differences")
    if n_bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap configuration")
    samples = np.random.default_rng(seed).integers(0, len(diffs), size=(n_bootstrap, len(diffs)))
    lower, upper = np.quantile(diffs[samples].mean(axis=1), [(1-confidence)/2, (1+confidence)/2])
    eps = 1e-10
    return {"mean_delta": float(diffs.mean()), "ci_lower": float(lower), "ci_upper": float(upper),
            "improved": int((diffs > eps).sum()), "unchanged": int((np.abs(diffs) <= eps).sum()),
            "degraded": int((diffs < -eps).sum()), "contains_zero": bool(lower <= 0 <= upper)}


def evidence_query_metrics(rankings, qrels, k_values=(1, 5, 10)):
    """Reuse the existing ClaimTrail evaluator, omitting unjudged-only queries."""
    from claimtrail.evaluation import evaluate_retrieval
    if set(rankings) != set(qrels):
        raise ValueError('Query IDs differ')
    output = {}
    for q in sorted(qrels):
        if not any(rel > 0 for rel in qrels[q].values()):
            continue
        frame = evaluate_retrieval({q: rankings[q]}, {q: qrels[q]}, tuple(k_values))
        output[q] = {f'{name}@{k}': float(frame.loc[k, col]) for k in k_values
                     for name, col in [('NDCG', 'ndcg'), ('Recall', 'recall'), ('MRR', 'MRR'), ('P', 'precision')]}
    if not output:
        raise ValueError('No evaluable queries')
    return output


def metric_dict(dataset, rankings, qrels, ks):
    if set(rankings) != set(qrels):
        raise ValueError('Ranking and qrels IDs differ')
    if dataset == 'beir':
        return evaluate_beir(rankings, qrels, ks)
    from claimtrail.evaluation import evaluate_retrieval
    # Explicit filtering keeps the population identical to notebook 03.
    truth = {q: docs for q, docs in qrels.items() if any(r > 0 for r in docs.values())}
    if not truth:
        raise ValueError('No evidence-bearing queries')
    frame = evaluate_retrieval({q: rankings[q] for q in truth}, truth, tuple(ks))
    return {f'{name}@{k}': float(frame.loc[k, col]) for k in ks
            for name, col in [('NDCG', 'ndcg'), ('Recall', 'recall'), ('MRR', 'MRR'), ('P', 'precision')]}


def query_metrics(dataset, rankings, qrels):
    return beir_query_metrics(rankings, qrels) if dataset == 'beir' else evidence_query_metrics(rankings, qrels)


def bootstrap_comparisons(per_query, comparisons, metrics=('NDCG@10', 'Recall@1', 'Recall@5', 'MRR@10'), **kwargs):
    rows = []
    for model, reference in comparisons:
        actual, baseline = per_query[model], per_query[reference]
        if set(actual) != set(baseline):
            raise ValueError('Paired comparisons require identical query IDs')
        for metric in metrics:
            differences = [actual[q][metric] - baseline[q][metric] for q in sorted(actual)]
            rows.append({'profile': model, 'reference': reference, 'metric': metric,
                         'n_queries': len(differences), **paired_bootstrap(differences, **kwargs)})
    return rows
