"""Reproduce notebook sampling with a shared eligible claim population."""
import numpy as np
import pandas as pd


from claimtrail.data.splitting import normalize_claim as normalize


def eligible_claims(queries, qrels, groups, external_queries, extra_excluded=()):
    """Exclude groups with exact external text overlaps (or explicit exclusions)."""
    if set(queries) != set(qrels) or not set(queries) <= set(groups):
        raise ValueError('Training manifest inconsistent')
    external = {normalize(t) for t in external_queries.values()}
    flagged = {q for q, t in queries.items() if normalize(t) in external} | set(extra_excluded)
    if not flagged <= set(queries):
        raise ValueError('Excluded IDs must belong to training split')
    affected = {groups[q] for q in flagged}
    excluded = sorted(q for q in queries if groups[q] in affected)
    eligible = sorted(q for q in queries if q not in excluded and any(r > 0 for r in qrels[q].values()))
    if not eligible:
        raise ValueError('No eligible training claims')
    return eligible, excluded


def sample_pairs(corpus, qrels, cited, candidates, eligible_ids, *, strategy, n_negatives=4, hard_k=10, seed=42):
    if strategy not in {'random', 'hard'} or n_negatives < 1 or hard_k < 1:
        raise ValueError('Invalid sampling parameters')
    rng = np.random.default_rng(seed)
    positives, negatives = [], []
    corpus_ids = set(corpus)
    if not eligible_ids or len(set(eligible_ids)) != len(eligible_ids):
        raise ValueError('Invalid eligible claim IDs')
    for q in sorted(eligible_ids):
        gold = {d for d, r in qrels[q].items() if r > 0}
        ids = candidates[q]
        if not gold or len(set(ids)) != len(ids) or not (gold | set(ids) | set(cited[q])) <= corpus_ids:
            raise ValueError(f'Invalid annotations or candidates for claim {q}')
        ranks = {d: i for i, d in enumerate(ids, 1)}
        banned = gold | set(cited[q])
        for d in sorted(gold):
            positives.append((q, d, 1, 'gold_positive', 'Positive', ranks.get(d)))
        if strategy == 'hard' and len(ids) < hard_k:
            raise ValueError(f'Hard pool depth unavailable for claim {q}')
        pool = sorted(corpus_ids - banned) if strategy == 'random' else [d for d in ids[:hard_k] if d not in banned]
        if len(pool) < n_negatives:
            raise ValueError(f'Insufficient {strategy} negatives for claim {q}; no silent fallback')
        for d in rng.choice(pool, size=n_negatives, replace=False):
            d = int(d)
            negatives.append((q, d, 0, 'random_negative' if strategy == 'random' else 'hybrid_hard_negative', 'Unjudged', ranks.get(d)))
    frame = pd.DataFrame(positives + negatives, columns=['claim_id','doc_id','label','sampling_source','annotation_status','hybrid_rank'])
    frame['hybrid_rank'] = frame['hybrid_rank'].astype('Int64')
    return frame


def validate_pairs(frame, corpus, train_queries, train_qrels, cited, eligible_ids, n_negatives):
    if frame[['claim_id','doc_id','label']].isna().any().any() or frame.duplicated(['claim_id','doc_id']).any():
        raise ValueError('Missing or duplicate training pairs')
    if not set(frame.label) <= {0,1} or set(frame.claim_id) != set(eligible_ids):
        raise ValueError('Invalid labels or training population')
    if not set(frame.claim_id) <= set(train_queries) or not set(frame.doc_id) <= set(corpus):
        raise ValueError('Training IDs outside the allowed split or corpus')
    for q, group in frame.groupby('claim_id'):
        gold = {d for d, r in train_qrels[q].items() if r > 0}
        pos = set(group.loc[group.label == 1, 'doc_id'])
        neg = set(group.loc[group.label == 0, 'doc_id'])
        if not gold or pos != gold or len(neg) != n_negatives or neg & (gold | set(cited[q])):
            raise ValueError(f'Invalid positive/negative labels for claim {q}')
