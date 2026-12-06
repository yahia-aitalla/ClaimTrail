"""Exploratory overlap audit; similarity is a flag, not proof of leakage."""
import numpy as np
import pandas as pd
from claimtrail.data.splitting import normalize_claim as normalize


def audit_overlap(reference_queries, target_queries, reference_qrels, target_qrels, threshold=.70):
    """Fit character TF-IDF on reference text only, then transform target text.

    Threshold is an audit rule, not a semantic equivalence classifier. Reports
    document overlap separately from text similarity (fixed-corpus retrieval).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not 0 <= threshold <= 1 or not reference_queries or not target_queries:
        raise ValueError('Invalid audit population or threshold')
    refs, targets = sorted(reference_queries), sorted(target_queries)
    ref_text = [normalize(reference_queries[q]) for q in refs]
    target_text = [normalize(target_queries[q]) for q in targets]
    tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), lowercase=False, norm='l2')
    x = tfidf.fit_transform(ref_text)
    scores = cosine_similarity(tfidf.transform(target_text), x)
    ref_gold = {q: {d for d,r in reference_qrels[q].items() if r > 0} for q in refs}
    all_gold = set().union(*ref_gold.values())
    summary, pairs = [], []
    for i,q in enumerate(targets):
        gold = {d for d,r in target_qrels[q].items() if r > 0}
        best = int(np.argmax(scores[i]))
        flagged = [j for j in range(len(refs)) if scores[i,j] >= threshold or ref_text[j] == target_text[i]]
        for j in flagged:
            pairs.append({'target_claim_id': q, 'reference_claim_id': refs[j], 'similarity': float(scores[i,j]),
                          'exact_text': ref_text[j] == target_text[i], 'shared_positive_docs': len(gold & ref_gold[refs[j]])})
        summary.append({'claim_id': q, 'nearest_reference_id': refs[best], 'max_similarity': float(scores[i,best]),
                        'exact_text': target_text[i] in ref_text, 'flagged': bool(flagged),
                        'shared_positive_docs_any': len(gold & all_gold),
                        'flagged_shared_positive': any(gold & ref_gold[refs[j]] for j in flagged)})
    return pd.DataFrame(summary), pd.DataFrame(pairs, columns=['target_claim_id','reference_claim_id','similarity','exact_text','shared_positive_docs'])
