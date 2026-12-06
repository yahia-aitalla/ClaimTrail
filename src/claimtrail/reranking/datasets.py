"""Dataset loading and integrity checks, without loading neural models."""
from pathlib import Path
from claimtrail.data.loader import load_json as read_json, load_jsonl as read_jsonl, save_json
from claimtrail.data.qrels import build_qrels as evidence_qrels
from claimtrail.data.preprocessing import build_queries
from claimtrail.evaluation.beir_evaluation import load_beir_scifact


def write_json(path, data):
    """Compatibility adapter for the V2 path-first, strict JSON writer."""
    save_json(data, path, allow_nan=False)


def int_queries(data):
    return {int(q): text for q, text in data.items()}


def int_qrels(data):
    return {int(q): {int(d): int(r) for d, r in docs.items()} for q, docs in data.items()}


def ids_to_int(rankings):
    return {int(q): [int(d) for d in docs] for q, docs in rankings.items()}


def validate_rankings(rankings, queries, corpus, depth=None):
    if set(rankings) != set(queries):
        raise ValueError("Ranking and query IDs differ")
    for q, docs in rankings.items():
        if not docs or len(set(docs)) != len(docs) or not set(docs) <= set(corpus):
            raise ValueError(f"Invalid ranking for claim {q}")
        if depth is not None and len(docs) < depth:
            raise ValueError(f"Saved rankings too shallow for claim {q}: need {depth}")


def load_dataset(root, dataset, corpus):
    root = Path(root)
    processed = root / 'data/processed'
    if dataset in {'validation', 'official-dev', 'calibration', 'train'}:
        split = dataset.replace('-', '_')
        queries = int_queries(read_json(processed / 'queries.json')[split])
        qrels = int_qrels(read_json(processed / 'qrels.json')[split])
        if dataset == 'official-dev':
            raw = read_jsonl(root / 'data/raw/Scifact/claims_dev.jsonl')
            if queries != build_queries(raw) or qrels != evidence_qrels(raw):
                raise ValueError('Raw and processed Official Dev annotations differ')
    elif dataset == 'beir':
        # Saved-ranking evaluation must not trigger a network download.
        external = root / 'data/external/beir/scifact'
        if not (external / 'qrels/test.tsv').is_file():
            raise FileNotFoundError(f'Missing local BEIR dataset: {external}')
        queries, raw_qrels = load_beir_scifact(root, corpus)
        qrels = int_qrels(raw_qrels)
    else:
        raise ValueError(f'Unknown dataset: {dataset}')
    if set(queries) != set(qrels) or any(not set(docs) <= set(corpus) for docs in qrels.values()):
        raise ValueError('Invalid qrels')
    return queries, qrels


def verify_external_alignment(root, corpus):
    dev, _ = load_dataset(root, 'official-dev', corpus)
    beir, _ = load_dataset(root, 'beir', corpus)
    if dev != beir:
        raise ValueError('Official Dev and BEIR queries differ; cannot reuse rankings')
