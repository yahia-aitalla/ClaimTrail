from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
BEIR_K_VALUES = (1, 3, 5, 10, 20, 30, 100)


def load_beir_scifact(root: Path, indexed_corpus: dict[int, str], *,
                     expected_corpus_size: int = 5183, expected_query_count: int = 300):
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    directory = root / "data/external/beir"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "scifact"
    if not (path / "qrels/test.tsv").is_file():
        path = Path(util.download_and_unzip(BEIR_URL, str(directory)))
    corpus, queries, qrels = GenericDataLoader(data_folder=str(path)).load(split="test")
    if len(corpus) != expected_corpus_size or len(queries) != expected_query_count or set(queries) != set(qrels):
        raise ValueError("Unexpected BEIR SciFact dataset.")
    if {int(d) for d in corpus} != set(indexed_corpus):
        raise ValueError("BEIR corpus IDs differ from indexed corpus.")
    for doc_id, doc in corpus.items():
        text = doc["title"] + "\n" + doc["text"]
        if " ".join(text.split()) != " ".join(indexed_corpus[int(doc_id)].split()):
            raise ValueError(f"Corpus text mismatch: {doc_id}")
    if any(int(d) not in indexed_corpus for docs in qrels.values() for d in docs):
        raise ValueError("Unknown BEIR judgment document ID.")
    return {int(q): text for q, text in queries.items()}, qrels


def evaluate_beir(rankings: dict[int, list[int]], qrels: dict,
                  k_values: tuple[int, ...] = BEIR_K_VALUES) -> dict[str, float]:
    from beir.retrieval.evaluation import EvaluateRetrieval
    if set(map(str, rankings)) != set(qrels):
        raise ValueError("Rankings and Qrels do not match.")
    top_k = max(k_values)
    if any(len(docs) > top_k or len(docs) != len(set(docs)) for docs in rankings.values()):
        raise ValueError("Invalid ranking.")
    run = {str(q): {str(d): float(top_k - rank + 1)
                    for rank, d in enumerate(docs, start=1)}
           for q, docs in rankings.items()}
    ndcg, maps, recall, precision = EvaluateRetrieval.evaluate(
        qrels, run, list(k_values), ignore_identical_ids=False)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, run, list(k_values), metric="mrr")
    return {**ndcg, **maps, **recall, **precision, **mrr}
