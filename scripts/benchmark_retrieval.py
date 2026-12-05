import argparse
import json
from pathlib import Path
import pandas as pd
from claimtrail.retrieval.factory import METHODS, build_retrievers, load_config, load_corpus
from claimtrail.evaluation import evaluate_retrieval, run_retrieval
from claimtrail.evaluation.beir_evaluation import BEIR_K_VALUES, load_beir_scifact, evaluate_beir


def load_internal(root: Path, split: str):
    with (root / "data/processed/queries.json").open(encoding="utf-8") as f:
        queries = {int(q): text for q, text in json.load(f)[split].items()}
    with (root / "data/processed/qrels.json").open(encoding="utf-8") as f:
        qrels = {int(q): {int(d): int(r) for d, r in docs.items()}
                 for q, docs in json.load(f)[split].items()}
    if set(queries) != set(qrels):
        raise ValueError("Queries and qrels differ.")
    return queries, qrels


def main():
    parser = argparse.ArgumentParser(description="Reproduce the frozen retrieval benchmarks.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--split", choices=["validation", "beir"], default="validation")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    root = args.root
    config, corpus = load_config(root), load_corpus(root)
    if args.split == "beir":
        queries, qrels = load_beir_scifact(root, corpus)
        ks = BEIR_K_VALUES
    else:
        queries, qrels = load_internal(root, config["evaluation_split"])
        ks = (1, 3, 5, 10, 20, 30)
    engines = build_retrievers(corpus, config, root / "artifacts/retrieval",
                               tuple(args.methods), args.device)
    output = root / "artifacts/retrieval/evaluation/modular" / args.split
    output.mkdir(parents=True, exist_ok=True)
    metrics_by_method, rankings_by_method, rows = {}, {}, []
    for name, retriever in engines.items():
        print(f"Evaluating {name} on {len(queries)} queries")
        rankings, diagnostics = run_retrieval(retriever.search, queries, max(ks))
        if any(len(ids) > max(ks) or len(ids) != len(set(ids)) or
               any(d not in corpus for d in ids) for ids in rankings.values()):
            raise ValueError(f"Invalid rankings from {name}.")
        if args.split == "beir":
            metrics = evaluate_beir(rankings, qrels, ks)
        else:
            frame = evaluate_retrieval(rankings, qrels, ks)
            metrics = {f"{label}@{k}": float(frame.loc[k, col])
                       for k in ks for col, label in [("recall", "Recall"),
                       ("precision", "P"), ("MRR", "MRR"), ("ndcg", "NDCG")]}
        metrics_by_method[name] = metrics
        rankings_by_method[name] = rankings
        diagnostics.to_csv(output / f"{name}_diagnostics.csv", index=False)
        rows.append({"method": name, **metrics,
                     "mean_latency_ms": diagnostics.latency_ms.mean(),
                     "p95_latency_ms": diagnostics.latency_ms.quantile(.95)})
    table = pd.DataFrame(rows).set_index("method")
    table.to_csv(output / "metrics.csv")
    for filename, payload in [("rankings.json", rankings_by_method),
                              ("all_metrics.json", metrics_by_method)]:
        with (output / filename).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    print(table[["NDCG@10", "Recall@10", "Recall@30", "MRR@10"]].round(5))
    print(f"Saved results: {output}")


if __name__ == "__main__":
    main()
