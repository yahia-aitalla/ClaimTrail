"""Run configurable reranking experiments on saved candidate rankings."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd

from claimtrail.reranking import load_reranking_config, build_reranker
from claimtrail.reranking.evaluation import (run_reranking, compare_reference,
                                              query_metrics, bootstrap_comparisons, metric_dict)
from claimtrail.reranking.datasets import load_dataset, verify_external_alignment, validate_rankings, read_json, write_json, ids_to_int

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_NAMES = {"hybrid-only": "Hybrid", "minilm-pretrained": "MiniLM-Pretrained",
                   "bge-reranker": "BGE-Reranker", "minilm-random": "MiniLM-Random",
                   "minilm-hard": "MiniLM-Hard"}


def load_benchmark(root, dataset, corpus, candidate_file=None, retriever_name="Hybrid-BM25-BGE"):
    queries, qrels = load_dataset(root, dataset, corpus)
    retrieval_dir = root / "artifacts/retrieval/evaluation"
    if dataset == "validation":
        path = candidate_file or retrieval_dir / "validation_candidates.json"
    else:
        verify_external_alignment(root, corpus)
        path = candidate_file or retrieval_dir / "beir_scifact/test_rankings.json"
    raw = read_json(path)
    if retriever_name in raw:
        raw = raw[retriever_name]
    elif dataset != "validation" and candidate_file is None:
        raise KeyError(f"Missing retriever {retriever_name}")
    candidates = ids_to_int(raw)
    validate_rankings(candidates, queries, corpus)
    return queries, qrels, candidates, path


def evaluate_saved(args, corpus):
    queries, qrels = load_dataset(ROOT, args.dataset, corpus)
    if args.dataset in {"beir", "official-dev"}:
        verify_external_alignment(ROOT, corpus)
    raw = read_json(args.rankings_file)
    if args.include_retrieval_baselines:
        if args.dataset == "validation":
            raise ValueError("Full validation retrieval rankings were not saved")
        extra = read_json(ROOT / "artifacts/retrieval/evaluation/beir_scifact/test_rankings.json")
        for name, ranks in extra.items():
            name = "Hybrid" if name == "Hybrid-BM25-BGE" else name
            if name in raw:
                common = ids_to_int(raw[name]); candidate = ids_to_int(ranks)
                if any(ids != candidate[q][:len(ids)] for q, ids in common.items()):
                    raise ValueError(f"Conflicting rankings for {name}")
            else:
                raw[name] = ranks
    names = args.profiles or list(raw)
    depth = 30 if args.candidate_k is None else args.candidate_k
    if len(set(names)) != len(names):
        raise ValueError("Selected model names must be unique")
    if depth < 10:
        raise ValueError("Saved evaluation requires depth >= 10")
    rankings = {}
    for name in names:
        full = ids_to_int(raw[name])
        validate_rankings(full, queries, corpus, depth)
        rankings[name] = {q: ids[:depth] for q, ids in full.items()}
    # For the named historical notebook runs, check full top-30 candidate membership.
    # An arbitrary new experiment can legitimately use a different retriever.
    if "Hybrid" in raw:
        hybrid = ids_to_int(raw["Hybrid"])
        for model in ("MiniLM-Pretrained", "MiniLM-Random", "MiniLM-Hard", "BGE-Reranker"):
            if model in raw:
                check = ids_to_int(raw[model])
                if set(check) != set(hybrid) or any(set(check[q]) != set(hybrid[q]) for q in hybrid):
                    raise ValueError(f"Historical reranker changed candidate membership: {model}")
    ks = sorted({k for k in (1, 3, 5, 10, 20, 30, depth) if k <= depth})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output_dir or ROOT / "artifacts/reranking/experiments" / f"{args.dataset}_saved_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    rows = [{"profile": n, **metric_dict(args.dataset, r, qrels, ks)} for n, r in rankings.items()]
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    write_json(out / "rankings.json", rankings)
    write_json(out / "config.json", {"dataset": args.dataset, "rankings_source": str(args.rankings_file),
        "n_queries": len(queries), "n_evaluable": sum(any(r > 0 for r in d.values()) for d in qrels.values()),
        "candidate_k": depth, "inference": False, "include_retrieval_baselines": args.include_retrieval_baselines})
    save_statistics(out, args, rankings, qrels)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print(f"Results: {out}")


def save_statistics(out, args, rankings, qrels):
    if not args.bootstrap_reference:
        return
    ref = args.bootstrap_reference
    if ref not in rankings or len(rankings) < 2:
        raise ValueError("Bootstrap reference must be a selected model")
    per_query = {n: query_metrics(args.dataset, r, qrels) for n, r in rankings.items()}
    rows = [{"profile": n, "claim_id": q, **m} for n, records in per_query.items() for q, m in records.items()]
    pd.DataFrame(rows).to_csv(out / "query_level_metrics.csv", index=False)
    comparisons = [(n, ref) for n in rankings if n != ref]
    pd.DataFrame(bootstrap_comparisons(per_query, comparisons)).to_csv(out / "paired_bootstrap.csv", index=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["validation", "official-dev", "beir"], default="validation")
    parser.add_argument("--profiles", nargs="+", default=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--device")
    parser.add_argument("--candidate-file", type=Path)
    parser.add_argument("--rankings-file", type=Path, help="Evaluate saved model rankings without inference")
    parser.add_argument("--include-retrieval-baselines", action="store_true", help="Merge saved retrieval methods in evaluation-only mode")
    parser.add_argument("--retriever", default="Hybrid-BM25-BGE")
    parser.add_argument("--check-reference", action="store_true", help="Compare saved BEIR notebook rankings, logits and metrics")
    parser.add_argument("--bootstrap-reference", help="Compare every selected model to this selected reference")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.rankings_file:
        if args.check_reference or args.candidate_file or args.retriever != "Hybrid-BM25-BGE" or any(getattr(args, k) is not None for k in ("batch_size", "max_length", "device", "top_k", "config")):
            parser.error("Saved evaluation does not accept inference options")
        from claimtrail.retrieval.factory import load_corpus
        corpus = load_corpus(ROOT)
        evaluate_saved(args, corpus)
        return
    if args.include_retrieval_baselines:
        parser.error("--include-retrieval-baselines requires --rankings-file")
    if args.check_reference and (args.dataset != "beir" or args.candidate_file is not None or args.retriever != "Hybrid-BM25-BGE"):
        parser.error("Reference check requires the original BEIR hybrid candidates")
    if args.dataset == "validation" and args.retriever != "Hybrid-BM25-BGE" and args.candidate_file is None:
        parser.error("Validation has only saved hybrid candidates; provide --candidate-file")
    from claimtrail.retrieval.factory import load_corpus
    corpus = load_corpus(ROOT)
    queries, qrels, candidates, candidate_path = load_benchmark(
        ROOT, args.dataset, corpus, args.candidate_file, args.retriever)
    config_path = args.config or ROOT / "configs/reranking.json"
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    profiles = args.profiles or [read_json(config_path)["default_profile"]]
    if len(set(profiles)) != len(profiles):
        parser.error("Profiles must be unique")
    if args.bootstrap_reference and (args.bootstrap_reference not in profiles or len(profiles) < 2):
        parser.error("Bootstrap requires a selected reference plus another profile")
    overrides = {name: getattr(args, name) for name in ("candidate_k", "top_k", "batch_size", "max_length", "device")
                 if getattr(args, name) is not None}
    configs = {name: load_reranking_config(ROOT, name, config_path, **overrides) for name in profiles}
    if args.check_reference:
        reference_dir = ROOT / "artifacts/reranking/evaluation/beir_scifact"
        reference_rankings = read_json(reference_dir / "test_rankings.json")
        reference_scores = read_json(reference_dir / "test_reranker_scores.json")
        reference_metrics = read_json(reference_dir / "test_all_metrics.json")
        if any(name not in REFERENCE_NAMES or cfg.candidate_k != 30 or cfg.batch_size != 16 or cfg.max_length != 512
               or cfg.representation != "document" for name, cfg in configs.items()):
            parser.error("Reference check requires original document profiles, depth 30, batch 16, length 512")
    if args.bootstrap_reference and any(c.candidate_k < 10 for c in configs.values()):
        parser.error("Bootstrap requires candidate depth >= 10")
    if args.bootstrap_reference and len({c.candidate_k for c in configs.values()}) != 1:
        parser.error("Bootstrap compares profiles on identical candidate depth")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output_dir or ROOT / "artifacts/reranking/experiments" / f"{args.dataset}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", {"dataset": args.dataset, "candidate_file": str(candidate_path),
                                     "retriever": args.retriever, "profiles": {n: asdict(c) for n, c in configs.items()}})
    rows, parity_rows = [], []
    all_rankings, all_scores = {}, {}
    for name, config in configs.items():
        print(f"Running {name} on {len(queries)} queries, candidate_k={config.candidate_k}", flush=True)
        if any(len(ids) < config.candidate_k for ids in candidates.values()):
            raise ValueError(f"Saved candidates too shallow for {name}; regenerate retrieval candidates")
        reranker = build_reranker(corpus, config, ROOT)
        rankings, scores, diagnostics = run_reranking(reranker, queries, candidates, config.candidate_k)
        ks = sorted({k for k in (1, 3, 5, 10, 20, 30, config.top_k, config.candidate_k) if k <= config.candidate_k})
        metrics = metric_dict(args.dataset, rankings, qrels, ks)
        baseline = metric_dict(args.dataset, {q: ids[:config.candidate_k] for q, ids in candidates.items()}, qrels, ks)
        np.testing.assert_allclose(metrics[f"Recall@{config.candidate_k}"], baseline[f"Recall@{config.candidate_k}"], atol=1e-10)
        latency = pd.DataFrame(diagnostics)
        row = {"profile": name, "candidate_k": config.candidate_k, "top_k": config.top_k,
               **metrics, "mean_reranking_ms": float(latency.latency_ms.mean()),
               "p95_reranking_ms": float(latency.latency_ms.quantile(.95))}
        rows.append(row)
        all_rankings[name], all_scores[name] = rankings, scores
        latency.to_csv(out / f"latency_{name}.csv", index=False)
        if args.check_reference:
            ref = REFERENCE_NAMES[name]
            expected = ids_to_int(reference_rankings[ref])
            if name == "hybrid-only":
                if rankings != expected:
                    raise AssertionError("Hybrid reference rankings differ")
                max_error = None
            else:
                expected_scores = {int(q): {int(d): float(s) for d, s in docs.items()} for q, docs in reference_scores[ref].items()}
                max_error = compare_reference(rankings, scores, expected, expected_scores)
            for metric, value in metrics.items():
                if metric in reference_metrics[ref]:
                    np.testing.assert_allclose(value, reference_metrics[ref][metric], atol=1e-5, rtol=0)
            parity_rows.append({"profile": name, "queries": len(queries), "max_logit_error": max_error, "status": "PASS"})
        del reranker
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Persist completed profiles in a fresh experiment directory.
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        write_json(out / "rankings.json", all_rankings)
        write_json(out / "scores.json", all_scores)
        if parity_rows:
            pd.DataFrame(parity_rows).to_csv(out / "reference_parity.csv", index=False)
    save_statistics(out, args, all_rankings, qrels)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
