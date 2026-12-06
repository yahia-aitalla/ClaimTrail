"""Search the existing corpus using a configurable retrieval + reranking pipeline."""
import argparse
from pathlib import Path
from claimtrail.retrieval.factory import load_corpus, load_config, build_retrievers
from claimtrail.reranking import load_reranking_config, build_reranker, RerankedRetriever

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claim")
    parser.add_argument("--profile")
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--retrieval-device", default="cpu")
    parser.add_argument("--retriever", default="Hybrid-BM25-BGE")
    args = parser.parse_args()
    overrides = {k: getattr(args, k) for k in ("candidate_k", "top_k", "batch_size", "device") if getattr(args, k) is not None}
    config = load_reranking_config(ROOT, args.profile, **overrides)
    corpus = load_corpus(ROOT)
    retriever = build_retrievers(corpus=corpus, config=load_config(ROOT),
                                artifacts_dir=ROOT / "artifacts/retrieval",
                                methods=(args.retriever,), device=args.retrieval_device)[args.retriever]
    pipeline = RerankedRetriever(retriever, build_reranker(corpus, config, ROOT), config)
    print("Score type:", "original retrieval score" if config.method == "identity" else "raw cross-encoder logit")
    for rank, (doc_id, score) in enumerate(pipeline.search(args.claim), 1):
        print(f"{rank:2d} | {doc_id} | {score: .5f} | {corpus[doc_id].split(chr(10))[0]}")


if __name__ == "__main__":
    main()
