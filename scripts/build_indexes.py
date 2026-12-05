import argparse
from pathlib import Path
from claimtrail.retrieval.factory import METHODS, build_retrievers, load_config, load_corpus


def main():
    parser = argparse.ArgumentParser(description="Prepare retrieval embedding caches and indexes.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["Hybrid-BM25-BGE"])
    args = parser.parse_args()
    corpus = load_corpus(args.root)
    engines = build_retrievers(corpus, load_config(args.root),
                               args.root / "artifacts/retrieval", tuple(args.methods), args.device)
    print(f"Prepared {len(engines)} engine(s) for {len(corpus)} documents.")
    print("Dense embedding caches are persisted; FAISS and lexical indexes are rebuilt in memory on startup.")
    for name in engines:
        print(name)


if __name__ == "__main__":
    main()
