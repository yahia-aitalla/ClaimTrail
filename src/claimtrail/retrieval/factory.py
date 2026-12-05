import json
from pathlib import Path
from .base import Retriever
from .tfidf import TFIDFRetriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever

METHODS = ("TF-IDF", "BM25", "BM25-tuned", "MiniLM-document", "MiniLM-chunk",
           "BGE-document", "Hybrid-BM25-BGE")


def load_corpus(root: Path) -> dict[int, str]:
    with (root / "data/processed/corpus.json").open(encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def load_config(root: Path) -> dict:
    with (root / "configs/retrieval.json").open(encoding="utf-8") as f:
        return json.load(f)


def build_retrievers(corpus: dict[int, str], config: dict, artifacts_dir: Path,
                     methods: tuple[str, ...] = METHODS,
                     device: str | None = None) -> dict[str, Retriever]:
    """Build requested engines and share dependencies instead of duplicating models."""
    built = {}
    models = {}
    def dense(name: str, spec: dict, representation: str):
        from sentence_transformers import SentenceTransformer
        model_name = spec["model_name"]
        revision = spec.get("revision")
        if model_name not in models:
            kw = {} if revision is None else {"revision": revision}
            models[model_name] = SentenceTransformer(model_name, device=device, **kw)
        return DenseRetriever(
            corpus, model_name=model_name, model=models[model_name],
            cache_dir=artifacts_dir / name, max_seq_length=spec["max_seq_length"],
            dimension=spec["embedding_dimension"], representation=representation,
            query_prompt=spec.get("query_prefix"), document_prompt=spec.get("document_prompt"),
            chunk_max_length=spec.get("chunk_max_length", 240),
            chunk_overlap=spec.get("chunk_overlap", 48), revision=revision,
            batch_size=config.get("encoding_batch_size", 32), device=device,
        )
    def get(method: str):
        if method in built:
            return built[method]
        if method == "TF-IDF":
            engine = TFIDFRetriever(corpus)
        elif method in {"BM25", "BM25-tuned"}:
            spec = config["bm25_baseline"] if method == "BM25" else config["lexical"]
            engine = BM25Retriever(corpus, k1=spec["k1"], b=spec["b"])
        elif method.startswith("MiniLM-") and method in METHODS:
            engine = dense("minilm", config["minilm"], method.split("-")[1])
        elif method == "BGE-document":
            engine = dense("bge", config["dense"], "document")
        elif method == "Hybrid-BM25-BGE":
            f = config["fusion"]
            engine = HybridRetriever(get("BM25-tuned"), get("BGE-document"),
                                     f["candidate_k"], f["rank_constant"])
        else:
            raise ValueError(f"Unknown retriever: {method}")
        built[method] = engine
        return engine
    return {method: get(method) for method in methods}
