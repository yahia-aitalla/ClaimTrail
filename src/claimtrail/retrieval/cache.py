import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any
import numpy as np


def validate_embeddings(embeddings: np.ndarray, count: int, dimension: int) -> None:
    if embeddings.shape != (count, dimension) or embeddings.dtype != np.float32:
        raise ValueError("Unexpected embedding shape or dtype.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5):
        raise ValueError("Embeddings must have unit L2 norm.")


def encode_with_cache(texts: list[str], model: Any, model_name: str,
                      cache_dir: Path, cache_name: str, dimension: int = 384,
                      batch_size: int = 32, document_prompt: str | None = None,
                      revision: str | None = None) -> np.ndarray:
    """Reuse exact notebook fingerprints when revision is unspecified.

    None omits the prompt key (MiniLM); empty string preserves BGE's key.
    A supplied revision changes the fingerprint and forces re-encoding.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_name}.npz"
    config = {"model": model_name, "max_seq_length": model.max_seq_length,
              "normalize_embeddings": True}
    if document_prompt is not None:
        config["prompt"] = document_prompt
    config["texts"] = texts
    if revision is not None:
        config["revision"] = revision
    fingerprint = hashlib.sha256(json.dumps(config, ensure_ascii=False).encode("utf-8")).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if stored["fingerprint"].item() == fingerprint:
                vectors = stored["embeddings"]
                validate_embeddings(vectors, len(texts), dimension)
                print(f"Loading cached embeddings: {path}")
                return np.ascontiguousarray(vectors)
    options = {} if document_prompt is None else {"prompt": document_prompt}
    start = perf_counter()
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True, **options)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    validate_embeddings(vectors, len(texts), dimension)
    # Atomic replacement avoids incomplete files after interrupted encoding.
    with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez(temp_path, embeddings=vectors, fingerprint=np.array(fingerprint))
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Encoded {len(texts)} texts in {perf_counter() - start:.2f}s: {path}")
    return vectors
