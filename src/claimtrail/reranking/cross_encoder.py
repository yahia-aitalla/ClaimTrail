"""Raw-logit cross-encoder inference and optional query-aware chunks."""
from collections.abc import Mapping, Sequence
from pathlib import Path
import numpy as np
from .chunking import build_document_chunks
from .config import RerankingConfig


def resolve_device(requested):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type == "cuda" and (not torch.cuda.is_available() or
            device.index is not None and device.index >= torch.cuda.device_count()):
        raise RuntimeError(f"CUDA device unavailable: {device}")
    return device


class TransformersScorer:
    """Load a one-logit classifier once; preserve notebook FP32 inference."""
    def __init__(self, config, root_dir):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.device = resolve_device(config.device)
        source = config.model_name_or_path
        if config.local_checkpoint:
            path = Path(root_dir) / source
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"Missing saved checkpoint: {path}")
            source = str(path.resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=config.local_checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=config.local_checkpoint
        ).to(device=self.device, dtype=torch.float32).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected one relevance logit, not a multi-label/NLI model")
        self.config = config

    def score(self, query, documents, *, truncate=True):
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(documents), self.config.batch_size):
                batch = documents[start:start + self.config.batch_size]
                inputs = self.tokenizer(
                    [query] * len(batch), batch, padding=True,
                    truncation=truncate, max_length=self.config.max_length,
                    return_tensors="pt"
                )
                if inputs['input_ids'].shape[1] > self.config.max_length:
                    raise ValueError("Pair exceeds configured token budget")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                scores.extend(self.model(**inputs).logits.reshape(-1).float().cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)


class CrossEncoderReranker:
    """Rerank IDs using corpus text; never change candidate membership."""
    def __init__(self, corpus: Mapping[int, str], config: RerankingConfig, scorer):
        self.corpus = corpus
        self.config = config
        self.scorer = scorer

    def rerank(self, query: str, candidate_doc_ids: Sequence[int]) -> list[tuple[int, float]]:
        ids = list(candidate_doc_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate documents")
        if not ids:
            return []
        documents = [self.corpus[doc_id] for doc_id in ids]
        if self.config.representation == "document":
            scores = self._checked_scores(query, documents, truncate=True)
        else:
            tokenizer = self.scorer.tokenizer
            query_tokens = len(tokenizer(query, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])
            chunks, owners = [], []
            for index, document in enumerate(documents):
                parts = build_document_chunks(document, query_tokens, tokenizer,
                                              self.config.max_length, self.config.overlap)
                chunks.extend(parts)
                owners.extend([index] * len(parts))
            chunk_scores = self._checked_scores(query, chunks, truncate=False)
            scores = np.full(len(ids), -np.inf)
            np.maximum.at(scores, owners, chunk_scores)
        order = np.argsort(-scores, kind="stable")
        return [(ids[i], float(scores[i])) for i in order]

    def _checked_scores(self, query, documents, *, truncate):
        scores = np.asarray(self.scorer.score(query, documents, truncate=truncate), dtype=np.float64)
        if scores.shape != (len(documents),) or not np.isfinite(scores).all():
            raise ValueError("Invalid relevance scores")
        return scores

    def synchronize(self):
        self.scorer.synchronize()
