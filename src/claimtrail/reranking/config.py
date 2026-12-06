"""Strict, JSON-backed reranking profiles."""
from dataclasses import dataclass
from pathlib import Path
from claimtrail.data.loader import load_json


@dataclass(frozen=True)
class RerankingConfig:
    method: str = "cross-encoder"
    model_name_or_path: str | None = None
    local_checkpoint: bool = False
    candidate_k: int = 30
    top_k: int = 5
    batch_size: int = 16
    max_length: int = 512
    device: str = "auto"
    representation: str = "document"
    overlap: int = 0
    pooling: str = "max"

    def __post_init__(self):
        if self.method not in {"identity", "cross-encoder"}:
            raise ValueError(f"Unknown method: {self.method}")
        if self.method == "cross-encoder" and not self.model_name_or_path:
            raise ValueError("A cross-encoder requires model_name_or_path")
        if self.method == "identity" and self.model_name_or_path is not None:
            raise ValueError("Identity does not load a model")
        for name in ("candidate_k", "top_k", "batch_size", "max_length"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.candidate_k:
            raise ValueError("top_k cannot exceed candidate_k")
        if self.max_length < 4:
            raise ValueError("max_length must be at least 4")
        if self.representation not in {"document", "chunk"}:
            raise ValueError("representation must be document or chunk")
        if type(self.overlap) is not int or not 0 <= self.overlap < self.max_length:
            raise ValueError("Invalid overlap")
        if self.representation == "document" and self.overlap:
            raise ValueError("Overlap only applies to chunk representation")
        if self.pooling != "max":
            raise ValueError("Only the evaluated max pooling is supported")
        if not isinstance(self.local_checkpoint, bool):
            raise ValueError("local_checkpoint must be boolean")
        if not (self.device in {"auto", "cpu", "cuda"} or
                self.device.startswith("cuda:") and self.device[5:].isdigit()):
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")


def load_reranking_config(root_dir, profile=None, config_path=None, **overrides):
    """Merge common defaults, named profile and explicit runtime overrides."""
    root = Path(root_dir)
    path = Path(config_path) if config_path else root / "configs/reranking.json"
    if config_path and not path.is_absolute():
        path = root / path
    data = load_json(path)
    name = profile if profile is not None else data["default_profile"]
    if name not in data["profiles"]:
        raise ValueError(f"Unknown profile {name!r}; choices: {list(data['profiles'])}")
    return RerankingConfig(**{**data.get("defaults", {}), **data["profiles"][name], **overrides})
