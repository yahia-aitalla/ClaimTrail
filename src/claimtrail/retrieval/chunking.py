from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_id: int
    chunk_index: int
    char_start: int
    char_end: int
    text: str


def build_chunks(corpus: dict[int, str], tokenizer: Any,
                 max_length: int = 240, overlap: int = 48) -> list[Chunk]:
    """Reproduce the notebook's overlapping token windows and text offsets."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer is required for character offsets.")
    special = tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < max_length - special:
        raise ValueError("Invalid chunk length or overlap.")
    chunks = []
    for doc_id in sorted(corpus):
        document = corpus[doc_id]
        encoded = tokenizer(
            document, max_length=max_length, truncation=True, stride=overlap,
            return_overflowing_tokens=True, return_offsets_mapping=True,
            add_special_tokens=True, padding=False,
        )
        for chunk_index, offsets in enumerate(encoded["offset_mapping"]):
            valid = [(start, end) for start, end in offsets if end > start]
            if not valid:
                continue
            start, end = valid[0][0], valid[-1][1]
            chunks.append(Chunk(len(chunks), doc_id, chunk_index,
                                start, end, document[start:end]))
    if {chunk.doc_id for chunk in chunks} != set(corpus):
        raise ValueError("At least one document has no tokenizable chunk.")
    return chunks


def validate_chunk_lengths(chunks: list[Chunk], tokenizer: Any,
                           max_seq_length: int, batch_size: int = 128) -> None:
    for start in range(0, len(chunks), batch_size):
        texts = [c.text for c in chunks[start:start + batch_size]]
        encoded = tokenizer(texts, truncation=False, padding=False,
                            add_special_tokens=True, verbose=False)
        if any(len(ids) > max_seq_length for ids in encoded["input_ids"]):
            raise ValueError("A chunk exceeds the encoder's sequence limit.")
