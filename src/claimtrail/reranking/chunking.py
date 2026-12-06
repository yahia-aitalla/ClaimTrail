"""Query-aware chunking ported from notebook 03."""

def build_document_chunks(
    document: str,
    query_token_count: int,
    tokenizer,
    max_length: int = 512,
    overlap: int = 0
) -> list[str]:

    special_tokens = (
        tokenizer.num_special_tokens_to_add(pair=True)
    )

    token_budget = (
        max_length - query_token_count - special_tokens
    )

    if not 0 <= overlap < token_budget:
        raise ValueError("Invalid overlap or token budget")

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required")

    encoding = tokenizer(
        document,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    offsets = encoding["offset_mapping"]
    n_tokens = len(encoding["input_ids"])

    # Preserve short documents.
    if n_tokens <= token_budget:
        return [document]

    chunks = []
    start = 0

    while start < n_tokens:

        end = min(start + token_budget, n_tokens)

        # Account for possible changes during re-tokenization.
        while end > start:

            chunk = document[
                offsets[start][0]:
                offsets[end - 1][1]
            ]

            chunk_length = len(
                tokenizer(
                    chunk,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False
                )["input_ids"]
            )

            if chunk_length <= token_budget:
                break

            end -= 1

        if end <= start:
            raise ValueError("Invalid document chunk")

        chunks.append(chunk)

        if end == n_tokens:
            break

        start = max(start + 1, end - overlap)

    return chunks
