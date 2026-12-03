"""Data preparation utilities for scientific document retrieval."""


def build_document_text(document: dict) -> str:
    """
    Combine the title and abstract of a scientific document
    into a single text representation.
    """

    # Remove unnecessary whitespace around the document title.
    title = document["title"].strip()

    # The abstract is originally a list of sentences.
    # Join these sentences to obtain a continuous text.
    abstract = " ".join(document["abstract"])

    # Combine the title and abstract.
    # The newline separates the two parts of the document.
    return f"{title}\n{abstract}"


def build_retrieval_corpus(
    documents: list[dict]
) -> dict[int, str]:
    """
    Convert raw scientific documents into an indexed dictionary.

    Each document identifier is associated with its full text.
    """

    # Initialize an empty dictionary.
    retrieval_corpus = {}

    # Process each scientific document independently.
    for document in documents:

        doc_id = int(document["doc_id"])

        # Transform the raw document into a single text.
        document_text = build_document_text(document)

        # Associate the document identifier with its text.
        retrieval_corpus[doc_id] = document_text

    return retrieval_corpus


def build_queries(
    claims: list[dict]
) -> dict[int, str]:
    """
    Extract claim identifiers and texts from raw annotations.

    Evidence and labels are intentionally excluded because
    they must not be available to the retrieval model.
    """

    return {
        int(claim["id"]): claim["claim"]
        for claim in claims
    }